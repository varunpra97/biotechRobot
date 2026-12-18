"""Train the local driver from recorded episodes (GPU computer).

    ../../../.venv-vlm/Scripts/python.exe train.py --episodes <folder> --out <model folder> [--steps 20000]
                                                  [--extra <folder of simulated episodes> --extra-share 0.3]

--episodes is the real arm's folder. --extra (may be given more than once) adds episodes from elsewhere, such
as a simulation of the same task: they are learned from, but the held-out episodes, the reported errors, the
bank of known pictures and the limits for calling Fable come from the real episodes only, and --extra-share
fixes what part of every batch they are, however many there are. So extra data can help or do nothing, and the
held-out error on real episodes with and without it says which.

Which episodes are used: every episode whose meta.json does not say success=false (pass --only-success to
use only the ones judged true). --drivers fable,leader keeps only steps driven by those.

Whose steps: by default every driver's except the local model's own ("local"): in an episode where Fable
had to take over, the model's steps are what went wrong, and Fable's are the lesson. --drivers fable,leader
names the drivers to keep instead.

What the model is asked to copy: the commands the driver sent over the next `chunk` steps, for all seven
joints (measured angles where a step has no command). The robot's program streams commands as fine way-points,
so copying them gives the same motion with the same motor lag. --arm-target measured copies where the arm
really was instead (for a driver whose commands jump far ahead); the gripper is copied from its command either
way (a gripper squeezing a thing sits still, and "stay where you are" would let go of it).

Steps where both the command and the arm stood still (Fable thinking, a person hesitating) are left out, except
the last half second of each episode, so the model learns to stop at the end and nowhere else.

Writes into the model folder: model.pt, config.json (sizes, tasks, joint statistics, the two limits used to
call for Fable), bank.npy (picture summaries of the training set) and report.json (errors on held-out
episodes, in degrees, beside the error of "do not move").
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import episodes as E
import policyio as pio
from model import ChunkPolicy, knn_distance


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", required=True)
    p.add_argument("--extra", action="append", default=[], help="more episodes to learn from (e.g. simulated); never held out")
    p.add_argument("--extra-share", type=float, default=0.3, help="part of each batch drawn from --extra episodes")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--chunk-s", type=float, default=1.5, help="how far ahead one answer reaches, seconds")
    p.add_argument("--lead", type=int, default=0, help="extra steps of look-ahead (with --arm-target measured, to make up for the motors' lag)")
    p.add_argument("--arm-target", choices=("cmd", "measured"), default="cmd")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--drivers", default="", help="comma list of drivers to learn from; empty = all but 'local'")
    p.add_argument("--only-success", action="store_true")
    p.add_argument("--wire-aug", action="store_true", help="teach the model the small colour picture the robot's computer can send "
                   "(shrunk, then JPEG): half the training pictures go through that at a random quality, and the measurements, "
                   "the bank and the limits are taken on pictures sent that way. The model folder then says so and the client uses it")
    p.add_argument("--hold-out", action="append", default=[], help="name of a real episode to keep out of training and measure on (repeatable); 'none' holds none out")
    p.add_argument("--trust-err-deg", type=float, default=2.0, help="a held-out answer counts as right below this arm error "
                   "(mean over the chunk); the limits for calling Fable are set from the right answers only")
    p.add_argument("--still-deg", type=float, default=0.5, help="a step counts as standing still below this much motion in 0.5 s")
    p.add_argument("--no-pretrained", action="store_true", help="do not start from ImageNet weights (tests without a network)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def pose_targets(ep, arm_target):
    """What to copy, per step: the command where there is one (for the arm only with arm_target 'cmd'), else the measured angle."""
    p = ep["q"].astype(np.float32).copy()
    ok = np.isfinite(ep["cmd"])
    if arm_target == "measured":
        ok[:, pio.ARM] = False
    p[ok] = ep["cmd"][ok]
    return p


def moving_steps(p, rate, still_deg):
    """True where p (targets beside measured angles) changes by more than still_deg within the next half second,
    or in the last half second."""
    n, w = len(p), max(1, int(round(0.5 * rate)))
    ahead = np.stack([p[np.minimum(np.arange(n) + k, n - 1)] for k in range(1, w + 1)])
    keep = np.abs(ahead - p).max(axis=(0, 2)) > still_deg
    keep[max(0, n - w):] = True
    return keep


def build(a):
    eps, used, skipped = [], [], []
    want = [d for d in a.drivers.split(",") if d]
    found = [(d, False) for d in E.list_episodes(a.episodes)] + [(d, True) for x in a.extra for d in E.list_episodes(x)]
    for d, extra in found:
        ep = E.load(d)
        m = ep["meta"]
        if m["success"] is False or (a.only_success and m["success"] is not True):
            skipped.append((d.name, "not judged a success"))
            continue
        if len(ep["t"]) < 10:
            skipped.append((d.name, "fewer than 10 steps"))
            continue
        p = pose_targets(ep, a.arm_target)
        keep = moving_steps(np.concatenate([p, ep["q"]], axis=1), m["rate_hz"], a.still_deg)
        names = np.array(m["drivers"])[ep["driver"]]
        keep &= np.isin(names, want) if want else names != "local"
        idx = np.flatnonzero(keep)
        if len(idx) < 10:
            skipped.append((d.name, "fewer than 10 moving steps"))
            continue
        real_rate = 1.0 / max(1e-6, float(np.median(np.diff(ep["t"]))))        # the recorder leaves gaps at standstills
        eps.append({"dir": str(d), "task": m["task"], "rate": m["rate_hz"], "real_rate": real_rate, "idx": idx,
                    "q": ep["q"][idx].astype(np.float32), "p": p[idx], "cam": (m["camera"]["width"], m["camera"]["height"]),
                    "scale": m["depth_scale"], "depth": bool(m.get("has_depth")), "all": len(ep["t"]), "extra": extra})
        used.append(f"{d.parent.name}/{d.name}" if extra else d.name)
    if not any(not e["extra"] for e in eps):
        sys.exit(f"no usable episodes in {a.episodes} (skipped: {skipped})")
    for key, what in (("rate", "step rates"), ("cam", "camera sizes"), ("depth", "depth (some with, some without)")):
        vals = sorted({e[key] for e in eps})
        if len(vals) > 1:
            sys.exit(f"the episodes have different {what}: {vals}. Train on one kind at a time.")
    off = [e for e in eps if abs(e["real_rate"] / e["rate"] - 1) > 0.1]
    if off:
        print(f"WARNING: {len(off)} episodes were not recorded at their stated rate (e.g. {Path(off[0]['dir']).name}: "
              f"{off[0]['real_rate']:.1f} per second, stated {off[0]['rate']:.0f}); motion will be replayed at the wrong speed", flush=True)
    return eps, used, skipped


class Samples(torch.utils.data.Dataset):
    def __init__(self, eps, which, chunk, lead, hw, tasks, wire=None):
        """wire: None = the stored picture; "live" = as the client sends it small (JPEG 95); "train" = half of them
        that way, at a random JPEG quality."""
        self.eps, self.chunk, self.lead, self.hw, self.tasks, self.wire = eps, chunk, lead, hw, tasks, wire
        self.index = [(e, i) for e in which for i in range(len(eps[e]["idx"]))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, n):
        e, i = self.index[n]
        ep = self.eps[e]
        frame = int(ep["idx"][i])
        bgr = E.read_rgb(ep["dir"], frame)
        if self.wire == "live" or (self.wire == "train" and random.random() < 0.5):
            small, _ = pio.small(bgr, None, self.hw)
            quality = pio.WIRE_JPG_QUALITY if self.wire == "live" else random.randint(85, 97)
            bgr = cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
        rgb, d = pio.prep(bgr, E.read_depth(ep["dir"], frame) if ep["depth"] else None, ep["scale"], self.hw)
        last = len(ep["p"]) - 1
        ahead = np.minimum(i + 1 + self.lead + np.arange(self.chunk), last)
        return (torch.from_numpy(rgb), torch.from_numpy(d.astype(np.int32)), torch.from_numpy(ep["q"][i]),
                torch.from_numpy(ep["p"][ahead]), self.tasks.index(ep["task"]), n)


def to_input(rgb, d, device, augment, gen=None):
    """uint8 [B,h,w,3] and int32 [B,h,w] -> float [B,4,h,w] on the GPU, with small shifts and lighting changes in training."""
    mean = torch.tensor(pio.IMAGENET_MEAN, device=device)
    std = torch.tensor(pio.IMAGENET_STD, device=device)
    c = (rgb.to(device).float() / 255.0 - mean) / std
    dd = (d.to(device).float() * 1e-4 / pio.DEPTH_MAX_M).clamp(0, 1)
    x = torch.cat([c, dd[..., None]], dim=-1).permute(0, 3, 1, 2)
    if augment:
        b, _, h, w = x.shape
        gain = 0.8 + 0.4 * torch.rand(b, 1, 1, 1, device=device, generator=gen)
        bias = 0.3 * (torch.rand(b, 1, 1, 1, device=device, generator=gen) - 0.5)
        x = torch.cat([x[:, :3] * gain + bias, x[:, 3:]], dim=1)
        pad = max(2, int(0.03 * min(h, w)))
        xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        dx = torch.randint(0, 2 * pad + 1, (b,), device=device, generator=gen)
        dy = torch.randint(0, 2 * pad + 1, (b,), device=device, generator=gen)
        x = torch.stack([xp[k, :, dy[k]:dy[k] + h, dx[k]:dx[k] + w] for k in range(b)])
    return x.contiguous()


def head_mask(ids, heads):
    """Each decoder skips a fixed fifth of the samples, a different fifth per decoder."""
    ids = ids.long()[:, None]
    e = torch.arange(heads, device=ids.device)[None]
    m = ((ids * 2654435761 + e * 40503) >> 7) % 5 != (e % 5)
    m[~m.any(dim=1)] = True
    return m.float()


@torch.no_grad()
def run_over(net, loader, device, mean, std):
    """Answers for a whole split: mean chunk [N,chunk,7] deg, spread [N] deg, summaries [N,d], truths, current poses."""
    net.eval()
    outs = {k: [] for k in ("pred", "spread", "emb", "true", "q")}
    for rgb, d, q, act, task, _ in loader:
        x = to_input(rgb, d, device, False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            ch, emb = net(x, ((q.to(device) - mean) / std), task.to(device))
        ch = ch.float() * std + mean
        outs["pred"].append(ch.mean(dim=1).cpu())
        outs["spread"].append(ch.std(dim=1).max(dim=-1).values.mean(dim=-1).cpu())
        outs["emb"].append(F.normalize(emb.float(), dim=-1).cpu())
        outs["true"].append(act)
        outs["q"].append(q)
    return {k: torch.cat(v) for k, v in outs.items()}


def errors(r, rate):
    """Mean absolute error in degrees, the model beside 'do not move'."""
    half = min(r["pred"].shape[1] - 1, int(round(0.5 * rate)))
    hold = r["q"][:, None, :].expand_as(r["true"])
    out = {}
    for name, guess in (("model", r["pred"]), ("do_not_move", hold)):
        e = (guess - r["true"]).abs()
        out[name] = {"arm_next_step_deg": float(e[:, 0, pio.ARM].mean()), "arm_at_half_second_deg": float(e[:, half, pio.ARM].mean()),
                     "arm_whole_chunk_deg": float(e[:, :, pio.ARM].mean()), "arm_worst_joint_whole_chunk_deg": float(e[:, :, pio.ARM].mean(dim=(0, 1)).max()),
                     "gripper_whole_chunk_deg": float(e[:, :, pio.GRIPPER].mean())}
    return out


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps, used, skipped = build(a)
    rate = eps[0]["rate"]
    chunk = int(round(a.chunk_s * rate))
    hw = pio.model_size(*eps[0]["cam"])
    tasks = sorted({e["task"] for e in eps})
    real = [i for i, e in enumerate(eps) if not e["extra"]]
    name = lambda i: Path(eps[i]["dir"]).name
    if a.hold_out:
        asked = [n for n in a.hold_out if n != "none"]
        val = [i for i in real if name(i) in asked]
        if len(val) != len(asked):
            sys.exit(f"--hold-out: not among the usable real episodes: {sorted(set(asked) - {name(i) for i in val})}")
    else:
        # every fifth real episode, but never one whose task would be left with fewer than two episodes to learn from
        val = []
        for i in (real[4::5] if len(real) >= 5 else []):
            if sum(eps[j]["task"] == eps[i]["task"] for j in real if j != i and j not in val) >= 2:
                val.append(i)
    for i in val:
        if not any(eps[j]["task"] == eps[i]["task"] for j in real if j not in val):
            sys.exit(f"holding out {name(i)} leaves no episode to learn its task from")
    trn = [i for i in range(len(eps)) if i not in val]
    trn_real, trn_extra = [i for i in trn if not eps[i]["extra"]], [i for i in trn if eps[i]["extra"]]
    all_q = np.concatenate([eps[i]["p"] for i in trn] + [eps[i]["q"] for i in trn])
    mean, std = all_q.mean(axis=0), np.maximum(all_q.std(axis=0), 1.0)
    kept, total = sum(len(e["idx"]) for e in eps), sum(e["all"] for e in eps)
    print(f"{len(eps)} episodes ({len(trn_real)} real + {len(trn_extra)} extra to learn from, {len(val)} real held out), {kept} of {total} steps kept "
          f"({total - kept} standing still), {len(tasks)} task(s), {rate:.0f} steps a second, chunk {chunk} steps, "
          f"picture {hw[1]}x{hw[0]}, depth {'yes' if eps[0]['depth'] else 'NO'}", flush=True)
    if skipped:
        print("left out:", skipped, flush=True)

    cfg = {"d_model": 256, "chunk": chunk, "heads": a.heads, "enc_layers": 4, "dec_layers": 2, "n_tasks": len(tasks), "img_hw": list(hw)}
    net = ChunkPolicy(cfg, pretrained=not a.no_pretrained).to(device)
    back = [p for n, p in net.named_parameters() if n.startswith("backbone")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW([{"params": back, "lr": a.lr * 0.1}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.1, a.lr], total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    mk = dict(batch_size=a.batch, num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=True)
    train_set = Samples(eps, trn, chunk, a.lead, hw, tasks, "train" if a.wire_aug else None)
    live = "live" if a.wire_aug else None
    if trn_extra:
        is_extra = np.array([eps[e]["extra"] for e, _ in train_set.index])
        w = np.where(is_extra, a.extra_share / is_extra.sum(), (1 - a.extra_share) / (~is_extra).sum())
        pick = torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), num_samples=len(train_set), replacement=True)
        loader = torch.utils.data.DataLoader(train_set, sampler=pick, drop_last=len(train_set) >= a.batch, **mk)
        print(f"extra episodes: {int(is_extra.sum())} samples beside {int((~is_extra).sum())} real ones, {a.extra_share:.0%} of every batch", flush=True)
    else:
        loader = torch.utils.data.DataLoader(train_set, shuffle=True, drop_last=len(train_set) >= a.batch, **mk)
    mean_t, std_t = torch.tensor(mean, device=device), torch.tensor(std, device=device)
    gen = torch.Generator(device=device).manual_seed(a.seed)

    step, t0, run = 0, time.time(), 0.0
    net.train()
    while step < a.steps:
        for rgb, d, q, act, task, ids in loader:
            x = to_input(rgb, d, device, True, gen)
            qn = (q.to(device) - mean_t) / std_t
            qn = qn + 0.02 * torch.randn(qn.shape, device=device, generator=gen)
            target = ((act.to(device) - mean_t) / std_t)[:, None]
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                ch, _ = net(x, qn, task.to(device))
            per = (ch.float() - target).abs().mean(dim=(2, 3))                    # [B, E]
            m = head_mask(ids.to(device), a.heads)
            loss = (per * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
            if step % 100 == 0 or step == a.steps:
                print(f"step {step}/{a.steps}  loss {run:.4f}  {step / (time.time() - t0):.1f} steps/s", flush=True)
            if step >= a.steps:
                break

    plain = dict(batch_size=a.batch, num_workers=a.workers, shuffle=False)
    r_trn = run_over(net, torch.utils.data.DataLoader(Samples(eps, trn_real, chunk, a.lead, hw, tasks, live), **plain), device, mean_t, std_t)
    bank = r_trn["emb"]
    if bank.shape[0] > 20000:
        bank = bank[torch.randperm(bank.shape[0], generator=torch.Generator().manual_seed(0))[:20000]]
    report = {"episodes_used": used, "episodes_held_out": [name(i) for i in val], "episodes_left_out": skipped, "steps_kept": kept, "steps_total": total,
              "train_steps": a.steps, "minutes": round((time.time() - t0) / 60, 1), "learned_from": errors(r_trn, rate)}
    if trn_extra:
        r_x = run_over(net, torch.utils.data.DataLoader(Samples(eps, trn_extra, chunk, a.lead, hw, tasks, live), **plain), device, mean_t, std_t)
        report["learned_from_extra"] = errors(r_x, rate)
        report["extra_share"] = a.extra_share
    if val:
        r_val = run_over(net, torch.utils.data.DataLoader(Samples(eps, val, chunk, a.lead, hw, tasks, live), **plain), device, mean_t, std_t)
        report["held_out"] = errors(r_val, rate)
    pct = lambda v: {f"p{k}": float(np.percentile(v.numpy(), k)) for k in (50, 90, 99)}
    spread, far = r_trn["spread"], knn_distance(r_trn["emb"], r_trn["emb"], skip_self=True)
    basis = "the training episodes themselves (too few episodes to hold any out)"
    if val:
        # Limits must describe answers that were right. Set from all held-out answers they would also cover the wrong
        # ones (a model that is wrong on new episodes would then trust itself everywhere).
        v_spread, v_far = r_val["spread"], knn_distance(r_val["emb"], bank)
        v_err = (r_val["pred"] - r_val["true"]).abs()[:, :, pio.ARM].mean(dim=(1, 2))
        right = v_err <= a.trust_err_deg
        share = float(right.float().mean())
        if int(right.sum()) >= 100 and share >= 0.2:
            spread, far = v_spread[right], v_far[right]
            basis = f"held-out answers within {a.trust_err_deg:g} deg ({share:.0%} of the held-out answers)"
        else:
            basis = (f"the training episodes themselves (only {share:.0%} of the held-out answers were within "
                     f"{a.trust_err_deg:g} deg: too few to set limits from)")
    limits = {"spread_deg": 1.25 * pct(spread)["p99"], "unfamiliar": 1.25 * pct(far)["p99"], "set_from": basis,
              "spread_seen": pct(spread), "unfamiliar_seen": pct(far)}
    if val:
        ok = (v_spread <= limits["spread_deg"]) & (v_far <= limits["unfamiliar"])
        err_of = lambda m: round(float(v_err[m].mean()), 2) if bool(m.any()) else None
        report["held_out_trust"] = {"right_within_deg": a.trust_err_deg, "share_right": round(share, 3),
                                    "share_trusted": round(float(ok.float().mean()), 3),
                                    "arm_error_when_trusted_deg": err_of(ok), "arm_error_when_not_trusted_deg": err_of(~ok),
                                    "share_of_trusted_that_were_wrong": round(float((ok & ~right).float().sum() / max(1, int(ok.sum()))), 3)}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / "model.pt")
    np.save(out / "bank.npy", bank.numpy())
    (out / "config.json").write_text(json.dumps({
        "model": cfg, "tasks": tasks, "rate_hz": rate, "lead": a.lead, "joints": pio.JOINTS,
        "stats": {"mean": mean.tolist(), "std": std.tolist()}, "limits": limits,
        "camera": {"width": eps[0]["cam"][0], "height": eps[0]["cam"][1], "depth": eps[0]["depth"]},
        "wire": {"small_rgb": bool(a.wire_aug), "jpg_quality": pio.WIRE_JPG_QUALITY},
        "trained": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("learned_from", "held_out", "held_out_trust") if k in report}, indent=1))
    print("limits for calling Fable:", json.dumps({k: limits[k] for k in ("spread_deg", "unfamiliar", "set_from")}))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
