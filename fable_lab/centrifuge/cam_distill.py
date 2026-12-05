r"""Train the small camera policy (cam_policy.py) to copy a hand-written centrifuge controller (controllers.py).

The controller is the teacher: it sees the simulator's exact state and uses the Jacobian. The camera policy is the
student: it sees three camera pictures and the arm's own readings, nothing else, and outputs the same joint action.
Imitation with corrections (DAgger, Ross et al. 2011), no reinforcement learning: round 0 records the controller's
own episodes; from round 1 the student drives (a shrinking share of episodes still by the controller) and the
controller, following along on the same states, labels every step with what it would have done.

Pictures are kept on disk (a memory-mapped file), so the data set is not limited by RAM.

Usage (from the IsaacLab folder):
    python ..\biotech-lab-robotics\fable_lab\centrifuge\cam_distill.py --task remove_joint --out remove_cam.pt --data D:\tmp\cam_remove --headless --enable_cameras
"""
import argparse
import json
import sys
import time
from pathlib import Path

RL = Path(__file__).resolve().parents[2] / "simulation" / "rl"      # the skill envs live there
sys.path.insert(0, str(RL))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["insert_joint", "remove_joint"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--data", required=True, help="folder for the memory-mapped pictures")
ap.add_argument("--num_envs", type=int, default=128)
ap.add_argument("--rounds", type=int, default=12)
ap.add_argument("--steps", type=int, default=190, help="env steps per round")
ap.add_argument("--train_steps", type=int, default=1500)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--max_samples", type=int, default=320000)
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--log", default=None)
ap.add_argument("--extra_renders", type=int, default=2, help="render passes per step beyond the first, so the picture "
                "shows the current state (see cam_env.images)")
ap.add_argument("--init", default=None, help="state dict (.pth written next to --out) to continue training from")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import cam_env  # noqa: E402
from cam_policy import CamPolicy  # noqa: E402
from controllers import CONTROLLERS  # noqa: E402
from skills import load  # noqa: E402

Env, EnvCfg, _ = load(args.task)
cfg = EnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.seed = args.seed
env = cam_env.with_cameras(Env)(cfg)
env.extra_renders = args.extra_renders
n, dev = env.num_envs, env.device
ctrl = CONTROLLERS[args.task](env)
net = CamPolicy(cam_env.PROPRIO_DIM).to(dev)
if args.init:
    net.load_state_dict(torch.load(args.init, map_location=dev))
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
print("camera policy weights:", sum(p.numel() for p in net.parameters()), flush=True)

D = Path(args.data)
D.mkdir(parents=True, exist_ok=True)
CAP = args.max_samples
RES = {k: cam_env.SPECS[k]["res"] for k in cam_env.NAMES}
IMG = {k: np.lib.format.open_memmap(D / f"{k}.npy", mode="w+", dtype=np.uint8, shape=(CAP, RES[k], RES[k], 3)) for k in cam_env.NAMES}
PROP = np.zeros((CAP, cam_env.PROPRIO_DIM), np.float32)
ACT = np.zeros((CAP, 8), np.float32)
count = 0            # samples written so far (a ring buffer once it is full: the oldest are overwritten)

done_stats = {}
_get_dones = env._get_dones
student = torch.zeros(n, dtype=torch.bool, device=dev)


def get_dones():
    term, trunc = _get_dones()
    end = term | trunc
    for who, m in (("student", student), ("teacher", ~student)):
        st = done_stats.setdefault(who, [0, 0, 0])
        st[0] += int((end & m & env.succeeded).sum())
        st[1] += int((end & m & env.failed & ~env.succeeded).sum())
        st[2] += int((end & m & ~env.succeeded & ~env.failed).sum())
    return term, trunc


env._get_dones = get_dones


def store(imgs, prop, act):
    global count
    idx = (count + np.arange(n)) % CAP
    for k in cam_env.NAMES:
        IMG[k][idx] = imgs[k].cpu().numpy()
    PROP[idx] = prop.cpu().numpy()
    ACT[idx] = act.cpu().numpy()
    count += n


obs = env.reset()[0]["policy"]
log, best = [], -1.0
for rnd in range(args.rounds):
    beta = 1.0 if rnd == 0 else max(0.0, 0.5 - 0.15 * (rnd - 1))      # share of episodes the controller drives
    student[:] = torch.rand(n, device=dev) >= beta
    done_stats.clear()
    net.eval()
    t0 = time.time()
    for _ in range(args.steps):
        with torch.inference_mode():
            a_t = ctrl.act()
            imgs = env.images()
            prop = cam_env.proprio(env, obs, args.task)
            a_s = net(imgs["top"], imgs["side"], imgs["wrist"], prop)
            store(imgs, prop, a_t)
            obs = env.step(torch.where(student.unsqueeze(-1), a_s, a_t))[0]["policy"]
        fresh = torch.nonzero(env.episode_length_buf == 0).flatten()
        ctrl.reset(fresh)
        student[fresh] = torch.rand(len(fresh), device=dev) >= beta
    t_roll = time.time() - t0
    m = min(count, CAP)
    net.train()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.train_steps, eta_min=1e-4)
    for g in opt.param_groups:
        g["lr"] = 1e-3
    t0 = time.time()
    with torch.inference_mode(False), torch.enable_grad():
        for it in range(args.train_steps):
            idx = np.sort(np.random.randint(0, m, args.batch))
            b = {k: torch.from_numpy(IMG[k][idx]).to(dev) for k in cam_env.NAMES}
            p, y = torch.from_numpy(PROP[idx]).to(dev), torch.from_numpy(ACT[idx]).to(dev)
            joints, grip = net.raw(b["top"], b["side"], b["wrist"], p)
            loss_j = nn.functional.smooth_l1_loss(joints, y[:, :7], beta=0.05)
            loss_g = nn.functional.binary_cross_entropy_with_logits(grip, (y[:, 7] > 0).float())
            loss = loss_j + 0.2 * loss_g
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    row = {"round": rnd, "beta": beta, "samples": m, "loss_joints": round(float(loss_j), 5), "loss_grip": round(float(loss_g), 5),
           "rollout_s": round(t_roll, 1), "train_s": round(time.time() - t0, 1),
           **{k: {"success": v[0], "fail": v[1], "timeout": v[2], "rate": round(v[0] / max(1, sum(v)), 3)} for k, v in done_stats.items()}}
    log.append(row)
    print("CAMDISTILL", json.dumps(row), flush=True)
    net.eval()
    scripted = torch.jit.script(net)
    scripted.save(args.out)                                 # the latest network, every round
    torch.save(net.state_dict(), str(Path(args.out).with_suffix(".pth")))
    np.save(D / "proprio.npy", PROP[:m])                    # the labels too, so the data can be trained on again
    np.save(D / "action.npy", ACT[:m])
    rate = row.get("student", {}).get("rate", -1.0)
    if rate > best and row.get("student", {}).get("success", 0) + row.get("student", {}).get("fail", 0) > 20:
        best = rate
        scripted.save(str(Path(args.out).with_suffix("")) + "_best.pt")
    if args.log:
        Path(args.log).write_text(json.dumps(log, indent=1))
for k in cam_env.NAMES:
    IMG[k].flush()
env.close()
app.close()
