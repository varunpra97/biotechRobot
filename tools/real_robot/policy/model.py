"""The local driver: one wrist picture (colour + depth) and the seven joint angles in, the next stretch of
joint angles out (an "action chunk", the idea of ACT, Zhao et al. 2023, without its latent variable).

    picture  -> ResNet-18 (ImageNet start, 4th input channel added for depth) -> picture tokens
    joints, task -> two more tokens
    tokens   -> transformer encoder
             -> E small decoders, each giving its own chunk of `chunk` steps x 7 joints

The E decoders are trained on slightly different halves of the data. Where they agree the answer is the mean;
how far apart they are ("spread") is one of the two signs used to decide that Fable must be asked. The other
is how far the encoder's summary of the picture is from everything seen in training ("unfamiliarity").

About 23 M weights. Runs only on the GPU computer.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import policyio as pio


def sine_pos(h, w, d):
    """Fixed 2-D position code, [h*w, d]."""
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    freq = torch.exp(torch.arange(0, d // 4, dtype=torch.float32) * (-math.log(10000.0) / (d // 4)))
    parts = [torch.sin(y[..., None] * freq), torch.cos(y[..., None] * freq),
             torch.sin(x[..., None] * freq), torch.cos(x[..., None] * freq)]
    return torch.cat(parts, dim=-1).reshape(h * w, -1)


class ChunkPolicy(nn.Module):
    def __init__(self, cfg, pretrained=False):
        super().__init__()
        self.cfg = cfg
        d, self.chunk, self.E = cfg["d_model"], cfg["chunk"], cfg["heads"]
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights, norm_layer=torchvision.ops.FrozenBatchNorm2d)
        old = net.conv1
        conv = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            conv.weight[:, :3] = old.weight
            conv.weight[:, 3:] = old.weight.mean(dim=1, keepdim=True)
        net.conv1 = conv
        self.backbone = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
        self.proj = nn.Conv2d(512, d, 1)
        h, w = cfg["img_hw"]
        self.register_buffer("pos", sine_pos(math.ceil(h / 32), math.ceil(w / 32), d), persistent=False)
        self.q_in = nn.Linear(7, d)
        self.task = nn.Embedding(max(1, cfg["n_tasks"]), d)
        self.kind = nn.Parameter(torch.zeros(3, d))
        layer = nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg["enc_layers"], enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)
        self.queries = nn.Parameter(torch.randn(self.E, self.chunk, d) * 0.02)
        self.decoders = nn.ModuleList([
            nn.TransformerDecoder(nn.TransformerDecoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True), cfg["dec_layers"])
            for _ in range(self.E)])
        self.out = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 7)) for _ in range(self.E)])

    def forward(self, img, q, task):
        """img [B, 4, h, w] floats, q [B, 7] normalised, task [B] index.
        Returns chunks [B, E, chunk, 7] (normalised) and the picture summary [B, d]."""
        f = self.proj(self.backbone(img))
        tok = f.flatten(2).transpose(1, 2) + self.pos + self.kind[0]
        extra = torch.stack([self.q_in(q) + self.kind[1], self.task(task) + self.kind[2]], dim=1)
        mem = self.enc_norm(self.encoder(torch.cat([extra, tok], dim=1)))
        summary = mem[:, 2:].mean(dim=1)
        outs = [self.out[e](self.decoders[e](self.queries[e].expand(img.shape[0], -1, -1), mem)) for e in range(self.E)]
        return torch.stack(outs, dim=1), summary


def knn_distance(x, bank, k=5, skip_self=False):
    """Mean cosine distance from each row of x to its k nearest rows of bank (both L2-normalised)."""
    out = []
    for i in range(0, x.shape[0], 2048):
        sim = x[i:i + 2048] @ bank.T
        top = sim.topk(min(k + int(skip_self), bank.shape[0]), dim=1).values
        if skip_self:
            top = top[:, 1:]
        out.append(1.0 - top.mean(dim=1))
    return torch.cat(out)


class Policy:
    """A trained model folder, ready to answer. Used by server.py and by the tests."""

    def __init__(self, folder, device="cuda", fast=True):
        folder = Path(folder)
        self.info = json.loads((folder / "config.json").read_text())
        self.name = folder.name
        self.device = torch.device(device)
        self.net = ChunkPolicy(self.info["model"]).to(self.device)
        self.net.load_state_dict(torch.load(folder / "model.pt", map_location=self.device, weights_only=True))
        self.net.eval()
        self.mean = torch.tensor(self.info["stats"]["mean"], device=self.device)
        self.std = torch.tensor(self.info["stats"]["std"], device=self.device)
        self.bank = torch.from_numpy(np.load(folder / "bank.npy")).to(self.device)
        self.tasks = self.info["tasks"]
        self.limits = self.info["limits"]
        self.hw = tuple(self.info["model"]["img_hw"])
        self._img_mean = torch.tensor(pio.IMAGENET_MEAN, device=self.device)
        self._img_std = torch.tensor(pio.IMAGENET_STD, device=self.device)
        torch.backends.cudnn.benchmark = True                    # one picture size: let cuDNN pick its fastest routines
        self._fwd = self.net
        if fast:
            # A traced copy answers the same (checked here, to 0.05 of a normalised unit) in about half the time: most
            # of one answer is Python stepping through the layers, not arithmetic. If tracing fails the plain net is used.
            try:
                g = torch.Generator(device="cpu").manual_seed(0)
                ex = lambda: (torch.randn(1, 4, *self.hw, generator=g).to(self.device), torch.randn(1, 7, generator=g).to(self.device),
                              torch.zeros(1, dtype=torch.long, device=self.device))
                with torch.no_grad(), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    traced = torch.jit.trace(self.net, ex(), check_trace=False)
                    for _ in range(3):
                        e = ex()
                        if not all(torch.allclose(u, v, atol=0.05) for u, v in zip(traced(*e), self.net(*e))):
                            raise RuntimeError("traced copy answers differently")
                self._fwd = traced
            except Exception as err:                                  # noqa: BLE001 - any failure means: use the plain net
                print(f"model: tracing not used ({str(err)[:120]})", flush=True)
        self.traced = self._fwd is not self.net

    @torch.no_grad()
    def act(self, rgb_bgr, depth_u16, depth_scale, q_deg, task):
        if task not in self.tasks:
            raise KeyError(f"task {task!r} was not in the training episodes; known tasks: {self.tasks}")
        rgb, d = pio.prep(rgb_bgr, depth_u16, depth_scale, self.hw)
        # the same arithmetic as pio.to_floats, on the GPU (the pictures go over as small whole numbers)
        c = (torch.from_numpy(rgb).to(self.device).float() / 255.0 - self._img_mean) / self._img_std
        dd = (torch.from_numpy(d.astype(np.int32)).to(self.device).float() * 1e-4 / pio.DEPTH_MAX_M).clamp(0.0, 1.0)
        x = torch.cat([c, dd[..., None]], dim=-1).permute(2, 0, 1)[None].contiguous()
        q = (torch.tensor(q_deg, dtype=torch.float32, device=self.device)[None] - self.mean) / self.std
        t = torch.tensor([self.tasks.index(task)], device=self.device)
        chunks, summary = self._fwd(x, q, t)        # full precision: for one small picture half precision is no faster
        chunks = chunks.float()[0] * self.std + self.mean                         # [E, chunk, 7] deg
        spread = float(chunks.std(dim=0).max(dim=-1).values.mean())               # deg
        far = float(knn_distance(F.normalize(summary.float(), dim=-1), self.bank)[0])
        why = []
        if spread > self.limits["spread_deg"]:
            why.append(f"the model's {self.net.E} answers are {spread:.1f} deg apart (limit {self.limits['spread_deg']:.1f})")
        if far > self.limits["unfamiliar"]:
            why.append(f"the picture is unlike the training pictures ({far:.3f}, limit {self.limits['unfamiliar']:.3f})")
        return {"actions": chunks.mean(dim=0).cpu().numpy(), "spread_deg": spread, "unfamiliar": far,
                "trusted": not why, "why": "; ".join(why)}
