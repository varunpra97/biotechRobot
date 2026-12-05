"""The small camera policy: three pictures + the arm's own readings in, the env's joint action out.

Per camera: four small convolutions, then a spatial soft-argmax (each feature map is reduced to the image position
where it is strongest: 2 numbers per map), which keeps sub-pixel position information that pooling would throw away.
The 3 x 2 x K positions and the arm's readings go through a 2-layer MLP to 7 joint-target changes (tanh) and the
gripper. About 0.8 million weights (K = 64). Exported as TorchScript: forward(top, side, wrist, proprio) -> action (N, 8).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, k: int = 48):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, k, 3))
        self.temp = nn.Parameter(torch.tensor(1.0))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """img: (N, H, W, 3) uint8 -> (N, 2k) feature positions in [-1, 1]."""
        x = img.permute(0, 3, 1, 2).float() / 255.0 - 0.5
        f = self.conv(x)
        n, k, h, w = f.shape
        p = torch.softmax(f.reshape(n, k, h * w) / self.temp.clamp(min=0.05), dim=-1).reshape(n, k, h, w)
        ys = torch.linspace(-1.0, 1.0, h, device=f.device).view(1, 1, h, 1)
        xs = torch.linspace(-1.0, 1.0, w, device=f.device).view(1, 1, 1, w)
        return torch.cat([(p * xs).sum(dim=(2, 3)), (p * ys).sum(dim=(2, 3))], dim=1)


class CamPolicy(nn.Module):
    def __init__(self, proprio_dim: int = 40, k: int = 64, hidden: int = 512):
        super().__init__()
        self.top, self.side, self.wrist = Encoder(k), Encoder(k), Encoder(k)
        self.prop = nn.Sequential(nn.Linear(proprio_dim, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(6 * k + 64, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 8))

    def raw(self, top: torch.Tensor, side: torch.Tensor, wrist: torch.Tensor, proprio: torch.Tensor):
        z = torch.cat([self.top(top), self.side(side), self.wrist(wrist), self.prop(proprio)], dim=1)
        y = self.head(z)
        return torch.tanh(y[:, :7]), y[:, 7]

    def forward(self, top: torch.Tensor, side: torch.Tensor, wrist: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        joints, grip = self.raw(top, side, wrist, proprio)
        g = torch.where(grip > 0, torch.ones_like(grip), -torch.ones_like(grip))
        return torch.cat([joints, g.unsqueeze(1)], dim=1)
