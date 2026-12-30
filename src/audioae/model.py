"""Convolutional autoencoder over log-mel fragments.

Encoder: three stride-2 conv blocks reduce an [1, n_mels, frag_frames] fragment
to a small feature map, then a linear layer projects to a latent vector.
Decoder mirrors it. The latent vector is the audio embedding used downstream.
"""

from __future__ import annotations

import torch
from torch import nn

from .config import Config


def _down(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=2, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


def _up(cin: int, cout: int, last: bool = False) -> nn.Sequential:
    layers = [nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1, output_padding=1)]
    if not last:
        layers += [nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class ConvAutoencoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        c = cfg.base_channels
        self.encoder = nn.Sequential(_down(1, c), _down(c, c * 2), _down(c * 2, c * 4))
        # Spatial size after three stride-2 layers (ceil division).
        h = _ceil3(cfg.n_mels)
        w = _ceil3(cfg.frag_frames)
        self._shape = (c * 4, h, w)
        flat = c * 4 * h * w
        self.to_latent = nn.Linear(flat, cfg.latent_dim)
        self.from_latent = nn.Linear(cfg.latent_dim, flat)
        self.decoder = nn.Sequential(
            _up(c * 4, c * 2), _up(c * 2, c), _up(c, 1, last=True))
        self.out_size = (cfg.n_mels, cfg.frag_frames)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.to_latent(z.flatten(1))

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        z = self.from_latent(latent).view(-1, *self._shape)
        y = self.decoder(z)
        # Crop any padding introduced by the strided (de)convolutions.
        return y[:, :, :self.out_size[0], :self.out_size[1]]

    def forward(self, x: torch.Tensor):
        latent = self.encode(x)
        return self.decode(latent), latent


def _ceil3(n: int) -> int:
    for _ in range(3):
        n = (n + 1) // 2
    return n
