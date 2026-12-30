"""Extract clip embeddings from a trained autoencoder.

A clip is described by the mean and the standard deviation of the latents of
its fragments: the first says what it sounds like, the second how much it moves.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import Clip, load_clips
from .model import ConvAutoencoder


def load_model(run_dir: str | Path):
    run = Path(run_dir)
    cfg = Config.from_json(run / "config.json")
    stats = np.load(run / "stats.npz")
    model = ConvAutoencoder(cfg)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, cfg, float(stats["mean"]), float(stats["std"])


def pool(fragments: np.ndarray) -> np.ndarray:
    return np.concatenate([fragments.mean(axis=0), fragments.std(axis=0)])


def embed_clip(model: ConvAutoencoder, clip: Clip, mean: float, std: float) -> np.ndarray:
    x = torch.from_numpy(((clip.frags - mean) / std).astype(np.float32))
    with torch.no_grad():
        latent = model.encode(x)          # [n_frag, latent_dim]
    return pool(latent.numpy())


def embed_dir(root: str | Path, run_dir: str | Path):
    """Return (embeddings [n_clips, 2 * latent], labels [n_clips])."""
    model, cfg, mean, std = load_model(run_dir)
    clips = load_clips(root, cfg)
    emb = np.stack([embed_clip(model, c, mean, std) for c in clips])
    labels = np.array([c.label for c in clips])
    return emb, labels
