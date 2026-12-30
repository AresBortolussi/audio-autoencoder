"""Extract clip embeddings from a trained autoencoder.

Each clip's embedding is the mean of its fragment latents (the strategy from
the original project: average the latent representation over a clip's
fragments), which is what the clustering step consumes.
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
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model.eval()
    return model, cfg, float(stats["mean"]), float(stats["std"])


def embed_clip(model: ConvAutoencoder, clip: Clip, mean: float, std: float) -> np.ndarray:
    x = torch.from_numpy(((clip.frags - mean) / std).astype(np.float32))
    with torch.no_grad():
        latent = model.encode(x)          # [n_frag, latent_dim]
    return latent.mean(dim=0).numpy()     # average over fragments


def embed_dir(root: str | Path, run_dir: str | Path):
    """Return (embeddings [n_clips, latent], labels [n_clips])."""
    model, cfg, mean, std = load_model(run_dir)
    clips = load_clips(root, cfg)
    emb = np.stack([embed_clip(model, c, mean, std) for c in clips])
    labels = np.array([c.label for c in clips])
    return emb, labels
