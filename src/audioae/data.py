"""Turn a folder of class subfolders of WAVs into clips and fragments.

Layout expected::

    root/
      class0/ *.wav
      class1/ *.wav
      ...

Feature extraction runs once; the train/validation split is done per clip (not
per fragment) so fragments from the same clip never straddle the split.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .audio import clip_fragments, mel_filterbank
from .config import Config

WAV_SUFFIXES = {".wav", ".flac", ".ogg"}


@dataclass
class Clip:
    label: int
    frags: np.ndarray  # [n_frag, 1, n_mels, frag_frames]


def index_dir(root: str | Path):
    """Return (items, class_names) where items is a list of (path, label)."""
    root = Path(root)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not classes:
        raise FileNotFoundError(f"no class subfolders under {root}")
    items = []
    for label, name in enumerate(classes):
        for f in sorted((root / name).iterdir()):
            if f.suffix.lower() in WAV_SUFFIXES:
                items.append((f, label))
    if not items:
        raise FileNotFoundError(f"no audio files under {root}")
    return items, classes


def load_clips(root: str | Path, cfg: Config) -> list[Clip]:
    fb = mel_filterbank(cfg)
    items, _ = index_dir(root)
    return [Clip(label, clip_fragments(path, cfg, fb)) for path, label in items]


def split_clips(clips: list[Clip], cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(clips))
    n_val = max(1, int(round(len(clips) * cfg.val_fraction)))
    val_idx = set(order[:n_val].tolist())
    train = [c for i, c in enumerate(clips) if i not in val_idx]
    val = [c for i, c in enumerate(clips) if i in val_idx]
    return train, val


def stack_fragments(clips: list[Clip]) -> np.ndarray:
    return np.concatenate([c.frags for c in clips], axis=0)


def standardizer(train_frags: np.ndarray):
    """Global mean/std over training fragments (log-mel is roughly stationary)."""
    mean = float(train_frags.mean())
    std = float(train_frags.std()) or 1.0
    return mean, std


class FragmentDataset(Dataset):
    """Yields (x, x): the autoencoder reconstructs each fragment."""

    def __init__(self, frags: np.ndarray, mean: float, std: float):
        self.x = torch.from_numpy(((frags - mean) / std).astype(np.float32))

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int):
        return self.x[i], self.x[i]
