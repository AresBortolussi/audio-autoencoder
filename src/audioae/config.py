"""Configuration for the audio autoencoder pipeline.

A single dataclass holds the audio front-end, model and training settings so
that a run is fully described by one object (and can be saved next to its
checkpoint for reproducibility).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path


@dataclass
class Config:
    # ---- audio front-end ----
    sample_rate: int = 16000
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 64
    fmin: float = 20.0
    fmax: float = 8000.0
    # A clip's mel-spectrogram is cut into non-overlapping fragments of this
    # many frames; the model sees one fragment at a time and a clip embedding
    # is the average of its fragment embeddings.
    frag_frames: int = 32

    # ---- model ----
    latent_dim: int = 16
    base_channels: int = 16

    # ---- training ----
    epochs: int = 40
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.0
    val_fraction: float = 0.2
    patience: int = 6          # early stop after this many epochs without val gain
    seed: int = 0

    extra: dict = field(default_factory=dict)

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text())
        return cls(**data)
