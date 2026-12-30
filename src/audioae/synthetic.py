"""Synthetic clips whose classes differ in how the sound evolves over time.

Pitch, loudness, phase and noise are random in every class, so an average
spectrum or the pitch says little about the class:

- ``steady``: a constant harmonic tone;
- ``tremolo``: the same kind of tone with its loudness pulsing 5 to 9 times a second;
- ``siren``: a tone whose pitch glides up and down 2 to 4 times a second.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

CLASSES = ("steady", "tremolo", "siren")


def make_clip(rng: np.random.Generator, kind: str, sample_rate: int = 16000, seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(sample_rate * seconds)) / sample_rate
    pitch = np.exp(rng.uniform(np.log(150), np.log(900)))
    angle = 2 * np.pi * pitch * t
    if kind == "siren":
        rate = rng.uniform(2, 4)
        angle = angle + pitch * 0.35 / rate * np.sin(2 * np.pi * rate * t + rng.uniform(0, 2 * np.pi))
    elif kind not in CLASSES:
        raise ValueError(f"unknown class {kind!r}")
    signal = sum(np.sin(k * angle + rng.uniform(0, 2 * np.pi)) / k for k in range(1, 6))
    if kind == "tremolo":
        rate, phase = rng.uniform(5, 9), rng.uniform(0, 2 * np.pi)
        signal = signal * (0.5 - 0.5 * np.cos(2 * np.pi * rate * t + phase)) ** 2
    signal = signal / np.abs(signal).max() * rng.uniform(0.2, 0.9)
    signal = signal + rng.uniform(0.002, 0.02) * rng.standard_normal(len(t))
    return (signal / max(1.0, np.abs(signal).max())).astype(np.float32)


def generate(out_dir: str | Path, clips_per_class: int = 80, sample_rate: int = 16000,
             seconds: float = 2.0, seed: int = 0) -> Path:
    out = Path(out_dir)
    rng = np.random.default_rng(seed)
    for kind in CLASSES:
        folder = out / kind
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(clips_per_class):
            sf.write(folder / f"{i:03d}.wav", make_clip(rng, kind, sample_rate, seconds), sample_rate)
    return out
