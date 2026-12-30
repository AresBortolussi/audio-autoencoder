"""Generate a small synthetic audio dataset so the pipeline runs out of the box.

Each class is a distinct acoustic texture (a fundamental with a few harmonics,
plus light noise and random onsets), so the classes are separable in a
mel-spectrogram without being trivially identical. This exists only to make the
repository self-contained and testable; point the pipeline at your own folder
of WAVs (one subfolder per class) for real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

# Fundamental frequencies (Hz) per class; add classes by extending this list.
CLASS_FREQS = [220.0, 660.0, 1760.0, 3520.0]


def _clip(rng: np.random.Generator, freq: float, sr: int, seconds: float) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    phase = rng.uniform(0, 2 * np.pi)
    sig = np.zeros_like(t)
    for k, amp in enumerate((1.0, 0.5, 0.25), start=1):
        sig += amp * np.sin(2 * np.pi * freq * k * t + phase)
    # Amplitude envelope with a random onset, so clips are not identical.
    onset = rng.integers(0, max(1, len(t) // 4))
    env = np.ones_like(t)
    env[:onset] = np.linspace(0, 1, onset) if onset else env[:onset]
    sig = sig * env + 0.05 * rng.standard_normal(len(t))
    peak = np.max(np.abs(sig)) or 1.0
    return (0.9 * sig / peak).astype(np.float32)


def generate(out_dir: str | Path, n_classes: int = 3, clips_per_class: int = 40,
             sample_rate: int = 16000, seconds: float = 2.0, seed: int = 0) -> Path:
    out = Path(out_dir)
    rng = np.random.default_rng(seed)
    for c in range(n_classes):
        d = out / f"class{c}"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(clips_per_class):
            clip = _clip(rng, CLASS_FREQS[c % len(CLASS_FREQS)], sample_rate, seconds)
            sf.write(d / f"{c}_{i:03d}.wav", clip, sample_rate)
    return out
