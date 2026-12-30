"""Audio front-end: load a WAV and turn it into log-mel fragments.

The only heavy dependency is PyTorch (for the STFT); the mel filterbank is
built with NumPy so the exact feature definition is visible and framework
independent. No torchaudio is required.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from .config import Config


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(cfg: Config) -> np.ndarray:
    """Triangular mel filters, shape [n_mels, n_bins] (HTK mel scale)."""
    bins = np.linspace(0, cfg.sample_rate / 2, cfg.n_bins)
    mel_points = np.linspace(_hz_to_mel(np.array(cfg.fmin)),
                             _hz_to_mel(np.array(cfg.fmax)), cfg.n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fb = np.zeros((cfg.n_mels, cfg.n_bins), dtype=np.float32)
    for m in range(cfg.n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = (bins - left) / max(center - left, 1e-9)
        falling = (right - bins) / max(right - center, 1e-9)
        fb[m] = np.clip(np.minimum(rising, falling), 0.0, None)
    return fb


def load_wav(path: str | Path, cfg: Config) -> np.ndarray:
    """Read a WAV as mono float32 at the configured sample rate."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)  # downmix to mono
    if sr != cfg.sample_rate and len(audio):
        divisor = gcd(sr, cfg.sample_rate)          # polyphase filter: no aliasing
        audio = resample_poly(audio, cfg.sample_rate // divisor, sr // divisor).astype(np.float32)
    return audio


DYNAMIC_RANGE = 8.0             # natural-log units kept below the loudest cell (35 dB)


def normalize(feat: np.ndarray, cfg: Config) -> np.ndarray:
    """Remove loudness and, when asked, pitch from a log-mel spectrogram."""
    feat = np.maximum(feat, feat.max() - DYNAMIC_RANGE) - feat.max()
    if cfg.align_pitch:
        strongest = int(np.argmax(np.exp(feat).mean(axis=1)))
        feat = np.roll(feat, cfg.n_mels // 4 - strongest, axis=0)
    return feat


def log_mel(audio: np.ndarray, cfg: Config, fb: np.ndarray | None = None) -> np.ndarray:
    """Log-mel spectrogram, shape [n_mels, frames]."""
    if fb is None:
        fb = mel_filterbank(cfg)
    wav = torch.from_numpy(np.ascontiguousarray(audio)).float()
    window = torch.hann_window(cfg.n_fft)
    spec = torch.stft(wav, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
                      window=window, return_complex=True, center=True)
    power = spec.abs().pow(2.0).numpy()                 # [n_bins, frames]
    mel = fb @ power                                    # [n_mels, frames]
    return np.log(mel + 1e-6).astype(np.float32)


def to_fragments(feat: np.ndarray, cfg: Config) -> np.ndarray:
    """Cut [n_mels, frames] into [n_frag, 1, n_mels, frag_frames].

    Frames after the last whole fragment are dropped. A clip shorter than one
    fragment is padded with its quietest value.
    """
    width = cfg.frag_frames
    missing = width - feat.shape[1]
    if missing > 0:
        feat = np.pad(feat, ((0, 0), (0, missing)), constant_values=feat.min())
    count = feat.shape[1] // width
    return feat[:, :count * width].reshape(cfg.n_mels, count, width).transpose(1, 0, 2)[:, None].copy()


def clip_fragments(path: str | Path, cfg: Config, fb: np.ndarray | None = None) -> np.ndarray:
    return to_fragments(normalize(log_mel(load_wav(path, cfg), cfg, fb), cfg), cfg)
