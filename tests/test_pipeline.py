"""End-to-end and unit tests. Kept small so CI stays fast on CPU."""

import tempfile
from pathlib import Path

import numpy as np
import torch

from audioae.audio import log_mel, mel_filterbank, to_fragments
from audioae.cluster import cluster
from audioae.config import Config
from audioae.embed import embed_dir
from audioae.model import ConvAutoencoder
from audioae.synthetic import generate
from audioae.train import train


def tiny_cfg() -> Config:
    return Config(epochs=12, batch_size=16, n_mels=32, frag_frames=24,
                  latent_dim=12, base_channels=8)


def test_mel_filterbank_shape():
    cfg = tiny_cfg()
    fb = mel_filterbank(cfg)
    assert fb.shape == (cfg.n_mels, cfg.n_bins)
    assert np.all(fb >= 0)


def test_fragments_shape():
    cfg = tiny_cfg()
    fb = mel_filterbank(cfg)
    wav = np.random.default_rng(0).standard_normal(cfg.sample_rate).astype(np.float32)
    frags = to_fragments(log_mel(wav, cfg, fb), cfg)
    assert frags.ndim == 4
    assert frags.shape[1:] == (1, cfg.n_mels, cfg.frag_frames)


def test_autoencoder_roundtrip_shape():
    cfg = tiny_cfg()
    model = ConvAutoencoder(cfg)
    x = torch.randn(4, 1, cfg.n_mels, cfg.frag_frames)
    recon, latent = model(x)
    assert recon.shape == x.shape
    assert latent.shape == (4, cfg.latent_dim)


def test_config_json_roundtrip():
    cfg = tiny_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "c.json"
        cfg.to_json(p)
        assert Config.from_json(p).latent_dim == cfg.latent_dim


def test_end_to_end_recovers_classes():
    cfg = tiny_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        data, run = Path(tmp) / "data", Path(tmp) / "run"
        generate(data, n_classes=3, clips_per_class=18, seconds=1.0, seed=1)
        hist = train(data, run, cfg, verbose=False)
        assert hist.val_loss[-1] < hist.train_loss[0]  # it learned something
        emb, labels = embed_dir(data, run)
        assert emb.shape[0] == labels.shape[0] == 54
        res = cluster(emb, labels)
        assert res.accuracy >= 0.75  # well above 1/3 chance
