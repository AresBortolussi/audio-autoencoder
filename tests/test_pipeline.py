"""Fast checks of each stage, and one small run from audio files to scores."""

import numpy as np
import soundfile as sf
import torch

from audioae.__main__ import evaluate, main
from audioae.audio import load_wav, log_mel, mel_filterbank, normalize, to_fragments
from audioae.cluster import cluster
from audioae.config import Config
from audioae.data import load_clips, split_clips
from audioae.model import ConvAutoencoder
from audioae.synthetic import CLASSES, generate, make_clip
from audioae.train import train

SMALL = dict(n_mels=32, frag_frames=24, latent_dim=12, base_channels=8, batch_size=16)


def tone(frequency, rate, seconds=1.0):
    return np.sin(2 * np.pi * frequency * np.arange(int(rate * seconds)) / rate).astype(np.float32)


def test_every_mel_band_has_weight_and_follows_frequency():
    cfg = Config()
    bank = mel_filterbank(cfg)
    assert bank.shape == (cfg.n_mels, cfg.n_bins) and np.all(bank >= 0)
    peaks = [int(log_mel(tone(f, cfg.sample_rate), cfg, bank).mean(axis=1).argmax()) for f in (300, 1000, 3000, 7000)]
    assert peaks == sorted(set(peaks))


def test_resampling_does_not_alias(tmp_path):
    cfg = Config()
    sf.write(tmp_path / "high.wav", tone(20000, 48000), 48000)     # above the new Nyquist frequency
    sf.write(tmp_path / "low.wav", tone(1000, 48000), 48000)
    high, low = (load_wav(tmp_path / name, cfg) for name in ("high.wav", "low.wav"))
    assert len(low) == cfg.sample_rate
    assert np.abs(high[200:-200]).max() < 0.01 * np.abs(low[200:-200]).max()


def test_normalization_ignores_loudness_and_pitch():
    cfg = Config()
    quiet, loud = (normalize(log_mel(gain * tone(440, cfg.sample_rate), cfg), cfg) for gain in (0.1, 0.9))
    np.testing.assert_allclose(quiet, loud, atol=1e-3)
    for frequency in (300, 1500):
        aligned = normalize(log_mel(tone(frequency, cfg.sample_rate), cfg), cfg)
        assert aligned.mean(axis=1).argmax() == cfg.n_mels // 4


def test_fragments_keep_the_order_of_frames():
    cfg = Config(**SMALL)
    feat = np.arange(cfg.n_mels * 60, dtype=np.float32).reshape(cfg.n_mels, 60)
    frags = to_fragments(feat, cfg)
    assert frags.shape == (2, 1, cfg.n_mels, 24)
    np.testing.assert_array_equal(frags[1, 0], feat[:, 24:48])
    short = to_fragments(feat[:, :5] + 7, cfg)
    assert short.shape == (1, 1, cfg.n_mels, 24) and short[0, 0, 0, -1] == 7


def test_model_keeps_the_input_shape():
    for bands, frames in ((32, 24), (64, 32), (50, 21)):
        cfg = Config(n_mels=bands, frag_frames=frames)
        x = torch.randn(3, 1, bands, frames)
        output, latent = ConvAutoencoder(cfg)(x)
        assert output.shape == x.shape and latent.shape == (3, cfg.latent_dim)


def test_split_is_by_clip(tmp_path):
    generate(tmp_path, 5, seconds=0.5)
    clips = load_clips(tmp_path, Config(**SMALL))
    seen, held = split_clips(clips, Config(**SMALL))
    assert len(seen) + len(held) == len(clips) == 5 * len(CLASSES)
    assert not {id(c) for c in seen} & {id(c) for c in held}


def test_cluster_scores_with_shuffled_and_random_groups():
    rng = np.random.default_rng(0)
    labels = np.repeat([4, 7, 9], 60)
    separate = rng.normal(size=(180, 3)) * 0.1 + labels[:, None]
    assert cluster(separate, separate, labels).accuracy == 1.0
    noise = rng.normal(size=(180, 3))
    assert cluster(noise, noise, labels).accuracy < 0.55


def test_synthetic_clips_are_reproducible():
    for kind in CLASSES:
        a, b = (make_clip(np.random.default_rng(5), kind) for _ in range(2))
        np.testing.assert_array_equal(a, b)
        assert np.abs(a).max() <= 1.0


def test_training_and_evaluation(tmp_path):
    generate(tmp_path / "train", 20, seed=1)
    generate(tmp_path / "test", 10, seed=2)
    history = train(tmp_path / "train", tmp_path / "run", Config(epochs=8, **SMALL), verbose=False)
    assert min(history.val_loss) < 0.7 * history.val_loss[0]
    scores = evaluate(tmp_path / "train", tmp_path / "test", tmp_path / "run")
    assert scores["autoencoder"] > 0.5                 # chance is 0.33


def test_command_line(tmp_path):
    main(["synth", str(tmp_path / "a"), "--per-class", "4"])
    main(["train", "--data", str(tmp_path / "a"), "--run", str(tmp_path / "r"), "--epochs", "1", "--keep-pitch"])
    main(["evaluate", "--train", str(tmp_path / "a"), "--test", str(tmp_path / "a"), "--run", str(tmp_path / "r")])
