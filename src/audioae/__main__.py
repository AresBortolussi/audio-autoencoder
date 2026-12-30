"""Learn embeddings of audio clips and group them."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import numpy as np

from .cluster import baselines, cluster
from .config import Config
from .data import load_clips
from .embed import embed_clip, load_model
from .synthetic import generate
from .train import train

OPTIONS = {"epochs": int, "batch_size": int, "latent_dim": int, "n_mels": int, "frag_frames": int, "seed": int}


def evaluate(train_dir: Path, test_dir: Path, run: Path) -> dict[str, float]:
    """Print and return the held-out accuracy of the model and of the baselines."""
    model, cfg, mean, std = load_model(run)
    seen, unseen = load_clips(train_dir, cfg), load_clips(test_dir, cfg)
    labels = np.array([clip.label for clip in unseen])
    features = {"autoencoder": tuple(np.stack([embed_clip(model, c, mean, std) for c in part])
                                     for part in (seen, unseen))}
    features.update(baselines(seen, unseen, cfg.latent_dim))
    print(f"{len(unseen)} held-out clips, chance {np.bincount(labels).max() / len(labels):.2f}")
    print(f"{'':24}accuracy   ARI   NMI")
    scores = {}
    for name, (a, b) in features.items():
        result = cluster(a, b, labels, seed=cfg.seed)
        scores[name] = result.accuracy
        print(f"{name:24}{result.accuracy:8.2f}{result.ari:6.2f}{result.nmi:6.2f}")
    return scores


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="audioae", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    synth = commands.add_parser("synth", help="write a synthetic dataset, one folder per class")
    synth.add_argument("out", type=Path)
    synth.add_argument("--per-class", type=int, default=80)
    synth.add_argument("--seed", type=int, default=0)

    fit = commands.add_parser("train", help="train the autoencoder; labels are not used")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--run", type=Path, required=True)
    fit.add_argument("--keep-pitch", action="store_true", help="do not align the pitch of the clips")

    test = commands.add_parser("evaluate", help="group held-out clips and compare with simple baselines")
    test.add_argument("--train", type=Path, required=True)
    test.add_argument("--test", type=Path, required=True)
    test.add_argument("--run", type=Path, required=True)

    demo = commands.add_parser("demo", help="all of the above on synthetic clips, in a temporary folder")
    for command in (fit, demo):
        for name, kind in OPTIONS.items():
            command.add_argument("--" + name.replace("_", "-"), type=kind)

    args = parser.parse_args(argv)
    if args.command == "synth":
        print(generate(args.out, args.per_class, seed=args.seed))
        return 0
    if args.command == "evaluate":
        evaluate(args.train, args.test, args.run)
        return 0
    cfg = Config(**{name: getattr(args, name) for name in OPTIONS if getattr(args, name) is not None})
    if args.command == "train":
        cfg.align_pitch = not args.keep_pitch
        train(args.data, args.run, cfg)
        return 0
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        generate(root / "train", 80, seed=cfg.seed)
        generate(root / "test", 40, seed=cfg.seed + 1000)
        train(root / "train", root / "run", cfg)
        evaluate(root / "train", root / "test", root / "run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
