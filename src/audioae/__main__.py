"""Command line: synth, train, cluster, or an end-to-end demo."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

from .cluster import cluster
from .config import Config
from .embed import embed_dir
from .synthetic import generate
from .train import train


def _cfg_from_args(args) -> Config:
    cfg = Config()
    for name in ("epochs", "batch_size", "latent_dim", "n_mels", "frag_frames", "seed"):
        v = getattr(args, name, None)
        if v is not None:
            setattr(cfg, name, v)
    return cfg


def _report(root, run):
    emb, labels = embed_dir(root, run)
    res = cluster(emb, labels)
    print(f"clips: {len(labels)}  classes: {len(set(labels.tolist()))}")
    print(f"clustering accuracy: {res.accuracy:.3f}")
    print(f"adjusted Rand index: {res.ari:.3f}")
    print(f"normalized mutual information: {res.nmi:.3f}")
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="audioae", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="write a synthetic dataset")
    s.add_argument("out", type=Path)
    s.add_argument("--classes", type=int, default=3)
    s.add_argument("--per-class", type=int, default=40)

    for name in ("train", "cluster"):
        q = sub.add_parser(name, help=f"{name} on a dataset")
        q.add_argument("--data", type=Path, required=True)
        q.add_argument("--run", type=Path, required=True)
        if name == "train":
            for opt, typ in (("--epochs", int), ("--batch-size", int),
                             ("--latent-dim", int), ("--n-mels", int),
                             ("--frag-frames", int), ("--seed", int)):
                q.add_argument(opt, type=typ, dest=opt[2:].replace("-", "_"))

    d = sub.add_parser("demo", help="synth + train + cluster in a temp dir")
    d.add_argument("--epochs", type=int, default=40)

    args = p.parse_args(argv)
    if args.cmd == "synth":
        out = generate(args.out, n_classes=args.classes, clips_per_class=args.per_class)
        print(f"wrote synthetic dataset to {out}")
    elif args.cmd == "train":
        train(args.data, args.run, _cfg_from_args(args))
    elif args.cmd == "cluster":
        _report(args.data, args.run)
    elif args.cmd == "demo":
        with tempfile.TemporaryDirectory() as tmp:
            data, run = Path(tmp) / "data", Path(tmp) / "run"
            generate(data, n_classes=3, clips_per_class=40)
            cfg = Config(epochs=args.epochs)
            train(data, run, cfg)
            _report(data, run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
