"""Train the autoencoder with validation-based early stopping and checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import FragmentDataset, load_clips, split_clips, stack_fragments, standardizer
from .model import ConvAutoencoder


@dataclass
class History:
    train_loss: list[float]
    val_loss: list[float]
    best_epoch: int
    best_val: float


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _run_epoch(model, loader, loss_fn, device, optim=None) -> float:
    train = optim is not None
    model.train(train)
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            out, _ = model(x)
            loss = loss_fn(out, y)
            if train:
                optim.zero_grad()
                loss.backward()
                optim.step()
        total += loss.detach().item() * x.size(0)
        count += x.size(0)
    return total / max(count, 1)


def train(root: str | Path, run_dir: str | Path, cfg: Config | None = None,
          verbose: bool = True) -> History:
    cfg = cfg or Config()
    _seed(cfg.seed)
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)

    clips = load_clips(root, cfg)
    train_clips, val_clips = split_clips(clips, cfg)
    train_frags = stack_fragments(train_clips)
    val_frags = stack_fragments(val_clips)
    mean, std = standardizer(train_frags)

    g = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(FragmentDataset(train_frags, mean, std),
                              batch_size=cfg.batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(FragmentDataset(val_frags, mean, std),
                            batch_size=cfg.batch_size)

    device = torch.device("cpu")
    model = ConvAutoencoder(cfg).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.MSELoss()

    cfg.to_json(run / "config.json")
    np.savez(run / "stats.npz", mean=mean, std=std)

    hist = History([], [], -1, float("inf"))
    bad = 0
    for epoch in range(cfg.epochs):
        tr = _run_epoch(model, train_loader, loss_fn, device, optim)
        va = _run_epoch(model, val_loader, loss_fn, device)
        hist.train_loss.append(tr)
        hist.val_loss.append(va)
        if va < hist.best_val - 1e-5:
            hist.best_val, hist.best_epoch, bad = va, epoch, 0
            torch.save(model.state_dict(), run / "best.pt")
        else:
            bad += 1
        if verbose:
            print(f"epoch {epoch:3d}  train {tr:.4f}  val {va:.4f}"
                  f"{'  *' if hist.best_epoch == epoch else ''}")
        if bad >= cfg.patience:
            if verbose:
                print(f"early stop: no improvement for {cfg.patience} epochs")
            break

    if hist.best_epoch < 0:  # degenerate: keep the final weights
        torch.save(model.state_dict(), run / "best.pt")
        hist.best_epoch, hist.best_val = len(hist.val_loss) - 1, hist.val_loss[-1]
    (run / "history.json").write_text(json.dumps(hist.__dict__, indent=2))
    return hist
