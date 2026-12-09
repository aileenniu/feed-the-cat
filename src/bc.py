"""Behavioral cloning: train an MLP to copy the human's moves.

The model maps the observation (16 numbers by default, see src/features.py
for details) to scores for the 5 actions and is trained with
cross-entropy on recorded (observation, human action) pairs.

Every option used in the experiments lives in BCConfig, so each experiment
in the notebook is "the same training run with one setting changed".

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import glob
import os
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .features import augment_flips, featurize
from .game import N_ACTIONS, OBS_DIM


class MLP(nn.Module):
    """in_dim -> hidden -> hidden -> 5 action scores, ReLU, optional dropout."""

    def __init__(self, in_dim: int = OBS_DIM, hidden: int = 64, out_dim: int = N_ACTIONS,
                 dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.drop(torch.relu(self.fc1(x)))
        x = self.drop(torch.relu(self.fc2(x)))
        return self.out(x)


@dataclass
class BCConfig:
    features: str = "engineered"   # input representation (see src/features.py)
    drop_stunned: bool = True      # data cleaning: drop ticks where keys had no effect
    class_weights: bool = True     # imbalance: weight rare actions up in the loss
    augment: bool = True           # 4x data with left-right / up-down mirroring
    lag: int = 0                   # reaction lag: pair the situation at tick t with
                                   # the key pressed at tick t + lag
    hidden: int = 64
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4     # L2 penalty
    lr_schedule: str = "cosine"    # cosine | none
    epochs: int = 60
    patience: int = 10             # early stopping on validation loss
    batch_size: int = 256
    seed: int = 0

    def but(self, **changes) -> "BCConfig":
        """Copy with some settings changed: cfg.but(augment=False)."""
        return replace(self, **changes)


# "v1": the plain first attempt, before any fixes. Used as the starting point
# of the model-improvement iterations in the notebook.
PLAIN = BCConfig(drop_stunned=False, class_weights=False, augment=False, dropout=0.0,
                 weight_decay=0.0, lr_schedule="none", patience=10_000)


# ------------------------------------------------------------------ data
def load_demos(directory: str = "data/human") -> list[dict]:
    """Load every recorded round (one .npz per round), in the order played."""
    episodes = []
    for path in sorted(glob.glob(os.path.join(directory, "*.npz"))):
        d = np.load(path)
        if d["obs"].shape[1] != OBS_DIM:  # recorded with an older version of the game
            print(f"skipping {path}: observation size {d['obs'].shape[1]}, expected {OBS_DIM}")
            continue
        episodes.append({k: d[k] for k in d.files} | {"path": path})
    return episodes


def load_split(episodes: list[dict], path: str = "data/splits.json"):
    """Rebuild the train / val / test split saved by notebook 01."""
    import json
    with open(path) as f:
        splits = json.load(f)
    by_name = {os.path.basename(e["path"]): e for e in episodes}
    missing = [n for names in splits.values() for n in names if n not in by_name]
    if missing:
        raise FileNotFoundError(f"rounds listed in {path} not found in data/human: {missing[:3]}. "
                                "Rerun notebook 01 to make a new split.")
    return tuple([by_name[n] for n in splits[k]] for k in ("train", "val", "test"))


def to_arrays(episodes: list[dict], drop_stunned: bool = True, lag: int = 0):
    """Stack episodes into raw observations X and human actions y.

    lag > 0 pairs the situation at tick t with the key pressed at tick t + lag,
    to test whether my key presses respond to what I saw a moment earlier
    (human reaction time is roughly 1 to 2 ticks at 5 ticks per second).
    drop_stunned removes ticks where the cat was frozen when the key was pressed."""
    Xs, ys, frozen = [], [], []
    for e in episodes:
        X, y, s = e["obs"], e["actions"], e["stunned"]
        if lag:
            X, y, s = X[:-lag], y[lag:], s[lag:]
        Xs.append(X); ys.append(y); frozen.append(s)
    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.int64)
    if drop_stunned:
        keep = np.concatenate(frozen) == 0
        X, y = X[keep], y[keep]
    return X, y


def prepare(episodes: list[dict], cfg: BCConfig, train: bool = True):
    """Episodes -> model-ready (inputs, labels). Augmentation only on training
    data; evaluation data always drops stunned ticks so every config is
    scored on the same, meaningful decisions."""
    X, y = to_arrays(episodes, drop_stunned=cfg.drop_stunned if train else True, lag=cfg.lag)
    if train and cfg.augment:
        X, y = augment_flips(X, y)
    return featurize(X, cfg.features), y


# ------------------------------------------------------------------ training
def train_bc(train_eps, val_eps, cfg: BCConfig = BCConfig(), verbose: bool = False):
    """Train an MLP. Keeps the weights with the best validation loss and stops
    early after `patience` epochs without improvement. Returns (model, history)."""
    torch.manual_seed(cfg.seed)
    Xtr, ytr = prepare(train_eps, cfg, train=True)
    Xv, yv = (torch.from_numpy(a) for a in prepare(val_eps, cfg, train=False))
    g = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=cfg.batch_size, shuffle=True, generator=g)

    model = MLP(in_dim=Xtr.shape[1], hidden=cfg.hidden, dropout=cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
             if cfg.lr_schedule == "cosine" else None)

    weight = None
    if cfg.class_weights:
        counts = np.bincount(ytr, minlength=N_ACTIONS).astype(np.float32)
        w = counts.sum() / (N_ACTIONS * np.maximum(counts, 1))
        weight = torch.from_numpy(w)
    train_loss_fn = nn.CrossEntropyLoss(weight=weight)
    eval_loss_fn = nn.CrossEntropyLoss()  # unweighted, comparable across configs

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "lr": []}
    best_state, best_val, since_best = None, float("inf"), 0
    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            loss = train_loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        history["lr"].append(opt.param_groups[0]["lr"])
        if sched:
            sched.step()
        history["train_loss"].append(total / len(Xtr))

        model.eval()
        with torch.no_grad():
            logits = model(Xv)
            vl = eval_loss_fn(logits, yv).item()
            va = (logits.argmax(1) == yv).float().mean().item()
        history["val_loss"].append(vl)
        history["val_acc"].append(va)
        if vl < best_val - 1e-4:
            best_val, since_best = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1
        if verbose and (epoch % 10 == 0 or epoch == cfg.epochs - 1):
            print(f"epoch {epoch:3d}  train {history['train_loss'][-1]:.3f}  "
                  f"val {vl:.3f}  acc {va:.3f}")
        if since_best >= cfg.patience:
            if verbose:
                print(f"early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    model.eval()
    model.cfg = cfg
    return model, history


def accuracy(model: MLP, episodes, cfg: BCConfig | None = None) -> float:
    """Share of (non-frozen) ticks where the model picks the human's key."""
    cfg = cfg or getattr(model, "cfg", BCConfig())
    X, y = prepare(episodes, cfg, train=False)
    with torch.no_grad():
        pred = model(torch.from_numpy(X)).argmax(1).numpy()
    return float((pred == y).mean())


class BCPolicy:
    """Wrap a trained MLP as a policy (obs -> action). Greedy (argmax) by
    default; sample=True picks actions in proportion to the softmax."""

    def __init__(self, model: MLP, features: str | None = None, sample: bool = False,
                 seed: int = 0, name: str = "bc_mlp"):
        self.model = model.eval()
        self.features = features or getattr(model, "cfg", BCConfig()).features
        self.sample = sample
        self.rng = np.random.default_rng(seed)
        self.name = name

    def probs(self, obs) -> np.ndarray:
        x = torch.from_numpy(featurize(np.asarray(obs, dtype=np.float32)[None], self.features))
        with torch.no_grad():
            return torch.softmax(self.model(x)[0], 0).numpy()

    def __call__(self, obs):
        p = self.probs(obs)
        if self.sample:
            return int(self.rng.choice(len(p), p=p / p.sum()))
        return int(p.argmax())


def save_model(model: MLP, path: str = "models/bc_mlp.pt") -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cfg = getattr(model, "cfg", BCConfig())
    torch.save({"state_dict": model.state_dict(), "cfg": asdict(cfg),
                "in_dim": model.fc1.in_features}, path)


def load_model(path: str = "models/bc_mlp.pt") -> MLP:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = BCConfig(**ckpt["cfg"])
    model = MLP(in_dim=ckpt["in_dim"], hidden=cfg.hidden, dropout=cfg.dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.cfg = cfg
    return model.eval()
