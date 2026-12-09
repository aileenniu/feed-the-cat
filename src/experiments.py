"""Helpers that run one experiment setting over several training seeds and
summarize it, so the notebook compares settings with one line each.

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bc import BCConfig, BCPolicy, accuracy, train_bc
from .evaluate import evaluate

# Development rounds (seeds 40000+) are used for every decision made in
# notebook 02. The final comparison in notebook 03 uses separate seeds
# (10000+), so no choice is tuned on the rounds used to report results.
DEV_SEED = 40_000


def run_config(label: str, cfg: BCConfig, train_eps, val_eps, test_eps=None,
               seeds=(0, 1, 2), n_eval: int = 100, seed0: int = DEV_SEED) -> dict:
    """Train `cfg` once per seed; report game score (mean over seeds of the
    mean over n_eval seeded rounds), its spread across training seeds, bumps,
    and agreement with the human on validation (and test) rounds."""
    scores, bumps, val_acc, test_acc, val_loss, epochs = [], [], [], [], [], []
    for s in seeds:
        model, hist = train_bc(train_eps, val_eps, cfg.but(seed=s))
        ev = evaluate(BCPolicy(model), n_eval, seed0=seed0)
        scores.append(ev.score.mean())
        bumps.append(ev.bumps.mean())
        val_acc.append(accuracy(model, val_eps))
        val_loss.append(min(hist["val_loss"]))
        epochs.append(len(hist["val_loss"]))
        if test_eps:
            test_acc.append(accuracy(model, test_eps))
    row = {"setting": label, "score": np.mean(scores), "score_sd_over_seeds": np.std(scores),
           "bumps": np.mean(bumps), "val_loss": np.mean(val_loss), "val_acc": np.mean(val_acc),
           "epochs": np.mean(epochs)}
    if test_eps:
        row["test_acc"] = np.mean(test_acc)
    return row


def compare(settings: dict, train_eps, val_eps, test_eps=None, seeds=(0, 1, 2),
            n_eval: int = 100, seed0: int = DEV_SEED) -> pd.DataFrame:
    """settings: {label: BCConfig}. One row per setting."""
    rows = [run_config(k, v, train_eps, val_eps, test_eps, seeds, n_eval, seed0)
            for k, v in settings.items()]
    return pd.DataFrame(rows).set_index("setting").round(3)
