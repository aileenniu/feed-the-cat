"""Chronological log of recorded rounds: data/human/rounds_log.csv.

The log is rebuilt from the .npz recordings themselves, so it always matches
what is on disk: delete a bad round's file, rerun this, and it drops out.
src/play.py rebuilds it automatically after every saved round.

    python -m src.round_log            # rebuild and print the log
    python -m src.round_log --plot     # also save docs/figures/human_progress.png

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd

from .game import GameConfig


def _played_at(path: str) -> str:
    """Parse the timestamp from names like human_20261205_161532.npz."""
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        return datetime.strptime("_".join(stem.split("_")[-2:]), "%Y%m%d_%H%M%S").isoformat(sep=" ")
    except ValueError:
        return ""


def build_log(directory: str = "data/human") -> pd.DataFrame:
    cfg = GameConfig()
    golden, penalty = cfg.golden_value, cfg.bump_penalty
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "*.npz"))):
        d = np.load(path)
        r, a, stunned = d["rewards"], d["actions"], d["stunned"]
        free = stunned == 0
        rows.append({
            "played_at": _played_at(path),
            "file": os.path.basename(path),
            "score": int(d["score"]),
            "fish_eaten": int(d["eaten"]),
            # only one fish fits on a cell, so a golden fish is a tick worth
            # +4, or +2 if the vacuum bumped the cat on that same tick
            "golden_eaten": int(np.sum((r == golden) | (r == golden - penalty))),
            "vacuum_bumps": int(d["bumps"]),
            "decisions": int(free.sum()),
            "stay_share": round(float(np.mean(a[free] == 0)), 3) if free.any() else 0.0,
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["played_at", "file"]).reset_index(drop=True)
        df.insert(0, "round", range(1, len(df) + 1))
        df["running_avg_score"] = df["score"].expanding().mean().round(1)
    return df


def write_log(directory: str = "data/human") -> pd.DataFrame:
    df = build_log(directory)
    df.to_csv(os.path.join(directory, "rounds_log.csv"), index=False)
    return df


def plot_progress(df: pd.DataFrame, path: str | None = "docs/figures/human_progress.png"):
    """Score and vacuum bumps by round, with running average."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(df["round"], df["score"], marker="o", alpha=0.6, label="round score")
    ax[0].plot(df["round"], df["running_avg_score"], lw=2, label="running average")
    ax[0].set(title="Your score by round", xlabel="round", ylabel="score")
    ax[0].legend()
    ax[1].bar(df["round"], df["vacuum_bumps"], color="gray")
    ax[1].set(title="Vacuum bumps by round", xlabel="round", ylabel="bumps")
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


if __name__ == "__main__":
    import sys
    df = write_log()
    if df.empty:
        print("No recorded rounds in data/human yet.")
    else:
        with pd.option_context("display.width", 140, "display.max_rows", 200):
            print(df.drop(columns=["file"]).to_string(index=False))
        print(f"\n{len(df)} rounds, average score {df.score.mean():.1f}, "
              f"average bumps {df.vacuum_bumps.mean():.2f}")
        if "--plot" in sys.argv:
            plot_progress(df)
            print("saved docs/figures/human_progress.png")
