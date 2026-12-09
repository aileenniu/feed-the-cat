"""Evaluate any policy on a fixed set of seeded rounds, and record GIFs.

Every agent is scored on the same seeds (10000, 10001, ...) so the comparison
is fair: they all see the same fish spawns and vacuum moves, as long as they
make the same moves.

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .game import CatGame, GameConfig

EVAL_SEED = 10_000


def run_episode(policy, seed: int, config: GameConfig | None = None, record: bool = False):
    game = CatGame(config, seed=seed)
    obs = game.observe()
    frames = []
    if record:
        from .render import render_frame
        frames.append(render_frame(game, label=getattr(policy, "name", None)))
    while not game.done:
        obs, _, _, info = game.step(policy(obs))
        if record:
            frames.append(render_frame(game, label=getattr(policy, "name", None)))
    stats = {"seed": seed, "score": game.score, "eaten": game.eaten,
             "golden_eaten": game.golden_eaten, "bumps": game.bumps,
             "expired": game.expired}
    return (stats, frames) if record else stats


def evaluate(policy, n_episodes: int = 100, config: GameConfig | None = None,
             seed0: int = EVAL_SEED) -> pd.DataFrame:
    """One row per round: score, fish eaten, golden fish eaten, vacuum bumps."""
    rows = [run_episode(policy, seed0 + i, config) for i in range(n_episodes)]
    df = pd.DataFrame(rows)
    df["agent"] = getattr(policy, "name", type(policy).__name__)
    return df


def save_gif(policy, path: str, seed: int = EVAL_SEED, fps: int = 10,
             config: GameConfig | None = None, max_frames: int | None = None) -> dict:
    """Record one round as a GIF. fps=10 plays at 2x real speed."""
    import imageio.v2 as imageio
    stats, frames = run_episode(policy, seed, config, record=True)
    if max_frames:
        frames = frames[:max_frames]
    imageio.mimsave(path, frames, duration=1 / fps, loop=0)
    return stats
