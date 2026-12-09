"""Tools for understanding how and why agents fail.

- rollout_diagnostics: plays rounds and counts specific failure behaviors
- accuracy_by_situation: where on the test set the clone disagrees with you
- inference_latency: time per decision, against the 200 ms tick budget

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .game import ACTIONS, CatGame, GameConfig, vacuum_index

OPPOSITE = {1: 2, 2: 1, 3: 4, 4: 3}


# ------------------------------------------------------------- rollouts
def rollout_diagnostics(policy, n: int = 50, seed0: int = 20_000,
                        config: GameConfig | None = None) -> dict:
    """Per-round averages of specific behaviors:
      bumps          vacuum collisions
      walked_into    bumps where the cat's own move ended next to the vacuum
      dithering      share of moves that undo the previous move (left then right)
      idle_with_fish share of free ticks spent standing still while fish are out
      wall_press     share of free ticks spent pushing into a wall
      fish_missed    fish that went stale"""
    cfg = config or GameConfig()
    s = cfg.grid_size - 1
    tot = dict(bumps=0, walked_into=0, reversals=0, moves=0, idle=0, wall=0, free=0, missed=0,
               score=0)
    for i in range(n):
        g = CatGame(cfg, seed=seed0 + i)
        obs, prev = g.observe(), 0
        while not g.done:
            a = policy(obs)
            free = g.stun == 0
            if free:
                tot["free"] += 1
                dx, dy = ACTIONS[a]
                if a and not (0 <= g.cat[0] + dx <= s and 0 <= g.cat[1] + dy <= s):
                    tot["wall"] += 1
                if a == 0 and g.treats:
                    tot["idle"] += 1
                if a:
                    tot["moves"] += 1
                    tot["reversals"] += OPPOSITE.get(prev) == a
                    prev = a
            bumps_before = g.bumps
            obs, *_ = g.step(a)
            if g.bumps > bumps_before:
                tot["bumps"] += 1
                tot["walked_into"] += free and a != 0
        tot["missed"] += g.expired
        tot["score"] += g.score
    return {"agent": getattr(policy, "name", type(policy).__name__),
            "score": tot["score"] / n,
            "bumps": tot["bumps"] / n,
            "walked_into_vacuum": tot["walked_into"] / n,
            "dithering": tot["reversals"] / max(tot["moves"], 1),
            "idle_with_fish": tot["idle"] / max(tot["free"], 1),
            "wall_press": tot["wall"] / max(tot["free"], 1),
            "fish_missed": tot["missed"] / n}


# ------------------------------------------------------------- test set
def accuracy_by_situation(policy, X: np.ndarray, y: np.ndarray,
                          config: GameConfig | None = None) -> pd.DataFrame:
    """Agreement with the human's key on held-out ticks, grouped by how close
    the vacuum was and by whether a golden fish was on the board."""
    cfg = config or GameConfig()
    s, vi = cfg.grid_size - 1, vacuum_index(cfg)
    pred = np.array([policy(o) for o in X])
    vac_dist = np.rint(np.abs(X[:, vi]) * s + np.abs(X[:, vi + 1]) * s).astype(int)
    golden = np.zeros(len(X), dtype=bool)
    for j in range(cfg.n_obs_treats):
        golden |= X[:, 2 + 5 * j + 3] > 0.5
    df = pd.DataFrame({
        "correct": pred == y,
        "vacuum distance": pd.cut(vac_dist, [-1, 1, 3, 100], labels=["1 (adjacent)", "2-3", "4+"]),
        "golden fish out": np.where(golden, "yes", "no"),
    })
    rows = []
    for col in ["vacuum distance", "golden fish out"]:
        for k, grp in df.groupby(col, observed=True):
            rows.append({"situation": f"{col}: {k}", "ticks": len(grp),
                         "accuracy": grp["correct"].mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- speed
def inference_latency(policy, n: int = 2000, seed: int = 0) -> dict:
    """Milliseconds per decision on this machine. One game tick is 200 ms."""
    g = CatGame(seed=seed)
    obs_list = []
    while len(obs_list) < n:
        if g.done:
            g.reset(seed + len(obs_list))
        obs_list.append(g.observe())
        g.step(int(np.random.default_rng(len(obs_list)).integers(5)))
    times = []
    for o in obs_list:
        t0 = time.perf_counter()
        policy(o)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"agent": getattr(policy, "name", type(policy).__name__),
            "mean_ms": t.mean(), "p99_ms": np.percentile(t, 99),
            "decisions_per_sec": 1000 / t.mean(), "tick_budget_ms": 200}
