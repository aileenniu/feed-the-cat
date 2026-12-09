"""Baseline policies. Every policy is a callable: obs (np.ndarray) -> action id.

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import numpy as np

from .game import ACTIONS, GameConfig, vacuum_index


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        return int(self.rng.integers(len(ACTIONS)))


class GreedyPolicy:
    """Hand-written baseline: chase the fish with the best value per step of
    travel that can still be reached before it expires, only refusing to step
    directly onto the vacuum. Reads only the observation vector, same as the MLP."""

    name = "greedy"

    def __init__(self, config: GameConfig | None = None):
        self.cfg = config or GameConfig()
        self.s = self.cfg.grid_size - 1
        self.max_life = max(self.cfg.treat_life[1], self.cfg.golden_life[1])

    def target(self, obs):
        """Relative (dx, dy) of the fish worth chasing, or None."""
        s, cfg = self.s, self.cfg
        best, best_score = None, -1.0
        for i in range(cfg.n_obs_treats):
            dx, dy, life, value, present = obs[2 + 5 * i: 7 + 5 * i]
            if present < 0.5:
                continue
            # convert to whole cells and ticks with explicit float64 rounding, so
            # the result doesn't depend on NumPy's float32/float64 scalar rules
            # (which differ between NumPy 1.x and 2.x)
            dx, dy = round(float(dx) * s), round(float(dy) * s)
            dist = abs(dx) + abs(dy)
            if dist > round(float(life) * self.max_life):
                continue  # will go stale before we arrive
            score = (value * cfg.golden_value) / (dist + 1)
            if score > best_score:
                best, best_score = (dx, dy), score
        return best

    def __call__(self, obs):
        s, cfg = self.s, self.cfg
        best = self.target(obs)
        if best is None:
            return 0
        vi = vacuum_index(cfg)
        vx, vy = round(float(obs[vi]) * s), round(float(obs[vi + 1]) * s)
        dx, dy = best
        # preferred moves: along the longer axis first
        moves = []
        if dx:
            moves.append(4 if dx > 0 else 3)
        if dy:
            moves.append(2 if dy > 0 else 1)
        if abs(dy) > abs(dx):
            moves.reverse()
        for a in moves:
            mx, my = ACTIONS[a]
            if (mx, my) != (vx, vy):  # don't step onto the vacuum
                return a
        return 0


class CarefulPolicy(GreedyPolicy):
    """Stronger hand-written baseline: same fish choice as GreedyPolicy, but
    only takes moves that end at least 2 cells (Manhattan) from the vacuum,
    so the vacuum cannot reach the cat on its next move. If no move is safe,
    it moves as far from the vacuum as it can."""

    name = "careful"

    def __call__(self, obs):
        s = self.s
        vi = vacuum_index(self.cfg)
        cx, cy = round(float(obs[0]) * s), round(float(obs[1]) * s)
        vx, vy = round(float(obs[vi]) * s), round(float(obs[vi + 1]) * s)
        best = self.target(obs)
        candidates = []
        for a, (mx, my) in ACTIONS.items():
            if not (0 <= cx + mx <= s and 0 <= cy + my <= s):
                continue  # walking into a wall
            vac_dist = abs(vx - mx) + abs(vy - my)
            fish_dist = abs(best[0] - mx) + abs(best[1] - my) if best else 0
            candidates.append((vac_dist < 2, fish_dist, -vac_dist, a))
        return min(candidates)[3]
