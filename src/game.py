"""Core game logic for Feed the Cat. Pure Python + NumPy, no pygame needed.

The same CatGame class is used by the human play script (src/play.py),
the Gymnasium environment (src/env.py) and the fast evaluation loop
(src/evaluate.py), so humans and agents play exactly the same game.

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Action ids -> (dx, dy). y grows downward (screen coordinates).
ACTIONS = {0: (0, 0), 1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
ACTION_NAMES = ["stay", "up", "down", "left", "right"]
N_ACTIONS = len(ACTIONS)


@dataclass
class GameConfig:
    grid_size: int = 10
    max_steps: int = 300            # 60 seconds at 5 ticks per second
    max_treats: int = 2
    spawn_prob: float = 0.35        # chance per tick to spawn when below max_treats
    treat_life: tuple = (10, 20)    # normal fish: lifetime range in ticks (2-4 s)
    treat_value: int = 1
    golden_prob: float = 0.2        # chance a new fish is golden
    golden_life: tuple = (6, 10)    # golden fish expire faster (1.2-2 s)...
    golden_value: int = 4           # ...but are worth more
    vacuum_move_every: int = 1      # vacuum moves every N ticks (1 = as fast as the cat)
    vacuum_turn_prob: float = 0.25  # chance a wandering vacuum picks a new direction
    vacuum_chase_prob: float = 0.5  # chance per move that the vacuum steps toward the cat
    stun_ticks: int = 20            # cat freezes for 4 s after a vacuum bump
    bump_penalty: int = 2           # points lost per vacuum bump (set 0 to disable)
    n_obs_treats: int = 2           # treats included in the observation (= max_treats)


@dataclass
class Treat:
    x: int
    y: int
    value: int
    life: int
    max_life: int


def vacuum_index(cfg: GameConfig | None = None) -> int:
    """Position of the vacuum dx feature in the observation."""
    cfg = cfg or GameConfig()
    return 2 + 5 * cfg.n_obs_treats


def obs_dim(cfg: GameConfig | None = None) -> int:
    cfg = cfg or GameConfig()
    # cat xy (2) + per fish (dx, dy, life, value, present) + vacuum dx, dy + stun + time
    return 2 + 5 * cfg.n_obs_treats + 2 + 1 + 1


OBS_DIM = obs_dim()


class CatGame:
    """A 10x10 apartment: eat fish before they go stale, dodge the robot vacuum."""

    def __init__(self, config: GameConfig | None = None, seed: int | None = None):
        self.cfg = config or GameConfig()
        self.reset(seed)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None) -> np.ndarray:
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        n = self.cfg.grid_size
        self.cat = [n // 2, n // 2]
        self.vacuum = [0, 0]
        self.vac_dir = (1, 0)
        self.treats: list[Treat] = []
        self.t = 0
        self.score = 0
        self.stun = 0
        self.eaten = 0
        self.golden_eaten = 0
        self.bumps = 0
        self.expired = 0
        for _ in range(2):
            self._spawn()
        return self.observe()

    def _spawn(self) -> None:
        n = self.cfg.grid_size
        occupied = {(tr.x, tr.y) for tr in self.treats}
        occupied |= {tuple(self.cat), tuple(self.vacuum)}
        free = [(x, y) for x in range(n) for y in range(n) if (x, y) not in occupied]
        if not free:
            return
        x, y = free[self.rng.integers(len(free))]
        if self.rng.random() < self.cfg.golden_prob:
            lo, hi = self.cfg.golden_life
            value = self.cfg.golden_value
        else:
            lo, hi = self.cfg.treat_life
            value = self.cfg.treat_value
        life = int(self.rng.integers(lo, hi + 1))
        self.treats.append(Treat(x, y, value, life, life))

    def _step_relative_to_cat(self, sign: int) -> None:
        """Move the vacuum one cell toward (sign=+1) or away from (sign=-1)
        the cat, along the axis with the larger gap (random on ties)."""
        n = self.cfg.grid_size
        dx, dy = self.cat[0] - self.vacuum[0], self.cat[1] - self.vacuum[1]
        options = []
        if dx:
            options.append((sign * (1 if dx > 0 else -1), 0, abs(dx)))
        if dy:
            options.append((0, sign * (1 if dy > 0 else -1), abs(dy)))
        if sign < 0 and not options:  # sitting on the cat: back off any valid way
            options = [(d[0], d[1], 0) for d in [(0, -1), (0, 1), (-1, 0), (1, 0)]]
        options = [o for o in options
                   if 0 <= self.vacuum[0] + o[0] < n and 0 <= self.vacuum[1] + o[1] < n]
        if not options:
            return
        top = max(o[2] for o in options)
        best = [o for o in options if o[2] == top]
        mx, my, _ = best[self.rng.integers(len(best))]
        self.vac_dir = (mx, my)
        self.vacuum = [self.vacuum[0] + mx, self.vacuum[1] + my]

    def _move_vacuum(self) -> None:
        # While the cat is frozen the vacuum backs away, so it can't pin the cat.
        if self.stun > 0:
            return self._step_relative_to_cat(-1)
        if self.rng.random() < self.cfg.vacuum_chase_prob:
            return self._step_relative_to_cat(+1)
        n = self.cfg.grid_size
        dirs = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        if self.rng.random() < self.cfg.vacuum_turn_prob:
            self.vac_dir = dirs[self.rng.integers(4)]
        nx, ny = self.vacuum[0] + self.vac_dir[0], self.vacuum[1] + self.vac_dir[1]
        if not (0 <= nx < n and 0 <= ny < n):
            valid = [d for d in dirs
                     if 0 <= self.vacuum[0] + d[0] < n and 0 <= self.vacuum[1] + d[1] < n]
            self.vac_dir = valid[self.rng.integers(len(valid))]
            nx, ny = self.vacuum[0] + self.vac_dir[0], self.vacuum[1] + self.vac_dir[1]
        self.vacuum = [nx, ny]

    # ------------------------------------------------------------------- step
    @property
    def done(self) -> bool:
        return self.t >= self.cfg.max_steps

    def step(self, action: int):
        """Advance one tick. Returns (obs, reward, done, info)."""
        n = self.cfg.grid_size
        reward = 0

        # 1. cat moves (unless stunned)
        if self.stun > 0:
            self.stun -= 1
        else:
            dx, dy = ACTIONS[int(action)]
            self.cat[0] = min(max(self.cat[0] + dx, 0), n - 1)
            self.cat[1] = min(max(self.cat[1] + dy, 0), n - 1)

        # 2. cat eats any fish on its cell
        for tr in list(self.treats):
            if (tr.x, tr.y) == tuple(self.cat):
                reward += tr.value
                self.eaten += 1
                self.golden_eaten += int(tr.value == self.cfg.golden_value)
                self.treats.remove(tr)

        # 3. vacuum moves, and may bump the cat
        if self.t % self.cfg.vacuum_move_every == 0:
            self._move_vacuum()
        if self.stun == 0 and self.cat == self.vacuum:
            self.stun = self.cfg.stun_ticks
            self.bumps += 1
            reward -= self.cfg.bump_penalty

        # 4. fish go stale, new fish appear
        for tr in list(self.treats):
            tr.life -= 1
            if tr.life <= 0:
                self.treats.remove(tr)
                self.expired += 1
        if len(self.treats) < self.cfg.max_treats and self.rng.random() < self.cfg.spawn_prob:
            self._spawn()

        self.t += 1
        self.score += reward
        info = {"score": self.score, "eaten": self.eaten, "bumps": self.bumps,
                "golden_eaten": self.golden_eaten, "expired": self.expired}
        return self.observe(), reward, self.done, info

    # ------------------------------------------------------------ observation
    def observe(self) -> np.ndarray:
        """Fixed-length feature vector (length OBS_DIM) in roughly [-1, 1].

        Layout:
          [0:2]   cat x, y (scaled to [0, 1])
          [2:12]  2 nearest fish, each: dx, dy, life left, value, present flag
          [12:14] vacuum dx, dy relative to the cat
          [14]    stun remaining (fraction)
          [15]    time remaining (fraction)
        (indices shown for the default config, OBS_DIM = 16)
        """
        cfg = self.cfg
        s = cfg.grid_size - 1
        cx, cy = self.cat
        feats = [cx / s, cy / s]
        nearest = sorted(self.treats, key=lambda tr: (abs(tr.x - cx) + abs(tr.y - cy), -tr.value))
        max_life = max(cfg.treat_life[1], cfg.golden_life[1])
        for i in range(cfg.n_obs_treats):
            if i < len(nearest):
                tr = nearest[i]
                feats += [(tr.x - cx) / s, (tr.y - cy) / s, tr.life / max_life,
                          tr.value / cfg.golden_value, 1.0]
            else:
                feats += [0.0, 0.0, 0.0, 0.0, 0.0]
        feats += [(self.vacuum[0] - cx) / s, (self.vacuum[1] - cy) / s]
        feats += [self.stun / cfg.stun_ticks, 1.0 - self.t / cfg.max_steps]
        return np.asarray(feats, dtype=np.float32)
