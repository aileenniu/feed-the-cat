"""Gymnasium wrapper around CatGame, so the game follows the standard RL environment API.

Headless by default. render_mode="rgb_array" draws frames off-screen.

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .game import N_ACTIONS, CatGame, GameConfig, obs_dim


class CatEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(self, config: GameConfig | None = None, render_mode: str | None = None):
        super().__init__()
        self.cfg = config or GameConfig()
        self.game = CatGame(self.cfg, seed=0)
        self.render_mode = render_mode
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(obs_dim(self.cfg),), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        game_seed = int(self.np_random.integers(2**31 - 1))
        obs = self.game.reset(game_seed)
        return obs, {}

    def step(self, action):
        obs, reward, done, info = self.game.step(int(action))
        # The episode ends on a fixed clock that is part of the observation,
        # so the end is a true termination, not a truncation.
        return obs, float(reward), done, False, info

    def render(self):
        if self.render_mode == "rgb_array":
            from .render import render_frame
            return render_frame(self.game)
        return None
