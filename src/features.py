"""Data augmentation and input preparation for the behavioral cloning MLP.

Augmentation: the game rules are symmetric under left-right and up-down
mirroring (uniform fish spawns, symmetric vacuum movement), so a mirrored
round is another valid round. Mirroring negates x (or y) offsets and swaps
the left/right (or up/down) key labels.

The model input is the recorded 16-number observation itself ("engineered"
features: cat position, the 2 nearest fish and the vacuum relative to the
cat, freeze time left, round time left).

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import numpy as np

from .game import GameConfig, vacuum_index

CFG = GameConfig()
S = CFG.grid_size - 1
VI = vacuum_index(CFG)
FISH_SLOTS = [2 + 5 * i for i in range(CFG.n_obs_treats)]

# action ids: 0 stay, 1 up, 2 down, 3 left, 4 right
FLIP_X_ACTION = np.array([0, 1, 2, 4, 3])
FLIP_Y_ACTION = np.array([0, 2, 1, 3, 4])


# ---------------------------------------------------------------- augmentation
def flip_x(X: np.ndarray, y: np.ndarray):
    X = X.copy()
    X[:, 0] = 1.0 - X[:, 0]
    for j in FISH_SLOTS:
        X[:, j] = -X[:, j]
    X[:, VI] = -X[:, VI]
    return X, FLIP_X_ACTION[y]


def flip_y(X: np.ndarray, y: np.ndarray):
    X = X.copy()
    X[:, 1] = 1.0 - X[:, 1]
    for j in FISH_SLOTS:
        X[:, j + 1] = -X[:, j + 1]
    X[:, VI + 1] = -X[:, VI + 1]
    return X, FLIP_Y_ACTION[y]


def augment_flips(X: np.ndarray, y: np.ndarray):
    """Original + left-right + up-down + both mirrors: 4x the data."""
    Xx, yx = flip_x(X, y)
    Xy, yy = flip_y(X, y)
    Xxy, yxy = flip_y(Xx, yx)
    return np.concatenate([X, Xx, Xy, Xxy]), np.concatenate([y, yx, yy, yxy])


# ---------------------------------------------------------------- feature sets
def engineered(X: np.ndarray) -> np.ndarray:
    return X


FEATURE_SETS = {"engineered": engineered}


def featurize(X: np.ndarray, name: str = "engineered") -> np.ndarray:
    return FEATURE_SETS[name](np.asarray(X, dtype=np.float32)).astype(np.float32)

