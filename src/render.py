"""Drawing code shared by the human play window and the off-screen video renderer.

Uses pygame Surfaces only, so it also works with no display (Colab, servers):
draw() never opens a window.

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

CELL = 56
TITLE = 56
HUD = 44
TOP = TITLE + HUD  # grid starts below the title and score bar

FLOOR_A = (222, 196, 160)
FLOOR_B = (210, 182, 145)
HUD_BG = (60, 52, 70)
TITLE_BG = (240, 150, 60)
TITLE_FG = (60, 40, 30)
FISH = (80, 150, 220)
GOLD = (240, 190, 40)
CAT = (240, 150, 60)
CAT_DARK = (190, 100, 30)
VAC = (70, 70, 78)
VAC_RING = (140, 140, 150)
WHITE = (250, 250, 250)
STUN = (120, 170, 255)

_fonts = {}


def _get_font(size=30):
    if size not in _fonts:
        if not pygame.font.get_init():
            pygame.font.init()
        _fonts[size] = pygame.font.Font(None, size)
    return _fonts[size]


def window_size(game) -> tuple[int, int]:
    n = game.cfg.grid_size
    return n * CELL, n * CELL + TOP


def _center(x, y):
    return x * CELL + CELL // 2, TOP + y * CELL + CELL // 2


def _draw_fish(surf, tr, golden):
    cx, cy = _center(tr.x, tr.y)
    scale = 0.55 + 0.45 * tr.life / tr.max_life   # fish shrink as they go stale
    w, h = int(30 * scale), int(16 * scale)
    color = GOLD if golden else FISH
    pygame.draw.ellipse(surf, color, (cx - w // 2, cy - h // 2, w, h))
    tail = [(cx + w // 2 - 2, cy), (cx + w // 2 + h // 2 + 2, cy - h // 2),
            (cx + w // 2 + h // 2 + 2, cy + h // 2)]
    pygame.draw.polygon(surf, color, tail)
    pygame.draw.circle(surf, (20, 20, 20), (cx - w // 4, cy - 1), max(1, int(2 * scale)))


def _draw_vacuum(surf, x, y):
    cx, cy = _center(x, y)
    pygame.draw.circle(surf, VAC_RING, (cx, cy), 22)
    pygame.draw.circle(surf, VAC, (cx, cy), 18)
    pygame.draw.circle(surf, (90, 220, 120), (cx + 7, cy - 7), 3)


def _draw_cat(surf, x, y, stunned):
    cx, cy = _center(x, y)
    body = STUN if stunned else CAT
    ear_l = [(cx - 16, cy - 6), (cx - 12, cy - 24), (cx - 3, cy - 13)]
    ear_r = [(cx + 16, cy - 6), (cx + 12, cy - 24), (cx + 3, cy - 13)]
    pygame.draw.polygon(surf, body, ear_l)
    pygame.draw.polygon(surf, body, ear_r)
    pygame.draw.circle(surf, body, (cx, cy), 17)
    eye = (30, 30, 30)
    if stunned:  # x_x eyes
        for ex in (cx - 7, cx + 7):
            pygame.draw.line(surf, eye, (ex - 3, cy - 5), (ex + 3, cy + 1), 2)
            pygame.draw.line(surf, eye, (ex + 3, cy - 5), (ex - 3, cy + 1), 2)
    else:
        pygame.draw.circle(surf, eye, (cx - 7, cy - 2), 3)
        pygame.draw.circle(surf, eye, (cx + 7, cy - 2), 3)
    pygame.draw.circle(surf, CAT_DARK, (cx, cy + 5), 2)


def draw(game, surface: pygame.Surface | None = None, label: str | None = None) -> pygame.Surface:
    """Draw the current game state onto `surface` (created if None) and return it."""
    n = game.cfg.grid_size
    if surface is None:
        surface = pygame.Surface(window_size(game))
    for x in range(n):
        for y in range(n):
            c = FLOOR_A if (x + y) % 2 == 0 else FLOOR_B
            pygame.draw.rect(surface, c, (x * CELL, TOP + y * CELL, CELL, CELL))
    for tr in game.treats:
        _draw_fish(surface, tr, tr.value == game.cfg.golden_value)
    _draw_vacuum(surface, *game.vacuum)
    _draw_cat(surface, *game.cat, stunned=game.stun > 0)

    width = n * CELL
    pygame.draw.rect(surface, TITLE_BG, (0, 0, width, TITLE))
    title = _get_font(48).render("Feed the Cat!", True, TITLE_FG)
    surface.blit(title, title.get_rect(center=(width // 2, TITLE // 2 + 2)))

    pygame.draw.rect(surface, HUD_BG, (0, TITLE, width, HUD))
    font = _get_font()
    secs = (game.cfg.max_steps - game.t) / 5
    text = f"Score {game.score}    Time {secs:4.1f}s"
    if label:
        text = f"{label}   {text}"
    surface.blit(font.render(text, True, WHITE), (12, TITLE + 12))
    return surface


def to_rgb_array(surface: pygame.Surface) -> np.ndarray:
    """(H, W, 3) uint8 array, ready for imageio / matplotlib."""
    return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2)).copy()


def render_frame(game, label: str | None = None) -> np.ndarray:
    return to_rgb_array(draw(game, label=label))
