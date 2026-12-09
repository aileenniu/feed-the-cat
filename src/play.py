"""Play Feed the Cat yourself and record every move for behavioral cloning.

Run from the repository root (needs a screen, so run it on your laptop):

    python -m src.play --rounds 5

Controls: arrow keys or WASD to move, SPACE to start a round, ESC to quit.

Watch a trained agent play live instead (nothing is saved; decision time
is measured against the 200 ms tick):

    python -m src.play --watch bc        # also: careful, greedy, random
Each finished round is saved to data/human/<name>_<timestamp>.npz with the
observation the cat saw at every tick and the key you pressed, and a
one-row-per-round summary is kept in data/human/rounds_log.csv.

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from .game import CatGame
from .render import HUD_BG, WHITE, draw, window_size
from .round_log import write_log

KEYMAP = {
    pygame.K_UP: 1, pygame.K_w: 1,
    pygame.K_DOWN: 2, pygame.K_s: 2,
    pygame.K_LEFT: 3, pygame.K_a: 3,
    pygame.K_RIGHT: 4, pygame.K_d: 4,
}


def message(screen, lines):
    font = pygame.font.Font(None, 36)
    w, h = screen.get_size()
    overlay = pygame.Surface((w, 40 * len(lines) + 30))
    overlay.fill(HUD_BG)
    top = h // 2 - (40 * len(lines) + 30) // 2
    screen.blit(overlay, (0, top))
    for i, line in enumerate(lines):
        img = font.render(line, True, WHITE)
        screen.blit(img, img.get_rect(center=(w // 2, top + 35 + i * 40)))
    pygame.display.flip()


def wait_for_space(screen, lines) -> bool:
    message(screen, lines)
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                return True
        time.sleep(0.01)


def play_round(screen, clock, seed: int, tick_rate: int, agent=None, label=None):
    """Returns a dict of arrays for the round, or None if the player quit.
    With an agent, the agent picks every move (keys are ignored) and the
    result also holds its per-decision latency in milliseconds."""
    game = CatGame(seed=seed)
    latency = []
    obs_log, act_log, rew_log, stun_log = [], [], [], []
    tick_ms = 1000 / tick_rate
    last_tick = pygame.time.get_ticks()
    pressed_this_tick = None

    while not game.done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return None
            if event.type == pygame.KEYDOWN and event.key in KEYMAP:
                pressed_this_tick = KEYMAP[event.key]  # quick taps still count

        now = pygame.time.get_ticks()
        if now - last_tick >= tick_ms:
            last_tick += tick_ms
            obs = game.observe()
            if agent is not None:
                t0 = time.perf_counter()
                action = agent(obs)
                latency.append((time.perf_counter() - t0) * 1000)
            else:
                action = pressed_this_tick
                if action is None:  # otherwise use whatever key is held down
                    keys = pygame.key.get_pressed()
                    action = next((a for k, a in KEYMAP.items() if keys[k]), 0)
            pressed_this_tick = None

            stunned = int(game.stun > 0)
            _, reward, _, _ = game.step(action)
            obs_log.append(obs)
            act_log.append(action)
            rew_log.append(reward)
            stun_log.append(stunned)

        draw(game, screen, label=label)
        pygame.display.flip()
        clock.tick(60)

    if agent is not None:
        return {"score": game.score, "bumps": game.bumps, "latency_ms": np.array(latency)}
    return {"obs": np.array(obs_log, dtype=np.float32),
            "actions": np.array(act_log, dtype=np.int64),
            "rewards": np.array(rew_log, dtype=np.float32),
            "stunned": np.array(stun_log, dtype=np.int8),
            "seed": np.array(seed), "score": np.array(game.score),
            "eaten": np.array(game.eaten), "bumps": np.array(game.bumps)}


def watch(args):
    """Let an agent play live in the game window, nothing recorded."""
    from .replay import load_agent
    agent = load_agent(args.watch)
    pygame.display.init()
    pygame.font.init()
    pygame.display.set_caption(f"Feed the Cat! (watching: {args.watch})")
    probe = CatGame(seed=0)
    screen = pygame.display.set_mode(window_size(probe))
    clock = pygame.time.Clock()
    rng = np.random.default_rng()
    all_ms = []
    for r in range(args.rounds):
        draw(probe, screen)
        if not wait_for_space(screen, [f"Watching: {args.watch}",
                                       f"Round {r + 1} of {args.rounds}",
                                       "SPACE to start, ESC to quit"]):
            break
        res = play_round(screen, clock, int(rng.integers(0, 10_000)), args.tick_rate,
                         agent=agent, label=args.watch)
        if res is None:
            break
        all_ms.extend(res["latency_ms"])
        print(f"round {r + 1}: score {res['score']}, bumps {res['bumps']}, "
              f"decision time {np.mean(res['latency_ms']):.2f} ms avg, "
              f"{np.percentile(res['latency_ms'], 99):.2f} ms p99 (budget {1000 / args.tick_rate:.0f} ms)")
    if all_ms:
        print(f"\noverall decision time: {np.mean(all_ms):.2f} ms avg over {len(all_ms)} decisions")
    pygame.quit()


def main():
    p = argparse.ArgumentParser(description="Play Feed the Cat and record your moves.")
    p.add_argument("--rounds", type=int, default=5, help="rounds to play this session")
    p.add_argument("--name", default="human", help="prefix for saved files")
    p.add_argument("--out", default="data/human", help="folder for recordings")
    p.add_argument("--tick-rate", type=int, default=5, help="game ticks per second")
    p.add_argument("--no-save", action="store_true", help="practice without recording")
    p.add_argument("--watch", default=None,
                   help="watch an agent play live: random | greedy | careful | bc")
    args = p.parse_args()
    if args.watch:
        return watch(args)

    os.makedirs(args.out, exist_ok=True)
    pygame.display.init()  # skip audio init
    pygame.font.init()
    pygame.display.set_caption("Feed the Cat!")
    probe = CatGame(seed=0)
    screen = pygame.display.set_mode(window_size(probe))
    clock = pygame.time.Clock()
    rng = np.random.default_rng()
    scores = []

    for r in range(args.rounds):
        draw(probe, screen)
        if not wait_for_space(screen, [f"Round {r + 1} of {args.rounds}",
                                       "Arrows/WASD to move, SPACE to start",
                                       f"Gold fish = {probe.cfg.golden_value} pts, blue = {probe.cfg.treat_value}",
                                       f"Vacuum bump: -{probe.cfg.bump_penalty} pts, frozen {probe.cfg.stun_ticks // args.tick_rate}s"]):
            break
        seed = int(rng.integers(0, 10_000))  # eval seeds start at 10000, so no overlap
        result = play_round(screen, clock, seed, args.tick_rate)
        if result is None:
            break
        scores.append(int(result["score"]))
        if not args.no_save:
            path = os.path.join(args.out, f"{args.name}_{time.strftime('%Y%m%d_%H%M%S')}.npz")
            np.savez_compressed(path, **result)
            log = write_log(args.out)  # keep data/human/rounds_log.csv in sync
            print(f"round {r + 1}: score {scores[-1]}, bumps {int(result['bumps'])}  "
                  f"-> saved {path}  ({len(log)} rounds recorded in total)")
        else:
            print(f"round {r + 1}: score {scores[-1]} (not saved)")

    if scores:
        print(f"\nsession average: {np.mean(scores):.1f} over {len(scores)} rounds")
    pygame.quit()


if __name__ == "__main__":
    main()
