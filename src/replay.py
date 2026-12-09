"""Turn recorded rounds into videos, optionally side by side with an agent.

Rounds are fully reproducible from their seed and the recorded key presses,
so no screen recording is needed.

    python -m src.replay data/human/human_20261206_180102.npz
    python -m src.replay data/human/human_20261206_180102.npz --vs bc --out videos/you_vs_clone.mp4

--vs: random | greedy | careful | bc (agent plays the same seed)
Output format follows the extension: .gif or .mp4 (mp4 needs imageio-ffmpeg).

AI attribution: initial version of this file was generated with Claude
(Anthropic). See ATTRIBUTION.md.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from .game import CatGame


def replay_frames(path: str, label: str = "you") -> list[np.ndarray]:
    from .render import render_frame
    d = np.load(path)
    g = CatGame(seed=int(d["seed"]))
    frames = [render_frame(g, label=label)]
    for a in d["actions"]:
        g.step(int(a))
        frames.append(render_frame(g, label=label))
    if g.score != int(d["score"]):
        print(f"warning: replay score {g.score} != recorded {int(d['score'])} "
              "(was this recorded with a different game version?)")
    return frames


def agent_frames(policy, seed: int, label: str) -> list[np.ndarray]:
    from .render import render_frame
    g = CatGame(seed=seed)
    obs = g.observe()
    frames = [render_frame(g, label=label)]
    while not g.done:
        obs, *_ = g.step(policy(obs))
        frames.append(render_frame(g, label=label))
    return frames


def side_by_side(left: list, right: list, gap: int = 12) -> list[np.ndarray]:
    n = max(len(left), len(right))
    left = left + [left[-1]] * (n - len(left))
    right = right + [right[-1]] * (n - len(right))
    h, _, _ = left[0].shape
    spacer = np.full((h, gap, 3), 255, dtype=np.uint8)
    return [np.concatenate([a, spacer, b], axis=1) for a, b in zip(left, right)]


def load_agent(name: str):
    from .policies import CarefulPolicy, GreedyPolicy, RandomPolicy
    if name == "random":
        return RandomPolicy()
    if name == "greedy":
        return GreedyPolicy()
    if name == "careful":
        return CarefulPolicy()
    if name == "bc":
        from .bc import BCPolicy, load_model
        return BCPolicy(load_model("models/bc_mlp.pt"), name="clone")
    raise ValueError(f"unknown agent {name}")


def save_video(frames: list, path: str, fps: int = 5) -> None:
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if path.endswith(".gif"):
        imageio.mimsave(path, frames, duration=1 / fps, loop=0)
    else:
        imageio.mimsave(path, frames, fps=fps, macro_block_size=1)


def main():
    p = argparse.ArgumentParser(description="Replay a recorded round as a video.")
    p.add_argument("round", help="path to a recorded .npz round")
    p.add_argument("--vs", default=None, help="agent to show next to you on the same seed")
    p.add_argument("--out", default=None, help="output .gif or .mp4")
    p.add_argument("--fps", type=int, default=5, help="5 = real speed, 10 = 2x")
    a = p.parse_args()
    frames = replay_frames(a.round)
    if a.vs:
        seed = int(np.load(a.round)["seed"])
        frames = side_by_side(frames, agent_frames(load_agent(a.vs), seed, a.vs))
    stem = os.path.splitext(os.path.basename(a.round))[0]
    out = a.out or f"videos/replay_{stem}{'_vs_' + a.vs if a.vs else ''}.gif"
    save_video(frames, out, a.fps)
    print(f"saved {out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
