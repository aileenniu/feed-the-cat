# Feed the Cat: Can an MLP Learn to Play by Watching My Moves?

A small grid game where a cat chases fish while dodging a robot vacuum. I played 30 rounds, recorded every move, and trained a multilayer perceptron to imitate me (behavioral cloning), then studied what it takes to make the copy work, where it fails, and whether a copy can end up playing better than the person it learned from.

![Me (left) vs. my clone (right) on the same round](docs/gifs/me_vs_clone.gif)

## What it Does

Feed the Cat is a 60-second game on a 10x10 grid, built as a custom Gymnasium environment: up to two fish appear at a time (blue = 1 point and lasts 2 to 4 seconds, golden = 4 points and lasts 1 to 2 seconds), and a robot vacuum that is as fast as the cat heads toward it on half its moves; a bump costs 2 points and freezes the cat for 4 seconds. I played 30 rounds (30 minutes) while the game recorded, at every 200 ms tick, a 16-number description of the situation (cat position, the two nearest fish relative to the cat, the vacuum relative to the cat, freeze time and round time left) and the key I pressed, giving about 9,000 labeled examples. A 16 → 64 → 64 → 5 MLP in PyTorch is trained to predict my key from that description, which turns it into an agent that plays like me. The project improves the clone step by step (data cleaning, mirror augmentation, tuning), evaluates it on held-out recordings and on 100 unseen test rounds against hand-written baselines and my own scores, and analyzes where and why it fails. The research question: **how well can a small model learn a skill from a few minutes of human demonstration, what limits it, and can the copy outperform the demonstrator?**

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.play --rounds 3 --no-save   # play the game yourself (arrows/WASD, needs a screen)
python -m src.play --watch bc             # watch the trained clone play live
jupyter notebook                          # run notebooks/01, 02, 03 in order
```

My recordings (`data/human/`) and trained models (`models/`) are included, so the notebooks run without playing. Details in [SETUP.md](SETUP.md).

| Notebook | Contents | Runtime (CPU) |
|---|---|---|
| `01_data_and_baselines` | Environment check, my gameplay, data quality issues, train/val/test split, baselines | ~1 min |
| `02_behavioral_cloning` | Clone v1 → v4: data fixes, augmentation, learning rate and regularization | ~10 min |
| `03_evaluation_and_analysis` | Final test results, error analysis, speed, me vs. my clone | ~2 min |

## Video Links

- **Project demo (3 to 5 min):** [videos/demo.mp4](videos/demo.mp4) 
- **Technical walkthrough (5 to 10 min):** [videos/walkthrough.mp4](videos/walkthrough.mp4)

## Evaluation

**Final test:** every agent plays the same 100 rounds (seeds 10000 to 10099), which no training or tuning decision used. My scores come from my own 30 recorded rounds.

| Agent | Score (mean ± sd) | Fish eaten | Vacuum bumps |
|---|---|---|---|
| Random | -19.1 ± 2.4 | 0.8 | 10.0 |
| Clone v1 (plain behavioral cloning) | 5.1 ± 7.1 | 8.2 | 3.1 |
| Me (30 recorded rounds) | 9.7 ± 9.3 | 13.4 | 4.9 |
| Greedy (rule: chase fish, ignore vacuum) | 14.1 ± 11.6 | 20.6 | 8.4 |
| **Final clone** | **22.9 ± 9.3** | 19.4 | **1.7** |
| Careful (rule: chase fish, never move next to vacuum) | 63.6 ± 8.4 | 42.2 | 0.0 |

![Final test leaderboard](docs/figures/leaderboard.png)

**Improving the clone** (development rounds, mean over training seeds):

| Version | Change | Score | Bumps | Validation accuracy |
|---|---|---|---|---|
| v1 | Plain behavioral cloning | 5.2 | 2.9 | 0.61 |
| v2 | Drop frozen ticks (labels with no effect) | 5.2 | 2.8 | 0.61 |
| v3 | Mirror augmentation (4x data) | 17.6 | 1.6 | 0.66 |
| v4 | Learning rate 0.003 + dropout | 23.5 | 1.8 | 0.69 |

![Clone improvement by iteration](docs/figures/iterations.png)

**Key results**
- **The clone outplays me.** It scores more than twice my average (22.9 vs. 9.7) with about a third of my bumps, and beats the greedy rule on 71 of 100 identical rounds. It learns my typical decision in each situation and applies it every tick, filtering out my slips and reaction delays.
- **It copies me 61% of the time on held-out recordings** (70% on validation), vs. 22% for always pressing my most common key.
- **What mattered:** mirror augmentation (5.2 → 17.6) and a higher learning rate (17.6 → 23.5). Dropping frozen ticks didn't raise the score but made training far more stable across seeds (spread 1.7 → 0.3). Class weighting backfired: it boosted the rare "stay" key and made the clone hesitate. Shifting labels to model reaction lag made it steadily worse, showing my key presses were already in sync with the situations recorded. Regularization had little effect because the model wasn't overfitting.
- **Where it fails:** accuracy is lowest exactly when mistakes are most costly (52% with the vacuum adjacent vs. about 63% otherwise); almost all its bumps come from its own moves (1.22 of 1.34 per round); and it inherits my habit of taking roundabout paths that let the vacuum corner it.
- **The remaining gap to the careful rule (22.9 vs. 63.6)** is strategy, not speed: the clone has no reaction limits but still plays my strategy, while the careful rule never ends a move next to the vacuum.
- **Real time:** the clone decides in about 0.03 ms, far under the 200 ms game tick.

![Error analysis](docs/figures/error_analysis.png)

## Individual Contributions

Solo project.

## Design Decisions

- **A custom game instead of an existing benchmark:** a small, fully controlled environment makes it possible to measure exactly what the clone gets wrong, generate unlimited test rounds with fixed seeds, and replay any recorded round exactly. The game was made harder (a vacuum that chases the cat, fewer and shorter-lived fish) after an early version was too easy for a simple rule to master.
- **Hand-designed relative features (16 numbers) as input:** positions are relative to the cat, so the same situation looks the same anywhere on the board, which keeps the model small enough to learn from 30 minutes of data.
- **Split by round, not by tick:** consecutive ticks are nearly identical, so a tick-level split would leak near-copies of test situations into training.
- **Separate development and test rounds:** every decision in notebook 02 uses development seeds (40000+) and validation data; final results use test seeds (10000+) and held-out recordings.
- **Building on "drop frozen ticks" rather than class weights:** both tied on score within noise, but dropping frozen ticks was far more stable across seeds and removes labels known to be meaningless.
- **Choosing settings by validation loss, not game score,** so tuning isn't fit to the rounds used to report play results.
- **64 hidden units:** the lowest validation loss of 32, 64 and 128.
