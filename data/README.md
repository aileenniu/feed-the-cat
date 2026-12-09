# Data

## How the dataset was collected

All data was recorded by me playing Feed the Cat with `python -m src.play` in one session on December 6, 2026: **30 rounds of 60 seconds each (30 minutes of play, 9,000 ticks)**.

- **Tick:** the game advances 5 times per second (200 ms per tick). Every tick saves one example: the situation the cat was in and the key I pressed.
- **Situation (input):** 16 numbers from `CatGame.observe` in `src/game.py`: the cat's position, the two nearest fish relative to the cat (offset, freshness, value, present), the vacuum's offset from the cat, freeze time left and round time left, all scaled to between -1 and 1.
- **Key (label):** if I tapped a movement key during the 200 ms window, that key; otherwise the key I was holding at the tick; otherwise "stay". So "stay" means no movement key was active during that tick.
- **Frozen ticks:** after a vacuum bump the cat is frozen for 4 seconds and keys have no effect. Each tick records whether the cat was frozen, so these ticks can be removed (31% of all ticks).
- **Seeds:** each round used a random seed below 10000, so recorded rounds never overlap with the evaluation rounds (10000+ for testing, 40000+ for development).
- **Reproducible:** replaying a round's seed with its recorded keys reproduces the round exactly (`src/replay.py`).

## Files

- `human/human_<date>_<time>.npz`: one file per round, containing
  - `obs` (300, 16): the situation at each tick
  - `actions` (300,): the key pressed (0 stay, 1 up, 2 down, 3 left, 4 right)
  - `rewards` (300,), `stunned` (300,): points earned and whether the cat was frozen at each tick
  - `seed`, `score`, `eaten`, `bumps`: round information
- `human/rounds_log.csv`: one row per round in the order played (score, fish eaten, golden fish eaten, vacuum bumps, decisions while not frozen, share of "stay", running average). Rebuilt from the `.npz` files by `python -m src.round_log`.
- `splits.json`: which rounds are in the train (22), validation (4) and test (4) sets, created by notebook 01. Split by round, never by tick.
