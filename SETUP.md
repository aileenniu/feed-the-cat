# Setup

Tested on macOS with Python 3.9. Everything runs on CPU; no GPU, API keys or external services are needed.

## 1. Install

```bash
git clone <this repository's URL>
cd feed-the-cat
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run every command below from the repository root, with the virtual environment active.

## 2. Run the experiments (no playing needed)

My 30 recorded rounds are in `data/human/`, and the trained models are in `models/`, so the notebooks run as they are:

```bash
jupyter notebook
```

Open and run the notebooks **in order** (Run → Run All Cells in each):

1. `notebooks/01_data_and_baselines.ipynb` (about 1 minute): explores the recordings, creates the train/validation/test split (`data/splits.json`), scores the baseline agents
2. `notebooks/02_behavioral_cloning.ipynb` (about 10 minutes): trains clone versions v1 to v4 and saves them to `models/`
3. `notebooks/03_evaluation_and_analysis.ipynb` (about 2 minutes): final test results and error analysis, using the models saved by notebook 02

Figures are written to `docs/figures/`, GIFs to `docs/gifs/`, and the side-by-side video to `videos/me_vs_clone.mp4`.

## 3. Play the game (needs a screen)

```bash
python -m src.play --rounds 3 --no-save    # practice, nothing recorded
python -m src.play --rounds 10             # record 10 rounds to data/human/
```

- Arrow keys or WASD move the cat, SPACE starts a round, ESC quits.
- Each round lasts 60 seconds (300 ticks at 5 per second) and is saved as one `.npz` file in `data/human/`, with a summary row added to `data/human/rounds_log.csv`.
- Recording new rounds changes the dataset: rerun notebook 01 to make a new split, then notebooks 02 and 03.

## 4. Watch an agent play live

```bash
python -m src.play --watch bc        # the trained clone (models/bc_mlp.pt)
python -m src.play --watch careful   # also: greedy, random
```

Nothing is recorded in watch mode. It prints each round's score and the agent's decision time.

## 5. Other tools

```bash
python -m src.round_log              # print the table of recorded rounds
python -m src.replay data/human/<round>.npz --vs bc --out videos/replay.mp4
                                     # replay a recorded round next to the clone on the same seed
```

## Notes

- The game window uses pygame and cannot open in Colab or on a server without a display; the notebooks set `SDL_VIDEODRIVER=dummy`, so they run anywhere.
- MP4 export uses `imageio-ffmpeg` (in `requirements.txt`). Without it, notebook 03 still saves the GIF and skips the MP4.
- Results are reproducible: evaluation uses fixed seeds, and training uses fixed PyTorch seeds. Small differences can appear across machines or library versions.
