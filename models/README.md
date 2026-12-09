# Models

Saved by `notebooks/02_behavioral_cloning.ipynb` (PyTorch checkpoints with their training settings):

- `bc_v1.pt`: clone v1, plain behavioral cloning
- `bc_v2.pt`: clone v2, frozen ticks dropped
- `bc_mlp.pt`: final clone (v4): mirror augmentation, learning rate 0.003, dropout 0.1

The architecture (16 -> 64 -> 64 -> 5 MLP) is the `MLP` class in `src/bc.py`; load a model with `src.bc.load_model(path)`.
