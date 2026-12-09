# Score model (MODEL_SCORE_GRAD)

## Adaptive Weighting

The score network outputs O(1) vectors (normalized data), while the data gradient magnitude depends on G's scale (can be 1e-10 to 1e+5). The adaptive factor ensures REG_WEIGHT controls the *ratio* between data fidelity and prior trust, regardless of absolute magnitudes.

## Hyperparameters

Every field of `ModelScoreGradConfig` (REG_WEIGHT, MOMENTUM, LR_MAX/MIN, MAX_STEPS, T0,
output_mesh_resolution, early-stopping and warm-start controls, ...) is documented inline
with its meaning and tuning direction in `src/types/config.py`. Current tuned values live in
`SCORE_MODEL_PRESETS["d32"]` and `SCORE_MODEL_PRESETS["d500"]` in that same file — read them
there rather than here, since they change as the models are retrained/tuned.

## Training Data Generation

Training SELE curves are generated in MATLAB (`MATLAB SELE Simulation/create_training_set.m`)
rather than in Python, and loaded from a `.mat` file by the training script in
`standalones/model_training/` (downsampled to the checkpoint's `target_length`). The model
learns the distribution of plausible SELE shapes from this dataset to serve as a prior during
reconstruction. Exact dataset size/path are tuned per training run — check the training
script's config for current values.
