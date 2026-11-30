# Parametric posterior model — training and inference

A network that reads an ELE measurement and returns a Gaussian over the five simulator
parameters, with the full covariance between them. SELE curves come from running the
physics on samples from that Gaussian, not from a generative model.

## Files

- `parametric_model_training.ipynb` — Colab notebook, the one you run
- `train_parametric_model.py` — the same training run locally (CPU is fine)
- `run_inference.py` — reconstruct SELE from a measurement: best draw plus the draws that fit
- `check_calibration.py` — whether the network is honest: how often the predicted Gaussian
  misses the true parameters, and whether each miss is ambiguity the data leaves open or a
  real failure
- `check_ambiguity.py` — whether the network is sharp and complete: its spread against every
  parameter set that truly fits the ELE, found without it by `../walkers.py`
- `cloud_minima.py` — from the clouds `check_ambiguity.py` cached, the best walker in each
  connected piece of the cloud, in physical units beside the truth: equally valid answers to
  judge on physical grounds
- `plot_test_set_results.py` — the consolidated figures for both test sets

## Workflow

### 1. Build the dataset (local, once)

```bash
python -m src.forward_model.standalones.generate_dataset --curves 100000 --seed 7 \n    --name parametric_100k
```

About 8 seconds. Writes two files to `Data/parametric_model/datasets/`. Only
`parametric_100k_train.npz` (29 MB) is needed for training; the `_sele.npz` companion is a
small sample of curves kept locally for sanity plots.

It is fast because `src/forward_model/analytic_ele.py` does the ELE integral in closed form
rather than on a depth mesh. That also means the measurement is computed at the
equivalent of a million mesh elements, so the training data carries no discretisation error
of its own.

This replaces `MATLAB SELE Simulation/create_training_set.m` for this model. That script
discards the parameter values that produced each curve, which are exactly what a parameter
inference network needs. The Python simulator it uses is checked against MATLAB by
`python -m src.forward_model.standalones.validate_matlab_port` and currently agrees to
4e-13 relative. `check_dataset.py` separately confirms the generated curves have the same
distribution as the MATLAB-made ones already in the repo, which is what would catch a
mis-transcribed sampling range that a per-curve comparison cannot.

### 2. Upload to Drive

Put these three files in one Google Drive folder, alongside each other:

| file | source |
|---|---|
| `parametric_100k_train.npz` | `Data/parametric_model/datasets/` |
| `model_definition.py` | `src/regularization/parametric_model/` |
| `features.py` | `src/regularization/parametric_model/` |

Both Python files are standalone, importing only numpy and torch, so nothing else from the
repo needs to come along.

### 3. Train on Colab

Open `parametric_model_training.ipynb`, set `DRIVE_DIR` in the configuration cell to that
folder, and run every cell. A GPU helps but is not required; the network is around 200k
parameters. Resume checkpoints are written every 25 epochs, so a disconnected session picks
up where it stopped.

**Read the coverage numbers, not only the loss.** Each evaluation prints the fraction of
held-out truths falling inside the predicted 68% and 95% ellipsoids, which should land near
68 and 95. Both low means the covariance is too tight, both high means too loose, and either
is fixed by rescaling.

Expect instead to see them miss in *opposite* directions -- around 75 and 93. No rescaling
fixes that, and it is the signature of an ellipsoid stretched over a solution set that is not
one. It is a property of the output head rather than a bad run, and it is why the reported
curve and spread come from scoring draws by data fit rather than from the network's
covariance directly.

### 4. Bring the checkpoint back

Download `parametric_posterior.pt` and put it in `Data/parametric_model/models/`.

### 5. Reconstruct

```bash
python -m src.regularization.parametric_model.standalones.run_inference --test-set
python -m src.regularization.parametric_model.standalones.run_inference --ele-sim
```

Figures land in `results/parametric_model/`. Around two seconds per curve at the default
4000 samples. Each run prints, in order:

1. **the input check** -- whether the measurement is the kind of curve the network was
   trained on. If this fails nothing below it means anything; see `in_distribution.py`.
2. **the posterior mean parameters**, and the ELE residual of the draws against the
   measurement.
3. **the best draw's parameters, the misfit distribution, and how many draws fit** within the
   tolerance, from `uncertainty.py`. If none does, a warning says so and by how much the best
   draw misses.
4. **scalars** for surface SELE, peak SELE, peak depth and mean SELE over 0-3 um: the best
   draw's value and the range over the draws that fit.

Quote the scalars rather than reading them off the envelope. Its edges are the extremes at
each depth taken separately, so it loses the correlation between depths -- it cannot express
that a draw with a high peak also puts that peak deeper -- and peak depth cannot be read off
it at all.

The residual is the number that matters. The whole method exists to produce a SELE profile
satisfying `ELE = G @ SELE`, and a profile that does not reproduce the measurement is not an
answer regardless of how the figure looks.

Test-set curves are fed their native-mesh `ele.csv`, never `ele_500.csv`. The latter was
built with the same 500-element operator the reconstruction uses, so using it would let the
method invert its own discretisation.

Score against the test set, not against `--ele-sim`. `Data/ELE_sim.csv` disagrees with its own
ground-truth profile pushed through the current G by up to 20%, because that file predates the
unification of the optical constants. Part of any residual there is that gap rather than the
reconstruction. The test-set pairs were built from one forward model and are self-consistent.

## Parameter calibration

```bash
python -m src.regularization.parametric_model.standalones.check_calibration
```

Scores the network on the training run's own validation split, rebuilt from the checkpoint's
seed, and then on `Data/test_set_forward_model/` curve by curve. Keep two quantities apart
when reading it. The *width* of the predicted Gaussian, relative to the prior, is the
ill-posedness: a parameter the ELE cannot pin down should get a wide spread. *Calibration*
is the network: even a perfect posterior leaves the truth outside 2σ 4.55% of the time, so
only the excess over that counts as failure. Misses are reported per parameter, jointly in
5-D, and along the covariance's own axes. Each joint miss is then triaged by pushing draws
back through the simulator. If some draw still reproduces the ELE, the network found a
different member of the set of equivalent solutions. If none does, it found nothing that
explains the data.

It warns if the dataset's ELE no longer matches the current simulator. In that case the
network learned older physics, and the triage and the forward-model rows mix the two.

Judge the network from its own centre with its own σ. Measuring misses from the best-fitting
draw instead looks natural but is biased: that draw is itself one random point of the spread,
so its scatter adds to the truth's, and even a perfect network would then be called wrong
about 16% of the time.

## What the data allows, and what the network shows of it

```bash
python -m src.regularization.parametric_model.standalones.check_ambiguity
```

Calibration cannot tell a network that is too narrow from one that is exactly right but
facing a narrow problem. That needs a yardstick that does not involve the network:
`walkers.py` finds every parameter set in the box whose ELE fits within a tolerance, using
only the simulator. A population of walkers is moved through parameter space while the
tolerance is tightened in steps, keeping only moves that still fit. Their spread is the
ambiguity of the problem itself.

The tolerance is 0.1%. The simulator is noiseless, so tighter is always better here; on a
real measurement it should be the measurement's own precision, since fitting below that fits
the noise.

The script compares, on fresh simulator curves: each quantity's spread, the share of the
walker cloud inside the network's 2σ region, whether the fitting set is curved, and the SELE
spread by depth. It also redraws the forward-model test set from the walkers alone. Two
things to keep in mind when reading it:

- The network learned from noiseless curves, so in the two directions the ELE pins down
  tightly its Gaussian is far thinner than any finite tolerance. Coverage in all five
  directions therefore reads low even for a good network; the three loosest directions are
  the fair comparison.
- The set of parameters that fit is curved, and a Gaussian is not. Its draws far from the
  centre stop fitting, so the draws that do fit come from a central patch and understate how
  far the SELE can vary at depth. The walker cloud is the honest account of that.

It takes about half an hour on 20 cores; `--replot` redraws from the cached clouds.

## The parameter box

The box is defined in `src/forward_model/parameters.py`. A checkpoint carries its `param_spec`, so one trained against a different box is detectable
rather than silently wrong.

## What the figure shows, and what it does not

The bold curve is the single draw that best reproduces the measurement -- a real simulator
curve with a parameter set behind it, never a depth-wise median, which would stitch different
draws together and correspond to no parameters. The light lines are every draw whose ELE is
within `uncertainty.TOLERANCE` (relative L2) of the measurement, with their envelope shaded.
`standalones/check_uncertainty.py` shows how that set changes with the tolerance.

Training data is clean: no measurement noise anywhere. So the spread of the light lines is
the ambiguity of the noiseless inverse problem at that tolerance -- how far the parameters can
move while still producing an ELE curve within it of the one given.

It is not an error bar on the truth. Every light line explains the measurement, so if the
truth lies outside all of them the error is one they share: a bias of the simulator, or of
the measurement itself, not ambiguity the data leaves open.

If a spread conditioned on a stated measurement precision is ever wanted, the change is small
and local: add relative noise to `ele` inside the training loop, resampled each epoch, and
the reported spread becomes "uncertainty given a measurement good to X percent". It would
require a retrain, not a redesign.

## Checkpoint format

```python
{
    'model_state_dict': ...,
    'config':      {...},                 # TrainingConfig, including input_mode and hidden_dims
    'input_stats': {'mean': ..., 'std': ...},   # how ELE was standardised
    'param_spec':  {'names', 'lower', 'upper', 'is_log'},
}
```

`input_stats` and `param_spec` travel with the weights on purpose. Inference must reproduce
the training transform exactly, and a mismatch there is silent — it looks like a badly
trained network rather than a bug.
