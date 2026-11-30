# Consolidating the parametric-model evaluation

One measure throughout: the network's own Gaussian (centre and σ).

- **Honesty:** truth against the network's σ, per parameter and jointly (`check_calibration.py`).
- **Sharpness and completeness:** the network against the walker cloud, every parameter set
  that fits the ELE within 0.1%, found without the network (`walkers.py`,
  `check_ambiguity.py`).
- **SELE ambiguity with depth:** spread of the fitting sets' SELE against the light's reach
  (in `check_ambiguity.py`, on the walker cloud rather than the network's draws).

## Done 2026-11-30

- `parameter_recovery_study.py` and its results folder removed. Its judgement measured from the
  best-fitting draw with σ from the fitting draws; the best draw is a random point of the spread,
  so even a perfect network would be called "wrong" about 16% of the time. Reconciliation on its
  400 curves, fraction with |z| > 2 per parameter:

  | centre | σ | miss rate |
  |---|---|---|
  | best draw | fitting draws (the study) | 17–22% |
  | best draw | network | 9–13% |
  | network centre | fitting draws | 4–9% |
  | network centre | network | 1.5–4.5% |

- `test_set_comparison/parameter_recovery.png` now shows the network's centre and ±2σ against
  the truth, not the best draw.
- Tolerance for clouds: 0.1%, simulator kept noiseless (no measurement-noise estimate yet).
  `uncertainty.TOLERANCE` stays 1% for the network's own draws, which rarely reach 0.1%.

## Open

- Retrain with a curved output (mixture or flow) versus walker refinement of the network's
  draws: see the retrain-decision report.
- The cloud for the real wafer's measured ELE, as the result figure.
