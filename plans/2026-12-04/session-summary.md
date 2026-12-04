# 2026-12-04 — alpha_scale, doping as input, and the next branch

## What was done

- **Instructor's question about "alpha".** He meant `alpha_scale`, the free multiplier on the
  emission-band α. It is not in any of the analytic equations; we added it on 2026-06-27
  (`0a00637`). As implemented it scales self-absorption but not the emission rate, which breaks
  detailed balance, and its 0.1–10 range is far wider than any ellipsometry error. Decision:
  remove it and stay strictly with the equations (Gideon/Zohara derivation, Yeshurun paper/SI).
- **The two absorption coefficients.** Written up in `alphas.md`: where α and α_b come from,
  which equation uses which (with references), the history of the free-carrier blend, and open
  questions for Gideon, ending with draft email bullets.
- **Reduced parameter set (hypothesis, not checked).** D, S and τ reach the curve through the
  diffusion length, S·Ln/D and τ_eff; the brightness amplitude is roughly the internal
  radiative efficiency τ_eff/τ_rad. Candidate for reparameterising later.
- **Curve-space vs parameter-space methods** discussed, and the Tamir/Gideon email thread
  read: no reply is owed there; the error-versus-parameter map is what they expect next.
- **Doping as a network input.** Agreed design: the network takes the ELE plus the doping and
  outputs D, S, τ (physical-parameter head kept). Train with random error on the doping input.
  No extrapolation concern: 1e16–1e19 is wide enough.
- **Test of the gain from known doping** (walker search, 50 truths × 2 arms, alpha_scale = 1).
  Full numbers in `doping_gain_summary.txt`. Knowing the doping halves the spread in D, S, τ,
  but only tightens Ln and S/D by 10–15% and the SELE at 5–20 µm by about 20% per curve.
  Above 1e18 the deep-SELE spread halves (20 µm: 6.7% → 3.5%); below 1e18 it gains nothing
  (about 37% at 20 µm either way). The paper's wafer is near 1e19, so the gain applies to it.
- **CLAUDE.md.** Long-running scripts use half the cores, and are launched already confined to
  half the cores at low priority, so library thread pools inside workers cannot take over the
  machine.

## Plan

1. **Email Gideon** with the questions in `alphas.md` §5: which k the escape α uses, how α
   should depend on doping, whether to fix doping near 1e19, and whether generation carries the
   α_b/α prefactor.
2. **After his answers, a new branch from `origin/master`** (ask before creating it). Bring over
   from `features/parametric-model-eval` only: the free-carrier blend in `sele_simulator.py`,
   `compute_sele_curve.m`, `create_training_set.m`, the matching lines of `parameters.py` and
   the forward-model README, plus the CLAUDE.md rules and `.gitignore` LaTeX entries. Leave the
   exploration code, plans, figures and the rebuilt test set behind.
3. On that branch: remove `alpha_scale` everywhere (Python simulator, analytic ELE, parameter
   definition, MATLAB, README); set the α–doping dependence per Gideon's answer; make the
   network take the doping as an input with training-time error; regenerate the training and
   test sets; retrain; produce clean figures; commit data through DVC.
4. Then, on its own branch, the instructor's map of SELE error against the physical parameters.
