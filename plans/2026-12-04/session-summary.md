# 2026-12-04 to 2026-12-09 — alpha_scale, doping as input, FCA, and the next branch

## What was done

- **Instructor's question about "alpha".** He meant `alpha_scale`, the free multiplier on the
  emission-band α. It is not in any of the analytic equations; we added it on 2026-06-27
  (`0a00637`). It scaled the whole self-absorption α (band-to-band and FCA together) but not
  the emission rate, which breaks detailed balance, and its 0.1–10 range is far wider than any
  ellipsometry error. Decision: remove it and stay with the equations (Gideon/Zohara
  derivation, Yeshurun paper/SI).
- **The two absorption coefficients.** Written up in `alphas.md`: where α and α_b come from,
  which equation uses which (with references), the history of the FCA blend, where the
  sources disagree, and the email to Gideon.
- **Doping as a network input.** Agreed design: the network takes the ELE plus the doping and
  outputs D, S, τ (physical-parameter head kept). Train with random error on the doping input.
  No extrapolation concern: 1e16–1e19 is wide enough.
- **Gain from known doping** (walker search, 50 truths × 2 arms, alpha_scale = 1; full numbers
  in `doping_gain_summary.txt`). Knowing the doping halves the spread in D, S, τ, but tightens
  Ln and S/D by only 10–15% and the SELE at 5–20 µm by about 20% per curve. Above 1e18 the
  deep-SELE spread halves (20 µm: 6.7% → 3.5%); below 1e18 it gains nothing.
- **Gideon's reply (2026-12-07).** He suggested avoiding FCA by using only PL emitted at
  wavelengths where FCA is low, which would allow any doping without modelling changes in
  self-absorption. He pointed to the FCA paper Tamir cites: Schinke et al., IEEE J. Photovolt.
  2013 (now in `Papers/`). It says FCA frees no carriers, grows in proportion to carrier
  density and with wavelength, is negligible below about 1e16 and matters at 1e18–1e20, by
  increasing reabsorption of emitted light.
- **Which FCA to use.** Only the measured one: Tamir's k with Drude minus k without. A
  recomputation from the Drude inputs of SI Table S2.1 disagrees with it (up to 6× near the
  band edge), but those inputs carry errors and the measurement is trusted.
- **What FCA does to the SELE** (one wafer, D = 30, S = 1e5, τ = 20 ns). It acts only on the
  escape of emitted light, so it cuts the deep tail. At 1e19 the SELE keeps about 95% at 1 µm,
  74% at 20 µm, 47% at 100 µm and 16% at 300 µm; at 1e17 the effect is under 2% everywhere.
- **Testing Gideon's trim** (keep emission up to a cutoff; FCA's largest effect on the SELE over
  depths where the SELE is at least 1% of its peak; measured FCA):

  | Doping | FCA effect < 1% | FCA effect < 0.1% |
  |---|---|---|
  | 1e16 | whole band, 100% of the PL | up to 885 nm, 58% of the PL |
  | 1e17 | up to 885 nm, 58% | up to 841 nm, 7% |
  | 1e18 | up to 836 nm, 6% | not reachable |
  | 1e19 | not reachable (at least 7%) | not reachable |

  The trim works up to about 1e17 and fails at the paper's 1e19. Trimming also limits the SELE
  to the top few µm (at 1e19 it falls to 1% of its peak by 6–9 µm).
- **Decision sent to Gideon.** Until he answers, keep the linear FCA scaling from the 1e19
  measurement, use the full PL band, drop `alpha_scale`, and train a new network.
- **Known limits.** The FCA scaling is our own addition: none of the sources scale α with
  doping, since each wafer brings its own measured α. Band-to-band absorption near the edge
  also changes with doping (bandgap narrowing, band tail) but stays at the 1e19 shape.
- **CLAUDE.md.** Long-running scripts use half the cores and are launched already confined to
  half the cores at low priority.

## Plan

1. **New branch from `origin/master`** (ask before creating it). Bring over from
   `features/parametric-model-eval` only: the FCA blend in `sele_simulator.py`,
   `compute_sele_curve.m` and `create_training_set.m`, the matching lines of `parameters.py`
   and the forward-model README, and the CLAUDE.md and `.gitignore` changes. Leave the
   exploration code, plans, figures and the rebuilt test set behind.
2. **Remove `alpha_scale`** from the Python simulator, the closed-form ELE, the parameter
   definition, the MATLAB code and the README; re-run the MATLAB-port and closed-form checks.
3. **Keep the FCA linear scaling** and the full emission band.
4. **Redefine the network:** doping as an input with training-time error; outputs D, S, τ.
5. **Regenerate** the training set and the forward-model test set; commit data through DVC.
6. **Train on Colab**; meanwhile plan the evaluation of each physical parameter's effect on
   SELE ambiguity, including combinations of parameters.
7. **Document and report** to Gideon and Tamir, naming the known limits above.
