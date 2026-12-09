# The two absorption coefficients (α and α_b)

## 1. Where the two α's come from

There is one ellipsometry measurement, made on the paper's own p-type GaAs wafer. The fit used a GenOsc model: one Drude oscillator for free carriers, plus band-structure oscillators for everything else. Two extinction curves were exported from that one fit:

- **k with Drude** gives **α**, the total absorption: band-to-band plus free-carrier.
- **k without Drude**, the same model with only the Drude oscillator switched off, gives **α_b**, band-to-band only.

Both are converted with α = 4πk/λ. In code, both come from `src/optical_constants.py`.

SI Table S2.1 lists the Drude parameters as **inputs**, not fitted values: doping 1·10¹⁹ cm⁻³, majority mobility 101.68 cm²/Vs, effective mass 0.1. So the free-carrier part of k was calculated from an assumed doping, not measured independently. The wafer's specification is (1.74 ± 0.83)·10¹⁹ (SI Table S5.1).

## 2. What each equation says

There are two physical mechanisms:

- **Band-to-band absorption** lifts an electron across the gap and creates a pair that can later recombine and emit.
- **Free-carrier absorption** is a photon swallowed by an existing hole, which is pushed up within its own band and relaxes as heat. No pair is created and no light can come of it.

The equations use the two α's as follows.

| Process | Uses | Why | Where to find it |
|---|---|---|---|
| Emission rate | α_b | Van Roosbroeck–Shockley: emission is band-to-band absorption run in reverse, and free-carrier absorption has no light-emitting reverse | Paper eq. 9 and §2.2; SI §S2 (p. S-6); thesis eq. 2.21 (PDF p. 50); Gideon's doc, B′(E) under "Calculation procedure" (unnumbered) |
| Escape of emitted light | α | Both mechanisms remove photons on the way out | Gideon's doc eq. 16–19; paper eq. 10; SI eq. S4.10 |
| Generation from incident light | α_b/α prefactor | Of the photons absorbed, only the band-to-band fraction makes carriers | SI eq. S4.1 (p. S-12); thesis eq. 2.23 (PDF p. 53) |
| Final Sp(x₀, E) | α | Self-absorption enters through e^(−αx₀), 1−(αLn)², and A₁ | Gideon's doc eq. 37–40 |

The Zohara manuscript repeats the emission rate with α_b and the escape with α. It differs in two places:

- Its generation is α_ex·e^(−α_ex x), with no α_b/α prefactor.
- Its methods define α = 4πk/λ without saying which k. Since the emission rate uses α_b, the k is presumably the with-Drude one.

In our code:

- **Python:** `curve_terms()` in `src/forward_model/sele_simulator.py` builds both.
- **MATLAB:** `calc_Sp2.m` lines 33–46.

**Correction to an earlier claim.** It was first said that Gideon's derivation has a single α. It doesn't: it uses α_b for emission and α for escape, the same split as the paper.

**On "depth".** α does not vary with depth in any of these models. The derivation's first assumption is a uniformly doped wafer. What depends on depth is which emission wavelengths matter:

- Light emitted deep in the wafer reaches the surface only in the weakly absorbed long-wavelength tail.
- In that tail (past about 900 nm), free-carrier absorption is comparable to or larger than band-to-band absorption: roughly 60–100 cm⁻¹ against 1–100 cm⁻¹ at 1e19.
- So the free-carrier term mostly shapes the deep part of the SELE.

## 3. The decisions so far, from the git history

1. **April (original MATLAB):** α from the with-Drude k and α_b from the without-Drude k, both fixed at the measured sample's values, even though doping is randomised from 1e16 to 1e19.
2. **June 27 (`0a00637`):** `alpha_scale` added. It multiplies the emission-band α by a random factor between 0.1 and 10. The motivation was the note in `calc_Sp2.m` saying α should be learned. This is not in any of the equations, and it is being removed.
3. **July 4 (`162d3a1`):** the free-carrier blend added: k_eff = k_bulk + (k − k_bulk)·p0/1e19. The free-carrier part is scaled linearly with doping from the sample's 1e19.
4. **September 23 (`d03f846`):** blend dropped. The reasoning in that day's plan was that `alpha_scale` could absorb the doping mismatch, so the ELE alone couldn't tell the two apart.
5. **November 28 (`3a6144a`, branch `features/parametric-model-eval`):** blend restored. The ELE could indeed be refitted with `alpha_scale`, but the SELE beyond a few µm changed, and `alpha_scale` had become a stand-in for doping.

With `alpha_scale` gone, the blend is the only remaining link between doping and α. It is our own construction; none of the three sources prescribes it.

## 4. Open questions for Gideon

The earlier list had four questions. The SI answers one and changes another.

- **Answered:** the ellipsometry sample is the paper's wafer, with the Drude term set at 1e19 (spec 1.74e19).
- **Retracted:** it was suggested that the without-Drude fit may have changed the band oscillators. The SI says only the Drude term was removed. The odd shape of the difference (peaking near 840 nm rather than growing with λ) is more likely because k is the square root of the dielectric function. Removing the Drude term shifts both its real and imaginary parts, and that interacts with the band absorption where it is strong. This is a hypothesis; it hasn't been checked.

The questions that remain:

1. Is the α in your escape factor meant to include free-carrier absorption? Your derivation and the manuscript don't say which k it comes from.
2. For a wafer at a different doping, should free-carrier absorption follow the doping? If so, is scaling the k difference linearly with doping acceptable? Since the Drude term was a calculated input, we could instead recompute it at each doping, with a doping-dependent mobility, and add it to the dielectric function before taking k. That stays closer to the ellipsometry model.
3. If we only ever analyse wafers like the paper's, should we keep the measured α unscaled and treat doping as known near 1e19?
4. The manuscript's generation lacks the α_b/α prefactor that SI eq. S4.1 has. Which is intended for the analytic model? Above the gap the two differ by a few percent at most, but they should be consistent.

## 5. Where the sources disagree or are silent

These are differences between the equation sources: Gideon's wafer derivation, the Zohara manuscript, and the paper with its SI and the thesis. Each item says what each source does and where to look, so you can decide whether you can settle it yourself or need to ask Gideon. The code column says what our simulator does today.

| # | Point | Gideon's derivation | Zohara manuscript | Paper / SI / thesis | Our code |
|---|---|---|---|---|---|
| A | Which k the escape α comes from (with or without Drude) | Writes α for escape (eq. 16–19), α_b for emission; doesn't say which k gives α | Defines α = 4πk/λ from ellipsometry (methods) without saying which k; uses α_em and α_ex "from the same measurement" | α includes free-carrier absorption (paper §2.2; SI §S2) | With-Drude k, blended by doping |
| B | How α depends on doping | Not addressed (one uniform wafer) | Not addressed | One wafer; Drude term set at 1e19 as an input (SI Table S2.1) | Linear blend k_bulk + (k − k_bulk)·p0/1e19 — our own addition |
| C | α_b/α prefactor in generation from incident light | Not applicable: the SELE is derived per unit generation at one depth (a delta-function source), so there is no incident-light profile | G = α_ex·e^(−α_ex x), no prefactor | Prefactor present (SI eq. S4.1; thesis eq. 2.23) | Prefactor present |
| D | Photon recycling (re-absorbed emission creating new carriers) | Assumed absent (assumptions list) | Same as the derivation | Included, iteratively (paper text after eq. 9; SI §S4) | Absent |
| E | Escape angle | Narrow escape cone, cos θ ≈ 1 (eq. 29) | Same as the derivation | Full angular integral (paper eq. 10) | Narrow cone, 1 − cos θ_c factor |
| F | Reflections at the back surface | Ignored: wafer much thicker than the absorption depth (before eq. 16) | Same as the derivation | Included, with front and back reflectance and wafer thickness (SI eq. S4.10) | Ignored |

A and B are the ones that bear on α directly and go into the email. C is only a question for the manuscript's version of the ELE, since our G follows the SI. D, E and F are deliberate simplifications of the analytic derivation rather than contradictions. They are listed because "100% true to the equations" means true to the derivation, not to the paper's full simulation, and they matter most where α is small: in the long-wavelength tail that carries light out from deep in the wafer.

## 6. Email to Gideon (draft bullets)

- **What `alpha_scale` was:** a fifth parameter in the simulator, a factor between 0.1 and 10 multiplying the absorption coefficient of the emitted light (the self-absorption α), drawn randomly per training curve and inferred by the network alongside doping, D, S and τ.
- **Why it was added:** the original `calc_Sp2.m` carries a note that α is calculated from the optical constants and should instead be found as part of the learning. The reasoning was that band-edge absorption, where the PL is emitted, is weak and poorly pinned down by ellipsometry.
- **Why it is being removed:** it is not in the derivation. It also scales self-absorption without scaling the emission rate, which uses α_b, so the simulated material absorbs its own light more or less without emitting more or less. Its tenfold range either way is far wider than any plausible ellipsometry error. And in practice it traded off against doping, acting as a stand-in for doping rather than a physical quantity. From now on the model stays strictly with the derivation's equations, so before retraining, a few questions about the absorption coefficients.
- **Q1, which α escapes:** in the derivation the emission rate uses α_b and the escape factor uses α. Should that escape α include free-carrier absorption, i.e. come from the with-Drude k?
- **Q2, α at other dopings:** the simulator covers doping from 1e16 to 1e19, but the optical constants come from one wafer with the Drude term set at 1e19. For other dopings, should free-carrier absorption scale with doping? If yes, is a simple proportional scaling acceptable, or should the Drude term be recomputed per doping, with mobility that changes with doping?
- **Q3, or keep it simple:** if we only analyse wafers like the paper's, should we just use the measured α as is and fix the doping near 1e19?
- **Q4, the generation prefactor:** the SI's generation includes an α_b/α prefactor (eq. S4.1), but the manuscript's generation doesn't. Which should the analytic model use?
- **Optional closing line:** a quick check showed that supplying the doping to the network halves the uncertainty in the deep SELE for heavily doped wafers, but helps little below 1e18. We plan to feed the doping in as a known input, and the answers above decide how α enters that model.
