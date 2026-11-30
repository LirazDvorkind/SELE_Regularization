# Should the parametric network return several parameter ranges?

*What the data allows, and what the network shows of it — 30 November 2026*

## Summary

The ELE fixes the SELE only where the light generates carriers, the first ~1.5 µm. Many parameter sets reproduce the same ELE, and they disagree about the deeper SELE however tight the fit. This is the ill-posedness of the problem, and no network, prior or retrain can remove it.

Against that, the network is honest. In the directions the data leaves open, it is about as wide as it should be.

Its one real shortfall is shape. The set of parameters that fit is curved, and a single Gaussian is not. As a result, the network reports only a third to a half of the SELE ambiguity that exists at depth.

Two things would fix that:
- a curved output (the "multiple ranges" of step 2);
- refining the network's draws with a short model-free search.

I recommend the latter first.

## The question

For a measured ELE $y$, every parameter vector $\theta$ in the training box $B$ whose simulated ELE matches it within a tolerance $\varepsilon$ is an equally valid answer:

$$F(\varepsilon) = \{\theta \in B : \lVert \mathrm{ELE}(\theta) - y\rVert / \lVert y\rVert \le \varepsilon \}$$

The spread of $F$ is ambiguity in the data itself. The network returns a Gaussian $\mathcal{N}(\mu,\Sigma)$ and ideally covers $F$, weighted by the training prior. Comparing the two separates the problem's ambiguity from the network's.

The simulator is noiseless, so $\varepsilon = 0.1\%$ is used throughout: the best fit should be as good as possible. For a real measurement, $\varepsilon$ should equal the measurement's precision, since fitting below it fits the noise.

## Finding F without the network

$F$ is sampled by a population of 1000 "walkers", using only the simulator.

1. The walkers start from the 1000 best of 200,000 random parameter sets.
2. The tolerance is then tightened in steps, from 30% to 0.1%.
3. At each step, walkers that no longer fit are replaced by copies of those that do.
4. Every walker repeatedly proposes a step along the difference of two others. The step is kept only if it stays in the box and still fits.

Steps built from differences stretch along a thin, curved set without knowing its shape. The symmetric proposal, with a fit-or-not acceptance, leaves every fitting set equally likely.

The method is sequential Monte Carlo for approximate Bayesian computation [Sisson 2007; Toni 2009; Del Moral 2012], with a differential-evolution MCMC move [ter Braak 2006; Storn 1997]. "Walkers" is the usual name in ensemble samplers [Goodman 2010; Foreman-Mackey 2013].

On one curve the walkers were checked against brute force, 2 million random draws:
- spreads agree within about 5%;
- centres agree within about a fifth of a spread.

The walkers mix slowly: about 2% of moves are accepted. The cloud is therefore an approximation. The truth falls inside the cloud's central 95% for 88–98% of curves, depending on the parameter, against 95% expected.

## Findings

Forty fresh simulator curves were used, plus the 24 curves of the forward-model test set.

| | $p_0$ | $D$ | $S$ | $\tau$ | $\alpha$-scale | $L_n$ | $S/D$ |
|---|---|---|---|---|---|---|---|
| network σ / cloud σ, median | 1.10 | 1.04 | 0.99 | 1.09 | 1.10 | 0.88 | 0.23 |

This is the spread per quantity; 1 means as wide as the data allows. $S/D$ is a direction the ELE pins down tightly, and there the network is far thinner than the cloud (see below).

- **Loose directions: the network is faithful.** Per parameter, its σ matches the cloud's. In its three loosest directions, its 2σ region contains a median 95% of the cloud, so it misses no branch of $F$ there.
- **Tight directions: the network assumes zero noise.** It learned from noiseless curves. In the two directions the ELE controls tightly (such as $S/D$), its Gaussian is therefore far thinner than any finite tolerance allows. Coverage in all five directions is only a median 11%. That is correct for perfect data and optimistic for a real measurement.
- **F is curved.**
  - The network's draws fit less often the further they lie from its centre along the loose directions: about 0.5% at 1–1.5σ, and none beyond 2.5σ.
  - The cloud sits further off the network's plane with distance, from about 6 to about 20 of the network's σ.
  - Almost none of the draws fit at the very centre: it sits inside the bend (landscape figure below).
- **The SELE is fixed where the light is, and open beyond.** For the most penetrating wavelength, 99% of carriers are generated within 1.5 µm.

The next table shows the SELE ambiguity by depth at 0.1% ELE tolerance, as the median over curves of the SELE's 5–95% half-spread relative to the truth.

| | 0–1 µm | 1–3 µm | 3–8 µm | 8–30 µm |
|---|---|---|---|---|
| network's fitting draws | 0.1% | 0.9% | 4.5% | 16% |
| every fitting set (cloud) | 0.3% | 3.3% | 13% | 38% |

The cloud is the problem's ambiguity; the network shows a third to a half of it.

On the 24 test curves, the best ELE fits are equally good either way: the median misfit is 6·10⁻⁵ for the network's best of 20,000 draws and 5·10⁻⁵ for the walkers. Their SELE errors are equally good too:

| 0–1 µm | 1–3 µm | 3–8 µm | 8–30 µm |
|---|---|---|---|
| 0.0% | 0.4% | about 2% | 7–8% |

An excellent ELE fit does not pin the tail, with or without the network (last figure).

![Ambiguity summary](../../results/parametric_model/ambiguity/ambiguity_summary.png)

*The network against the walker cloud on 40 fresh curves.*
- *Left: the spread ratio per quantity.*
- *Middle: SELE ambiguity by depth.*
- *Right: the share of network draws that fit, against distance from its centre. A flat fitting set would give a flat line.*

![Landscape example](../../results/parametric_model/ambiguity/landscape_example.png)

*One ELE.*
- *A: a slice of the misfit landscape over doping and α-scale. These two trade off because both set how fast emitted light is reabsorbed; the fitting set is a curved arch.*
- *B: the full five-dimensional cloud projected on the same axes, against the network's straight 2σ region.*
- *C: the SELE behind them.*

![Forward-model curves, walkers](../../results/parametric_model/ambiguity/forward_model_curves_walkers.png)

*The forward-model test set reconstructed without the network: the walkers' best ELE fit, and the spread of every parameter set fitting within 0.1%.*

## Reading it

| cloud | network | meaning |
|---|---|---|
| wide | wide, covers it | ill-posedness, reported honestly |
| wide | narrow or partial | network overconfident: misses valid answers |
| narrow | wide | network under-uses the data |
| narrow | narrow, elsewhere | hard miss |

The deep SELE is the first row in the data and the second row in the network. The ambiguity is real, and the network shows only part of it because its Gaussian cannot bend. Nothing falls in the third or fourth row.

## Options

1. **Retrain with a mixture** of $K$ Gaussians (the "multiple ranges").
   - It covers a curved set piecewise.
   - It needs $K$ chosen and a retrain, and components can collapse.
2. **Retrain with a normalising flow**, an output density that can bend.
   - It is the cleanest description of a curved set.
   - It is a larger change to the code.
3. **Keep the network and refine with walkers.** The network's draws seed the walkers, which then spread over all of $F$.
   - It needs no retrain, is exact by construction, and yields the cloud figure for every measurement.
   - It costs minutes per ELE rather than seconds.
4. **Change nothing.** This is only acceptable if the deep SELE is never quoted.

Whichever is chosen, the walker cloud is the yardstick. A good answer covers about 95% of the cloud in the loose directions and reproduces its SELE spread by depth.

**Recommendation.** Option 3 now. It is cheap, needs no retraining, and gives an honest SELE band for any single measurement, including the real wafer. Option 2 (or 1) later, if speed across many measurements matters; option 3 then serves as its test.

**Caveats.**
- The cloud is approximate: it mixes slowly and was checked against brute force on one curve only.
- Only forty curves were used.
- All of this is for the noiseless simulator. With a real measurement, the tolerance, and so the size of $F$, depends on the measurement's precision, which is not yet known.

## References

- J. Goodman and J. Weare, Ensemble samplers with affine invariance, *Commun. Appl. Math. Comput. Sci.* **5**, 65–80 (2010). doi:10.2140/camcos.2010.5.65
- D. Foreman-Mackey, D. W. Hogg, D. Lang and J. Goodman, emcee: the MCMC hammer, *Publ. Astron. Soc. Pac.* **125**, 306–312 (2013). doi:10.1086/670067
- C. J. F. ter Braak, A Markov chain Monte Carlo version of the genetic algorithm differential evolution, *Stat. Comput.* **16**, 239–249 (2006). doi:10.1007/s11222-006-8769-1
- R. Storn and K. Price, Differential evolution – a simple and efficient heuristic for global optimization over continuous spaces, *J. Glob. Optim.* **11**, 341–359 (1997). doi:10.1023/A:1008202821328
- S. A. Sisson, Y. Fan and M. M. Tanaka, Sequential Monte Carlo without likelihoods, *Proc. Natl. Acad. Sci. USA* **104**, 1760–1765 (2007). doi:10.1073/pnas.0607208104
- T. Toni, D. Welch, N. Strelkowa, A. Ipsen and M. P. H. Stumpf, Approximate Bayesian computation scheme for parameter inference and model selection in dynamical systems, *J. R. Soc. Interface* **6**, 187–202 (2009). doi:10.1098/rsif.2008.0172
- P. Del Moral, A. Doucet and A. Jasra, An adaptive sequential Monte Carlo method for approximate Bayesian computation, *Stat. Comput.* **22**, 1009–1020 (2012). doi:10.1007/s11222-011-9271-y
