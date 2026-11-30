# How often does the parametric network fail?

*Failure rate against its own stated uncertainty — 30 November 2026*

## Summary

Measured against its own uncertainty, the network is honest. Per parameter, the truth falls outside its 2σ between 1.9% and 4.9% of the time, against the 4.55% a perfect network would show. Jointly, over all five parameters, the figure is 6.9%.

None of these misses is a failure to explain the data. In every one, the network's distribution still contains parameter sets that reproduce the measured ELE. When it "misses", it has found a different member of the family of parameter sets that fit equally well.

The small joint excess, and its shape, come from a single Gaussian describing a curved family. The retrain-decision note treats that.

## Setup

For a measured ELE, the network returns a Gaussian over the five simulator parameters ($p_0, D, S, \tau$, $\alpha$-scale), each mapped to $[-1,1]$ on a logarithmic scale. The Gaussian has a centre $\mu$ and a full covariance $\Sigma$.

Test data are simulator curves with known parameters, so there is no model mismatch. There are two sets:
- the 10,000 validation curves held out of training;
- the 24 curves of the forward-model test set.

All data are noiseless.

## The metric

**Per parameter.** The miss is measured in units of the network's own spread:

$$z_i = \frac{\theta^{\text{true}}_i - \mu_i}{\sqrt{\Sigma_{ii}}}$$

It counts as a failure when $|z_i| > 2$. If the Gaussian is right, $z_i$ is standard normal and $|z_i|>2$ happens 4.55% of the time. That is the reference, and only the excess over it is the network's fault.

**Jointly.** The squared Mahalanobis distance $r^2 = (\theta^{\text{true}}-\mu)^{\mathsf T}\Sigma^{-1}(\theta^{\text{true}}-\mu)$ measures the miss in all five dimensions at once, accounting for parameters that move together. For an exact Gaussian, $r^2 \sim \chi^2_5$. The 2σ-equivalent cut, $r > 3.36$, again has a 4.55% reference. It catches a truth that breaks a correlation the network claims, which no single parameter can.

**From the centre, with the network's σ.** The miss must be measured from $\mu$. Measuring it from the best-fitting draw is tempting but biased. That draw is itself one random point of the spread, so its scatter adds to the truth's, and even a perfect network would be called wrong about 16% of the time.

An earlier recovery study did this and reported roughly a fifth of parameters "wrong". Swapping its reference point and σ back to the network's, one at a time, brings that down to 1.5–4.5%, in line with the results below. The study has been retired.

**Triage.** Each joint miss is checked by drawing 1000 parameter sets from the network's Gaussian and running them through the simulator.
- If any draw reproduces the measured ELE within 1%, it is an *equivalent miss*: the network found other valid answers, and the truth is one it did not centre on.
- If none does, it is a *hard miss*: a real failure.

## Results

The table covers the validation split, 10,000 curves.

| | truth outside 1σ | truth outside 2σ | std(z) (1 = calibrated) | mean z (bias) | σ/σ_prior (1 = data silent) |
|---|---|---|---|---|---|
| reference (perfect network) | 31.7% | 4.55% | 1 | 0 | – |
| $p_0$ | 35.7% | 2.1% | 0.98 | −0.00 | 0.50 |
| $D$ | 35.1% | 2.6% | 0.98 | −0.00 | 0.71 |
| $S$ | 34.7% | 2.7% | 0.98 | −0.06 | 0.24 |
| $\tau$ | 39.8% | 1.9% | 1.02 | 0.04 | 0.93 |
| $\alpha$-scale | 35.4% | 4.9% | 1.06 | −0.03 | 0.49 |
| joint (5-D) | 26.6% | 6.9% | | | |

σ/σ_prior compares the network's spread with the spread of the uniform training box. It measures how much the data narrows each parameter. That is the ill-posedness, not a failure.

- **Honest per parameter.** The spread of $z$ is within a few percent of 1, and there is no bias. Every parameter misses at 2σ no more often than the reference.
- **A small joint excess, with a telling shape.** Jointly, the network misses slightly too often at 2σ (6.9% against 4.55%) and too rarely at 1σ (26.6% against 31.7%). A Gaussian that is simply too narrow or too wide misses too often or too rarely at both levels. Missing in opposite directions means the true family of answers is not Gaussian in shape. It is curved, as the retrain-decision note shows directly.
- **No hard misses.** All 694 joint misses are equivalent misses: draws reproduce the ELE in every case. Their median best misfit is 0.044%, the same as for hits (0.040%).
- **Edges.** Joint misses concentrate where the truth sits near an edge of the training box: typically 11–16% in the outer fifth of a parameter's range, against 2.2–6.1% in the middle fifth. A Gaussian cut off by the box edge is a poor description there.
- **Test set.** On the 24 forward-model curves there are no joint misses (largest radius 3.30, against the 3.36 cut), and every best draw reproduces the ELE within 0.13%.

![Calibration](../../results/parametric_model/calibration.png)

*Validation split: the distribution of $z$ per parameter against the standard normal, and the fraction of truths inside the predicted region against the nominal level.*

![Parameter recovery](../../results/parametric_model/test_set_comparison/parameter_recovery.png)

*Forward-model test set: the network's centre and ±2σ against the true parameters. $S$ is the best determined and $\tau$ the least, in line with σ/σ_prior above.*

## Conclusion

The failure rate is how often the true parameters fall outside the network's 2σ. It is 1.9–4.9% per parameter and 6.9% jointly, against 4.55% for a perfect network.

No miss is a failure to explain the measurement. Most of the mismatch between predicted and true parameters is therefore the ill-posedness of the problem, which the network reports honestly. The remainder is the shape of its output distribution.
