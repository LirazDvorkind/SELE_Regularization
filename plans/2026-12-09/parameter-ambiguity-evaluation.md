# How each physical parameter shapes SELE ambiguity — evaluation plan

## Question

For a wafer with given (p0, D, S, tau), how many different SELE profiles reproduce its ELE,
and how does that depend on each parameter? The answer says where in parameter space the
method can be trusted, and to what depth.

## What "ambiguity" means here

For one truth: every parameter vector whose ELE matches the truth's within 0.1% relative,
with the doping held exactly at the truth's. That is the noiseless limit: the ambiguity of the
physics itself, before any measurement error. The ambiguity is the spread of the SELE over
that set, by depth zone (0–1, 1–3, 3–8, 8–30 µm), as a relative half-width of the 5–95% band.
The spreads of D, S, tau, Ln and S/D over the same set are reported alongside, since they
explain why the SELE spreads.

## How the set is found

The walker search from `features/parametric-model-eval` (`walkers.py`), ported to three free
parameters (D, S, tau) with p0 fixed. A uniform screen of the box seeds the walkers; the
tolerance is tightened in steps, and survivors are resampled and moved by differential-
evolution MCMC, which follows a thin curved fitting set without being told its shape. It uses
no network, so it measures the physics.

Seeding from network draws instead was considered and not adopted:

- The uniform screen is cheap (seconds); the time goes into the moves at tight tolerance,
  which seeding does not shorten.
- A network seed makes the yardstick depend on the network and can miss pieces of the fitting
  set the network does not cover.
- It would also have to wait for training; the uniform-seeded search can run now.

## Designs

1. **One parameter at a time.** Each of p0, D, S, tau swept over its range (7 log-spaced
   levels), the others at the box centre. 28 truths. One curve per parameter: ambiguity per
   depth zone against that parameter.
2. **Physical combinations.** The same results plotted against Ln = sqrt(D tau_eff) and the
   surface recombination number S·Ln/D, the combinations the analytic SELE depends on. If the
   ambiguity collapses onto these two, that is the headline result. This is a hypothesis.

Pair grids and a whole-box sensitivity analysis are deferred; add them if design 1 shows
behaviour the sweeps through the centre cannot explain.

## Cost

About 300 s per truth per process on the old branch with five free parameters; less with
three. With 8 workers, design 1 takes roughly 20 minutes.

## Outputs

`results/parametric_model/ambiguity/`: the one-at-a-time curves, and the same points against
Ln and S·Ln/D.
