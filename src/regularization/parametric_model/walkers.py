"""Every parameter set in the box that reproduces an ELE, found without the network.

The target is the training prior (uniform in normalised space) restricted to the *fitting set*
``{theta in box : relative ELE misfit <= tolerance}``. Its spread is the ambiguity the data
itself leaves open, so it is the yardstick for the network's own spread.

Method: sequential Monte Carlo for approximate Bayesian computation (Sisson, Fan & Tanaka 2007;
Toni et al. 2009; Del Moral, Doucet & Jasra 2012) with a fit-or-not criterion, so every particle
("walker") weighs the same. The tolerance is tightened in steps; at each step survivors are
resampled and moved with differential-evolution MCMC (ter Braak 2006): a step along the
difference of two other walkers, accepted if it stays in the box and still fits. The move is
symmetric and the target uniform, so that rule leaves the target invariant, and steps built
from walker differences stretch along a thin curved fitting set without being told its shape.

Checked against brute-force rejection on one curve (2M uniform draws): spreads agree within
about 5%, centres within about a fifth of a spread. Mixing is slow (about 2% of moves accepted
at 1%), so treat the cloud as approximate, especially at tight tolerance.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from numpy.typing import NDArray

# Coarse-to-fine; the cloud is kept at each entry of ``keep_at`` that appears here.
TOLERANCE_LADDER: tuple = (0.3, 0.2, 0.1, 0.07, 0.05, 0.035, 0.025, 0.017, 0.012, 0.01,
                           0.007, 0.005, 0.0035, 0.0025, 0.0017, 0.0012, 0.001)
N_WALKERS = 1000
SCREEN = 200_000
SWEEPS = 20
SETTLE_SWEEPS = 400
_GAMMA = 2.38 / np.sqrt(2 * 5)
_JUMP_PROBABILITY = 0.1


@dataclass
class Cloud:
    """Walkers at each kept tolerance, normalised, and the best fit seen on the way."""

    particles: Dict[float, NDArray[np.float64]]   # tolerance -> (N_WALKERS, 5)
    best_normalized: NDArray[np.float64]           # (5,)
    best_misfit: float


def fitting_cloud(target_ele: NDArray[np.float64], seed: int,
                  keep_at: Sequence[float] = (0.001,), progress=None) -> Cloud:
    """Walk ``N_WALKERS`` walkers down ``TOLERANCE_LADDER`` to the last tolerance in ``keep_at``."""
    from src.forward_model.analytic_ele import simulate_ele
    from src.forward_model.parameters import PARAMETER_SPEC as spec

    target = np.asarray(target_ele, dtype=np.float64).ravel()
    norm = np.linalg.norm(target)
    rng = np.random.default_rng(seed)
    ladder = [t for t in TOLERANCE_LADDER if t >= min(keep_at)]
    missing = set(keep_at) - set(ladder)
    if missing:
        raise ValueError(f"tolerances {sorted(missing)} are not on TOLERANCE_LADDER")

    def misfit(x):
        ele = simulate_ele(spec.from_normalized(x), workers=1)
        return np.linalg.norm(ele - target, axis=1) / norm

    x = rng.uniform(-1.0, 1.0, (SCREEN, 5))
    m = np.concatenate([misfit(c) for c in np.array_split(x, 50)])
    order = np.argsort(m)[:N_WALKERS]
    x, m = x[order], m[order]
    best_x, best_m = x[0].copy(), float(m[0])

    kept = {}
    for tol in ladder:
        inside = np.flatnonzero(m <= tol)
        if inside.size == 0:
            raise RuntimeError(f"no walker fits within {tol:.2%}")
        pick = rng.choice(inside, N_WALKERS)
        x, m = x[pick], m[pick]
        for _ in range(SETTLE_SWEEPS if tol in keep_at else SWEEPS):
            a, b = rng.integers(0, N_WALKERS, (2, N_WALKERS))
            gamma = np.where(rng.random(N_WALKERS) < _JUMP_PROBABILITY, 1.0, _GAMMA)[:, None]
            proposal = x + gamma * (x[a] - x[b]) + 1e-5 * rng.standard_normal(x.shape)
            in_box = np.all(np.abs(proposal) <= 1.0, axis=1)
            mp = np.full(N_WALKERS, np.inf)
            if in_box.any():
                mp[in_box] = misfit(proposal[in_box])
            accept = mp <= tol
            x[accept], m[accept] = proposal[accept], mp[accept]
            k = int(np.argmin(m))
            if m[k] < best_m:
                best_x, best_m = x[k].copy(), float(m[k])
        if tol in keep_at:
            kept[tol] = x.copy()
        if progress is not None:
            progress.put(1)
    return Cloud(kept, best_x, best_m)


def _single_threaded_worker(args):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    target, seed, keep_at, queue = args
    return fitting_cloud(target, seed, keep_at, queue)


def fitting_clouds(targets: NDArray[np.float64], seed: int,
                   keep_at: Sequence[float] = (0.001,),
                   workers: int | None = None) -> List[Cloud]:
    """One cloud per ELE, one process per ELE, with a progress bar over tolerance steps."""
    from multiprocessing import Manager

    from tqdm import tqdm

    targets = np.atleast_2d(targets)
    workers = workers or min(os.cpu_count() or 1, len(targets))
    steps = len([t for t in TOLERANCE_LADDER if t >= min(keep_at)])
    with Manager() as manager:
        queue = manager.Queue()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_single_threaded_worker, (t, seed + i, tuple(keep_at), queue))
                       for i, t in enumerate(targets)]
            with tqdm(total=len(targets) * steps, desc="walker tolerance steps",
                      file=sys.stdout, mininterval=10, ascii=True) as bar:
                while not all(f.done() for f in futures):
                    try:
                        bar.update(queue.get(timeout=5))
                    except Exception:
                        pass
                    for f in futures:
                        if f.done() and f.exception() is not None:
                            raise f.exception()
                while not queue.empty():
                    bar.update(queue.get())
            return [f.result() for f in futures]
