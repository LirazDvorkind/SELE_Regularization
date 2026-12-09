"""How each physical parameter shapes the SELE ambiguity the ELE leaves open.

    python -m src.regularization.parametric_model.standalones.parameter_ambiguity
    python -m src.regularization.parametric_model.standalones.parameter_ambiguity --replot
    python -m src.regularization.parametric_model.standalones.parameter_ambiguity --pairs

Each of p0, D, S, tau is swept over its range (``N_LEVELS`` log-spaced levels) with the
others at the box center. For each such truth, ``walkers.py`` finds every (D, S, tau) whose
ELE matches within ``TOLERANCE`` at the truth's own doping. The SELE spread over that set,
by depth zone, is the ambiguity; it uses no network, so it measures the physics alone.

``--pairs`` instead runs every pair of parameters over a ``N_PAIR_LEVELS`` square grid, the
other two at the box center, to show whether parameters interact. Grid points shared between
pairs are searched once.

Writes to ``results/parametric_model/ambiguity/``. On eight cores the sweeps take about 20
minutes and the pair grids about 80; ``--replot`` redraws from the cached clouds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from numpy.typing import NDArray

from src.forward_model.analytic_ele import simulate_ele
from src.forward_model.parameters import PARAMETER_SPEC as SPEC
from src.forward_model.sele_simulator import effective_lifetime, simulate_sele
from src.regularization.parametric_model.walkers import fitting_clouds, with_doping

_ROOT = Path(__file__).resolve().parents[4]
_OUTPUT_DIR = _ROOT / "results" / "parametric_model" / "ambiguity"

TOLERANCE = 0.001
N_LEVELS = 7
N_PAIR_LEVELS = 5
_SEED = 20261209
_ZONES = ((0.0, 1.0), (1.0, 3.0), (3.0, 8.0), (8.0, 30.0))
_Z_UM = np.unique(np.concatenate([np.linspace(0.0, 1.0, 101), np.linspace(1.0, 30.0, 291)]))
_LABELS = {"p0": "doping p0 (cm$^{-3}$)", "D": "diffusivity D (cm$^2$/s)",
           "S": "surface recombination S (cm/s)", "tau": "SRH lifetime tau (s)"}


def sweep_truths() -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """``(4 * N_LEVELS, 4)`` truths, the swept parameter of each, and its level index."""
    levels = np.linspace(-1.0, 1.0, N_LEVELS)
    normalized, swept, level = [], [], []
    for p in range(SPEC.size):
        for i, v in enumerate(levels):
            x = np.zeros(SPEC.size)
            x[p] = v
            normalized.append(x)
            swept.append(p)
            level.append(i)
    return SPEC.from_normalized(np.array(normalized)), np.array(swept), np.array(level)


def search(output_dir: Path) -> Path:
    truths, swept, level = sweep_truths()
    clouds = fitting_clouds(simulate_ele(truths), truths[:, 0], seed=_SEED, keep_at=(TOLERANCE,))
    path = output_dir / "clouds.npz"
    np.savez(path, truths=truths, swept=swept, level=level,
             particles=np.array([c.particles[TOLERANCE] for c in clouds]),
             best_misfit=np.array([c.best_misfit for c in clouds]),
             tolerance=np.array(TOLERANCE))
    return path


def pair_truths() -> NDArray[np.float64]:
    """Normalized truths covering every pair's grid, each distinct point once."""
    levels = np.linspace(-1.0, 1.0, N_PAIR_LEVELS)
    points = []
    for a in range(SPEC.size):
        for b in range(a + 1, SPEC.size):
            for u in levels:
                for v in levels:
                    x = np.zeros(SPEC.size)
                    x[a], x[b] = u, v
                    points.append(x)
    return np.unique(np.round(np.array(points), 12), axis=0)


def search_pairs(output_dir: Path) -> Path:
    normalized = pair_truths()
    truths = SPEC.from_normalized(normalized)
    clouds = fitting_clouds(simulate_ele(truths), truths[:, 0], seed=_SEED, keep_at=(TOLERANCE,))
    path = output_dir / "pair_clouds.npz"
    np.savez(path, truths=truths, normalized=normalized,
             particles=np.array([c.particles[TOLERANCE] for c in clouds]),
             best_misfit=np.array([c.best_misfit for c in clouds]),
             tolerance=np.array(TOLERANCE))
    return path


def derived(params: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Diffusion length Ln (cm) and the surface recombination number S Ln / D."""
    p0, d, s, tau = np.atleast_2d(params).T
    ln = np.sqrt(d * effective_lifetime(p0, tau))
    return ln, s * ln / d


def srh_share(params: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fraction of bulk recombination through SRH, tau_eff / tau: how much the free tau controls."""
    p0, _, _, tau = np.atleast_2d(params).T
    return effective_lifetime(p0, tau) / tau


def cache_spreads(cache: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The truths in a cache of clouds and the SELE uncertainty of each, by depth zone."""
    data = np.load(cache)
    truths, particles = data["truths"], data["particles"]
    z_cm = _Z_UM * 1e-4
    true_sele = simulate_sele(truths, z_cm)
    spreads = np.array([zone_spread(simulate_sele(with_doping(particles[i], truths[i, 0]), z_cm),
                                    true_sele[i]) for i in range(len(truths))])
    return truths, spreads


def zone_spread(sele: NDArray[np.float64], truth: NDArray[np.float64]) -> NDArray[np.float64]:
    """Median over each depth zone of the 5-95% half-width, relative to the true SELE."""
    low, high = np.percentile(sele, [5, 95], axis=0)
    r = (high - low) / (2.0 * truth)
    return np.array([np.median(r[(_Z_UM >= a) & (_Z_UM < b)]) for a, b in _ZONES])


def _zone_label(i: int) -> str:
    a, b = _ZONES[i]
    return f"{a:g}-{b:g} µm"


def analyze(cache: Path, output_dir: Path) -> None:
    data = np.load(cache)
    truths, swept, level = data["truths"], data["swept"], data["level"]
    particles = data["particles"]
    z_cm = _Z_UM * 1e-4
    n = len(truths)

    true_sele = simulate_sele(truths, z_cm)
    cloud_params = np.array([with_doping(particles[i], truths[i, 0]) for i in range(n)])
    cloud_sele = simulate_sele(cloud_params.reshape(-1, 4), z_cm).reshape(n, -1, _Z_UM.size)
    spreads = np.array([zone_spread(cloud_sele[i], true_sele[i]) for i in range(n)])

    lines = [f"Fitting sets at {float(data['tolerance']):.1%} ELE tolerance, doping exact.",
             "Zone columns: median over the zone of the 5-95% SELE half-width / true SELE.",
             "Parameter columns: 5-95% half-width of log10 over the set, in decades.",
             "",
             f"{'swept':>5} {'p0':>9} {'D':>7} {'S':>9} {'tau':>9} {'best':>7} "
             + " ".join(f"{_zone_label(z):>9}" for z in range(4))
             + f" {'dlogD':>6} {'dlogS':>6} {'dlogtau':>7} {'dlogLn':>6} {'dlogN':>6}"]
    for i in range(n):
        cl_ln, cl_number = derived(cloud_params[i])
        logs = np.log10(np.column_stack([cloud_params[i][:, 1:], cl_ln, cl_number]))
        half = (np.percentile(logs, 95, axis=0) - np.percentile(logs, 5, axis=0)) / 2
        p0, d, s, tau = truths[i]
        lines.append(f"{SPEC.names[swept[i]]:>5} {p0:9.2e} {d:7.1f} {s:9.2e} {tau:9.2e} "
                     f"{data['best_misfit'][i]:7.1e} "
                     + " ".join(f"{v:9.1%}" for v in spreads[i])
                     + " " + " ".join(f"{v:6.2f}" for v in half[:3])
                     + f" {half[3]:6.2f} {half[4]:6.2f}")
    (output_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    _plot_curves(truths, swept, level, true_sele, cloud_sele, output_dir)
    _plot_sweeps(truths, swept, level, true_sele, cloud_sele, output_dir)


def _plot_curves(truths, swept, level, true_sele, cloud_sele, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, N_LEVELS))
    styles = ("-", "--", "-.", ":", "-", "--", "-.")
    for p, ax in enumerate(axes.flat):
        for i in np.flatnonzero((swept == p) & np.isin(level, (0, N_LEVELS // 2, N_LEVELS - 1))):
            c = colors[level[i]]
            low, high = np.percentile(cloud_sele[i], [5, 95], axis=0)
            ax.fill_between(_Z_UM, 100 * low, 100 * high, color=c, alpha=0.25, lw=0)
            ax.plot(_Z_UM, 100 * true_sele[i], color=c, ls=styles[level[i]], lw=1.5,
                    label=f"{truths[i, p]:.3g}")
        ax.set_ylim(bottom=0)
        ax.set_title(f"sweeping {_LABELS[SPEC.names[p]]}")
        ax.legend(title=SPEC.names[p], fontsize=8)
        ax.set_ylabel("SELE (%)")
        ax.grid(alpha=0.3, which="both")
    for ax in axes[1]:
        ax.set_xlabel("depth (µm)")
    fig.suptitle("True SELE (lines) and the 5-95% band of every SELE whose ELE matches within "
                 f"{TOLERANCE:.1%} (shading)")
    fig.tight_layout()
    fig.savefig(output_dir / "1_sweep_curves.png", dpi=150)
    plt.close(fig)


def _plot_sweeps(truths, swept, level, true_sele, cloud_sele, output_dir):
    low, high = np.percentile(cloud_sele, [5, 95], axis=1)
    spread = 100 * (high - low) / (2.0 * true_sele)
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, N_LEVELS))
    styles = ("-", "--", "-.", ":", "-", "--", "-.")
    # The first ~0.2 µm divides by a SELE that surface recombination drives toward zero.
    shown = _Z_UM >= 0.2
    near = shown & (_Z_UM <= 3.0)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    for p, ax in enumerate(axes.flat):
        inset = ax.inset_axes([0.45, 0.63, 0.53, 0.32])
        for i in np.flatnonzero(swept == p):
            style = dict(color=colors[level[i]], ls=styles[level[i]], lw=1.5)
            ax.plot(_Z_UM[shown], spread[i, shown], label=f"{truths[i, p]:.3g}", **style)
            inset.plot(_Z_UM[near], spread[i, near], **style)
        # Headroom above the curves for the legend and the inset.
        ax.set_ylim(0, 1.8 * spread[:, shown].max())
        ax.set_title(f"sweeping {_LABELS[SPEC.names[p]]}")
        ax.legend(title=SPEC.names[p], fontsize=8, ncol=2, loc="upper left")
        ax.grid(alpha=0.3)
        inset.set_xlim(0.0, 3.0)
        inset.set_ylim(0, 1.05 * spread[:, near].max())
        inset.set_title("first 3 µm", fontsize=8)
        inset.tick_params(labelsize=7)
        inset.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("depth (µm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("SELE uncertainty (± %, relative)")
    fig.suptitle("SELE uncertainty against depth, one line per value of the swept parameter, "
                 "the others at the box center")
    fig.tight_layout()
    fig.savefig(output_dir / "2_sweep_uncertainty.png", dpi=150)
    plt.close(fig)


def analyze_pairs(cache: Path, output_dir: Path) -> None:
    """One figure per depth zone: a heat map of SELE uncertainty for each parameter pair."""
    normalized = np.load(cache)["normalized"]
    truths, spreads = cache_spreads(cache)
    levels = np.linspace(-1.0, 1.0, N_PAIR_LEVELS)
    pairs = [(a, b) for a in range(SPEC.size) for b in range(a + 1, SPEC.size)]

    def grid(a, b):
        out = np.full((N_PAIR_LEVELS, N_PAIR_LEVELS, len(_ZONES)), np.nan)
        for i, u in enumerate(levels):
            for j, v in enumerate(levels):
                x = np.zeros(SPEC.size)
                x[a], x[b] = u, v
                out[j, i] = spreads[np.flatnonzero(np.all(np.isclose(normalized, x), axis=1))[0]]
        return out

    grids = 100 * np.array([grid(a, b) for a, b in pairs])
    norm = LogNorm(vmin=grids.min(), vmax=grids.max())
    for z in range(len(_ZONES)):
        maps = grids[..., z]
        fig, axes = plt.subplots(2, 3, figsize=(14, 9), layout="constrained")
        for (a, b), m, ax in zip(pairs, maps, axes.flat):
            im = ax.imshow(m, origin="lower", cmap="viridis", norm=norm)
            for i in range(N_PAIR_LEVELS):
                for j in range(N_PAIR_LEVELS):
                    dark = norm(m[j, i]) < 0.6
                    ax.text(i, j, f"{m[j, i]:.2g}", ha="center", va="center", fontsize=8,
                            color="white" if dark else "black")
            values = SPEC.from_normalized(np.outer(levels, np.ones(SPEC.size)))
            ax.set_xticks(range(N_PAIR_LEVELS), [f"{v:.2g}" for v in values[:, a]])
            ax.set_yticks(range(N_PAIR_LEVELS), [f"{v:.2g}" for v in values[:, b]])
            ax.set_xlabel(_LABELS[SPEC.names[a]])
            ax.set_ylabel(_LABELS[SPEC.names[b]])
        fig.colorbar(im, ax=axes, label="SELE uncertainty (± %, relative)")
        fig.suptitle(f"SELE uncertainty at {_zone_label(z)} for each pair of parameters, "
                     "the other two at the box center")
        fig.savefig(output_dir / f"3_pair_maps_{_ZONES[z][0]:g}-{_ZONES[z][1]:g}um.png", dpi=150)
        plt.close(fig)


def plot_srh_share(caches: list[Path], output_dir: Path) -> None:
    """Deep SELE uncertainty of every searched wafer against its SRH share."""
    truths, spreads = (np.concatenate(a) for a in zip(*(cache_spreads(c) for c in caches)))
    edge = np.any(np.isclose(np.abs(SPEC.to_normalized(truths)[:, 1:]), 1.0), axis=1)
    share = srh_share(truths)
    z = len(_ZONES) - 1
    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    for rows, label, marker, color in ((~edge, "D, S and tau inside the range", "o", "#0072B2"),
                                       (edge, "D, S or tau on the edge of the range", "^",
                                        "#E69F00")):
        ax.scatter(share[rows], 100 * spreads[rows, z], marker=marker, s=40, color=color,
                   edgecolors="k", linewidths=0.5, label=f"{label} ({rows.sum()})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("SRH share of bulk recombination, tau_eff / tau")
    ax.set_ylabel(f"SELE uncertainty at {_zone_label(z)} (± %, relative)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    ax.set_title(f"All {len(truths)} searched wafers: deep uncertainty against the share of "
                 "recombination the unknown tau controls", fontsize=10)
    fig.savefig(output_dir / "4_srh_share.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replot", action="store_true", help="redraw from the cached clouds")
    parser.add_argument("--pairs", action="store_true", help="search the pair grids instead")
    args = parser.parse_args()
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.pairs:
        cache = _OUTPUT_DIR / "pair_clouds.npz" if args.replot else search_pairs(_OUTPUT_DIR)
        analyze_pairs(cache, _OUTPUT_DIR)
        plot_srh_share([_OUTPUT_DIR / "clouds.npz", cache], _OUTPUT_DIR)
        return
    cache = _OUTPUT_DIR / "clouds.npz" if args.replot else search(_OUTPUT_DIR)
    analyze(cache, _OUTPUT_DIR)


if __name__ == "__main__":
    main()
