"""How much of the network's spread is the problem's, and how much is the network's.

    python -m src.regularization.parametric_model.standalones.check_ambiguity
    python -m src.regularization.parametric_model.standalones.check_ambiguity --replot

``check_calibration.py`` asks whether the network is *honest*: does the truth land inside its
2σ as often as it should. This asks whether it is *sharp* and *complete*, against a yardstick
that does not involve it: the walker cloud of ``walkers.py``, every parameter set in the box
whose ELE fits within ``CLOUD_TOLERANCE``. One measure throughout: the network's own Gaussian,
centre and σ.

On fresh random simulator curves it reports
  * the spread of each quantity (the five parameters, the diffusion length Ln and S/D), network
    σ against the cloud's;
  * how much of the cloud the network's 2σ region covers, in all five directions and in its
    three loosest only (the two tightest are set by the noiseless training, not the data);
  * whether the fitting set is curved: how often the network's draws fit, and how far the cloud
    sits off the network's plane, against distance from the network's centre;
  * the SELE spread by depth of the network's fitting draws against the cloud's, beside how
    deep the light generates carriers.
On ``Data/test_set_forward_model/`` it redraws ``forward_model_curves.png`` from the walkers.

Tolerance is 0.1%: the simulator is noiseless, and the best fit should be as good as it can
be. The network's own draws rarely reach it (a few dozen in 20000), which is the point.

Writes to ``results/parametric_model/ambiguity/``. The walker search takes about half an hour
on 20 cores; ``--replot`` redraws from the cached clouds.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray
from scipy.stats import chi2

from src.forward_model.analytic_ele import simulate_ele
from src.forward_model.ele import mesh_and_operator
from src.forward_model.parameters import PARAMETER_SPEC as SPEC
from src.forward_model.sele_simulator import effective_lifetime, simulate_sele
from src.regularization.parametric_model.inference import load_model
from src.regularization.parametric_model.standalones.check_calibration import _posterior
from src.regularization.parametric_model.standalones.run_inference import _DEFAULT_CHECKPOINT
from src.regularization.parametric_model.walkers import fitting_clouds
from src.test_set.build_forward_model_set import random_parameters
from src.test_set.loader import load_forward_model_set

_ROOT = Path(__file__).resolve().parents[4]
_OUTPUT_DIR = _ROOT / "results" / "parametric_model" / "ambiguity"

CLOUD_TOLERANCE = 0.001
_SEED = 20261127            # fresh curves, distinct from training (7) and the test set
_N_RANDOM = 40
_NETWORK_DRAWS = 20_000
_MIN_FITTING = 20
_ZONES = ((0.0, 1.0), (1.0, 3.0), (3.0, 8.0), (8.0, 30.0))
_LOOSE_EDGES = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 10])
_EXAMPLE = 12               # a random curve whose fitting set bends visibly
QUANTITIES = ("p0", "D", "S", "tau", "alpha_scale", "Ln", "S/D")

# Okabe-Ito, per this repo's plotting conventions.
_TRUTH = "#D55E00"
_BEST = "#0072B2"
_CLOUD = "#56B4E9"
_NETWORK = "#E69F00"
_INK_MUTED = "#555555"


def log_quantities(params: NDArray[np.float64]) -> NDArray[np.float64]:
    """``(n, 7)`` log10 of the five parameters, the diffusion length and S/D."""
    params = np.atleast_2d(params)
    p0, d, s, tau, _ = params.T
    ln = np.sqrt(d * effective_lifetime(p0, tau))
    return np.log10(np.column_stack([params, ln, s / d]))


def _misfit(params, target):
    ele = simulate_ele(params)
    return np.linalg.norm(ele - target, axis=1) / np.linalg.norm(target)


def _zone_spread(sele, truth, z_um):
    """Median over each depth zone of the 5-95% half-spread, relative to the truth."""
    low, high = np.percentile(sele, [5, 95], axis=0)
    r = (high - low) / (2.0 * truth)
    return np.array([np.median(r[(z_um >= a) & (z_um < b)]) for a, b in _ZONES])


def _zone_error(curve, truth, z_um):
    return np.array([np.linalg.norm(curve[m] - truth[m]) / np.linalg.norm(truth[m])
                     for m in ((z_um >= a) & (z_um < b) for a, b in _ZONES)])


def _light_reach_um() -> float:
    """Depth by which the most penetrating wavelength has generated 99% of its carriers."""
    z_cm, g = mesh_and_operator(500)
    cumulative = np.cumsum(g, axis=1) / g.sum(axis=1, keepdims=True)
    return float(z_cm[np.max(np.argmax(cumulative >= 0.99, axis=1))] / 1e-4)


def search(output_dir: Path) -> Path:
    _, random_params = random_parameters(seed=_SEED, n=_N_RANDOM)
    test = load_forward_model_set()
    targets = np.vstack([simulate_ele(random_params), np.array([c.ele for c in test])])
    clouds = fitting_clouds(targets, seed=_SEED, keep_at=(CLOUD_TOLERANCE,))
    path = output_dir / "clouds.npz"
    np.savez(path,
             random_params=random_params,
             test_ids=np.array([c.curve_id for c in test]),
             particles=np.array([c.particles[CLOUD_TOLERANCE] for c in clouds]),
             best_normalized=np.array([c.best_normalized for c in clouds]),
             best_misfit=np.array([c.best_misfit for c in clouds]),
             tolerance=np.array(CLOUD_TOLERANCE))
    return path


def _network(model, ele, rng):
    """Centre, covariance and ``_NETWORK_DRAWS`` clipped draws for each ELE, with their misfit."""
    mean, tril = _posterior(model, ele)
    cov = tril @ np.transpose(tril, (0, 2, 1))
    draws, misfit, raw = [], [], []
    for i in range(len(ele)):
        x = rng.multivariate_normal(mean[i], cov[i], _NETWORK_DRAWS)
        raw.append(x)
        # The simulator was only exercised inside the box, so draws are clipped before use.
        draws.append(np.clip(x, -1.0, 1.0))
        misfit.append(_misfit(SPEC.from_normalized(draws[-1]), ele[i]))
    return mean, cov, np.array(draws), np.array(misfit), np.array(raw)


def analyse(cache: Path, output_dir: Path) -> None:
    data = np.load(cache)
    tol = float(data["tolerance"])
    n_random = len(data["random_params"])
    particles = data["particles"]
    test = load_forward_model_set()
    z_cm, _ = mesh_and_operator(500)
    z_um = z_cm / 1e-4
    half = np.ptp(np.array(SPEC._bounds_in_transform_space()), axis=0) / 2.0

    params = data["random_params"]
    ele = simulate_ele(params)
    model = load_model(str(_DEFAULT_CHECKPOINT))
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean, cov, draws, draw_misfit, raw = _network(model, ele, rng)
    truth_n = SPEC.to_normalized(params)
    truth_sele = simulate_sele(params, z_cm)

    # Spread per quantity, in decades. The derived quantities are read off the unclipped
    # Gaussian: clipping piles draws onto the box faces and would distort Ln and S/D.
    net_sigma, cloud_sigma = [], []
    for i in range(n_random):
        net_log = log_quantities(SPEC.from_normalized(raw[i]))
        cloud_log = log_quantities(SPEC.from_normalized(particles[i]))
        parameter_sigma = np.sqrt(np.diag(cov[i])) * half
        net_sigma.append(np.concatenate([parameter_sigma, net_log[:, 5:].std(axis=0)]))
        cloud_sigma.append(cloud_log.std(axis=0))
    ratio = np.array(net_sigma) / np.array(cloud_sigma)

    # Coverage and curvature, in the network's own axes.
    full, loose, inside_truth = [], [], []
    n_bins = len(_LOOSE_EDGES) - 1
    fit_by_r = np.full((n_random, n_bins), np.nan)
    offset_by_r = [[] for _ in range(n_bins)]
    for i in range(n_random):
        w, v = np.linalg.eigh(cov[i])
        proj = (particles[i] - mean[i]) @ v / np.sqrt(w)
        full.append(np.mean((proj ** 2).sum(1) <= chi2.ppf(0.9545, 5)))
        loose.append(np.mean((proj[:, 2:] ** 2).sum(1) <= chi2.ppf(0.9545, 3)))
        lo, hi = np.percentile(particles[i], [2.5, 97.5], axis=0)
        inside_truth.append((truth_n[i] >= lo) & (truth_n[i] <= hi))
        bins = np.digitize(np.sqrt((proj[:, 2:] ** 2).sum(1)), _LOOSE_EDGES) - 1
        off = np.sqrt((proj[:, :2] ** 2).sum(1))
        for k in range(n_bins):
            offset_by_r[k].extend(off[bins == k].tolist())
        draw_proj = (draws[i] - mean[i]) @ v / np.sqrt(w)
        draw_bins = np.digitize(np.sqrt((draw_proj[:, 2:] ** 2).sum(1)), _LOOSE_EDGES) - 1
        for k in range(n_bins):
            sel = draw_bins == k
            if sel.sum() >= 50:
                fit_by_r[i, k] = np.mean(draw_misfit[i][sel] <= tol)

    # SELE spread by depth.
    net_zone, cloud_zone, n_fitting = [], [], []
    for i in range(n_random):
        cloud_zone.append(_zone_spread(simulate_sele(SPEC.from_normalized(particles[i]), z_cm),
                                       truth_sele[i], z_um))
        fitting = draws[i][draw_misfit[i] <= tol]
        n_fitting.append(len(fitting))
        if len(fitting) >= _MIN_FITTING:
            net_zone.append(_zone_spread(simulate_sele(SPEC.from_normalized(fitting), z_cm),
                                         truth_sele[i], z_um))
    net_zone, cloud_zone = np.array(net_zone), np.array(cloud_zone)

    reach = _light_reach_um()
    lines = [f"{n_random} fresh curves; cloud tolerance {tol:.1%}; light: 99% of carriers are "
             f"generated within {reach:.1f} um for the most penetrating wavelength",
             "", "spread per quantity, network sigma / cloud sigma (1 = as wide as the data allows)",
             "              " + " ".join(f"{q:>11}" for q in QUANTITIES)]
    for q in (10, 50, 90):
        lines.append(f"  p{q:<3}        " + " ".join(f"{v:>11.2f}" for v in np.percentile(ratio, q, 0)))
    lines.append("  truth in cloud's central 95%: " + " ".join(
        f"{n} {v:.0%}" for n, v in zip(SPEC.names, np.mean(inside_truth, 0))))
    lines += ["", "share of the cloud inside the network's 2-sigma region (faithful: ~95%)"]
    for label, vals in (("all five directions", full), ("three loosest directions", loose)):
        q = np.percentile(vals, [10, 50, 90])
        lines.append(f"  {label:<25} p10 {q[0]:.0%}  median {q[1]:.0%}  p90 {q[2]:.0%}")
    labels = [f"{_LOOSE_EDGES[k]:g}-{_LOOSE_EDGES[k + 1]:g}" for k in range(n_bins)]
    lines += ["", "curvature, against distance from the network's centre along its loose axes (its sigmas)",
              "                                  " + " ".join(f"{s:>7}" for s in labels),
              "  network draws that fit          " + " ".join(f"{v:>7.2%}" for v in np.nanmedian(fit_by_r, 0)),
              "  cloud's offset off network plane" + " ".join(
                  f"{np.median(o):>7.1f}" if len(o) >= 20 else "      -" for o in offset_by_r)]
    lines += ["", f"SELE 5-95% half-spread / truth, median (network: {len(net_zone)} curves with "
              f">= {_MIN_FITTING} of {_NETWORK_DRAWS} draws fitting; median {np.median(n_fitting):.0f})",
              "                " + " ".join(f"{a:g}-{b:g} um".rjust(10) for a, b in _ZONES),
              "  network draws " + " ".join(f"{v:>10.1%}" for v in np.median(net_zone, 0)),
              "  cloud         " + " ".join(f"{v:>10.1%}" for v in np.median(cloud_zone, 0))]

    test_lines = _test_set_figure(data, test, model, n_random, z_cm, z_um, tol,
                                  output_dir / "forward_model_curves_walkers.png")
    lines += [""] + test_lines
    _summary_figure(ratio, net_zone, cloud_zone, fit_by_r, labels, tol,
                    output_dir / "ambiguity_summary.png")
    _landscape_figure(_EXAMPLE, params[_EXAMPLE], mean[_EXAMPLE], cov[_EXAMPLE],
                      draws[_EXAMPLE], draw_misfit[_EXAMPLE], particles[_EXAMPLE], tol, z_cm,
                      output_dir / "landscape_example.png")
    report = "\n".join(lines)
    print(report)
    (output_dir / "summary.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\nfigures written to {output_dir}")


def _test_set_figure(data, test, model, n_random, z_cm, z_um, tol, path):
    particles = data["particles"][n_random:]
    best = data["best_normalized"][n_random:]
    best_misfit = data["best_misfit"][n_random:]
    rng = np.random.default_rng(1)
    ele = np.array([c.ele for c in test])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, draws, draw_misfit, _ = _network(model, ele, rng)

    cols = 6
    rows = int(np.ceil(len(test) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.5 * rows + 0.8), squeeze=False)
    walker_err, net_err = [], []
    for k, (ax, curve) in enumerate(zip(axes.flat, test)):
        truth = np.interp(z_cm, curve.z_cm, curve.sele)
        best_sele = simulate_sele(SPEC.from_normalized(best[k][None]), z_cm)[0]
        cloud = simulate_sele(SPEC.from_normalized(particles[k]), z_cm)
        net_best = simulate_sele(SPEC.from_normalized(draws[k][np.argmin(draw_misfit[k])][None]),
                                 z_cm)[0]
        walker_err.append(_zone_error(best_sele, truth, z_um))
        net_err.append(_zone_error(net_best, truth, z_um))
        low, high = np.percentile(cloud, [5, 95], axis=0)
        ax.fill_between(z_um, low * 100, high * 100, color=_CLOUD, alpha=0.4, linewidth=0)
        ax.plot(z_um, best_sele * 100, color=_BEST, linewidth=2.0)
        ax.plot(z_um, truth * 100, color=_TRUTH, linewidth=1.6, linestyle="--")
        ax.set_xlim(0, z_um[-1])
        ax.set_ylim(bottom=0)
        e = walker_err[-1]
        ax.set_title(f"{curve.curve_id}  (ELE misfit {best_misfit[k]:.0e})\n"
                     f"error 1–3 µm {e[1]:.1%}, 3–8 µm {e[2]:.1%}", fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)
    for ax in axes.flat[len(test):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("depth z [µm]", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("SELE [%]", fontsize=8)
    handles = [
        plt.Line2D([], [], color=_TRUTH, linewidth=1.6, linestyle="--", label="ground truth"),
        plt.Line2D([], [], color=_BEST, linewidth=2.0, label="walkers' best ELE fit"),
        plt.Rectangle((0, 0), 1, 1, color=_CLOUD, alpha=0.4,
                      label=f"5-95% of every parameter set fitting within {tol:.1%} (no network)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0 - 0.15 / fig.get_figheight()))
    fig.suptitle("Forward-model test set: what the ELE allows, found without the network",
                 fontsize=11, y=1.0 + 0.1 / fig.get_figheight())
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    walker_err, net_err = np.array(walker_err), np.array(net_err)
    zones = " ".join(f"{a:g}-{b:g} um".rjust(10) for a, b in _ZONES)
    net_best_misfit = draw_misfit.min(axis=1)
    return [f"forward-model test set ({len(test)} curves): SELE error of the best ELE fit, median",
            f"                         {zones}   ELE misfit",
            "  network's best draw    " + " ".join(f"{v:>10.1%}" for v in np.median(net_err, 0))
            + f"   {np.median(net_best_misfit):.0e}",
            "  walkers' best fit      " + " ".join(f"{v:>10.1%}" for v in np.median(walker_err, 0))
            + f"   {np.median(best_misfit):.0e}"]


def _summary_figure(ratio, net_zone, cloud_zone, fit_by_r, labels, tol, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    parts = ax.boxplot(ratio, tick_labels=QUANTITIES, whis=(10, 90), showfliers=False,
                       patch_artist=True)
    for box in parts["boxes"]:
        box.set(facecolor=_CLOUD, alpha=0.6)
    ax.axhline(1.0, color=_INK_MUTED, linestyle=":", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_ylabel("network σ / cloud σ")
    ax.set_title("Spread: 1 = as wide as the data allows", fontsize=10)
    ax.tick_params(axis="x", labelrotation=30)
    ax.grid(alpha=0.2, axis="y")

    ax = axes[1]
    x = np.arange(len(_ZONES))
    for offset, values, color, hatch, label in (
            (-0.2, net_zone, _NETWORK, "", "network's fitting draws"),
            (0.2, cloud_zone, _CLOUD, "//", "cloud (every fitting set)")):
        med = np.median(values, 0) * 100
        err = np.abs(np.percentile(values, [10, 90], axis=0) * 100 - med)
        ax.bar(x + offset, med, width=0.4, color=color, hatch=hatch, edgecolor="#333333",
               yerr=err, capsize=3, label=label)
    ax.set_xticks(x, [f"{a:g}–{b:g} µm" for a, b in _ZONES])
    ax.set_yscale("log")
    ax.set_ylabel("SELE 5–95% half-spread / truth [%]")
    ax.set_title(f"SELE ambiguity by depth, fits within {tol:.1%}\n(bars: median, whiskers: p10–p90)",
                 fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.2, axis="y")

    ax = axes[2]
    centres = np.arange(len(labels))
    ax.plot(centres, np.nanmedian(fit_by_r, 0) * 100, color=_BEST, marker="o", linewidth=1.8)
    ax.set_xticks(centres, labels)
    ax.set_xlabel("distance from the network's centre along its loose axes [its σ]")
    ax.set_ylabel(f"network draws fitting within {tol:.1%} [%]")
    ax.set_title("Curvature: a flat fitting set would give a flat line\n"
                 "(few fit at the centre: it sits inside the bend)", fontsize=10)
    ax.grid(alpha=0.2)

    fig.suptitle("Network against the walker cloud, on fresh simulator curves", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _landscape_figure(index, params, mean, cov, draws, draw_misfit, cloud, tol, z_cm, path):
    a, b = 0, 4    # doping and alpha_scale: both set how fast emitted light is reabsorbed
    truth_n = SPEC.to_normalized(params[None])[0]
    target = simulate_ele(params[None])[0]
    lo, hi = SPEC._bounds_in_transform_space()

    def to_log(n, k):
        return lo[k] + (np.asarray(n) + 1.0) * (hi[k] - lo[k]) / 2.0

    grid_n = 240
    ga, gb = np.meshgrid(np.linspace(-1, 1, grid_n), np.linspace(-1, 1, grid_n))
    grid = np.tile(truth_n, (grid_n * grid_n, 1))
    grid[:, a], grid[:, b] = ga.ravel(), gb.ravel()
    landscape = np.log10(_misfit(SPEC.from_normalized(grid), target)).reshape(grid_n, grid_n)
    fitting = draws[draw_misfit <= tol]
    decade = FuncFormatter(lambda v, _: f"$10^{{{v:g}}}$" if abs(v - round(v)) < 1e-6 else "")
    names = {0: "doping p0 [cm$^{-3}$]", 4: "alpha_scale [-]"}

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), gridspec_kw={"width_ratios": [1.1, 1, 1.15]})
    ax = axes[0]
    xa, xb = to_log(ga, a), to_log(gb, b)
    mesh = ax.pcolormesh(xa, xb, landscape, cmap="viridis", shading="auto", vmin=-4, vmax=0)
    ax.contour(xa, xb, landscape, levels=[np.log10(tol)], colors="white", linewidths=1.6)
    fig.colorbar(mesh, ax=ax, label="log$_{10}$ relative ELE misfit")
    ax.plot(to_log(truth_n[a], a), to_log(truth_n[b], b), "*", color="black", ms=15,
            mec="white", mew=1.2, label="truth")
    ax.plot(to_log(mean[a], a), to_log(mean[b], b), "D", color=_TRUTH, ms=8, mec="white",
            label="network centre")
    ax.plot([], [], color="white", label=f"{tol:.1%} contour")
    ax.set_title("A. Misfit landscape: a slice, other three\nparameters held at the truth",
                 fontsize=10)
    ax.legend(fontsize=8, loc="lower left", framealpha=0.85)

    ax = axes[1]
    ax.scatter(to_log(cloud[:, a], a), to_log(cloud[:, b], b), s=7, color=_BEST, alpha=0.6,
               marker="s", lw=0, label=f"cloud: every set fitting within {tol:.1%}")
    ax.scatter(to_log(fitting[:, a], a), to_log(fitting[:, b], b), s=22, facecolor="none",
               edgecolor=_TRUTH, marker="^", lw=0.9,
               label=f"network draws fitting within {tol:.1%} ({len(fitting)} of {len(draws)})")
    scale = np.array([(hi[a] - lo[a]) / 2.0, (hi[b] - lo[b]) / 2.0])
    c2 = cov[np.ix_([a, b], [a, b])] * np.outer(scale, scale)
    w, v = np.linalg.eigh(c2)
    radius = np.sqrt(chi2.ppf(0.9545, 2))
    ax.add_patch(Ellipse((to_log(mean[a], a), to_log(mean[b], b)), 2 * radius * np.sqrt(w[1]),
                         2 * radius * np.sqrt(w[0]),
                         angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])), fill=False,
                         color=_TRUTH, lw=1.8, ls="-.", label="network's 2σ region (projected)"))
    ax.plot(to_log(truth_n[a], a), to_log(truth_n[b], b), "*", color="black", ms=15,
            mec="white", mew=1.2, label="truth")
    ax.set_xlim(lo[a], hi[a])
    ax.set_ylim(lo[b], hi[b])
    ax.set_title("B. The same two parameters, all five free:\nwhat fits vs what the network claims",
                 fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.85)
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(decade)
        ax.yaxis.set_major_formatter(decade)
        ax.set_xticks(np.arange(np.ceil(lo[a]), hi[a] + 1e-9))
        ax.set_yticks(np.arange(np.ceil(lo[b]), hi[b] + 1e-9))
        ax.set_xlabel(names[a])
        ax.set_ylabel(names[b])

    ax = axes[2]
    z_um = z_cm / 1e-4
    truth = simulate_sele(params[None], z_cm)[0]
    cloud_sele = simulate_sele(SPEC.from_normalized(cloud), z_cm)
    low, high = np.percentile(cloud_sele, [5, 95], axis=0)
    ax.axvspan(0, 1.0, color="#999999", alpha=0.18, lw=0)
    ax.fill_between(z_um, low * 100, high * 100, color=_CLOUD, alpha=0.45, lw=0,
                    label="cloud, 5–95%")
    if len(fitting) >= _MIN_FITTING:
        net_low, net_high = np.percentile(
            simulate_sele(SPEC.from_normalized(fitting), z_cm), [5, 95], axis=0)
        ax.plot(z_um, net_low * 100, color=_TRUTH, ls="--", lw=1.6,
                label="network's fitting draws, 5–95%")
        ax.plot(z_um, net_high * 100, color=_TRUTH, ls="--", lw=1.6)
    ax.plot(z_um, truth * 100, color="black", lw=1.8, label="truth")
    ax.text(1.2, 0.03, "grey: where the light\ngenerates carriers", transform=ax.get_xaxis_transform(),
            fontsize=8, color=_INK_MUTED)
    ax.set_xlim(0, 30)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("depth z [µm]")
    ax.set_ylabel("SELE [%]")
    ax.set_title("C. The SELE behind those parameter sets", fontsize=10)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.85)
    ax.grid(alpha=0.2)

    fig.suptitle(f"One ELE (fresh curve {index}): every parameter set that reproduces it, "
                 "and what the network reports", fontsize=12)
    fig.text(0.5, -0.02, "A is a 2-D slice of a 5-D region, so it shows only part of it; "
             "B projects the full 5-D cloud onto the same two axes.", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replot", action="store_true",
                        help="redraw from the cached clouds instead of searching again")
    args = parser.parse_args()
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = _OUTPUT_DIR / "clouds.npz"
    if not args.replot:
        search(_OUTPUT_DIR)
    analyse(cache, _OUTPUT_DIR)


if __name__ == "__main__":
    main()
