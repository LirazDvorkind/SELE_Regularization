"""The best parameter set in each separate piece of each walker cloud, beside the truth.

    python -m src.regularization.parametric_model.standalones.cloud_minima

Reads the clouds cached by ``check_ambiguity.py``. Every walker there already fits its ELE
within the cloud tolerance, so each is a valid answer as far as the data goes. A walker is a
local minimum when its ELE misfit is below that of its ``NEIGHBOURS`` nearest walkers. Walkers
are linked to those same neighbours, and local minima that fall in one connected piece of the
cloud collapse to that piece's global minimum: one candidate per piece, often just one.
Uses only the cloud's walkers, so no new simulations beyond their misfits.

Writes ``cloud_minima.csv`` and ``cloud_minima.txt`` to ``results/parametric_model/ambiguity/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from tqdm import tqdm

from src.forward_model.analytic_ele import simulate_ele
from src.forward_model.ele import mesh_and_operator
from src.forward_model.parameters import PARAMETER_SPEC as SPEC
from src.forward_model.sele_simulator import effective_lifetime, simulate_sele
from src.regularization.parametric_model.standalones.check_ambiguity import _misfit
from src.test_set.loader import load_forward_model_set

_DIR = Path(__file__).resolve().parents[4] / "results" / "parametric_model" / "ambiguity"
NEIGHBOURS = 10
_SELE_DEPTH_UM = 30.0
_COLUMNS = ("curve", "candidate", "walkers", "local minima merged", "p0 [cm^-3]", "D [cm^2/s]",
            "S [cm/s]", "tau [s]", "alpha_scale [-]", "Ln [um]", "ELE misfit [%]",
            "param err [decades]", "SELE dev 0-30um [%]")


def _diffusion_length_um(params):
    p0, d, _, tau, _ = np.atleast_2d(params).T
    return np.sqrt(d * effective_lifetime(p0, tau)) / 1e-4


def _pieces(cloud, misfit):
    """Per connected piece of the neighbour graph: its best walker, size and local-minimum count."""
    _, nb = cKDTree(cloud).query(cloud, NEIGHBOURS + 1)
    nb = nb[:, 1:]
    local_min = misfit < misfit[nb].min(axis=1)
    rows = np.repeat(np.arange(len(cloud)), NEIGHBOURS)
    graph = coo_matrix((np.ones(rows.size), (rows, nb.ravel())), shape=(len(cloud),) * 2)
    _, label = connected_components(graph, directed=False)
    out = []
    for piece in np.unique(label):
        members = np.flatnonzero(label == piece)
        out.append((int(members[np.argmin(misfit[members])]), len(members),
                    int(local_min[members].sum())))
    return sorted(out, key=lambda p: misfit[p[0]])


def main() -> None:
    data = np.load(_DIR / "clouds.npz")
    tol = float(data["tolerance"])
    test = {c.curve_id: c for c in load_forward_model_set()}
    test_ids = [str(t) for t in data["test_ids"]]
    names = [f"random_{i:02d}" for i in range(len(data["random_params"]))] + test_ids
    truths = np.vstack([data["random_params"], [test[t].true_params for t in test_ids]])
    targets = np.vstack([simulate_ele(data["random_params"]), [test[t].ele for t in test_ids]])
    z_cm, _ = mesh_and_operator(500)
    depth = z_cm / 1e-4 <= _SELE_DEPTH_UM

    rows = []
    for i in tqdm(range(len(names)), desc="curves"):
        cloud = data["particles"][i]
        misfit = _misfit(SPEC.from_normalized(cloud), targets[i])
        pieces = _pieces(cloud, misfit)

        chosen = [p[0] for p in pieces]
        params = np.vstack([truths[i], SPEC.from_normalized(cloud[chosen])])
        fits = np.concatenate([_misfit(truths[i][None], targets[i]), misfit[chosen]])
        param_err = np.sqrt(np.mean(np.log10(params / truths[i]) ** 2, axis=1))
        sele = simulate_sele(params, z_cm)
        dev = (np.linalg.norm(sele[:, depth] - sele[0, depth], axis=1)
               / np.linalg.norm(sele[0, depth]))
        ln = _diffusion_length_um(params)
        info = [("truth", "", "")] + [(f"piece {k + 1}", n, m) for k, (_, n, m) in enumerate(pieces)]
        for k, (label, n, m) in enumerate(info):
            rows.append((names[i], label, n, m, *params[k], ln[k], 100 * fits[k],
                         param_err[k], 100 * dev[k]))

    with open(_DIR / "cloud_minima.csv", "w", encoding="utf-8") as f:
        f.write(",".join(_COLUMNS) + "\n")
        for r in rows:
            f.write(",".join([r[0], r[1], str(r[2]), str(r[3])] + [f"{v:.5g}" for v in r[4:]])
                    + "\n")

    header = (f"{'candidate':<10}{'walkers':>8}{'minima':>7}{'p0 [cm^-3]':>12}{'D [cm2/s]':>11}"
              f"{'S [cm/s]':>11}{'tau [s]':>11}{'alpha_sc':>10}{'Ln [um]':>9}{'ELE err%':>10}"
              f"{'par err dec':>12}{'SELE dev%':>11}")
    with open(_DIR / "cloud_minima.txt", "w", encoding="utf-8") as f:
        f.write(f"Every walker fits its ELE within {tol:.1%} (relative L2). One row per connected "
                f"piece of the cloud ({NEIGHBOURS}-nearest-neighbour graph): its best walker.\n"
                "minima: local ELE minima in that piece, merged into it. par err: RMS over the five "
                "parameters of |log10(value/true)|, in decades.\n"
                f"SELE dev: relative L2 distance from the true SELE over 0-{_SELE_DEPTH_UM:.0f} um.\n")
        for name in names:
            f.write(f"\n{name}\n{header}\n")
            for r in (r for r in rows if r[0] == name):
                f.write(f"{r[1]:<10}{r[2]!s:>8}{r[3]!s:>7}{r[4]:>12.3e}{r[5]:>11.3g}{r[6]:>11.3e}"
                        f"{r[7]:>11.3e}{r[8]:>10.3g}{r[9]:>9.3g}{r[10]:>10.4f}{r[11]:>12.3f}"
                        f"{r[12]:>11.2f}\n")
    print(f"wrote {_DIR / 'cloud_minima.csv'} and .txt")


if __name__ == "__main__":
    main()
