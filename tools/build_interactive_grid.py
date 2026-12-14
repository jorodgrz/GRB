"""Precompute the rates behind the sliders of grb_main.ipynb, Section 6.

For each of the 20 models, on a grid of redshift, TNG table, equation of state
(``grb_classification.EOS_MODELS``) and BH spin:

* ``plots/cache/interactive_rates.npz``: the intrinsic rate of every GRB class
  and formation channel, BNS and BHNS, with the sbGRB rate at both ends of the 68
  percent interval of the lowest BNS edge and the BHNS rate outside the simulated
  range of the Foucart et al. (2018) fit;
* ``plots/cache/interactive_mass_plane.npz``: the rate density on the BNS and BHNS
  mass planes before the cold-stability cut.  Every M_TOV is a cell edge, so an
  EOS is a choice of cells.

Everything comes from the science path of the notebook: the loaders with failed CE
dropped, ``per_system_rate_weights`` on the binned S(Z, z) tables, one
``simulation_star_forming_mass`` for every model, and the classifiers.  At the
fiducial EOS the z = 0 rates must reproduce the Section 3.4 cache, and Model A's
sums must reproduce ``compute_merger_rate``, or nothing is written.

    conda run -n grb-env python tools/build_interactive_grid.py
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from compas_python_utils.cosmic_integration import FastCosmicIntegration as fci  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402

from grb_classification import (  # noqa: E402
    A_BH_FID,
    BNS_DISPLAY_CLASSES,
    EOS_FID,
    EOS_MODELS,
    K_CG26_SIGMA,
    K_VL_CG26,
    bns_display_classes,
    classify_bhns,
    eos_edges,
    ns_radius,
    outside_foucart18,
)
from grb_constants import COSMOLOGY  # noqa: E402
from grb_interactive import (  # noqa: E402
    COLUMNS,
    MASS_PLANE_CACHE,
    RATES_CACHE,
    interactive_cache_stamp,
    pack_log_density,
    unpack_log_density,
)
from grb_io import (  # noqa: E402
    ALL_MODEL_SUFFIXES,
    BROEKGAARDEN22_PAPER_II_LETTERS,
    METALLICITY_GRID,
    load_bhns_with_channels,
    load_bns_with_channels,
)
from grb_population import (  # noqa: E402
    FORMATION_CHANNEL_INPUTS,
    classify_formation_channels,
    cold_stable_bhns_mask,
    cold_stable_ns_mask,
)
from grb_rates import (  # noqa: E402
    Z_FIRST_SF_LEVINA26,
    compute_merger_rate,
    dPdlogZ_binned_to_grid,
    fine_metallicity_grid,
    per_system_rate_weights,
    simulation_star_forming_mass,
    tng_sfr_and_dPdlogZ,
)

SCAN_CACHE = os.path.join(_ROOT, "plots", "cache", "grid_scan_results.npz")

# z stops at 6: past it the rates are small and the shares rest on few systems.
# Spin stops at 0.9, the top of the Foucart et al. (2018) calibration.
Z_GRID = np.round(np.arange(0.0, 6.0 + 1e-9, 0.2), 2)
SPIN_GRID = np.round(np.arange(0.0, 0.9 + 1e-9, 0.1), 2)
BOXES = ["TNG50-1", "TNG100-1", "TNG300-1"]
I_FID_BOX = BOXES.index("TNG100-1")
I_FID_SPIN = int(np.argmin(np.abs(SPIN_GRID - A_BH_FID)))
I_FID_EOS = list(EOS_MODELS).index(EOS_FID)

BNS_KEYS = list(BNS_DISPLAY_CLASSES)
BHNS_KEYS = ["lbGRB + red KN (BHNS disk)", "Faint lbGRB (BHNS)", "No GRB"]
CH_KEYS = [
    "I  Stable MT + CE",
    "II  Stable MT only",
    "III Single-core CE",
    "IV  Double-core CE",
    "V   Other",
]

# Section 2.3 cells: 0.02 Msun in NS mass and about 0.02 dex in M_BH between 2.5 and
# 25 Msun.  Every M_TOV of the sweep is an extra edge (SLy's 2.05 splits a cell), so the
# cold-stability cut never runs through a cell.  The NS edges run from below the lightest
# NS of the grid (1.108 Msun, Model L) to the largest M_TOV.
M_TOVS = np.array(sorted({e["m_tov"] for e in EOS_MODELS.values()}))
_fine = np.union1d(np.round(np.arange(1.10, 2.5 - 1e-9, 0.02), 10), M_TOVS)
NS_EDGES = _fine[_fine <= M_TOVS[-1]]
# Model M (m_NS,max = 2 Msun) has BHs from 2.07 Msun, up to a quarter of its BHNS rate at
# high z, so the fine rows carry the M_BH axis down to the smallest M_TOV.
BH_EDGES = np.concatenate([_fine[_fine >= M_TOVS[0]], np.geomspace(2.5, 25.0, 51)])
for _eos in EOS_MODELS.values():
    assert np.isclose(NS_EDGES, _eos["m_tov"]).any(), _eos
    assert np.isclose(BH_EDGES, _eos["m_tov"]).any(), _eos


def rate_inputs(box: str):
    """FCI inputs on one TNG table, star formation from z = 14 as in the notebook."""
    redshifts, _, times, t_first, _, _ = fci.calculate_redshift_related_params(
        max_redshift=Z_FIRST_SF_LEVINA26,
        redshift_step=0.01,
        z_first_SF=Z_FIRST_SF_LEVINA26,
        cosmology=COSMOLOGY,
    )
    z53 = np.unique(METALLICITY_GRID)
    met, p_draw = fine_metallicity_grid(float(z53[0]), float(z53[-1]))
    sfr, dp = tng_sfr_and_dPdlogZ(redshifts, met, box=box)
    dp = dPdlogZ_binned_to_grid(dp, met, z53, p_draw)
    n_formed = sfr / simulation_star_forming_mass(n_metallicities=z53.size)
    return redshifts, times, t_first, n_formed, p_draw, dp, met


def system_rates(fin, pop) -> np.ndarray:
    """Rate of every system at every grid redshift, shape (n_systems, n_z)."""
    return np.stack(
        [
            per_system_rate_weights(z, *fin, pop["metallicity"], pop["delay_time"], pop["weights"])
            for z in Z_GRID
        ],
        axis=1,
    )


def index_of(masks: dict, keys: list[str]) -> np.ndarray:
    """Position in ``keys`` of the one mask each system is in."""
    stack = np.stack([masks[k] for k in keys])
    assert np.all(stack.sum(0) == 1), keys
    return stack.argmax(0)


def selector(index: np.ndarray, keep: np.ndarray, n: int) -> csr_matrix:
    """Matrix that sums per-system rates over the kept systems of each index."""
    on = np.flatnonzero(keep)
    return csr_matrix((np.ones(on.size), (index[on], on)), shape=(n, index.size))


def bns_selectors(bns, channel, own_edges: bool = False) -> list:
    """One selector per EOS: (class, channel) cells after the cut at its M_TOV."""
    out = []
    for name, eos in EOS_MODELS.items():
        keep = cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=eos["m_tov"])
        masks = bns_display_classes(
            bns["m1"], bns["m2"], m_tov=eos["m_tov"], **eos_edges(name, own_edges)
        )
        cls = index_of(masks, BNS_KEYS)
        out.append(selector(len(CH_KEYS) * cls + channel, keep, len(BNS_KEYS) * len(CH_KEYS)))
    return out


def sbgrb_edge_selectors(bns) -> list:
    """One selector per EOS: the sbGRB class with k_vl at the low and high end of its 68
    percent interval (Chen and Gottlieb 2026, Table 1), the other edges at their medians."""
    minus, plus = K_CG26_SIGMA["k_vl"]
    out = []
    for eos in EOS_MODELS.values():
        keep = cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=eos["m_tov"])
        ends = [
            bns_display_classes(bns["m1"], bns["m2"], m_tov=eos["m_tov"], k_vl=k)["sbGRB + blue KN"]
            for k in (K_VL_CG26 - minus, K_VL_CG26 + plus)
        ]
        out.append(csr_matrix(np.stack(ends) & keep, dtype=float))
    return out


def bhns_selectors(bhns, channel) -> tuple[list, list, list]:
    """Selectors per EOS and BH spin, the same for the classes of the systems outside the
    Foucart et al. (2018) simulations, and the cold-stable masks per EOS."""
    out, fits, keeps = [], [], []
    for eos in EOS_MODELS.values():
        keep = cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=eos["m_tov"])
        on = np.flatnonzero(keep)
        mbh, mns = bhns["M_BH"][on], bhns["M_NS"][on]
        radius = ns_radius(mns, R_1p4_km=eos["R_1p4_km"], M_TOV_local=eos["m_tov"])
        outside = np.zeros(keep.size, dtype=bool)
        outside[on] = outside_foucart18(mbh, mns, radius)
        row, fit_row = [], []
        for spin in SPIN_GRID:
            cls = np.zeros(keep.size, dtype=int)
            with warnings.catch_warnings():
                # Foucart Q > 7 extrapolation; the rate it touches is exported.
                warnings.simplefilter("ignore", UserWarning)
                masks = classify_bhns(mbh, mns, a_BH=float(spin), R_NS_km=radius)
            cls[on] = index_of(masks, BHNS_KEYS)
            row.append(selector(len(CH_KEYS) * cls + channel, keep, len(BHNS_KEYS) * len(CH_KEYS)))
            fit_row.append(selector(cls, outside, len(BHNS_KEYS)))
        out.append(row)
        fits.append(fit_row)
        keeps.append(keep)
    return out, fits, keeps


def effective_size(rates: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Kish effective sample size of the rate weights of the kept systems, per z."""
    r = rates[keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        return r.sum(0) ** 2 / (r**2).sum(0)


def ns_cell(mass) -> np.ndarray:
    """NS cell of each mass.  A mass equal to an M_TOV belongs to the cell below it, since
    the cold-stability cut keeps it."""
    at_limit = np.isin(mass, M_TOVS)
    return np.searchsorted(NS_EDGES, mass, side="right") - 1 - at_limit


def cell_selector(i, j, x_edges, y_edges):
    """Selector of the occupied mass-plane cells, their indices and areas, from the cell
    (i, j) of every system."""
    keep = (i >= 0) & (i < x_edges.size - 1) & (j >= 0) & (j < y_edges.size - 1)
    flat = np.where(keep, i * (y_edges.size - 1) + j, 0)
    used, index = np.unique(flat[keep], return_inverse=True)
    full = np.zeros(flat.size, dtype=int)
    full[keep] = index
    cells = np.column_stack(np.divmod(used, y_edges.size - 1))
    area = np.diff(x_edges)[cells[:, 0]] * np.diff(y_edges)[cells[:, 1]]
    return selector(full, keep, used.size), cells.astype(np.int16), area


def log_density(rate: np.ndarray, area: np.ndarray) -> np.ndarray:
    """log10 rate density per (z, cell), packed by ``grb_interactive.pack_log_density``."""
    with np.errstate(divide="ignore"):
        return pack_log_density(np.log10(rate / area[:, None]).T)


def check_fiducial(k: int, scan, rec: dict) -> None:
    """The fiducial TNG100-1, z = 0 rates against the Section 3.4 scan."""
    jb = rec["bns"][I_FID_EOS, I_FID_BOX, 0]
    jh = rec["bhns"][I_FID_EOS, I_FID_BOX, I_FID_SPIN, 0]
    for pop, j in (("bns", jb), ("bhns", jh)):
        total = scan[f"R0_{pop}"][k]
        for got, want in (
            (j.sum(), total),
            (j.sum(1), total * scan[f"r0frac_{pop}"][k]),
            (j.sum(0), total * scan[f"r0chfrac_{pop}"][k]),
        ):
            assert np.allclose(got, want, rtol=1e-6, atol=1e-9), (pop, got, want)
    for a, share in zip(scan["spin_grid"], scan["r0lb_spin"][k]):
        i = int(np.argmin(np.abs(SPIN_GRID - a)))
        got = rec["bhns"][I_FID_EOS, I_FID_BOX, i, 0, 0].sum()
        assert np.isclose(got, scan["R0_bhns"][k] * share, rtol=1e-6, atol=1e-9), a
    got = rec["sbgrb_kvl"][I_FID_EOS, I_FID_BOX, 0]
    want = scan["R0_bns"][k] * scan["r0sb_kvl"][k]
    assert np.allclose(np.sort(got), np.sort(want), rtol=1e-6, atol=1e-9), (got, want)


def main() -> None:
    fins = {box: rate_inputs(box) for box in BOXES}
    scan = np.load(SCAN_CACHE, allow_pickle=False)
    scan_suffixes = [str(s) for s in scan["suffixes"]]
    suffix_of = {BROEKGAARDEN22_PAPER_II_LETTERS[s]: s for s in ALL_MODEL_SUFFIXES}
    n_eos, n_box, n_spin, n_z = len(EOS_MODELS), len(BOXES), SPIN_GRID.size, Z_GRID.size
    n_ch = len(CH_KEYS)
    rows: list[dict] = []
    plane: dict[str, np.ndarray] = {}
    peak = -np.inf

    for letter in COLUMNS:
        s = suffix_of[letter]
        path = os.path.join(_ROOT, "data", "COMPASCompactOutput_{}_" + s + ".h5")
        bns = load_bns_with_channels(path=path.format("BNS"), expected_model=s)
        bhns = load_bhns_with_channels(path=path.format("BHNS"), expected_model=s)
        ch_b, ch_h = (
            index_of(classify_formation_channels(**{k: p[k] for k in FORMATION_CHANNEL_INPUTS}), CH_KEYS)
            for p in (bns, bhns)
        )  # fmt: skip
        sel_b = bns_selectors(bns, ch_b)
        sel_own = bns_selectors(bns, ch_b, own_edges=True)
        sel_edge = sbgrb_edge_selectors(bns)
        sel_h, sel_fit, keep_h = bhns_selectors(bhns, ch_h)
        keep_b = [
            cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=e["m_tov"]) for e in EOS_MODELS.values()
        ]
        cells_b, at_b, area_b = cell_selector(
            ns_cell(bns["m2"]), ns_cell(bns["m1"]), NS_EDGES, NS_EDGES
        )
        # The m1 = m2 diagonal cuts its cells in half.
        area_b = area_b * np.where(at_b[:, 0] == at_b[:, 1], 0.5, 1.0)
        cells_h, at_h, area_h = cell_selector(
            ns_cell(bhns["M_NS"]),
            np.searchsorted(BH_EDGES, bhns["M_BH"], side="right") - 1,
            NS_EDGES,
            BH_EDGES,
        )
        rec = {
            "bns": np.zeros((n_eos, n_box, n_z, len(BNS_KEYS), n_ch)),
            "bns_own": np.zeros((n_eos, n_box, n_z, len(BNS_KEYS), n_ch)),
            "bhns": np.zeros((n_eos, n_box, n_spin, n_z, len(BHNS_KEYS), n_ch)),
            "ess_bns": np.zeros((n_eos, n_box, n_z)),
            "ess_bhns": np.zeros((n_eos, n_box, n_z)),
            "sbgrb_kvl": np.zeros((n_eos, n_box, n_z, 2)),
            "bhns_extrap": np.zeros((n_eos, n_box, n_spin, n_z, len(BHNS_KEYS))),
        }
        dens_b, dens_h = [], []
        for b, box in enumerate(BOXES):
            rb, rh = system_rates(fins[box], bns), system_rates(fins[box], bhns)
            dens_b.append(log_density(cells_b @ rb, area_b))
            dens_h.append(log_density(cells_h @ rh, area_h))
            for e in range(n_eos):
                rec["bns"][e, b] = (sel_b[e] @ rb).T.reshape(n_z, len(BNS_KEYS), n_ch)
                rec["bns_own"][e, b] = (sel_own[e] @ rb).T.reshape(n_z, len(BNS_KEYS), n_ch)
                rec["ess_bns"][e, b] = effective_size(rb, keep_b[e])
                rec["ess_bhns"][e, b] = effective_size(rh, keep_h[e])
                for a in range(n_spin):
                    rec["bhns"][e, b, a] = (sel_h[e][a] @ rh).T.reshape(n_z, len(BHNS_KEYS), n_ch)
                    rec["bhns_extrap"][e, b, a] = (sel_fit[e][a] @ rh).T
                rec["sbgrb_kvl"][e, b] = (sel_edge[e] @ rb).T
            # The per-system sums must be the FCI rate at every grid z; one model is
            # enough, since the code path is shared.  Every EOS is checked.
            if letter == "A":
                iz = [int(np.argmin(np.abs(fins[box][0] - z))) for z in Z_GRID]
                for p, keeps, j in (
                    (bns, keep_b, rec["bns"]),
                    (bhns, keep_h, rec["bhns"][:, :, 0]),
                ):
                    for e, keep in enumerate(keeps):
                        big = compute_merger_rate(
                            *fins[box],
                            p["metallicity"][keep],
                            p["delay_time"][keep],
                            p["weights"][keep],
                            smooth_sigma=0,
                        )
                        assert np.allclose(j[e, b].sum((-1, -2)), big[iz], rtol=1e-6), (box, e)
        check_fiducial(scan_suffixes.index(s), scan, rec)
        rows.append(rec)
        for pop, at, dens in (("bns", at_b, dens_b), ("bhns", at_h, dens_h)):
            plane[f"{pop}_cells_{letter}"] = at
            plane[f"{pop}_logd_{letter}"] = np.stack(dens)  # (box, z, cell)
            peak = max(peak, float(unpack_log_density(np.stack(dens)).max()))
        r0 = [rec["bns"][e, I_FID_BOX, 0].sum() for e in range(n_eos)]
        print(
            f"  {letter} ({s}): R_BNS(0) per EOS "
            + ", ".join(f"{k} {v:.1f}" for k, v in zip(EOS_MODELS, r0)),
            flush=True,
        )
    scan.close()

    # Single precision (relative error under 1e-7) for everything a table quotes.
    axes = dict(
        letters=np.array(COLUMNS),
        z=Z_GRID,
        spin=SPIN_GRID,
        boxes=np.array(BOXES),
        eos=np.array(list(EOS_MODELS)),
        stamp=np.array(interactive_cache_stamp()),
    )
    for name, arrays in (
        (
            RATES_CACHE,
            dict(
                bns_classes=np.array(BNS_KEYS),
                bhns_classes=np.array(BHNS_KEYS),
                channels=np.array(CH_KEYS),
                **{k: np.stack([r[k] for r in rows]).astype(np.float32) for k in rows[0]},
            ),
        ),
        (
            MASS_PLANE_CACHE,
            dict(ns_edges=NS_EDGES, bh_edges=BH_EDGES, log_peak=np.array(peak), **plane),
        ),
    ):
        path = os.path.join(_ROOT, name)
        np.savez_compressed(path, **axes, **arrays)
        print(f"  wrote {name} ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
