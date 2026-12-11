"""Precompute the data behind the two interactive figure pages and build them.

Two standalone HTML pages, one per notebook figure:

* ``composition.html``: Section 3.4, the joint (GRB class x formation
  channel) share of R(z) and R(z) itself for the 20 models, on a redshift
  grid, with the BHNS classes also on a BH spin grid.
* ``mass_plane.html``: Section 2.3, Model A rate density on the mass plane on
  the same redshift grid, with the BHNS disk-mass contours and class shares
  on the spin grid.

Both are computed on each of the TNG50-1, TNG100-1 (fiducial) and TNG300-1
S(Z, z) tables.

Everything comes from the science path the notebook uses: the loaders with
failed CE dropped, the cold-stability cut at M_TOV, the TNG100-1 S(Z, z)
(and TNG50-1, TNG300-1) binned to the COMPAS grid, one simulation_star_forming_mass for every model,
and per_system_rate_weights (unsmoothed).  The script checks its z = 0 values
against the Section 3.4 cache and its rate sums against compute_merger_rate
before it writes anything.

    conda run -n grb-env python tools/build_interactive_figures.py

Writes the pages and their JSON to paper/interactive/ (gitignored).  The page
templates live next to this script in tools/interactive/; index.html there holds
both explorers as tabs.  ``--site DIR`` also copies the three pages, without the
JSON, into DIR with a .nojekyll file, ready to serve as a static site (for
example on GitHub Pages).  ``--pages-only`` rebuilds the pages from the
saved JSON.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import warnings

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import contourpy  # noqa: E402
from compas_python_utils.cosmic_integration import FastCosmicIntegration as fci  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

import grb_plot_style as ps  # noqa: E402
from grb_classification import (  # noqa: E402
    A_BH_FID,
    BNS_DISPLAY_CLASSES,
    BNS_NO_GRB,
    K_LS_CG26,
    K_PC_CG26,
    K_VL_CG26,
    MDISK_LONG,
    MDISK_SHORT,
    Q_LOW_CG26,
    bns_boundary_lines_chen_gottlieb,
    bns_display_classes,
    classify_bhns,
    foucart_disk_mass,
)
from grb_constants import COSMOLOGY, M_TOV  # noqa: E402
from grb_io import (  # noqa: E402
    ALL_MODEL_SUFFIXES,
    BROEKGAARDEN22_PAPER_II_GROUPS,
    BROEKGAARDEN22_PAPER_II_LETTERS,
    METALLICITY_GRID,
    OBSERVED_GW_EVENTS,
    filter_systems,
    load_bhns,
    load_bhns_with_channels,
    load_bns,
    load_bns_with_channels,
)
from grb_population import (  # noqa: E402
    FORMATION_CHANNEL_INPUTS,
    channel_class_crosstab,
    classify_formation_channels,
    cold_stable_bhns_mask,
    cold_stable_ns_mask,
)
from grb_rates import (  # noqa: E402
    LVK_GWTC5_LOCAL_RATES,
    Z_FIRST_SF_LEVINA26,
    compute_merger_rate,
    dPdlogZ_binned_to_grid,
    fine_metallicity_grid,
    per_system_rate_weights,
    simulation_star_forming_mass,
    tng_sfr_and_dPdlogZ,
)

DATA_DIR = os.path.join(_ROOT, "data")
OUT_DIR = os.path.join(_ROOT, "paper", "interactive")
TEMPLATE_DIR = os.path.join(_ROOT, "tools", "interactive")
SCAN_CACHE = os.path.join(_ROOT, "plots", "cache", "grid_scan_results.npz")

# Slider grids.  z stops at 6: past it the S(Z, z) table and the merger rate
# are both small and the shares rest on few systems.  Spin stops at 0.9, the
# top of the Foucart et al. (2018) calibration.
Z_GRID = np.round(np.arange(0.0, 6.0 + 1e-9, 0.2), 2)
SPIN_GRID = np.round(np.arange(0.0, 0.9 + 1e-9, 0.1), 2)
TNG_BOXES = ["TNG50-1", "TNG100-1", "TNG300-1"]
FID_BOX = "TNG100-1"
assert np.any(np.isclose(SPIN_GRID, A_BH_FID))

BNS_CLASS_KEYS = list(BNS_DISPLAY_CLASSES)
BHNS_CLASS_KEYS = ["lbGRB + red KN (BHNS disk)", "Faint lbGRB (BHNS)", "No GRB"]
CH_KEYS = [
    "I  Stable MT + CE",
    "II  Stable MT only",
    "III Single-core CE",
    "IV  Double-core CE",
    "V   Other",
]

# Row order of the Section 3.4 figure: Table 1 clusters, letter order inside each.
ROW_GROUPS = BROEKGAARDEN22_PAPER_II_GROUPS

# Plain-text versions of BROEKGAARDEN22_PAPER_II_LABELS for HTML.
MODEL_LABELS_TEXT = {
    "A": "fiducial",
    "B": "β = 0.25",
    "C": "β = 0.5",
    "D": "β = 0.75",
    "E": "unstable case BB",
    "F": "E + K",
    "G": "α_CE = 0.1",
    "H": "α_CE = 0.5",
    "I": "α_CE = 2",
    "J": "α_CE = 10",
    "K": "optimistic CE",
    "L": "rapid SN",
    "M": "m_NS,max = 2 M☉",
    "N": "m_NS,max = 3 M☉",
    "O": "no PISN",
    "P": "σ = 100 km/s",
    "Q": "σ = 30 km/s",
    "R": "v_k,BH = 0",
    "S": "f_WR = 0.1",
    "T": "f_WR = 5",
}

# Section 2.3 binning (grb_main.ipynb, Section 2.3 cell): 0.02 Msun NS cells
# ending at M_TOV, about 0.02 dex M_BH rows between 2.5 and 25 Msun.
NS_LO, BH_LO, BH_HI = 1.22, 2.5, 25.0
NS_BW = 0.02
DENSITY_FLOOR = 1.0  # Gpc^-3 yr^-1 Msun^-2, the Section 2.3 colour floor (display only)


def _path(kind: str, suffix: str) -> str:
    return os.path.join(DATA_DIR, f"COMPASCompactOutput_{kind}_{suffix}.h5")


def _rate_inputs(box: str):
    # Star formation from z = 14 over 0 < z < 14, as in the notebook figures
    # (Levina et al. 2026, v2, Sec. IV.1.1); the z = 0 check against the 3.4
    # cache below fails on any other grid.
    redshifts, _, times, t_first, _, _ = fci.calculate_redshift_related_params(
        max_redshift=Z_FIRST_SF_LEVINA26,
        redshift_step=0.01,
        z_first_SF=Z_FIRST_SF_LEVINA26,
        cosmology=COSMOLOGY,
    )
    z53 = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    met, p_draw = fine_metallicity_grid(float(METALLICITY_GRID[0]), float(METALLICITY_GRID[-1]))
    sfr, dp = tng_sfr_and_dPdlogZ(redshifts, met, box=box)
    dp = dPdlogZ_binned_to_grid(dp, met, z53, p_draw)
    n_formed = sfr / simulation_star_forming_mass(n_metallicities=z53.size)
    return redshifts, (redshifts, times, t_first, n_formed, p_draw, dp, met)


def _rates(fin, pop) -> np.ndarray:
    """Per-system rate weights, shape (n_z, n_systems)."""
    return np.stack(
        [
            per_system_rate_weights(z, *fin, pop["metallicity"], pop["delay_time"], pop["weights"])
            for z in Z_GRID
        ]
    )


def _shares(r: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Share of the rate per mask, shape (n_z, n_masks); NaN where R = 0."""
    tot = r.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (r @ masks.T.astype(float)) / tot[:, None]


def _ess(r: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return r.sum(-1) ** 2 / (r**2).sum(-1)


def _r(x, nd=4):
    """Round for JSON; NaN becomes null."""
    a = np.round(np.asarray(x, dtype=float), nd)
    return (
        [None if not np.isfinite(v) else float(v) for v in a.ravel()]
        if a.ndim == 1
        else [_r(row, nd) for row in a]
    )


def _bhns_class_masks(bhns, spin) -> np.ndarray:
    with warnings.catch_warnings():
        # Foucart Q > 7 extrapolation; its rate share is exported per model.
        warnings.simplefilter("ignore", UserWarning)
        c = classify_bhns(bhns["M_BH"], bhns["M_NS"], a_BH=float(spin))
    return np.stack([c[k] for k in BHNS_CLASS_KEYS])


def _joint(r: np.ndarray, m_cls: np.ndarray, m_ch: np.ndarray) -> np.ndarray:
    """Share of R(z) in each (class, channel) cell, shape (n_z, n_cls, n_ch)."""
    tot = r.sum(-1)
    j = np.einsum("zn,cn,hn->zch", r, m_cls.astype(float), m_ch.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return j / tot[:, None, None]


def _ess_masks(r: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Kish effective sample size of the rate weights inside each mask, (n_z, n_masks)."""
    mf = masks.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (r @ mf.T) ** 2 / ((r**2) @ mf.T)


def build_composition(fins: dict, redshifts) -> dict:
    cache = np.load(SCAN_CACHE, allow_pickle=False)
    cache_sfx = [str(s) for s in cache["suffixes"]]
    letter_to_sfx = {BROEKGAARDEN22_PAPER_II_LETTERS[s]: s for s in ALL_MODEL_SUFFIXES}
    i_fid = int(np.argmin(np.abs(SPIN_GRID - A_BH_FID)))
    models = []
    for group, letters in ROW_GROUPS.items():
        for letter in letters:
            s = letter_to_sfx[letter]
            bns = load_bns_with_channels(path=_path("BNS", s), expected_model=s)
            bhns = load_bhns_with_channels(path=_path("BHNS", s), expected_model=s)
            bns = filter_systems(bns, cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=M_TOV))
            bhns = filter_systems(
                bhns, cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV)
            )
            cb = bns_display_classes(bns["m1"], bns["m2"])
            m_cls_b = np.stack([cb[k] for k in BNS_CLASS_KEYS])
            chb = classify_formation_channels(**{k: bns[k] for k in FORMATION_CHANNEL_INPUTS})
            chh = classify_formation_channels(**{k: bhns[k] for k in FORMATION_CHANNEL_INPUTS})
            m_ch_b = np.stack([chb[k] for k in CH_KEYS])
            m_ch_h = np.stack([chh[k] for k in CH_KEYS])
            m_cls_h = [_bhns_class_masks(bhns, a) for a in SPIN_GRID]
            q7 = (bhns["M_BH"] / bhns["M_NS"] > 7.0)[None, :]
            k = cache_sfx.index(s)

            # Masks against the Section 3.4 scan: its formation-weighted
            # (channel x class) table, P(class | channel).
            xt = channel_class_crosstab(chb, cb, bns["weights"], normalise="channel").to_numpy()
            assert np.allclose(xt, cache["crosstab_bns"][k], equal_nan=True), (s, "crosstab")

            rec = {
                "suffix": s,
                "letter": letter,
                "group": group,
                "label": MODEL_LABELS_TEXT[letter],
            }
            for key in ("R_bns", "R_bhns", "J_bns", "J_bhns", "ess_bns", "ess_bhns", "q7_bhns"):
                rec[key] = {}
            for box in TNG_BOXES:
                rb, rh = _rates(fins[box], bns), _rates(fins[box], bhns)
                jb = _joint(rb, m_cls_b, m_ch_b)
                jh = np.stack([_joint(rh, m, m_ch_h) for m in m_cls_h])
                # Rate-weighted joint table against the library function at z = 0.
                xt0 = channel_class_crosstab(chb, cb, rb[0], normalise="total").to_numpy()
                assert np.allclose(jb[0].T, xt0, equal_nan=True), (s, box, "joint")
                rec["R_bns"][box] = _r(rb.sum(-1), 3)
                rec["R_bhns"][box] = _r(rh.sum(-1), 3)
                rec["J_bns"][box] = [_r(m) for m in jb]  # [z][class][channel]
                rec["J_bhns"][box] = [[_r(m) for m in js] for js in jh]  # [spin][z][class][channel]
                # Total, then per class: [z][1 + n_cls]; BHNS classes per spin.
                rec["ess_bns"][box] = _r(np.column_stack([_ess(rb), _ess_masks(rb, m_cls_b)]), 0)
                rec["ess_bhns"][box] = [
                    _r(np.column_stack([_ess(rh), _ess_masks(rh, m)]), 0) for m in m_cls_h
                ]
                rec["q7_bhns"][box] = _r(_shares(rh, q7)[:, 0])

                if box != FID_BOX:
                    continue
                # z = 0 must reproduce the Section 3.4 cache at the fiducial spin.
                checks = [
                    (rb[0].sum(), cache["R0_bns"][k]),
                    (rh[0].sum(), cache["R0_bhns"][k]),
                    (jb[0].sum(1), cache["r0frac_bns"][k]),
                    (jb[0].sum(0), cache["r0chfrac_bns"][k]),
                    (jh[i_fid, 0].sum(0), cache["r0chfrac_bhns"][k]),
                    (jh[i_fid, 0].sum(1), cache["r0frac_bhns"][k]),
                ]
                for got, want in checks:
                    assert np.allclose(got, want, rtol=1e-6, atol=1e-9), (s, got, want)
                print(
                    f"  {letter} ({s}): R_BNS(0) = {rb[0].sum():.1f}, R_BHNS(0) = {rh[0].sum():.1f}"
                )

            # The per-system sums must be the FCI rate at every grid z (one
            # model is enough: the code path is shared), on every box.
            if s == "A":
                iz = [int(np.argmin(np.abs(redshifts - z))) for z in Z_GRID]
                for box in TNG_BOXES:
                    for key, pop in (("R_bns", bns), ("R_bhns", bhns)):
                        big = compute_merger_rate(
                            *fins[box],
                            pop["metallicity"],
                            pop["delay_time"],
                            pop["weights"],
                            smooth_sigma=0,
                        )
                        assert np.allclose(rec[key][box], big[iz], rtol=1e-3, atol=1e-3), (
                            "FCI",
                            box,
                        )
            models.append(rec)
    cache.close()
    return {
        "z": Z_GRID.tolist(),
        "spin": SPIN_GRID.tolist(),
        "spin_fid": A_BH_FID,
        "boxes": TNG_BOXES,
        "box_fid": FID_BOX,
        "bns_classes": BNS_CLASS_KEYS,
        "bhns_classes": BHNS_CLASS_KEYS,
        "channels": CH_KEYS,
        "lvk": {
            "BNS": [LVK_GWTC5_LOCAL_RATES["BNS"]["R_lo"], LVK_GWTC5_LOCAL_RATES["BNS"]["R_hi"]],
            "NSBH": [LVK_GWTC5_LOCAL_RATES["NSBH"]["R_lo"], LVK_GWTC5_LOCAL_RATES["NSBH"]["R_hi"]],
        },
        "models": models,
    }


def _lines(level, x, y, f) -> list:
    """Contour polylines of f(x, y) at one level, rounded for JSON."""
    gen = contourpy.contour_generator(x, y, f, line_type="Separate")
    return [np.round(seg, 4).tolist() for seg in gen.lines(level) if len(seg) > 1]


def build_mass_plane(fins: dict) -> dict:
    bns = load_bns(path=_path("BNS", "A"), expected_model="A")
    bhns = load_bhns(path=_path("BHNS", "A"), expected_model="A")
    bns = filter_systems(bns, cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=M_TOV))
    bhns = filter_systems(bhns, cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV))
    rbs = {box: _rates(fins[box], bns) for box in TNG_BOXES}
    rhs = {box: _rates(fins[box], bhns) for box in TNG_BOXES}
    rb, rh = rbs[FID_BOX], rhs[FID_BOX]

    nb = int(np.ceil((M_TOV - NS_LO) / NS_BW))
    ns_edges = np.round(M_TOV - NS_BW * np.arange(nb, -1, -1), 10)
    n_bh = int(round(np.log10(BH_HI / BH_LO) / 0.02))
    bh_edges = np.geomspace(BH_LO, BH_HI, n_bh + 1)

    i, j = np.indices((nb, nb))
    area_bns = NS_BW**2 * np.where(i == j, 0.5, 1.0)
    area_bhns = np.outer(np.diff(ns_edges), np.diff(bh_edges))
    d_bns, d_bhns = [], []  # [box][z]
    for box in TNG_BOXES:
        db, dh = [], []
        for k in range(Z_GRID.size):
            h, _, _ = np.histogram2d(
                bns["m2"], bns["m1"], bins=[ns_edges, ns_edges], weights=rbs[box][k]
            )
            assert np.isclose(h.sum(), rbs[box][k].sum())
            db.append(np.where(j >= i, h / area_bns, 0.0))
            h, _, _ = np.histogram2d(
                bhns["M_NS"], bhns["M_BH"], bins=[ns_edges, bh_edges], weights=rhs[box][k]
            )
            dh.append(h / area_bhns)
        d_bns.append(db)
        d_bhns.append(dh)
    d_bns_a, d_bhns_a = np.array(d_bns), np.array(d_bhns)  # (box, z, x, y)

    # Sparse storage: the cells occupied on any box at any z, then log10
    # density per box and z.
    def _sparse(d):
        occ = np.argwhere((d > 0).any((0, 1)))
        vals = d[:, :, occ[:, 0], occ[:, 1]]
        with np.errstate(divide="ignore"):
            lg = np.where(vals > 0, np.log10(np.where(vals > 0, vals, 1.0)), np.nan)
        return occ.tolist(), {box: _r(lg[n], 3) for n, box in enumerate(TNG_BOXES)}

    cb = bns_display_classes(bns["m1"], bns["m2"])
    m_cls_b = np.stack([cb[k] for k in BNS_CLASS_KEYS])
    m_cls_h = [_bhns_class_masks(bhns, a) for a in SPIN_GRID]
    q7 = (bhns["M_BH"] / bhns["M_NS"] > 7.0)[None, :]

    # Disk-mass contours per spin on a (M_NS, log M_BH) grid, as Section 2.3 draws them.
    mns = np.linspace(0.9, 2.24, 250)
    mbh = np.geomspace(BH_LO, BH_HI, 600)
    mns_g, mbh_g = np.meshgrid(mns, mbh)
    contours = []
    for a in SPIN_GRID:
        disk = foucart_disk_mass(mbh_g, mns_g, a_BH=float(a))
        contours.append(
            {
                "onset": _lines(0.5, mns, mbh, (disk > 0).astype(float)),
                "short": _lines(MDISK_SHORT, mns, mbh, np.where(disk > 0, disk, 0.0)),
                "long": _lines(MDISK_LONG, mns, mbh, np.where(disk > 0, disk, 0.0)),
            }
        )

    m2 = np.linspace(NS_LO, 2.24, 500)
    bdy = bns_boundary_lines_chen_gottlieb(m2, m1_lim=(NS_LO, 2.24))
    bdy_out = {k: np.round(np.column_stack(v), 4).tolist() for k, v in bdy.items()}

    occ_b, lg_b = _sparse(d_bns_a)
    occ_h, lg_h = _sparse(d_bhns_a)
    ib = TNG_BOXES.index(FID_BOX)
    peak_b, peak_h = d_bns_a[ib, 0].max(), d_bhns_a[ib, 0].max()
    print(
        f"  mass plane z = 0: R_BNS = {rb[0].sum():.1f}, R_BHNS = {rh[0].sum():.1f}, "
        f"peak {peak_b:.3g} / {peak_h:.3g} per Msun^2"
    )
    return {
        "z": Z_GRID.tolist(),
        "spin": SPIN_GRID.tolist(),
        "spin_fid": A_BH_FID,
        "m_tov": M_TOV,
        "ns_edges": np.round(ns_edges, 4).tolist(),
        "bh_edges": np.round(bh_edges, 5).tolist(),
        "bns_cells": occ_b,
        "bns_logd": lg_b,
        "bhns_cells": occ_h,
        "bhns_logd": lg_h,
        "floor": DENSITY_FLOOR,
        "boxes": TNG_BOXES,
        "box_fid": FID_BOX,
        "R_bns": {b: _r(rbs[b].sum(-1), 3) for b in TNG_BOXES},
        "R_bhns": {b: _r(rhs[b].sum(-1), 3) for b in TNG_BOXES},
        "ess_bns": {b: _r(_ess(rbs[b]), 0) for b in TNG_BOXES},
        "ess_bhns": {b: _r(_ess(rhs[b]), 0) for b in TNG_BOXES},
        "bns_classes": BNS_CLASS_KEYS,
        "bhns_classes": BHNS_CLASS_KEYS,
        "cls_bns": {b: _r(_shares(rbs[b], m_cls_b)) for b in TNG_BOXES},
        "cls_bhns": {b: [_r(_shares(rhs[b], m)) for m in m_cls_h] for b in TNG_BOXES},
        "q7_bhns": {b: _r(_shares(rhs[b], q7)[:, 0]) for b in TNG_BOXES},
        "bns_lines": bdy_out,
        "bns_edges": {
            "VL": K_VL_CG26 * M_TOV,
            "LS": K_LS_CG26 * M_TOV,
            "PC": K_PC_CG26 * M_TOV,
            "k_vl": K_VL_CG26,
            "k_ls": K_LS_CG26,
            "k_pc": K_PC_CG26,
            "q": Q_LOW_CG26,
        },
        "mdisk": [MDISK_SHORT, MDISK_LONG],
        "bhns_contours": contours,
        "gw": [{"name": n, "m1": e["M1"], "m2": e["M2"]} for n, e in OBSERVED_GW_EVENTS.items()],
        "n_raw": [int(bns["m1"].size), int(bhns["M_BH"].size)],
    }


def palette() -> dict:
    cmap = ps.mass_plane_cmap()
    return {
        "cls": {
            "sbGRB + blue KN": ps.C_SB_BLUE,
            "lbGRB + red KN (HMNS)": ps.C_LB_HMNS,
            "lbGRB + red KN (disk)": ps.C_LB_DISK,
            BNS_NO_GRB: ps.C_NO_GRB,
            "lbGRB + red KN (BHNS disk)": ps.C_LB_DISK,
            "Faint lbGRB (BHNS)": ps.C_FAINT,
            "No GRB": ps.C_NO_GRB,
        },
        "ch": {k: ps.CHANNEL_PALETTE[k.split()[0]] for k in CH_KEYS},
        "gw": ps.C_OBS_GW,
        "guide": ps.C_GUIDE,
        "shade": ps.C_SHADE,
        "cmap": [to_hex(c) for c in cmap(np.linspace(0, 1, 64))],
    }


def _build_page(template: str, out: str, payload: dict) -> None:
    src = os.path.join(TEMPLATE_DIR, template)
    if not os.path.exists(src):
        print(f"  no template {template}; data only")
        return
    with open(src, encoding="utf-8") as f:
        html = f.read()
    blob = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    assert html.count("/*DATA*/null") == 1
    with open(os.path.join(OUT_DIR, out), "w", encoding="utf-8") as f:
        f.write(html.replace("/*DATA*/null", blob))
    print(f"  wrote {out} ({os.path.getsize(os.path.join(OUT_DIR, out)) / 1024:.0f} KiB)")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    fins = {}
    for box in TNG_BOXES:
        redshifts, fins[box] = _rate_inputs(box)
    pal = palette()
    data_path = os.path.join(OUT_DIR, "data.json")
    if "--pages-only" in sys.argv and os.path.exists(data_path):
        with open(data_path, encoding="utf-8") as f:
            cached = json.load(f)
        comp, mp = cached["composition"], cached["mass_plane"]
        # A cache written under an older row order is re-sorted, not recomputed.
        rank = {m: i for i, m in enumerate(sum(ROW_GROUPS.values(), []))}
        comp["models"].sort(key=lambda m: rank[m["letter"]])
    else:
        print("Mass plane (Model A):")
        mp = build_mass_plane(fins)
        print("Composition (20 models):")
        comp = build_composition(fins, redshifts)
        with open(data_path, "w", encoding="utf-8") as f:
            json.dump({"composition": comp, "mass_plane": mp}, f, separators=(",", ":"))
    # Lookback time to each grid z, for the slider readout.
    t_lb = [round(float(t), 3) for t in COSMOLOGY.lookback_time(Z_GRID).value]
    _build_page("composition.html", "composition.html", dict(comp, pal=pal, t_lb=t_lb))
    _build_page("mass_plane.html", "mass_plane.html", dict(mp, pal=pal, t_lb=t_lb))
    shutil.copyfile(os.path.join(TEMPLATE_DIR, "index.html"), os.path.join(OUT_DIR, "index.html"))
    if "--site" in sys.argv:
        site = os.path.join(_ROOT, sys.argv[sys.argv.index("--site") + 1])
        os.makedirs(site, exist_ok=True)
        for name in ("index.html", "composition.html", "mass_plane.html"):
            shutil.copyfile(os.path.join(OUT_DIR, name), os.path.join(site, name))
        open(os.path.join(site, ".nojekyll"), "w").close()
        print(f"  site written to {os.path.relpath(site, _ROOT)}/")


if __name__ == "__main__":
    main()
