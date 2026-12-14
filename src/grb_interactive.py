"""Section 6: the Section 3.4 and 2.3 figures with sliders, inside the notebook.

``tools/build_interactive_grid.py`` precomputes the rates of the 20 models on a grid of
redshift, TNG table, equation of state and BH spin with the loaders, cuts, classes and
rate code of the notebook, and writes them to ``RATES_CACHE`` and ``MASS_PLANE_CACHE``.
This module reads those files and redraws the figure for each position of the controls,
so moving a slider needs no COMPAS file.

``rate_explorer`` draws with ``grb_plot_style.draw_model_rate_figure``, the function
behind the Section 3.4 figure, and ``mass_plane_explorer`` follows the Section 2.3 cell.
"""

from __future__ import annotations

import io
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from grb_classification import (
    A_BH_FID,
    BNS_NO_GRB,
    BNS_SCHEME_DEFAULT,
    EOS_FID,
    EOS_INTERVALS_95,
    EOS_LAMBDA_1P4,
    EOS_MODELS,
    EOS_OWN_EDGES,
    FOUCART18_C_NS,
    FOUCART18_Q,
    K_CG26_SIGMA,
    K_LS_CG26,
    K_PC_CG26,
    K_VL_CG26,
    LAMBDA_1P4_ABBOTT18,
    M_TOV_ROMANI26,
    MDISK_LONG,
    MDISK_SHORT,
    Q_LOW_CG26,
    bns_boundary_lines_chen_gottlieb,
    eos_edges,
    eos_outside_95,
    foucart_disk_mass,
    ns_radius,
)
from grb_constants import COSMOLOGY
from grb_io import (
    BROEKGAARDEN22_PAPER_II_GROUPS,
    BROEKGAARDEN22_PAPER_II_LABELS,
    LOADER_SELECTION,
    OBSERVED_GW_EVENTS,
)
from grb_plot_style import (
    C_BACKGROUND,
    C_BOX_EDGE,
    C_FAINT,
    C_GUIDE,
    C_INK,
    C_LB_DISK,
    C_LB_HMNS,
    C_NO_GRB,
    C_OBS_GW,
    C_SB_BLUE,
    C_SHADE,
    C_TEXT,
    draw_model_rate_figure,
    mass_plane_cmap,
)
from grb_population import BROEKGAARDEN21_CHANNEL_CODE
from grb_rates import (
    LVK_GWTC5_LOCAL_RATES,
    PRACCHIA_SALAFIA_2026_ELF_POWERLAW,
    PRACCHIA_SALAFIA_2026_QUSJ_LOGNORMAL,
    Z_FIRST_SF_LEVINA26,
    cao26_interval,
    simulation_star_forming_mass,
)

RATES_CACHE = "plots/cache/interactive_rates.npz"
MASS_PLANE_CACHE = "plots/cache/interactive_mass_plane.npz"
REBUILD_COMMAND = "conda run -n grb-env python tools/build_interactive_grid.py"

COLUMNS = [m for members in BROEKGAARDEN22_PAPER_II_GROUPS.values() for m in members]

# One axis for every position of the controls, so the markers move and the axis does
# not.  BNS as in Section 3.4; BHNS reaches 1.5e3 (Model Q near z = 1, TNG50-1, DD2).
RATE_YMAX = {"BNS": 5e3, "BHNS": 2e3}

# Colour floor of the Section 2.3 map [Gpc^-3 yr^-1 Msun^-2]; CODE HEURISTIC, display only.
DENSITY_FLOOR = 1.0

# Kish effective sample size under which the readout flags a model; CODE HEURISTIC.
N_EFF_MIN = 50.0

# Class label, the classifier keys it sums, colour.  The first entries are the stars of
# the Section 3.4 figure; the rest are drawn only when picked.
CLASS_STARS: dict[str, dict[str, tuple[tuple[str, ...], str]]] = {
    "BNS": {
        "sbGRB": (("sbGRB + blue KN",), C_SB_BLUE),
        "lbGRB (HMNS + disk)": (("lbGRB + red KN (HMNS)", "lbGRB + red KN (disk)"), C_LB_HMNS),
    },
    "BHNS": {"lbGRB (disk)": (("lbGRB + red KN (BHNS disk)",), C_LB_DISK)},
}
CLASS_PICKS: dict[str, dict[str, tuple[tuple[str, ...], str]]] = {
    "BNS": {**CLASS_STARS["BNS"], "No/faint GRB": ((BNS_NO_GRB,), C_NO_GRB)},
    "BHNS": {
        **CLASS_STARS["BHNS"],
        "Faint lbGRB": (("Faint lbGRB (BHNS)",), C_FAINT),
        "No GRB": (("No GRB",), C_NO_GRB),
    },
}
ALL_MERGERS = "all mergers"
# BROEKGAARDEN22_PAPER_II_LABELS without the TeX, for the dropdowns.
MODEL_NAMES = {
    "A": "fiducial",
    "B": "\u03b2 = 0.25",
    "C": "\u03b2 = 0.5",
    "D": "\u03b2 = 0.75",
    "E": "unstable case BB",
    "F": "E + K",
    "G": "\u03b1_CE = 0.1",
    "H": "\u03b1_CE = 0.5",
    "I": "\u03b1_CE = 2",
    "J": "\u03b1_CE = 10",
    "K": "optimistic CE",
    "L": "rapid SN",
    "M": "m_NS = 2 M\u2609",
    "N": "m_NS = 3 M\u2609",
    "O": "no PISN",
    "P": "\u03c3 = 100 km/s",
    "Q": "\u03c3 = 30 km/s",
    "R": "v_k,BH = 0",
    "S": "f_WR = 0.1",
    "T": "f_WR = 5",
}


def interactive_cache_stamp() -> str:
    """Everything the precomputed grid depends on, as one string.

    The physics values are written out, so changing a threshold, ``M_TOV`` or the
    normalisation in ``src/`` makes the cache stale instead of silently wrong.
    """
    return "|".join(
        [
            f"M_SF={simulation_star_forming_mass(n_metallicities=53):.6g}",
            f"zSF={Z_FIRST_SF_LEVINA26:g}",
            LOADER_SELECTION,
            "NS<=M_TOV<BH",
            *(f"{k}: {e['m_tov']:g},{e['R_1p4_km']:g}" for k, e in EOS_MODELS.items()),
            *(
                f"own {k}: {','.join(f'{v:g}' for v in e.values())}"
                for k, e in EOS_OWN_EDGES.items()
            ),
            f"{BNS_SCHEME_DEFAULT} k={K_VL_CG26:g},{K_LS_CG26:g},{K_PC_CG26:g} q={Q_LOW_CG26:g}",
            "k_vl -{:g} +{:g}".format(*K_CG26_SIGMA["k_vl"]),
            f"a_BH={A_BH_FID:g} Mdisk={MDISK_SHORT:g},{MDISK_LONG:g}",
            "Foucart18 Q={:g},{:g} C={:g},{:g}".format(*FOUCART18_Q, *FOUCART18_C_NS),
            BROEKGAARDEN21_CHANNEL_CODE,
        ]
    )


def _read(path: str) -> dict[str, Any]:
    """Open a precomputed file; refuse one written under other physics values."""
    try:
        f = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        raise FileNotFoundError(f"{path} is missing; write it with: {REBUILD_COMMAND}") from None
    if str(f["stamp"]) != interactive_cache_stamp():
        raise ValueError(
            f"{path} was written with other physics values; rebuild it with: {REBUILD_COMMAND}\n"
            f"  file: {f['stamp']}\n  code: {interactive_cache_stamp()}"
        )
    if [str(v) for v in f["letters"]] != COLUMNS or [str(v) for v in f["eos"]] != list(EOS_MODELS):
        raise ValueError(f"{path} lists the models or the EOSs in another order")
    out = {k: f[k] for k in f.files}
    return out | {k: [str(v) for v in f[k]] for k in ("letters", "boxes", "eos")}


def load_interactive_grid(
    rates: str = RATES_CACHE, mass_plane: str = MASS_PLANE_CACHE
) -> dict[str, Any]:
    """The precomputed grid of Section 6.

    ``bns`` holds the rates as (model, EOS, box, z, class, channel) with the Chen and
    Gottlieb (2026) edges, ``bns_own`` the same with ``EOS_OWN_EDGES``, and ``bhns`` as
    (model, EOS, box, spin, z, class, channel), after the cold-stability cut at the M_TOV
    of the EOS.  ``sbgrb_kvl`` is the sbGRB rate at the two ends of the 68 percent interval
    of the lowest default edge, and ``bhns_extrap`` the BHNS rate per class outside the
    Foucart et al. (2018) simulations.  ``bns_logd_<letter>`` holds the mass-plane densities before that cut.
    """
    grid = _read(rates) | _read(mass_plane)
    for k in ("bns_classes", "bhns_classes", "channels"):
        grid[k] = [str(v) for v in grid[k]]
    return grid


# Densities are stored as 16-bit steps of log10, code 0 for an empty cell: the range covers
# 1e-4 to 3e6 and rounding changes a cell by under 0.02 percent.  Half-precision floats
# take the same space and round the densest cell by up to 0.45 percent.
_LOGD_MIN, _LOGD_STEP = -4.0, 1.6e-4


def pack_log_density(logd: np.ndarray) -> np.ndarray:
    """log10 density as 16-bit codes; anything under the range counts as empty."""
    code = np.where(logd >= _LOGD_MIN, (np.maximum(logd, _LOGD_MIN) - _LOGD_MIN) / _LOGD_STEP, -1)
    code = np.round(code) + 1
    if code.max(initial=0) > np.iinfo(np.uint16).max:
        raise ValueError(f"log10 density {logd.max():.2f} is over the packed range")
    return code.astype(np.uint16)


def unpack_log_density(code: np.ndarray) -> np.ndarray:
    """Inverse of ``pack_log_density``; an empty cell is -inf."""
    return np.where(code > 0, _LOGD_MIN + (code.astype(float) - 1) * _LOGD_STEP, -np.inf)


@dataclass(frozen=True)
class Position:
    """Where the controls stand, as indices into the grid."""

    z: int
    spin: int
    box: int
    eos: int
    own_edges: bool = False


def position(
    grid: dict,
    z: float = 0.0,
    spin: float = A_BH_FID,
    box: str = "TNG100-1",
    eos: str = EOS_FID,
    own_edges: bool = False,
) -> Position:
    """The grid position of physical values; the defaults are those of Sections 2.3 and 3.4."""
    iz, ispin = (int(np.argmin(np.abs(grid[k] - v))) for k, v in (("z", z), ("spin", spin)))
    if not (np.isclose(grid["z"][iz], z) and np.isclose(grid["spin"][ispin], spin)):
        raise ValueError(f"z = {z} or spin = {spin} is not on the grid")
    return Position(iz, ispin, grid["boxes"].index(box), grid["eos"].index(eos), own_edges)


def class_rates(grid: dict, at: Position) -> dict[str, np.ndarray]:
    """(model, class, channel) rates of both populations at one position."""
    return {
        "BNS": grid["bns_own" if at.own_edges else "bns"][:, at.eos, at.box, at.z].astype(float),
        "BHNS": grid["bhns"][:, at.eos, at.box, at.spin, at.z].astype(float),
    }


def local_rate_bands() -> tuple[dict, dict]:
    """The z = 0 reference intervals of Section 3.4: LVK per panel, PS26 short GRBs.

    LVK 2026 (GWTC-5.0) Table 2, bottom row, and Pracchia and Salafia (2026, v2)
    Table 2, ELF with a power-law DTD and QUSJ with a log-normal DTD, 90 percent.
    """
    lvk = {
        pop: (LVK_GWTC5_LOCAL_RATES[k]["R_lo"], LVK_GWTC5_LOCAL_RATES[k]["R_hi"])
        for pop, k in (("BNS", "BNS"), ("BHNS", "NSBH"))
    }
    ps26 = {
        name: (
            10.0 ** (row["log10_R0"] - row["log10_R0_minus90"]),
            10.0 ** (row["log10_R0"] + row["log10_R0_plus90"]),
        )
        for name, row in (
            ("no jet angle", PRACCHIA_SALAFIA_2026_ELF_POWERLAW),
            ("structured jet", PRACCHIA_SALAFIA_2026_QUSJ_LOGNORMAL),
        )
    }
    return lvk, ps26


def _z_text(grid: dict, at: Position) -> str:
    """Redshift for an axis label: "0" as in Sections 2.3 and 3.4, else one decimal."""
    return "0" if grid["z"][at.z] == 0.0 else f"{grid['z'][at.z]:.1f}"


# ---------------------------------------------------------------- 6.1 rates per model
def rate_panels(grid: dict, at: Position, pick: dict[str, str]) -> dict:
    """The two panels of ``draw_model_rate_figure`` at one position of the controls.

    ``pick`` names, per population, the class whose formation channels the dots show,
    or ``ALL_MERGERS``.  A picked class that has no star in Section 3.4 gets one.
    """
    panels = {}
    for pop, rate in class_rates(grid, at).items():
        keys = grid[f"{pop.lower()}_classes"]
        chosen = pick[pop]
        stars = dict(CLASS_STARS[pop])
        if chosen != ALL_MERGERS:
            stars[chosen] = CLASS_PICKS[pop][chosen]
        members = keys if chosen == ALL_MERGERS else CLASS_PICKS[pop][chosen][0]
        dots = rate[:, [keys.index(k) for k in members]].sum(1)
        panels[pop] = {
            "total": rate.sum((1, 2)),
            "classes": {
                label: (rate[:, [keys.index(k) for k in summed]].sum((1, 2)), colour)
                for label, (summed, colour) in stars.items()
            },
            "channels": {c: dots[:, j] for j, c in enumerate(grid["channels"])},
        }
        if chosen != ALL_MERGERS:
            panels[pop]["tag"] = f"{pop}, channels of {chosen}"
    return panels


def rate_figure(grid: dict, at: Position, pick: dict[str, str]) -> Figure:
    """The Section 3.4 figure at one position of the controls."""
    local = grid["z"][at.z] == 0.0
    lvk, ps26 = local_rate_bands() if local else (None, None)
    fig = Figure(figsize=(7.0, 6.05))
    FigureCanvasAgg(fig)
    draw_model_rate_figure(
        fig,
        rate_panels(grid, at, pick),
        BROEKGAARDEN22_PAPER_II_GROUPS,
        BROEKGAARDEN22_PAPER_II_LABELS,
        RATE_YMAX,
        epoch=f"z{{=}}{_z_text(grid, at)}",
        lvk=lvk,
        ps26=ps26,
        cao26=cao26_interval() if local else None,
    )
    return fig


# ---------------------------------------------------------------- 6.2 mass plane
def mass_plane_cells(
    grid: dict, at: Position, model: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Cells (i_NS, j) and log10 density of one model after the cut of the chosen EOS.

    Every M_TOV is a cell edge on both axes, so the cut (NS at or below it, BH above it)
    keeps or drops whole cells.
    """
    ns, m_tov = grid["ns_edges"], EOS_MODELS[grid["eos"][at.eos]]["m_tov"]
    ns_kept = ns[1:] < m_tov + 1e-9
    bh_kept = grid["bh_edges"][:-1] > m_tov - 1e-9
    out = {}
    for pop in ("bns", "bhns"):
        cells = grid[f"{pop}_cells_{model}"]
        keep = ns_kept[cells[:, 0]] & (ns_kept if pop == "bns" else bh_kept)[cells[:, 1]]
        logd = unpack_log_density(grid[f"{pop}_logd_{model}"][at.box, at.z])
        out[pop] = (cells[keep], logd[keep])
    return out


def mass_plane_figure(grid: dict, at: Position, model: str) -> Figure:
    """The Section 2.3 mass plane of one model at one position of the controls."""
    import matplotlib.patheffects as pe
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, MultipleLocator, NullFormatter, ScalarFormatter

    lw, dotted, dashed, dashdot = 1.2, ":", "--", "-."
    casing = [pe.Stroke(linewidth=lw + 0.4, foreground=C_INK), pe.Normal()]
    ns, bh = grid["ns_edges"], grid["bh_edges"]
    spin = float(grid["spin"][at.spin])
    eos = EOS_MODELS[grid["eos"][at.eos]]
    m_tov = eos["m_tov"]
    k = eos_edges(grid["eos"][at.eos], at.own_edges)
    planes = mass_plane_cells(grid, at, model)
    # Section 2.3 pads the NS range (1.26 Msun to M_TOV) by 0.04 Msun.  Model L, the
    # rapid engine, has lighter NSs, so its axis starts lower.
    lightest = min(ns[cells[:, 0]].min() for cells, _ in planes.values())
    ns_lim = (min(1.22, lightest - 0.04), m_tov + 0.04)
    # M_BH from 2.5 Msun as in Section 2.3, or from the lightest BH of Model M.
    bh_lim = (min(2.5, bh[planes["bhns"][0][:, 1]].min()), bh[-1])
    # One colour scale for every model and every position of the controls.
    norm = LogNorm(vmin=DENSITY_FLOOR, vmax=10.0 ** float(grid["log_peak"]))

    fig = Figure(figsize=(7.0, 4.0))
    FigureCanvasAgg(fig)
    ax_b = fig.add_axes((0.08, 0.11, 0.41, 0.7175))
    ax_h = fig.add_axes((0.575, 0.11, 0.41, 0.7175))
    cax = fig.add_axes((0.08, 0.865, 0.905, 0.03))
    for ax, pop, y in ((ax_b, "bns", ns), (ax_h, "bhns", bh)):
        density = np.zeros((ns.size - 1, y.size - 1))
        cells, logd = planes[pop]
        density[cells[:, 0], cells[:, 1]] = 10.0**logd
        mesh = ax.pcolormesh(
            ns, y, np.ma.masked_where(density <= 0, density).T, cmap=mass_plane_cmap(),
            norm=norm, shading="flat", zorder=2,
        )  # fmt: skip
        ax.set_xlim(*ns_lim)
        ax.xaxis.set_minor_locator(MultipleLocator(0.1))
        ax.set_axisbelow(False)
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    cbar.set_label(
        rf"$\mathcal{{R}}(z={_z_text(grid, at)})$ density (Gpc$^{{-3}}$ yr$^{{-1}}$ $M_\odot^{{-2}}$)"
    )

    def edge(colour, ls, label):
        return Line2D([], [], color=colour, lw=lw, ls=ls, path_effects=casing, label=label)

    # (a) BNS: class edges as multiples of the M_TOV of the EOS.
    lines = bns_boundary_lines_chen_gottlieb(
        np.linspace(*ns_lim, 500), m_tov=m_tov, m1_lim=ns_lim, **k
    )
    for key, colour, ls in (
        ("VL", C_NO_GRB, dotted),
        ("LS", C_SB_BLUE, dashdot),
        ("PC", C_LB_HMNS, dashed),
        ("q", C_NO_GRB, dotted),
    ):
        ax_b.plot(*lines[key], color=colour, lw=lw, ls=ls, path_effects=casing, zorder=4)
    star: dict[str, Any] = dict(
        marker="*", ms=7.5, mfc=C_OBS_GW, mec=C_INK, mew=0.5, ls="none", zorder=14
    )
    events: dict[str, Any] = OBSERVED_GW_EVENTS
    for name, ev in events.items():
        ax_b.plot(ev["M2"], ev["M1"], **star)
        ax_b.annotate(
            name, xy=(ev["M2"], ev["M1"]), xytext=(ev["M1"] + 0.04, ev["M1"]), ha="left",
            va="center", fontsize=7, color=C_TEXT, zorder=12,
            arrowprops=dict(arrowstyle="-", color=C_GUIDE, lw=0.6, shrinkA=2, shrinkB=2),
        )  # fmt: skip
    ax_b.set_ylim(*ns_lim)
    ax_b.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax_b.set_xlabel(r"$M_2\ (M_\odot)$  (lighter)")
    ax_b.set_ylabel(r"$M_1\ (M_\odot)$  (heavier)")

    def k_label(edge_k):
        return rf"${edge_k:g}\,M_{{\mathrm{{TOV}}}} = {edge_k * m_tov:.2f}\,M_\odot$"

    handles_b = [
        edge(C_NO_GRB, dotted, k_label(k["k_vl"]) + rf"; $q = {Q_LOW_CG26:g}$"),
        edge(C_SB_BLUE, dashdot, k_label(k["k_ls"])),
        edge(C_LB_HMNS, dashed, k_label(k["k_pc"])),
        Line2D([], [], label="GW event (median)", **star),
    ]

    # (b) BHNS: disk-mass contours, Foucart et al. (2018) remnant minus Kruger and
    # Foucart (2020) ejecta, at the chosen spin and NS radius.
    mns_g, mbh_g = np.meshgrid(np.linspace(0.9, ns_lim[1], 250), np.linspace(*bh_lim, 600))
    with warnings.catch_warnings():
        # Q > 7 warning on contour grid points; the readout gives the extrapolated share.
        warnings.simplefilter("ignore", UserWarning)
        radius = ns_radius(mns_g, R_1p4_km=eos["R_1p4_km"], M_TOV_local=m_tov)
        disk = foucart_disk_mass(mbh_g, mns_g, a_BH=spin, R_NS_km=radius)
    handles_h = []
    for level, colour, ls, text in (
        (0.0, C_TEXT, dashdot, r"$M_\mathrm{disk} > 0$ (onset)"),
        (MDISK_SHORT, C_FAINT, dotted, rf"$M_\mathrm{{disk}} = {MDISK_SHORT:g}\,M_\odot$"),
        (MDISK_LONG, C_LB_DISK, dashed, rf"$M_\mathrm{{disk}} = {MDISK_LONG:g}\,M_\odot$"),
    ):
        field = (disk > 0).astype(float) if level == 0.0 else np.where(disk > 0, disk, np.nan)
        iso = 0.5 if level == 0.0 else level
        handles_h.append(edge(colour, ls, text))
        # At low spin no grid point reaches the disk threshold; contour would warn.
        if not np.nanmin(field, initial=np.inf) < iso < np.nanmax(field, initial=-np.inf):
            continue
        cs = ax_h.contour(
            mns_g, mbh_g, field, levels=[iso], colors=[colour], linewidths=lw, linestyles=[ls],
            zorder=4,
        )  # fmt: skip
        if level > 0.0:
            cs.set_path_effects(casing)
    ax_h.set_yscale("log")
    ax_h.set_ylim(*bh_lim)
    ax_h.yaxis.set_major_locator(FixedLocator([3, 5, 10, 20]))
    ax_h.yaxis.set_major_formatter(ScalarFormatter())
    ax_h.yaxis.set_minor_formatter(NullFormatter())
    ax_h.set_xlabel(r"$M_\mathrm{NS}\ (M_\odot)$  (lighter)")
    ax_h.set_ylabel(r"$M_\mathrm{BH}\ (M_\odot)$  (heavier)")

    for ax, tag, handles, loc in (
        (ax_b, f"(a) BNS, Model {model}", handles_b, "lower right"),
        (ax_h, rf"(b) BHNS, $a_{{\mathrm{{BH}}}} = {spin:.1f}$", handles_h, "upper right"),
    ):
        ax.text(
            0.03, 0.97, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", color=C_TEXT,
            va="top", ha="left", zorder=13,
            bbox=dict(boxstyle="square,pad=0.15", fc=C_BACKGROUND, ec="none", alpha=0.8),
        )  # fmt: skip
        ax.legend(
            handles=handles, loc=loc, frameon=True, edgecolor=C_BOX_EDGE, facecolor=C_BACKGROUND,
            framealpha=0.95, fontsize=6, handlelength=1.8, handletextpad=0.5, labelspacing=0.3,
            borderpad=0.4, borderaxespad=0.4, fancybox=False,
        )  # fmt: skip
        ax.get_legend().get_frame().set_linewidth(0.5)
        ax.get_legend().set_zorder(14)
    return fig


# ---------------------------------------------------------------- readouts and widgets
def rate_shares(grid: dict, at: Position, model: str) -> dict[str, dict]:
    """Total rate, N_eff and class shares of one model at one position."""
    m = COLUMNS.index(model)
    out = {}
    for pop, rate in class_rates(grid, at).items():
        p = pop.lower()
        total = rate[m].sum()
        share = rate[m].sum(-1) / total if total > 0 else np.full(rate.shape[1], np.nan)
        out[pop] = {
            "R": float(total),
            "n_eff": float(grid[f"ess_{p}"][m, at.eos, at.box, at.z]),
            "share": dict(zip(grid[f"{p}_classes"], map(float, share), strict=True)),
        }
    return out


def off_axis_share(grid: dict, at: Position, model: str) -> float:
    """Share of the BHNS rate above the 25 Msun top of the mass-plane M_BH axis."""
    cells, logd = mass_plane_cells(grid, at, model)["bhns"]
    area = np.diff(grid["ns_edges"])[cells[:, 0]] * np.diff(grid["bh_edges"])[cells[:, 1]]
    total = rate_shares(grid, at, model)["BHNS"]["R"]
    return 1.0 - float((10.0**logd * area).sum()) / total


SUN = "M<sub>&#9737;</sub>"
M_TOV_HTML = "M<sub>TOV</sub>"


def _eos_note(name: str) -> tuple[str, str]:
    """How an EOS stands against the measurements of ``grb_classification``, as a table row."""
    eos = EOS_MODELS[name]
    symbols = {"m_tov": M_TOV_HTML, "R_1p4_km": "R<sub>1.4</sub>"}
    outside = {k: v for k, v in eos_outside_95(name).items() if v}
    notes = []
    for key, sources in outside.items():
        where = "every 95% interval"
        if len(sources) < len(EOS_INTERVALS_95):
            # "Paper (year) set" per source: name a paper once for both of its sets.
            papers: dict[str, list[str]] = {}
            for source in sources:
                paper, _, which = source.partition(") ")
                papers.setdefault(f"{paper})", []).append(which)
            where = ", ".join(f"{paper} {' and '.join(w)}" for paper, w in papers.items())
        notes.append(f"{symbols[key]} outside {where}")
    if eos["m_tov"] < M_TOV_ROMANI26["3 sigma"]:
        notes.append(
            f"{M_TOV_HTML} under the 3&sigma; limit of PSR J0952-0607, "
            f"{M_TOV_ROMANI26['3 sigma']:g} {SUN} (Romani et al. 2026; mass debated)"
        )
    lam = EOS_LAMBDA_1P4.get(name)
    tidal = lam is not None and not LAMBDA_1P4_ABBOTT18[0] <= lam <= LAMBDA_1P4_ABBOTT18[1]
    if tidal:
        notes.append(f"&Lambda;<sub>1.4</sub> = {lam:.0f} outside GW170817 (Abbott et al. 2018)")
    if not notes:
        return "EOS check", f"{M_TOV_HTML} and R<sub>1.4</sub> inside every 95% interval"
    disfavoured = tidal or any(len(v) == len(EOS_INTERVALS_95) for v in outside.values())
    return "EOS disfavoured" if disfavoured else "EOS check", "; ".join(notes)


def _edge_note(at: Position, name: str) -> str:
    """The multiples of M_TOV behind the BNS mass ranges, and their source."""
    low, mid, high = (f"{v:g}" for v in eos_edges(name, at.own_edges).values())
    source = "Chen and Gottlieb 2026"
    if at.own_edges:
        own = name in EOS_OWN_EDGES
        source = "own edges, Section 6 table" if own else f"{source}; no own edges"
    return f"{low}, {mid}, {high} {M_TOV_HTML} ({source})"


def _heading(grid: dict, at: Position, model: str) -> str:
    """The model, redshift, TNG table and EOS behind the numbers of a table."""
    name = grid["eos"][at.eos]
    eos = EOS_MODELS[name]
    label = re.sub(r"_([\w,]+)", r"<sub>\1</sub>", MODEL_NAMES[model])
    return (
        f"<b>Model {model} ({label})</b> at z = {_z_text(grid, at)}, {grid['boxes'][at.box]}. "
        f"EOS {name}: {M_TOV_HTML} = {eos['m_tov']:.2f} {SUN}, "
        f"R<sub>1.4</sub> = {eos['R_1p4_km']:.2f} km."
    )


def _rate_text(rate: float, total: float) -> str:
    """A rate with the decimals of its table: one from 10 up, two below."""
    digits = 1 if total >= 10.0 else 2
    floor = 10.0**-digits
    return f"&lt; {floor:g}" if 0.0 < rate < floor / 2 else f"{rate:.{digits}f}"


def _class_ranges(at: Position, name: str) -> dict[str, str]:
    """What puts a merger in each class: M_tot and q for BNS, disk mass for BHNS."""
    m_tov = EOS_MODELS[name]["m_tov"]
    low, mid, high = (f"{k * m_tov:.2f}" for k in eos_edges(name, at.own_edges).values())
    return {
        "sbGRB + blue KN": f"{low} to {mid}",
        "lbGRB + red KN (HMNS)": f"{mid} to {high}",
        "lbGRB + red KN (disk)": f"&gt; {high}, q &ge; {Q_LOW_CG26:g}",
        BNS_NO_GRB: f"&lt; {low}, or &gt; {high} with q &lt; {Q_LOW_CG26:g}",
        "lbGRB + red KN (BHNS disk)": f"&gt; {MDISK_LONG:g}",
        "Faint lbGRB (BHNS)": f"{MDISK_SHORT:g} to {MDISK_LONG:g}",
        "No GRB": f"&lt; {MDISK_SHORT:g}",
    }


def _table(
    rows: Sequence[tuple[str, ...]],
    sides: tuple[str, ...],
    heads: tuple[int, ...],
    first: str = "auto",
) -> str:
    """Full-width HTML table with hairlines; the rows numbered in ``heads`` are bold,
    and ``first`` is the width of the first column.

    Inline styles, because Jupyter's own table rules stripe the rows and right-align text.
    """
    body = []
    for i, cells in enumerate(rows):
        tag = "th" if i in heads else "td"
        line = f"border-top:1px solid {C_SHADE}" if i else ""
        body.append(
            f'<tr style="background:none;{line}">'
            + "".join(
                f'<{tag} style="padding:4px 12px 4px 0;text-align:{side};vertical-align:baseline;'
                f'line-height:18px">{c}</{tag}>'
                for side, c in zip(sides, cells, strict=True)
            )
            + "</tr>"
        )
    return (
        '<table style="border-collapse:collapse;margin:0;width:100%;font-size:13px">'
        + f'<colgroup><col style="width:{first}"></colgroup>'
        + "".join(body)
        + "</table>"
    )


def _class_table(grid: dict, at: Position, shares: dict[str, dict]) -> str:
    """The class ranges, shares and rates, one table per population, side by side."""
    colour = {k: c for picks in CLASS_PICKS.values() for keys, c in picks.values() for k in keys}
    ranges = _class_ranges(at, grid["eos"][at.eos])
    spin = float(grid["spin"][at.spin])
    heads = {
        "BNS": ("BNS", f"M<sub>tot</sub> ({SUN})"),
        "BHNS": (f"BHNS, a<sub>BH</sub> = {spin:.1f}", f"M<sub>disk</sub> ({SUN})"),
    }
    blocks = []
    for pop, s in shares.items():
        rows = [(*heads[pop], "share", "rate")]
        for k, v in s["share"].items():
            label = k.replace("(BHNS disk)", "(disk)").removesuffix(f" ({pop})")
            mark = f'<span style="color:{colour[k]}">&#9632;</span> {label}'
            rows.append((mark, ranges[k], f"{100 * v:.1f}%", _rate_text(s["R"] * v, s["R"])))
        rows.append(("All mergers", "", "", _rate_text(s["R"], s["R"])))
        blocks.append(_table(rows, ("left", "left", "right", "right"), (0, len(rows) - 1)))
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));'
        'gap:12px 36px;margin:8px 0 16px;white-space:nowrap">'
        + "".join(f"<div>{b}</div>" for b in blocks)
        + "</div>"
    )


def sbgrb_edge_range(grid: dict, at: Position, model: str) -> tuple[float, float]:
    """sbGRB share of the BNS rate, low and high, over the 68 percent interval of the
    lowest Chen and Gottlieb (2026) edge."""
    m = COLUMNS.index(model)
    total = float(grid["bns"][m, at.eos, at.box, at.z].sum())
    low, high = sorted(float(r) / total for r in grid["sbgrb_kvl"][m, at.eos, at.box, at.z])
    return low, high


def extrapolated_shares(grid: dict, at: Position, model: str) -> dict[str, float]:
    """Share of the BHNS rate, in total ("all") and of each class with any rate, outside
    the mass ratios and compactnesses simulated by Foucart et al. (2018)."""
    m = COLUMNS.index(model)
    out = grid["bhns_extrap"][m, at.eos, at.box, at.spin, at.z].astype(float)
    rate = grid["bhns"][m, at.eos, at.box, at.spin, at.z].sum(-1).astype(float)
    shares = {k: o / r for k, o, r in zip(grid["bhns_classes"], out, rate, strict=True) if r > 0.0}
    return {"all": float(out.sum() / rate.sum()), **shares}


def _percent(share: float) -> str:
    """A share for running text: no decimals, and never a rounded-off 0 or 100."""
    if 0.0 < share < 0.01:
        return "under 1%"
    return "over 99%" if 0.99 < share < 1.0 else f"{100 * share:.0f}%"


def _sampling_note(shares: dict[str, dict]) -> str:
    """Sampling error of the totals, 1 / sqrt(N_eff) for a weighted sum of Poisson counts."""
    return ", ".join(
        f"{pop} {100 * s['n_eff'] ** -0.5:.1f}% (N<sub>eff</sub> = {s['n_eff']:,.0f})"
        if s["n_eff"] > 0.0
        else f"no {pop} mergers here"
        for pop, s in shares.items()
    )


def _readout(grid: dict, at: Position, model: str, extra: tuple[tuple[str, str], ...] = ()) -> str:
    """Everything under a figure: heading, class tables, and what the numbers rest on."""
    name, shares = grid["eos"][at.eos], rate_shares(grid, at, model)
    notes = [
        (
            "Rates",
            "Gpc<sup>-3</sup> yr<sup>-1</sup>, all viewing angles; GRB rates are upper limits "
            "(every jet launches)",
        ),
        ("BNS edges", _edge_note(at, name)),
    ]
    # The Chen and Gottlieb interval does not apply to the edges of one EOS.
    if not (at.own_edges and name in EOS_OWN_EDGES):
        low, high = (_percent(v) for v in sbgrb_edge_range(grid, at, model))
        k_low, k_high = (K_VL_CG26 + s for s in (-K_CG26_SIGMA["k_vl"][0], K_CG26_SIGMA["k_vl"][1]))
        span = low if low == high else f"{low} to {high}"
        notes.append(
            (
                "sbGRB share",
                f"{span} over the 68% interval of the lowest edge "
                f"({k_low:.2f} to {k_high:.2f} {M_TOV_HTML})",
            )
        )
    fit = extrapolated_shares(grid, at, model)
    of_class = [f"{_percent(fit['all'])} of BHNS"]
    of_class += [
        f"{_percent(fit[k])} of {label}"
        for k, label in (
            ("lbGRB + red KN (BHNS disk)", "lbGRB"),
            ("Faint lbGRB (BHNS)", "faint lbGRB"),
        )
        if k in fit
    ]
    notes += [
        (
            "Disk-mass fit",
            f"rate outside the simulations of Foucart et al. (2018): {', '.join(of_class)}",
        ),
        ("Sampling error", _sampling_note(shares)),
        _eos_note(name),
        *extra,
    ]
    rows = [(f"<b>{k}</b>", v) for k, v in notes]
    return (
        f'<div style="font-size:13px;line-height:1.4;max-width:{WIDTH_PX}px">'
        f"{_heading(grid, at, model)}{_class_table(grid, at, shares)}"
        f"{_table(rows, ('left', 'left'), (), first='132px')}</div>"
    )


# Width shared by the controls, the picture and the tables.
WIDTH_PX = 1050
# Square corners and hairlines; the widget themes round the buttons and the slider handle.
_STYLE = f"""<style>
.grb-panel button, .grb-panel select, .grb-panel .noUi-target, .grb-panel .noUi-handle,
.grb-panel .noUi-connects {{ border-radius: 0 !important; box-shadow: none !important; }}
.grb-panel button, .grb-panel select {{ border: 1px solid {C_SHADE} !important; }}
.grb-panel button {{ padding: 0 4px !important; }}
.grb-panel sub, .grb-panel sup {{ line-height: 0; }}
</style>"""


@dataclass
class Explorer:
    """A widget tree with its controls and the picture they drive."""

    ui: Any
    controls: dict[str, Any]
    image: Any
    readout: Any


def _explorer(
    grid: dict,
    draw: Callable[..., Figure],
    describe: Callable[..., str],
    extra: dict[str, Any],
    draw_keys: tuple[str, ...] = (),
) -> Explorer:
    """Controls for z, BH spin, EOS and TNG table, plus ``extra``, over one figure.

    ``draw`` receives the position and the ``draw_keys`` controls; ``describe`` receives
    the position and every extra control.  Pictures are kept, so going back to a
    position is instant.  The figure is a PNG in an Image widget, which updates in place
    and needs no interactive matplotlib backend.
    """
    import ipywidgets as w

    z, start = grid["z"], position(grid)
    lookback = COSMOLOGY.lookback_time(z).value
    slide = w.Layout(width="220px", flex="0 0 auto")
    z_slider = w.IntSlider(value=start.z, min=0, max=len(z) - 1, readout=False, layout=slide)
    play = w.Play(
        value=start.z, min=0, max=len(z) - 1, interval=900, show_repeat=False,
        layout=w.Layout(width="72px", height="28px", flex="0 0 auto"),
    )  # fmt: skip
    w.jslink((play, "value"), (z_slider, "value"))
    spin_slider = w.SelectionSlider(
        options=[(f"{a:.1f}", i) for i, a in enumerate(grid["spin"])], value=start.spin,
        layout=slide,
    )  # fmt: skip

    def buttons(options, value, width):
        return w.ToggleButtons(options=options, value=value, style={"button_width": f"{width}px"})

    box = buttons([(b, i) for i, b in enumerate(grid["boxes"])], start.box, 110)
    eos = buttons([(k, i) for i, k in enumerate(grid["eos"])], start.eos, 115)
    own_edges = buttons(
        [("Chen+Gottlieb 2026", False), ("own per EOS", True)], start.own_edges, 167
    )
    z_text, readout = w.HTML(), w.HTML()
    image = w.Image(format="png", layout=w.Layout(width="100%", max_width=f"{WIDTH_PX}px"))
    controls = {
        "z": z_slider,
        "spin": spin_slider,
        "box": box,
        "eos": eos,
        "own_edges": own_edges,
        **extra,
    }

    @lru_cache(maxsize=256)
    def png(at, *args):
        buffer = io.BytesIO()
        # print_png, not savefig: the tight bounding box of the project style would
        # change the picture size from one position to the next.
        fig = draw(grid, at, *args)
        fig.set_dpi(200)  # sharp at the display width on a high-density screen
        fig.canvas.print_png(buffer)
        return buffer.getvalue()

    def update(_change=None):
        at = Position(z_slider.value, spin_slider.value, box.value, eos.value, own_edges.value)
        z_text.value = (
            f'<span style="white-space:nowrap">{z[at.z]:.1f} ({lookback[at.z]:.1f} Gyr ago)</span>'
        )
        image.value = png(at, *(extra[k].value for k in draw_keys))
        readout.value = describe(at, **{k: c.value for k, c in extra.items()})

    for control in controls.values():
        control.observe(update, names="value")
    update()

    def labelled(text, *items, width="50%"):
        name = w.Label(text, layout=w.Layout(width="75px", flex="0 0 auto"))
        return w.HBox([name, *items], layout=w.Layout(width=width))

    picks = {"model": "model", "bns": "BNS dots", "bhns": "BHNS dots"}
    rows = [
        w.HBox([labelled("redshift", z_slider, play, z_text), labelled("S(Z, z)", box)]),
        w.HBox([labelled("BH spin", spin_slider), labelled("BNS edges", own_edges)]),
        labelled("EOS", eos, width="100%"),
        w.HBox(
            [labelled(text, extra[k], width="33.3%") for k, text in picks.items() if k in extra]
        ),
    ]
    ui = w.VBox(
        [w.HTML(_STYLE, layout=w.Layout(display="none")), *rows, image, readout],
        layout=w.Layout(max_width=f"{WIDTH_PX}px"),
    )
    ui.add_class("grb-panel")
    return Explorer(ui, controls, image, readout)


def _picker(options: list, value: str) -> Any:
    import ipywidgets as w

    return w.Dropdown(options=options, value=value, layout=w.Layout(width="240px"))


def _model_picker() -> Any:
    """Dropdown over the 20 models, named as on the axis of the Section 3.4 figure."""
    return _picker([(f"{m} ({MODEL_NAMES[m]})", m) for m in COLUMNS], "A")


def rate_explorer(grid: dict) -> Explorer:
    """Section 6.1: R(z) per model, class and channel with sliders."""

    def draw(g, at, bns, bhns):
        return rate_figure(g, at, {"BNS": bns, "BHNS": bhns})

    def describe(at, bns, bhns, model):
        few = [
            f"{pop} {', '.join(np.array(COLUMNS)[low])}"
            for pop in ("BNS", "BHNS")
            if (low := ~(grid[f"ess_{pop.lower()}"][:, at.eos, at.box, at.z] >= N_EFF_MIN)).any()
        ]
        note = ("Few systems", f"N<sub>eff</sub> under {N_EFF_MIN:g}: {'; '.join(few)}")
        return _readout(grid, at, model, (note,) if few else ())

    extra = {
        "bns": _picker([ALL_MERGERS, *CLASS_PICKS["BNS"]], ALL_MERGERS),
        "bhns": _picker([ALL_MERGERS, *CLASS_PICKS["BHNS"]], ALL_MERGERS),
        "model": _model_picker(),
    }
    return _explorer(grid, draw, describe, extra, draw_keys=("bns", "bhns"))


def mass_plane_explorer(grid: dict) -> Explorer:
    """Section 6.2: the mass plane of any of the 20 models with sliders."""

    def describe(at, model):
        off = 100 * off_axis_share(grid, at, model)
        note = ("Off the map", f"{off:.1f}% of the BHNS rate, above M<sub>BH</sub> = 25 {SUN}")
        return _readout(grid, at, model, (note,) if off >= 0.05 else ())

    extra = {"model": _model_picker()}
    return _explorer(grid, mass_plane_figure, describe, extra, draw_keys=("model",))
