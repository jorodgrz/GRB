"""Canonical project palette and ApJ rcParams.

Every colour in a figure comes from here, and every colour here comes from
Paul Tol's colour-blind-safe schemes through the ``tol_colors`` package: the
qualitative sets for categories, the discrete rainbow for the 20 models, and
the sequential ``YlOrBr`` map for densities.  ``apply_apj_rcparams()``
registers the rcParams the figure code uses.

Colours that meet in one figure are taken from one set where the set is large
enough, because Tol tunes each set as a whole.  The assignments were checked
by the smallest pairwise CIELab distance under normal vision and simulated
deuteranopia, protanopia and tritanopia; ``tests/unit/test_palette_and_rcparams.py``
pins the hex codes and those distances.

References
----------
Tol (2021), "Colour Schemes", SRON/EPS/TN/09-002, issue 3.2.
ApJ figure guidelines (single column 3.5 in, double column 7.0 in).
"""

from __future__ import annotations

import numpy as np
import tol_colors as tc
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, to_hex
from numpy.typing import ArrayLike, NDArray

C_SB_BLUE: str = tc.bright.blue
"""sbGRB plus blue KN (long-lived HMNS engine)."""

C_LB_HMNS: str = tc.bright.red
"""lbGRB plus red KN (short-lived HMNS engine)."""

C_LB_DISK: str = tc.bright.red
"""lbGRB plus red KN (disk; prompt collapse, massive disk).  The same red as
``C_LB_HMNS``: both are the long-burst, red-kilonova outcome, and figures that
show them together separate them by line style or hatch."""

C_FAINT: str = tc.bright.yellow
"""Faint lbGRB (prompt collapse, small disk)."""

C_NO_GRB: str = tc.dark.dark_grey
"""No GRB / background."""

C_MODEL_A: str = tc.high_contrast.blue
"""Model A reference (dark blue, drawn heavier than the other models)."""


C_PS26: str = tc.muted.indigo
"""Pracchia and Salafia 2026 R(z) overlay (indigo, dashed)."""

C_DU25: str = tc.muted.teal
"""Du et al. 2025 Swift/BAT local-rate marker (teal square).  Teal rather than
the bright green, which a tritanope cannot tell from ``C_SB_BLUE``."""

C_OBSERVED: str = tc.bright.purple
"""Observed sample overlay (purple)."""

C_OBS_GW: str = tc.bright.cyan
"""Observed GW event markers on the Section 1 mass planes (light cyan).  It
sits on the blue side of the yellow-to-brown density map at every level."""

C_ON_MAP: str = tc.bright.blue
"""Lines and labels drawn on top of the density map.  Blue is far from every
level of the yellow-to-brown map and still reads where the map is empty."""

C_GUIDE: str = tc.bright.grey
"""Guide lines and secondary annotations (grey)."""

C_TEXT: str = tc.high_contrast.black
"""Annotation text drawn on a figure."""

C_BOX_EDGE: str = tc.pale.pale_grey
"""Edges of annotation and legend boxes."""

C_TNG_TABLE: str = tc.vibrant.orange
"""IllustrisTNG S(Z, z) simulation table in the Section 4e marginals
(orange, solid), against the black dashed Levina+ 2026 fit, as in their
Fig. 3."""

C_POPULATION_DTD: str = tc.high_contrast.black
"""Whole-class delay-time distribution over its channel curves in Section 3f
(black, thin and dashed), matching its power-law fit lines; blue and red stay
for channels I and IV."""

C_INK: str = tc.high_contrast.black
"""Black linework: marker outlines, fitted and published reference curves, the
summed curve under per-class curves, and the Section 12 decision-tree lines."""

C_INK_SOFT: str = tc.dark.dark_grey
"""Dark grey for neutral legend entries that stand in for coloured curves or
markers, and for secondary text on a figure."""

C_BACKGROUND: str = tc.high_contrast.white
"""Page colour: faces of annotation and legend boxes, hollow markers, and the
thin edges that keep stacked bars and overlapping markers apart."""

C_SHADE: str = tc.pale.pale_grey
"""Light fill behind the data: grid lines and shaded flagged rows."""

C_SLOPE_GUIDE: str = tc.dark.dark_grey
"""Power-law slope guides (t^-1, t^-2) in Section 3c: solid dark grey, so a
reference slope reads apart from both the model curves and the dashed
literature fits."""

LITERATURE_DTD_PALETTE: dict[str, str] = {
    "PS26_ELF": tc.muted.wine,
    "PS26_QUSJ": tc.muted.rose,
    "Gao25": tc.muted.green,
    "Zevin22": tc.muted.cyan,
    "DAvanzo14": tc.muted.sand,
    "WP15": tc.muted.olive,
    "MN25_slow": tc.muted.purple,
    "MN25_fast": tc.muted.purple,
    "Chen25": tc.muted.teal,
}
"""Published delay-time constraints in Section 3c, keyed like
``grb_rates.SGRB_DTD_POWERLAW_LITERATURE``.  Eight colours of Tol's muted set.
Its indigo is left out because it sits close to Model A's dark blue, which
this panel also draws.  The two Maoz and Nakar populations share one colour:
they are one fit, told apart by marker fill."""


# Canonical display labels, keyed by the classify_bns_2024 / classify_bhns
# output strings so a figure looks up its legend text by the same key it uses
# to index the mask dict.  Values match grb_classify.GRID_CLASS_LABELS so every
# panel names the seven classes identically; kept as literals here (not imported
# from grb_classify) so the plotting layer stays free of the classifier module,
# following MODEL_GRID_FAMILY_ORDER.  Drift is caught by
# tests/unit/test_palette_and_rcparams.py.
CLASS_LABELS: dict[str, str] = {
    "sbGRB + blue KN": "sbGRB + blue KN (HMNS)",
    "lbGRB + red KN (HMNS)": "lbGRB + red KN (HMNS)",
    "lbGRB + red KN (disk)": "lbGRB + red KN (BNS disk)",
    "Faint lbGRB": "Faint lbGRB (BNS)",
    "lbGRB + red KN (BHNS disk)": "lbGRB + red KN (BHNS disk)",
    "Faint lbGRB (BHNS)": "Faint lbGRB (BHNS)",
    "No GRB": "No GRB",
}

# Two-line forms for the crowded axes (the Section 12 decision-tree boxes)
# where the full label overruns the width budget.
CLASS_LABELS_SHORT: dict[str, str] = {
    "sbGRB + blue KN": "sbGRB\n+ blue KN",
    "lbGRB + red KN (HMNS)": "lbGRB\n(HMNS)",
    "lbGRB + red KN (disk)": "lbGRB\n(BNS disk)",
    "Faint lbGRB": "Faint lbGRB\n(BNS)",
    "lbGRB + red KN (BHNS disk)": "lbGRB\n(BHNS disk)",
    "Faint lbGRB (BHNS)": "Faint lbGRB\n(BHNS)",
    "No GRB": "No GRB",
}


# Channels take Tol's muted set and classes his bright set, so a figure that
# shows a class panel beside a channel panel (Section 11.1) does not reuse a
# colour for two meanings.
# Broekgaarden+ 2021 formation channels I-V (Sec. 4, Fig. 9).  Fixed once and
# reused wherever a figure splits a population by channel, so a reader tracks
# a channel across panels by colour.
C_CHANNEL_I: str = tc.muted.indigo
"""Channel I: classic isolated binary (stable MT then CE)."""

C_CHANNEL_II: str = tc.muted.teal
"""Channel II: stable mass transfer only (no CE)."""

C_CHANNEL_III: str = tc.muted.olive
"""Channel III: single-core CE."""

C_CHANNEL_IV: str = tc.muted.wine
"""Channel IV: double-core CE."""

C_CHANNEL_V: str = tc.muted.purple
"""Channel V: other / unclassified."""

CHANNEL_PALETTE: dict[str, str] = {
    "I": C_CHANNEL_I,
    "II": C_CHANNEL_II,
    "III": C_CHANNEL_III,
    "IV": C_CHANNEL_IV,
    "V": C_CHANNEL_V,
}


# Physics-knob families of the Broekgaarden+ 2021 grid, in the order the
# 20-model figures group the variations.  Mirrors the ``family`` field of
# ``grb_io.BROEKGAARDEN21_MODELS``; kept here so the plotting layer does not
# import the loader module.
MODEL_GRID_FAMILY_ORDER: list[str] = [
    "fiducial",
    "alpha_ce",
    "mt_efficiency",
    "case_bb",
    "ce_survival",
    "sn_engine",
    "ns_mass_cap",
    "pisn",
    "sn_kick",
    "bh_kick",
    "wr_winds",
]

# One colour per model of the 20-model grid.  Model A keeps ``C_MODEL_A``: it
# is the fiducial and is drawn heavier than the rest.  The other 19 are Tol's
# discrete rainbow at 19 colours, which is his scheme for more categories than
# a qualitative set holds.  They are handed out in ``MODEL_GRID_FAMILY_ORDER``,
# so one physics knob occupies one stretch of the rainbow.
#
# Smallest pairwise CIELab distance over the 20, pinned by
# tests/unit/test_palette_and_rcparams.py: normal 12.1, deuteranopia 8.9,
# protanopia 10.4, tritanopia 4.4.  Twenty colours cannot all be told apart by
# colour alone, so figures also label the models or order the legend.
_MODEL_GRID_ORDER: tuple[str, ...] = (
    "alpha0p1", "F", "G", "alpha10",
    "B", "C", "D",
    "E", "EH",
    "H",
    "I",
    "J", "K",
    "L",
    "M", "N",
    "O",
    "fWR0p1", "fWR5",
)  # fmt: skip
_RAINBOW_19 = tc.rainbow_discrete(n_colors=len(_MODEL_GRID_ORDER))
MODEL_GRID_COLORS: dict[str, str] = {
    "A": C_MODEL_A,
    **{suffix: to_hex(_RAINBOW_19(i)).upper() for i, suffix in enumerate(_MODEL_GRID_ORDER)},
}


DTD_CHANNEL_LINES: dict[str, tuple] = {"cosmic": ("-", 1.3), "grid": ((0, (3, 1.5)), 0.8)}
"""Channel curves in the Section 3 sequence figures, as (linestyle, width).  Each
pattern means one thing across a figure: plain dashes are only the grid-Z channels."""

DTD_POPULATION_LINES: dict[str, tuple] = {
    "cosmic": ((0, (7, 2, 1, 2)), 0.55),
    "grid": ((0, (4, 1.5, 1, 1.5, 1, 1.5)), 0.55),
}
"""Whole-class DTD: dash-dot for cosmic Z and dash-dot-dot for grid Z.  Thinner than
the grid-Z channels, so it reads clearly without covering them."""

LITERATURE_DTD_TAGS: dict[str, str] = {
    "PS26_ELF": "PS26 ELF",
    "PS26_QUSJ": "PS26 QUSJ",
    "Gao25": "Gao25",
    "Zevin22": "Zevin22",
    "DAvanzo14": "D'Av14",
    "WP15": "WP15",
    "MN25_slow": "MN25 slow",
    "MN25_fast": "MN25 fast",
    "Chen25": "Chen25",
}
"""Short tags for published DTD indices, as on the Section 3c axis."""


def draw_dtd_literature_indices(
    ax,
    literature: dict[str, dict],
    x_start: float,
    ylim: tuple[float, float],
    spacing: float = 1.0,
    non_sgrb: tuple[str, ...] = ("MN25_slow", "MN25_fast", "Chen25"),
) -> NDArray[np.float64]:
    """Draw published indices as alpha = -alpha_tau on an axis limited to ``ylim``.

    An interval is clipped to the axis.  A central value below the axis becomes a
    triangle at the edge with its value, and a one-sided limit an arrow from it.
    Squares are short-GRB fits, diamonds the ``non_sgrb`` entries.  Returns the x
    position of each entry.
    """
    xs = x_start + spacing * np.arange(len(literature), dtype=float)
    for x, (key, r) in zip(xs, literature.items(), strict=True):
        col = LITERATURE_DTD_PALETTE[key]
        a0, lo_t, hi_t = r["alpha_tau"], r["alpha_tau_lo"], r["alpha_tau_hi"]
        if np.isfinite(lo_t) and np.isfinite(hi_t):
            ax.plot([x, x], [max(-hi_t, ylim[0]), min(-lo_t, ylim[1])], color=col, lw=1.4, zorder=2)
        if r["ci"] == "lower limit":
            ax.annotate(
                "",
                xy=(x, max(-lo_t - 0.4, ylim[0])),
                xytext=(x, -lo_t),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
            )
            ax.plot(x, -lo_t, "_", ms=6, mew=1.4, color=col)
        if not np.isfinite(a0):
            continue
        if -a0 < ylim[0]:
            ax.plot(x, ylim[0] + 0.05, "v", ms=3.6, mfc=col, mec=C_INK, mew=0.4, zorder=3)
            ax.text(
                x + 0.12,
                ylim[0] + 0.12,
                f"{-a0:.2f}",
                rotation=90,
                fontsize=5.5,
                color=col,
                ha="left",
                va="bottom",
            )
        else:
            hollow = key == "MN25_slow"
            ax.plot(
                x,
                -a0,
                "D" if key in non_sgrb else "s",
                ms=3.8,
                mfc=C_BACKGROUND if hollow else col,
                mec=col if hollow else C_INK,
                mew=1.0 if hollow else 0.4,
                zorder=3,
            )
    return xs


def label_dtd_literature_groups(
    ax,
    xs: NDArray[np.float64],
    keys,
    divider_color,
    text_color,
    non_sgrb: tuple[str, ...] = ("MN25_slow", "MN25_fast", "Chen25"),
) -> None:
    """Name the two literature groups at the top of an index panel, with a divider.

    The short-GRB label says what those values are, since they sit on the same axis
    as window indices without being measured the same way.
    """
    is_non = np.array([k in non_sgrb for k in keys])
    xs = np.asarray(xs, dtype=float)
    divider = 0.5 * (xs[~is_non].max() + xs[is_non].min())
    ax.axvline(divider, color=divider_color, lw=0.6, ls=":", zorder=0)
    trans = ax.get_xaxis_transform()
    for x, label in (
        (xs[~is_non].mean(), r"short GRBs: one power law from own $\tau_\mathrm{min}$"),
        (xs[is_non].mean(), "Milky Way"),
    ):
        ax.text(
            x, 0.97, label, transform=trans, fontsize=6, color=text_color, ha="center", va="top"
        )


DTD_WINDOW_MARKERS = ("o", "^")
"""Marker per fixed delay window, in the order of ``grb_rates.DTD_INDEX_WINDOWS_MYR``.
Circles and upward triangles, since squares, diamonds and downward triangles already
mean published fits, other constraints and off-axis values in the same panels."""


def draw_dtd_window_indices(
    ax,
    x: float,
    fits_grid: list[dict] | None,
    fits_cosmic: list[dict] | None,
    color,
    ess_min: float = 100.0,
    dx_window: float = 0.06,
) -> None:
    """Draw one curve's fixed-window indices: cosmic Z filled, grid Z open, joined by a line.

    ``fits_*`` come from ``grb_rates.powerlaw_indices_in_windows``, or are None for a
    weighting with no fit.  A window under ``ess_min`` effective systems is not drawn.
    Sampling errors are not drawn; the captions quote them.
    """
    present = fits_grid if fits_grid is not None else fits_cosmic
    if present is None:
        return
    n_windows = len(present)
    for j in range(n_windows):
        xj = x + dx_window * (2 * j - (n_windows - 1))
        g = None if fits_grid is None else fits_grid[j]
        c = None if fits_cosmic is None else fits_cosmic[j]
        g = g if g is not None and g["ess"] >= ess_min else None
        c = c if c is not None and c["ess"] >= ess_min else None
        marker = DTD_WINDOW_MARKERS[j]
        if g is not None and c is not None:
            ax.plot([xj, xj], [g["alpha"], c["alpha"]], color=color, lw=0.8, zorder=2)
        for fit, face, edge, mew in ((g, C_BACKGROUND, color, 0.9), (c, color, C_INK, 0.3)):
            if fit is None:
                continue
            ax.plot(xj, fit["alpha"], marker, ms=3.2, mfc=face, mec=edge, mew=mew, zorder=3)


TNG_BOX_COLORS: dict[str, str] = {
    "TNG50-1": tc.high_contrast.yellow,
    "TNG100-1": tc.high_contrast.blue,
    "TNG300-1": tc.high_contrast.red,
}
"""One colour per IllustrisTNG box, Tol's high-contrast triplet.  The fiducial
TNG100-1 takes the blue."""


CMAP_DENSITY_NAME: str = "tol.YlOrBr"
"""Sequential map for densities, registered with matplotlib by ``tol_colors``."""

_DENSITY_CMAP_LOW: float = 0.15
"""Fraction of ``YlOrBr`` cut from its pale end by ``density_cmap``."""


def density_cmap() -> LinearSegmentedColormap:
    """Tol's ``YlOrBr`` without its near-white end, for maps on a white page.

    The full map starts at an off-white that cannot be told from an empty
    cell.  Starting at ``_DENSITY_CMAP_LOW`` makes the faintest filled cell a
    visible yellow.  Values under the norm, and masked cells, are white.
    """
    base = tc.YlOrBr
    cmap = LinearSegmentedColormap.from_list(
        "tol.YlOrBr_page", base(np.linspace(_DENSITY_CMAP_LOW, 1.0, 256))
    )
    cmap.set_under(C_BACKGROUND)
    cmap.set_bad(C_BACKGROUND)
    return cmap


def ordered_line_colors(n: int) -> list[tuple[float, float, float, float]]:
    """``n`` colours for curves of an ordered quantity, darkest first.

    Samples Tol's ``YlOrBr`` from its dark end down to a mid orange, so the
    last curve still reads on white.
    """
    return [tuple(c) for c in tc.YlOrBr(np.linspace(1.0, 0.45, n))]


def model_grid_colors(
    models: dict[str, dict] | None = None,
) -> dict[str, tuple[float, float, float, float]]:
    """One colour per model of the 20-variation Broekgaarden+ 2021 grid.

    Returns ``{suffix: rgba}`` from ``MODEL_GRID_COLORS`` for every key of
    ``models`` (default: all 20).  A suffix with no entry is an error, not a
    colormap sample, so a model keeps one colour across every figure.
    """
    from matplotlib.colors import to_rgba

    keys = list(models) if models is not None else list(MODEL_GRID_COLORS)
    missing = [k for k in keys if k not in MODEL_GRID_COLORS]
    if missing:
        raise KeyError(f"MODEL_GRID_COLORS has no colour for {missing}; add one there.")
    return {k: to_rgba(MODEL_GRID_COLORS[k]) for k in keys}


APJ_RCPARAMS: dict[str, object] = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.format": "pdf",
    "axes.linewidth": 0.7,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.top": True,
    "ytick.right": True,
    "legend.fontsize": 7,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "lines.linewidth": 1.0,
    "font.size": 8,
    # STIX is Times-like and has matching math, so text and symbols read as one
    # font; it ships with matplotlib, so no figure depends on a system install.
    "font.family": ["serif"],
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "savefig.bbox": "tight",
    # Curves drawn without an explicit colour cycle through Tol's bright set.
    "axes.prop_cycle": cycler(color=list(tc.bright)),
}


def apply_apj_rcparams(extra: dict[str, object] | None = None) -> None:
    """Register the canonical ApJ rcParams on the active matplotlib runtime.

    Parameters
    ----------
    extra : dict, optional
        Additional rcParams overrides applied on top of ``APJ_RCPARAMS``.
    """
    import matplotlib as mpl

    mpl.rcParams.update(APJ_RCPARAMS)
    if extra:
        mpl.rcParams.update(extra)


def weighted_kde_per_dex(
    data: ArrayLike,
    w: ArrayLike,
    x_lo: float,
    x_hi: float,
    bw_dex: float,
    n_grid: int = 3001,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Weighted Gaussian KDE of ``log10(data)``, as ``dp/dlog10(x)`` on ``[x_lo, x_hi]``.

    In the form Broekgaarden+ 2021 use for their Fig. 7 distributions (a weighted kernel
    density estimate on a log axis).  ``bw_dex`` is the Gaussian sigma in dex.

    Evaluated as a binned KDE: the weights are histogrammed on ``n_grid``
    points in log10(x) and convolved with the kernel, which matches the exact
    estimator to second order in the grid step (1.2e-3 dex at the default over
    the Section 3 range, against kernels of a few 1e-2 dex).  Both ends reflect,
    so a sample cut off sharply at ``x_hi`` keeps its full height there instead
    of rolling off over a kernel width; at an end where the density is already
    zero the reflection changes nothing.  Normalised to the weight inside
    ``[x_lo, x_hi]``, so the curve integrates to 1 over the range.

    Returns ``(x, density)`` with ``x`` in the units of ``data``.
    """
    from scipy.ndimage import gaussian_filter1d

    t = np.asarray(data, dtype=float)
    wt = np.asarray(w, dtype=float)
    # Cells tile [x_lo, x_hi] exactly and the density is evaluated at their
    # centres, so scipy's 'reflect' mirror (about the outer cell boundary)
    # falls on x_lo and x_hi themselves.
    edges = np.linspace(np.log10(x_lo), np.log10(x_hi), n_grid + 1)
    lx = 0.5 * (edges[:-1] + edges[1:])
    dx = edges[1] - edges[0]
    h, _ = np.histogram(np.log10(t), edges, weights=wt)
    if h.sum() <= 0:
        return 10**lx, np.zeros_like(lx)
    dens = gaussian_filter1d(h / (h.sum() * dx), bw_dex / dx, mode="reflect")
    return 10**lx, dens


def weighted_kde_direct_per_dex(
    data: ArrayLike,
    w: ArrayLike,
    x_eval: ArrayLike,
    x_lo: float,
    x_hi: float,
    bw_dex: float,
) -> NDArray[np.float64]:
    """The estimator of ``weighted_kde_per_dex`` as a direct kernel sum at ``x_eval``.

    Slow and exact, so it can check the binned evaluation.  Each system also
    contributes its mirror images about ``x_lo`` and ``x_hi``; as in the binned
    form, the kernel is cut at 4 sigma and renormalised over the retained range.
    """
    lt = np.log10(np.asarray(data, dtype=float))
    wt = np.asarray(w, dtype=float)
    lx = np.log10(np.asarray(x_eval, dtype=float))
    lo, hi = np.log10(x_lo), np.log10(x_hi)
    u_max = 4.0
    grid_u = np.linspace(-u_max, u_max, 4001)
    kernel = np.exp(-0.5 * grid_u**2)
    norm = bw_dex * 0.5 * ((kernel[1:] + kernel[:-1]) * np.diff(grid_u)).sum()
    out = np.zeros_like(lx)
    for centres in (lt, 2.0 * lo - lt, 2.0 * hi - lt):
        for i, xi in enumerate(lx):
            u = (xi - centres) / bw_dex
            out[i] += (wt * np.exp(-0.5 * u**2) * (np.abs(u) <= u_max)).sum()
    return out / (wt.sum() * norm)


def dpdt_share_gyr(
    t: ArrayLike,
    w: ArrayLike,
    mask: ArrayLike,
    x_lo: float,
    x_hi: float,
    bw_dex: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """KDE dp/dt of the ``mask`` subset in Gyr^-1, normalised by the weight of all of ``w``.

    Delays and range are in Myr, and the returned time is in Gyr.  Because the
    normalisation is the whole sample, subset curves add up to the whole-sample
    curve and their heights carry each subset's share.
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    x, p = weighted_kde_per_dex(t[mask], w[mask], x_lo, x_hi, bw_dex)
    x_gyr = x / 1e3
    return x_gyr, p * w[mask].sum() / w.sum() / (x_gyr * np.log(10.0))


def plot_gated_curve(
    ax,
    x,
    y,
    ok,
    color,
    ls="-",
    label=None,
    lw=1.1,
    ms=2.5,
    marker="o",
    yerr=None,
    n_raw=None,
    y_ul=None,
    artifact=None,
    faded_alpha=0.35,
    alpha=1.0,
):
    """Draw ``y(x)`` over a quality gate, showing every bin the sample has.

    The gate (``ok``) sets how a bin is drawn, never whether it appears.
    Four states, matching what ``grb_rates.formation_efficiency_binned``
    returns:

    ``ok``
        filled marker joined by a solid line, the well-measured curve.
        ``marker`` sets the shape, which is how two curves sharing a
        colour stay separable once the points are dense enough to hide
        the linestyle.
    ``~ok`` with ``n_raw > 0``
        measured but imprecise: open marker with no connecting line, so it
        reads as a point estimate rather than as part of the curve.
        ``yerr`` is optional and adds a 1-sigma bar to that marker; without
        it the open marker carries the sample-support statement alone.  It
        may be a 1-D symmetric bar or a ``(2, N)`` [lower, upper] pair; on a
        log ordinate the asymmetric form is the honest one for a bin holding
        a few systems, since the symmetric bar reaches below zero.
    ``n_raw == 0``
        the subset produces nothing in this bin, which a log ordinate
        cannot show as a value.  Drawn as a downward-arrow upper limit at
        ``y_ul`` so an exact zero is distinguishable from an unmeasured bin.
    ``artifact``
        bins the caller has flagged as simulation artefact rather than
        physics.  Rendered at ``faded_alpha`` in whichever of the three
        states above applies, keeping the curve's own linestyle, so the
        reader sees the values and their provenance at once without two
        same-coloured classes merging.  The segment joining a flagged point
        to an unflagged neighbour is drawn in the faded style, so a step at
        the flag boundary reads as a step rather than as a gap in the data.
        ``alpha`` scales the whole curve, for a reference envelope that
        should not compete with the classes.

    Passing only the original arguments reproduces the plain gated curve.
    Returns the Line2D list of the main curve, so the caller's legend
    handling is unchanged.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.asarray(ok, dtype=bool)
    art = np.zeros_like(ok) if artifact is None else np.asarray(artifact, dtype=bool)
    n = None if n_raw is None else np.asarray(n_raw)

    drawable = np.isfinite(y) & (y > 0)
    solid = ok & drawable & ~art
    faded = ok & drawable & art

    handle = ax.plot(
        x,
        np.where(solid, y, np.nan),
        color=color,
        ls=ls,
        lw=lw,
        marker=marker,
        ms=ms,
        alpha=alpha,
        label=label,
    )
    if faded.any():
        # Keep the caller's linestyle here.  Overriding it with a dash made
        # two curves that share a colour and differ only by linestyle (the
        # two lbGRB + red KN classes) collapse onto each other inside the
        # flagged range, which on the Section 5 panel is a fifth of the BNS
        # weight.  Provenance is carried by the alpha and by the caller's
        # shaded band instead.
        ax.plot(
            x,
            np.where(faded, y, np.nan),
            color=color,
            ls=ls,
            lw=lw,
            marker=marker,
            ms=ms,
            alpha=faded_alpha * alpha,
            zorder=1,
        )

        # The solid and faded runs are two separate series, so the one segment
        # that spans the state change belongs to neither and the curve reads as
        # broken right at the flag boundary.  On the Section 5 panel that is
        # the CE-lambda step itself, the feature the shaded band exists to
        # show, and a gap there reads as missing data rather than as a jump.
        # Bridge each crossing with a line-only segment in the faded style;
        # NaN separators keep it to one artist however many crossings there
        # are, and no marker is drawn so neither endpoint is doubled.
        cross = np.flatnonzero((solid[:-1] & faded[1:]) | (faded[:-1] & solid[1:]))
        if cross.size:
            xb = np.full(3 * cross.size, np.nan)
            yb = np.full(3 * cross.size, np.nan)
            xb[0::3], xb[1::3] = x[cross], x[cross + 1]
            yb[0::3], yb[1::3] = y[cross], y[cross + 1]
            ax.plot(
                xb,
                yb,
                color=color,
                ls=ls,
                lw=lw,
                alpha=faded_alpha * alpha,
                zorder=1,
            )

    # Measured but below the precision gate.  Drawn whether or not the caller
    # supplies an uncertainty: the open marker is a statement about how many
    # systems back the bin, which stands on its own.
    if n is not None:
        # A (2, N) yerr is the asymmetric [lower, upper] pair; a 1-D yerr is
        # the symmetric bar.  Matplotlib wants the asymmetric form as (2, k)
        # after the subset, so index the columns rather than the rows.
        err = None if yerr is None else np.asarray(yerr, dtype=float)
        thin = (~ok) & drawable & (n > 0)
        for sub, a in ((thin & ~art, alpha), (thin & art, faded_alpha * alpha)):
            if not sub.any():
                continue
            if err is None:
                bar = None
            else:
                bar = err[:, sub] if err.ndim == 2 else err[sub]
            ax.errorbar(
                x[sub],
                y[sub],
                yerr=bar,
                fmt=marker,
                ms=ms,
                mfc="none",
                mec=color,
                ecolor=color,
                elinewidth=0.7,
                capsize=1.5,
                ls="none",
                alpha=a,
                zorder=1,
            )

    # Exact zeros, as upper limits.
    if y_ul is not None and n is not None:
        ul = np.asarray(y_ul, dtype=float)
        empty = (n == 0) & np.isfinite(ul) & (ul > 0)
        for sub, a in ((empty & ~art, alpha), (empty & art, faded_alpha * alpha)):
            if not sub.any():
                continue
            container = ax.errorbar(
                x[sub],
                ul[sub],
                yerr=ul[sub] * 0.30,
                uplims=True,
                fmt="none",
                ecolor=color,
                elinewidth=0.7,
                alpha=a,
                zorder=1,
            )
            # matplotlib draws the uplims caret at the default marker size,
            # which swamps the data markers on a crowded panel.
            for cap in container.lines[1]:
                cap.set_markersize(ms * 1.6)
    return handle
