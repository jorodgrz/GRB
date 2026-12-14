"""Lock the project palette and ApJ rcParams against drift.

The palette is built from Paul Tol's colour-blind-safe schemes
(``tol_colors``).  This file pins the resulting hex codes, the smallest
colour distances under simulated colour-vision deficiency, and the
rcParams block, so a silent edit to ``grb_plot_style`` fails loudly.
"""

from __future__ import annotations

import numpy as np
import pytest

import grb_plot_style
from grb_plot_style import (
    APJ_RCPARAMS,
    C_MODEL_A,
    CHANNEL_PALETTE,
    CLASS_LABELS,
    CLASS_LABELS_SHORT,
    apply_apj_rcparams,
)


def test_channel_palette_covers_broekgaarden_channels_I_to_V():
    """The five Broekgaarden+ 2021 formation channels each carry a hex."""
    assert set(CHANNEL_PALETTE) == {"I", "II", "III", "IV", "V"}
    assert CHANNEL_PALETTE["I"] == grb_plot_style.C_SEQ_CHANNEL_I, "as in Section 4.3"
    assert CHANNEL_PALETTE["II"].lower() == "#225522"
    assert CHANNEL_PALETTE["III"].lower() == "#222255"
    assert CHANNEL_PALETTE["IV"] == grb_plot_style.C_SEQ_CHANNEL_IV, "as in Section 4.3"
    assert CHANNEL_PALETTE["V"].lower() == "#aa3377"
    distinct = {v.lower() for v in CHANNEL_PALETTE.values()}
    assert len(distinct) == len(CHANNEL_PALETTE), "channel colours are not distinct"
    # Section 3.4 draws classes and channels side by side: no shared colour.
    classes = {grb_plot_style.C_SB_BLUE, grb_plot_style.C_LB_HMNS, grb_plot_style.C_FAINT}
    assert not classes & set(CHANNEL_PALETTE.values())


def _lvk_fill():
    """The gold of the GWTC-5.0 band as ``draw_model_rate_figure`` mixes it with white."""
    from matplotlib.colors import to_hex, to_rgb

    return to_hex(0.38 * np.array(to_rgb(grb_plot_style.C_LVK_BAND)) + 0.62).upper()


def test_channel_colours_stand_clear_of_everything_in_the_20_model_figure():
    """Section 3.4 draws channel dots over the class stars, the black
    totals and the rate bands."""
    # The page, the PS26 band and the GWTC-5.0 band, as composited in the figure.
    bands = ("#FFFFFF", "#D6E5F5", _lvk_fill())
    marks = (grb_plot_style.C_SB_BLUE, grb_plot_style.C_LB_HMNS, grb_plot_style.C_TEXT)
    for kind in _VISIONS:
        assert _min_separation(list(CHANNEL_PALETTE.values()), kind) >= 15.0, kind
        for channel, colour in CHANNEL_PALETTE.items():
            for mark in marks:
                assert _min_separation([colour, mark], kind) >= 18.0, (kind, channel, mark)
            for band in bands:
                assert _min_separation([colour, band], kind) >= 30.0, (kind, channel, band)


def test_rate_bands_show_against_the_page_and_each_other():
    """Section 3.4: the light blue PS26 band (alpha 0.30) and the gold GWTC-5.0 band."""
    from matplotlib.colors import to_hex, to_rgb

    fill = 0.30 * np.array(to_rgb(grb_plot_style.C_PS26_BAND)) + 0.70
    ps26 = to_hex(fill).upper()
    for kind in _VISIONS:
        assert _min_separation(["#FFFFFF", ps26], kind) >= 11.0, kind
        assert _min_separation(["#FFFFFF", _lvk_fill()], kind) >= 14.0, kind
        assert _min_separation([ps26, _lvk_fill()], kind) >= 17.0, kind


def _classifier_class_keys():
    """The seven class labels the classifiers emit (minus BHNS ``M_disk``)."""
    import numpy as np

    from grb_classification import bns_display_classes, classify_bhns

    m1 = np.array([1.4, 1.6])
    m2 = np.array([1.3, 1.5])
    bns = set(bns_display_classes(m1, m2))
    bhns = set(classify_bhns(np.array([8.0, 6.0]), np.array([1.4, 1.4])))
    bhns.discard("M_disk")
    return bns | bhns


def test_class_label_maps_share_the_canonical_keys():
    """Both label maps are keyed by exactly the classifier output keys."""
    keys = _classifier_class_keys()
    assert set(CLASS_LABELS) == keys
    assert set(CLASS_LABELS_SHORT) == keys


def test_class_labels_match_grid_class_labels():
    """The display values reproduce the GRID_CLASS_LABELS strings (plus the
    background 'No GRB'), so every figure names the classes identically."""
    from grb_classification import GRID_CLASS_LABELS

    assert set(CLASS_LABELS.values()) == set(GRID_CLASS_LABELS.values()) | {"No GRB"}


def test_short_labels_collapse_to_full_labels():
    """Stripping the newline from a short label recovers a string whose tokens
    all appear in the matching full label, so the two maps cannot drift apart."""
    for key, full in CLASS_LABELS.items():
        short = CLASS_LABELS_SHORT[key]
        for token in short.replace("\n", " ").split():
            assert token in full, (key, token, full)


# Tol (2021) hex codes: bright, high-contrast, muted, dark, pale and vibrant sets.
REFERENCE_PALETTE = {
    "C_SB_BLUE": "#4477AA",
    "C_LB_HMNS": "#EE6677",
    "C_LB_DISK": "#EE6677",
    "C_FAINT": "#CCBB44",
    "C_NO_GRB": "#555555",
    "C_MODEL_A": "#004488",
    "C_PS26": "#332288",
    "C_DU25": "#44AA99",
    "C_BURNS26": "#DDAA33",
    "C_OBSERVED": "#AA3377",
    "C_OBS_GW": "#66CCEE",
    "C_GUIDE": "#BBBBBB",
    "C_TEXT": "#000000",
    "C_BOX_EDGE": "#DDDDDD",
    "C_SLOPE_GUIDE": "#555555",
    "C_POPULATION_DTD": "#000000",
    "C_INK": "#000000",
    "C_INK_SOFT": "#555555",
    "C_BACKGROUND": "#FFFFFF",
    "C_SHADE": "#DDDDDD",
}


@pytest.mark.parametrize("name", sorted(REFERENCE_PALETTE))
def test_palette_hex_matches_reference(name):
    assert getattr(grb_plot_style, name).lower() == REFERENCE_PALETTE[name].lower(), (
        f"{name} drift: module={getattr(grb_plot_style, name)} reference={REFERENCE_PALETTE[name]}"
    )


def test_apj_rcparams_carry_the_notebook_figure_defaults():
    """The setup cell takes its rcParams from here, so the keys it used to set
    by hand are pinned."""
    assert APJ_RCPARAMS["savefig.dpi"] == 300
    assert APJ_RCPARAMS["figure.dpi"] == 150
    assert APJ_RCPARAMS["xtick.top"] is True and APJ_RCPARAMS["ytick.right"] is True
    assert APJ_RCPARAMS["legend.fontsize"] == 7 and APJ_RCPARAMS["axes.labelsize"] == 9


def test_apj_rcparams_match_reference():
    assert APJ_RCPARAMS["font.size"] == 8
    assert APJ_RCPARAMS["font.family"] == ["serif"]
    assert APJ_RCPARAMS["font.serif"] == ["STIXGeneral"]
    assert APJ_RCPARAMS["mathtext.fontset"] == "stix"
    assert APJ_RCPARAMS["xtick.direction"] == "in"
    assert APJ_RCPARAMS["ytick.direction"] == "in"
    assert APJ_RCPARAMS["xtick.minor.visible"] is True
    assert APJ_RCPARAMS["ytick.minor.visible"] is True
    assert APJ_RCPARAMS["savefig.bbox"] == "tight"
    assert APJ_RCPARAMS["pdf.fonttype"] == 42 and APJ_RCPARAMS["ps.fonttype"] == 42
    import tol_colors as tc

    assert APJ_RCPARAMS["axes.prop_cycle"].by_key()["color"] == list(tc.bright)


def test_saved_pdf_embeds_truetype_not_type3(tmp_path):
    """A figure saved under the ApJ rcParams carries Type 42 (TrueType) fonts,
    text and mathtext alike, and no Type 3 font."""
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    with mpl.rc_context(APJ_RCPARAMS):
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        ax.plot([1, 2], [1, 2])
        ax.set_xlabel(r"$M_\mathrm{tot}\ (M_\odot)$")
        ax.set_ylabel("Rate (Gpc$^{-3}$ yr$^{-1}$)")
        out = tmp_path / "fonts.pdf"
        fig.savefig(out)
        plt.close(fig)
    raw = out.read_bytes()
    assert b"/Subtype /TrueType" in raw or b"/Subtype /CIDFontType2" in raw
    assert b"/Subtype /Type3" not in raw


def test_apply_apj_rcparams_updates_runtime():
    """``apply_apj_rcparams`` writes every entry from ``APJ_RCPARAMS``
    onto the active ``matplotlib.rcParams``."""
    pytest.importorskip("matplotlib")
    import matplotlib as mpl

    saved = {k: mpl.rcParams[k] for k in APJ_RCPARAMS}
    try:
        apply_apj_rcparams()
        for k, v in APJ_RCPARAMS.items():
            assert mpl.rcParams[k] == v, (k, mpl.rcParams[k], v)
    finally:
        mpl.rcParams.update(saved)


def test_model_grid_colors_cover_all_twenty_and_are_distinct():
    """The 20-model colour helper returns one distinct colour per variation."""
    from grb_io import BROEKGAARDEN21_MODELS
    from grb_plot_style import model_grid_colors

    colors = model_grid_colors()
    assert set(colors) == set(BROEKGAARDEN21_MODELS), (
        "model_grid_colors does not cover exactly the registry suffixes."
    )
    rounded = {tuple(round(c, 6) for c in rgba) for rgba in colors.values()}
    assert len(rounded) == len(colors), "model_grid_colors produced duplicate colours."


_M_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])
_LMS = np.array(
    [
        [0.31399022, 0.63951294, 0.04649755],
        [0.15537241, 0.75789446, 0.08670142],
        [0.01775239, 0.10944209, 0.87256922],
    ]
)
# Vienot, Brettel and Mollon (1999) dichromat projections.
_DICHROMAT = {
    "deuteranopia": np.array([[1.0, 0.0, 0.0], [0.9513092, 0.0, 0.04866992], [0.0, 0.0, 1.0]]),
    "protanopia": np.array([[0.0, 1.05118294, -0.05116099], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    "tritanopia": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.86744736, 1.86727089, 0.0]]),
}


def _lab(hexcode, cvd=None):
    """CIELab coordinates of a hex colour, optionally as a dichromat sees it."""
    rgb = np.array([int(hexcode[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    if cvd is not None:
        lin = lin @ _LMS.T @ _DICHROMAT[cvd].T @ np.linalg.inv(_LMS).T
        lin = np.clip(lin, 0.0, 1.0)
    xyz = lin @ _M_RGB2XYZ.T / _WHITE_D65
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.array([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])])


def _min_separation(hexes, cvd=None):
    """Smallest pairwise CIELab distance in a set of hex colours."""
    lab = np.array([_lab(h, cvd) for h in hexes])
    d = np.linalg.norm(lab[:, None] - lab[None, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


_VISIONS = (None, "deuteranopia", "protanopia", "tritanopia")


def test_model_grid_colors_are_the_tol_rainbow_in_family_order():
    """Model A keeps C_MODEL_A; the other 19 are Tol's discrete rainbow, handed
    out family by family so one physics knob occupies one stretch of it."""
    import tol_colors as tc
    from matplotlib.colors import to_hex

    from grb_io import BROEKGAARDEN21_MODELS
    from grb_plot_style import MODEL_GRID_COLORS

    assert set(MODEL_GRID_COLORS) == set(BROEKGAARDEN21_MODELS)
    assert MODEL_GRID_COLORS["A"] == C_MODEL_A
    assert len(set(MODEL_GRID_COLORS.values())) == 20, "duplicate colour in the set"
    rainbow = tc.rainbow_discrete(n_colors=19)
    others = [k for k in MODEL_GRID_COLORS if k != "A"]
    assert [MODEL_GRID_COLORS[k] for k in others] == [to_hex(rainbow(i)).upper() for i in range(19)]
    families = [BROEKGAARDEN21_MODELS[k]["family"] for k in others]
    runs = [f for i, f in enumerate(families) if i == 0 or f != families[i - 1]]
    assert len(runs) == len(set(runs)), "a family is split across the rainbow"


def test_model_grid_separation_survives_colour_vision_deficiency():
    """Smallest pairwise CIELab distance over the 20 models, per vision type.

    Floors sit just under the achieved values (12.1 / 8.9 / 10.4 / 4.4).  A
    regression means a hex was edited and two models collapsed onto each other.
    """
    from grb_plot_style import MODEL_GRID_COLORS

    hexes = list(MODEL_GRID_COLORS.values())
    for kind, floor in zip(_VISIONS, (12.0, 8.8, 10.3, 4.3), strict=True):
        got = _min_separation(hexes, kind)
        assert got >= floor, f"{kind or 'normal vision'}: minimum dE fell to {got:.1f}"


@pytest.mark.parametrize(
    "names",
    [
        # GRB classes with the observed overlay (Sections 3 and 4).
        ("C_SB_BLUE", "C_LB_HMNS", "C_FAINT", "C_NO_GRB", "C_OBSERVED"),
        # Formation channels (Section 3.4).
        ("C_CHANNEL_I", "C_CHANNEL_II", "C_CHANNEL_III", "C_CHANNEL_IV", "C_CHANNEL_V"),
        # Section 4.3: channels I and IV against the black population curve.
        ("C_SEQ_CHANNEL_I", "C_SEQ_CHANNEL_IV", "C_POPULATION_DTD"),
        # Section 3.5: the sbGRB model, two references and the observations.
        ("C_SB_BLUE", "C_PS26", "C_DU25", "C_OBSERVED", "C_BURNS26", "C_INK"),
        # Section 5: model curves, the observed curves and the stellar-light reference.
        ("C_SB_BLUE", "C_LB_HMNS", "C_INK", "C_GUIDE"),
    ],
)
def test_colours_sharing_a_figure_stay_apart_under_colour_vision_deficiency(names):
    """Colours drawn together keep a CIELab distance of at least 10 in every
    vision type.  The pre-Tol channel palette reached 1.1 under deuteranopia
    (channels I and V)."""
    hexes = [getattr(grb_plot_style, n) for n in names]
    for kind in _VISIONS:
        got = _min_separation(hexes, kind)
        assert got >= 10.0, f"{names} under {kind or 'normal vision'}: dE = {got:.1f}"


def test_mass_plane_cmap_is_tol_iridescent_and_starts_visible():
    """Figure 1 map: the faintest filled cell is not white, the top is dark, empty is white."""
    import tol_colors as tc
    from matplotlib.colors import to_hex

    from grb_plot_style import mass_plane_cmap

    cmap = mass_plane_cmap()
    assert to_hex(cmap(1.0)) == to_hex(tc.iridescent(1.0))
    assert _lab(to_hex(cmap(0.0)).upper())[0] < 97.0, "faintest cell must not read as empty"
    assert _lab(to_hex(cmap(1.0)).upper())[0] < 30.0
    assert to_hex(cmap.get_under()) == "#ffffff" and to_hex(cmap.get_bad()) == "#ffffff"


def test_sequence_channels_stay_apart_from_the_literature_in_the_index_panel():
    """Channels I and IV share the 3f / 3g index panel with the published DTD fits."""
    from grb_plot_style import C_SEQ_CHANNEL_I, C_SEQ_CHANNEL_IV, LITERATURE_DTD_PALETTE

    for ch in (C_SEQ_CHANNEL_I, C_SEQ_CHANNEL_IV):
        for lit in LITERATURE_DTD_PALETTE.values():
            for kind in _VISIONS:
                assert _min_separation([ch, lit], kind) >= 10.0, (ch, lit, kind)


def test_model_grid_colors_rejects_an_unknown_suffix():
    """A model with no entry is an error, not a colormap fallback.

    Falling back would give the new model a colour that changes whenever the
    registry grows, so it would not match between the BNS and BHNS panels.
    """
    from grb_plot_style import model_grid_colors

    with pytest.raises(KeyError, match="MODEL_GRID_COLORS"):
        model_grid_colors(models={"NOT_A_MODEL": {"family": "fiducial"}})


def _segments(ax):
    """Every consecutive finite point pair actually joined by a drawn line."""
    import numpy as np

    out = []
    for line in ax.lines:
        x, y = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
        good = np.isfinite(x) & np.isfinite(y)
        joined = good[:-1] & good[1:]
        out += [(x[i], x[i + 1]) for i in np.flatnonzero(joined)]
    return out


def test_plot_flagged_curve_joins_the_artifact_boundary():
    """The step at the flag boundary is drawn as a step, not as a gap.

    ``plot_flagged_curve`` renders the unflagged and flagged runs as two
    separate series, so the segment spanning the change of state belongs
    to neither.  On the Section 3.2 panel that segment carries the
    Broekgaarden+ 2022 common-envelope lambda step, the feature the shaded
    band exists to point at, and leaving it out reads as missing data
    rather than as a jump in the yield.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from grb_plot_style import plot_flagged_curve

    x = np.arange(6.0)
    y = np.array([1.0, 1.0, 1.0, 3.0, 3.0, 3.0])
    art = np.array([False, False, False, True, True, True])

    fig, ax = plt.subplots()
    plot_flagged_curve(ax, x, y, "k", artifact=art)
    seg = _segments(ax)
    plt.close(fig)

    assert (2.0, 3.0) in seg, (
        "no line segment spans the artifact boundary: the curve breaks exactly "
        "where the CE-lambda step is."
    )
    # The bridge must not double the markers at either endpoint, and must not
    # invent joins across a genuine gap.
    assert seg.count((2.0, 3.0)) == 1
    y_gap = y.copy()
    y_gap[3] = 0.0  # an empty bin: eta = 0 is not drawable on a log ordinate
    fig, ax = plt.subplots()
    plot_flagged_curve(ax, x, y_gap, "k", artifact=art)
    seg_gap = _segments(ax)
    plt.close(fig)
    assert (2.0, 3.0) not in seg_gap, "bridged across an undrawable point"


def test_plot_flagged_curve_marker_applies_to_solid_and_faded():
    """Marker shape carries across the artifact flag.

    Two Section 3.2 classes share the palette red and are told apart by
    shape, so a shape that reverted to the default inside the shaded band
    would merge them exactly where the CE-lambda step is.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from grb_plot_style import plot_flagged_curve

    x = np.arange(6.0)
    y = np.full(6, 2.0)
    art = np.array([False, False, False, True, True, True])

    fig, ax = plt.subplots()
    plot_flagged_curve(ax, x, y, "k", marker="^", artifact=art)
    shapes = {line.get_marker() for line in ax.lines if line.get_marker() not in (None, "None", "")}
    plt.close(fig)

    assert shapes == {"^"}, f"marker not carried through every state: {shapes}"


def test_weighted_kde_per_dex_matches_exact_reflected_kernel_sum():
    """The binned KDE equals a direct weighted Gaussian sum with mirror images at both ends."""
    from grb_plot_style import weighted_kde_per_dex

    rng = np.random.default_rng(7)
    t = 10 ** rng.uniform(0.5, 4.1, 3000)
    w = rng.uniform(0.1, 2.0, t.size)
    lo, hi, bw = 3.0, 14100.0, 0.04
    x, d = weighted_kde_per_dex(t, w, lo, hi, bw)
    xs = np.log10(x[::150])
    lt, a, b = np.log10(t), np.log10(lo), np.log10(hi)
    exact = sum(
        np.exp(-0.5 * ((xs[:, None] - c[None, :]) / bw) ** 2) @ w
        for c in (lt, 2 * a - lt, 2 * b - lt)
    ) / (w.sum() * bw * np.sqrt(2 * np.pi))
    assert np.allclose(d[::150], exact, rtol=2e-3)


def test_weighted_kde_per_dex_normalised_and_flat_for_log_uniform():
    """A log-uniform sample has dp/dlog10 t = 1/range, including at the reflected edges."""
    from grb_plot_style import weighted_kde_per_dex

    rng = np.random.default_rng(8)
    lo, hi = 10.0, 1e4
    t = 10 ** rng.uniform(1.0, 4.0, 400_000)
    x, d = weighted_kde_per_dex(t, np.ones_like(t), lo, hi, 0.04)
    assert np.trapezoid(d, np.log10(x)) == pytest.approx(1.0, abs=2e-3)
    assert np.allclose(d, 1.0 / 3.0, rtol=0.03), (d[0], d[-1], d.min(), d.max())


def test_weighted_kde_per_dex_weights_matter():
    """Weighting one half of a sample up moves the mass there, as STROOPWAFEL weights must."""
    from grb_plot_style import weighted_kde_per_dex

    t = np.r_[np.full(1000, 100.0), np.full(1000, 1000.0)]
    w = np.r_[np.full(1000, 3.0), np.full(1000, 1.0)]
    x, d = weighted_kde_per_dex(t, w, 10.0, 1e4, 0.05)
    lx = np.log10(x)
    left = np.trapezoid(d[lx < 2.5], lx[lx < 2.5])
    assert left == pytest.approx(0.75, abs=0.01)


def test_literature_dtd_palette_covers_every_literature_entry():
    from grb_delay_times import SGRB_DTD_POWERLAW_LITERATURE
    from grb_plot_style import LITERATURE_DTD_PALETTE

    assert set(LITERATURE_DTD_PALETTE) == set(SGRB_DTD_POWERLAW_LITERATURE)
    # One colour per study; the two Maoz and Nakar populations are one fit.
    studies = {k.split("_slow")[0].split("_fast")[0]: v for k, v in LITERATURE_DTD_PALETTE.items()}
    assert len(set(studies.values())) == len(studies)
    assert LITERATURE_DTD_PALETTE["MN25_slow"] == LITERATURE_DTD_PALETTE["MN25_fast"]
    assert C_MODEL_A not in LITERATURE_DTD_PALETTE.values()
    # Tol's muted set, without the indigo that sits near Model A's dark blue, and one
    # high-contrast yellow.
    import tol_colors as tc

    muted = set(tc.muted) - {tc.muted.indigo}
    assert set(LITERATURE_DTD_PALETTE.values()) <= muted | {tc.high_contrast.yellow}
    for kind in _VISIONS:
        assert _min_separation(sorted(set(studies.values())), kind) >= 10.0, kind


def test_weighted_kde_direct_sum_matches_the_binned_evaluation():
    """Both forms cut the kernel at 4 sigma and reflect at the range ends."""
    from grb_plot_style import weighted_kde_direct_per_dex, weighted_kde_per_dex

    rng = np.random.default_rng(5)
    t = 10 ** rng.uniform(1.0, 4.1, 3000)
    w = rng.uniform(0.1, 2.0, t.size)
    x, d = weighted_kde_per_dex(t, w, 3.0, 14100.0, 0.04)
    sub = np.arange(50, x.size, 100)
    direct = weighted_kde_direct_per_dex(t, w, x[sub], 3.0, 14100.0, 0.04)
    ok = direct > 1e-3 * direct.max()
    np.testing.assert_allclose(d[sub][ok], direct[ok], rtol=0.02)


def test_weighted_kde_direct_reflects_at_the_upper_cut():
    """A sample piled against x_hi keeps its height there instead of halving."""
    from grb_plot_style import weighted_kde_direct_per_dex

    t = np.full(10, 14000.0)
    x_hi = 14100.0
    at_cut = weighted_kde_direct_per_dex(t, np.ones(10), [x_hi], 3.0, x_hi, 0.04)[0]
    one_side = np.exp(-0.5 * (np.log10(x_hi / 14000.0) / 0.04) ** 2) / (0.04 * np.sqrt(2 * np.pi))
    assert at_cut == pytest.approx(2.0 * one_side, rel=1e-3)


def test_population_dtd_colour_stands_apart_from_the_channels():
    from matplotlib.colors import to_rgb

    from grb_plot_style import C_POPULATION_DTD, CHANNEL_PALETTE

    for channel in ("I", "IV"):
        gap = np.linalg.norm(
            np.subtract(to_rgb(C_POPULATION_DTD), to_rgb(CHANNEL_PALETTE[channel]))
        )
        assert gap > 0.3, channel


def test_literature_tags_cover_the_literature_table():
    from grb_delay_times import SGRB_DTD_POWERLAW_LITERATURE
    from grb_plot_style import LITERATURE_DTD_PALETTE, LITERATURE_DTD_TAGS

    assert set(LITERATURE_DTD_TAGS) == set(SGRB_DTD_POWERLAW_LITERATURE)
    assert set(LITERATURE_DTD_TAGS) == set(LITERATURE_DTD_PALETTE)


def test_draw_dtd_literature_indices_keeps_every_mark_inside_the_axis():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from grb_delay_times import SGRB_DTD_POWERLAW_LITERATURE
    from grb_plot_style import draw_dtd_literature_indices

    fig, ax = plt.subplots()
    ylim = (-2.5, -0.4)
    xs = draw_dtd_literature_indices(ax, SGRB_DTD_POWERLAW_LITERATURE, 5.0, ylim, spacing=0.5)
    assert xs.size == len(SGRB_DTD_POWERLAW_LITERATURE)
    assert np.allclose(np.diff(xs), 0.5)
    for line in ax.get_lines():
        y = np.asarray(line.get_ydata(), dtype=float)
        assert y.min() >= ylim[0] and y.max() <= ylim[1], line
    plt.close(fig)


def _window_fit(alpha, ess=1000.0):
    return dict(alpha=alpha, sigma=0.01, ess=ess)


def _marks(ax):
    return [ln for ln in ax.get_lines() if ln.get_marker() not in ("None", None, "")]


def test_draw_dtd_window_indices_leaves_out_sparse_fits():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from grb_plot_style import draw_dtd_window_indices

    fig, ax = plt.subplots()
    grid = [_window_fit(-1.0), _window_fit(-1.5, ess=50.0)]
    cosmic = [_window_fit(-1.2), _window_fit(-1.4, ess=50.0)]
    draw_dtd_window_indices(ax, 0.0, grid, cosmic, "k", ess_min=100.0)
    ys = sorted(float(ln.get_ydata()[0]) for ln in _marks(ax))
    assert ys == [-1.2, -1.0], "only the first window survives, in both weightings"
    assert len(ax.get_lines()) == 3, "one join line, between the two that remain"
    plt.close(fig)

    fig, ax = plt.subplots()
    draw_dtd_window_indices(ax, 0.0, None, cosmic, "k", ess_min=100.0)
    assert len(_marks(ax)) == 1 and len(ax.get_lines()) == 1, "no partner, so no join line"
    draw_dtd_window_indices(ax, 1.0, None, None, "k")
    assert len(ax.get_lines()) == 1
    plt.close(fig)


def test_label_dtd_literature_groups_names_both_groups_between_their_members():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from grb_delay_times import SGRB_DTD_POWERLAW_LITERATURE as lit
    from grb_plot_style import draw_dtd_literature_indices, label_dtd_literature_groups

    fig, ax = plt.subplots()
    xs = draw_dtd_literature_indices(ax, lit, 5.0, (-2.5, -0.4), spacing=0.5)
    before = len(ax.get_lines())
    label_dtd_literature_groups(ax, xs, lit, "0.5", "k")
    keys = list(lit)
    last_sgrb, first_non = xs[keys.index("WP15")], xs[keys.index("MN25_slow")]
    divider = ax.get_lines()[before].get_xdata()[0]
    assert last_sgrb < divider < first_non
    labels = [
        t.get_text()
        for t in ax.texts
        if "short GRBs" in t.get_text() or t.get_text() == "Milky Way"
    ]
    assert len(labels) == 2
    plt.close(fig)


def test_notebook_code_cells_name_no_literal_colour():
    """Every colour in grb_main.ipynb comes from a grb_plot_style constant.  A
    keyword such as ``color='k'`` or ``mec='0.6'`` bypasses the palette and the
    colour-vision test above, so none may appear in a code cell."""
    import json
    import re
    from pathlib import Path

    nb = json.loads((Path(__file__).resolve().parents[2] / "grb_main.ipynb").read_text())
    value = r"""(['"])(?:k|w|black|white|gr[ae]y|red|blue|green|orange|purple|yellow|C\d|tab:\w+|0?\.\d+|#[0-9A-Fa-f]{3,8})\1"""
    keyword = r"\b(?:\w*colou?rs?|fc|ec|mfc|mec|foreground|facecolors?|edgecolors?|ecolor)\s*=\s*"
    found = []
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        for n, line in enumerate("".join(cell["source"]).splitlines(), 1):
            if re.search(keyword + value, line) or re.search(r"\belse\s+" + value, line):
                found.append(f"cell {i} line {n}: {line.strip()}")
    assert not found, "literal colours in grb_main.ipynb:\n" + "\n".join(found)
