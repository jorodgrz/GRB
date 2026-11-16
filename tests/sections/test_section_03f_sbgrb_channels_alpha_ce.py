"""Section 3f: sbGRB channels I and IV along the alpha_CE sequence.

Source-level checks on the cell, and data-bound checks of the numbers its caption
quotes, including the match to the sbGRB panel of Section 3b.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
_NB_PATH = os.path.join(_REPO_ROOT, "grb_main.ipynb")
_DATA = os.path.join(_REPO_ROOT, "data")
_I, _IV = "I  Stable MT + CE", "IV  Double-core CE"
_SEQUENCE = ("alpha0p1", "F", "A", "G", "alpha10")
_LO, _HI, _BW = 3.0, 14100.0, 0.04


def _section_cells():
    with open(_NB_PATH) as fh:
        cells = json.load(fh)["cells"]
    i = next(k for k, c in enumerate(cells) if "".join(c["source"]).startswith("## 3f."))
    code, caption = cells[i + 1], cells[i + 2]
    assert code["cell_type"] == "code"
    assert "".join(caption["source"]).startswith("**Figure 3f.**")
    return "".join(code["source"]), "".join(caption["source"])


@pytest.mark.unit
def test_section_3f_cell_keeps_the_conventions():
    src, caption = _section_cells()
    assert (
        "ALPHA_CE_3f = (('alpha0p1', 0.1), ('F', 0.5), ('A', 1.0), ('G', 2.0), ('alpha10', 10.0))"
        in src
    )
    assert "KDE_BW_DEX_3f = 0.04" in src
    assert "cold_stable_ns_mask" in src
    assert "CH_COLORS[_I_3f]" in src and "CH_COLORS[_IV_3f]" in src
    assert "('wc', '-'" in src and "'grid Z')" in src, "both weightings are drawn"
    assert "_POP_STYLE_3f" in src and "np.ones(_d['t'].size, dtype=bool)" in src, "population DTD"
    assert "drop_failed_ce=False" in src, "the failed-CE sensitivity is printed"
    # Only TNG100-1 is drawn; the other two tables are printed and tabulated.  The
    # population fit lines stay off the curve panels.
    assert "_BOXES_3f = (('TNG50-1', 'wc50'), ('TNG100-1', 'wc'), ('TNG300-1', 'wc300'))" in src
    assert "for _wk, _ls, _lw, _ in _WT_3f:" in src, (
        "the panels draw only cosmic (TNG100-1) and grid"
    )
    assert "tng_box_shades" not in src and "_BOX_MARKER_3f" not in src
    assert "_ax.plot(_tt, _pl" not in src and "_FIT_STYLE_3f" not in src
    assert "TNG table" in caption
    # Each line pattern has one meaning: plain dashes are only the grid-Z channels.
    assert "(0, (3, 1.5)), 0.8, 'grid Z'" in src
    assert (
        "_POP_STYLE_3f = {'wc': DTD_POPULATION_LINES['cosmic'], 'w': DTD_POPULATION_LINES['grid']}"
        in src
    )
    assert "powerlaw_indices_in_windows" in src, "the index is fixed-window maximum likelihood"
    # Bottom panel: one helper draws both windows, cosmic Z filled and grid Z open; the
    # peak-start fits stay printed checks.
    assert "draw_dtd_window_indices(ax_al" in src
    assert "marker=DTD_WINDOW_MARKERS[j]" in src, "one marker per window in the legend pairs"
    assert "cosmic Z (filled)" in src and "grid Z (open)" in src
    assert "peak to 14.1 Gyr" not in src, "the drawn index does not start at the peak"
    assert "Filled is cosmic $Z$, open is grid $Z$" in caption
    assert "0.1 to 1 Gyr (circles) and 1 to 14.1 Gyr (triangles)" in caption
    # Six marker columns per model need dividers, and the caption says what they are.
    assert "ax_al.axvline(_i + 0.5, color=C_GUIDE, lw=0.6, ls=':', zorder=0)" in src
    assert "for _i in range(_nm_3f - 1):" in src
    # The indices carry no bars; the caption quotes the sampling errors instead.
    import inspect

    from grb_plot_style import draw_dtd_window_indices

    assert "errorbar" not in inspect.getsource(draw_dtd_window_indices)
    assert "errorbar" not in src and "Capped bars" not in caption
    # Squares and diamonds belong to the literature, and channels are named as channels.
    assert (
        "(_mk_3f(0, True), _mk_3f(1, True))" in src
        and "(_mk_3f(0, False), _mk_3f(1, False))" in src
    )
    assert (
        "marker='s', ms=3.2, mfc='0.6'" not in src and "marker='s', ms=3.2, mfc='white'" not in src
    )
    assert "'Channel ' + _pretty_ch(_I_3f)" in src and "'Channel ' + _pretty_ch(_IV_3f)" in src
    assert (
        "label_dtd_literature_groups(ax_al, _lit_x_3f, SGRB_DTD_POWERLAW_LITERATURE, C_GUIDE, C_TEXT)"
        in src
    )
    # The gate on a fit is its effective sample; k-hat does not apply to capped mixture weights.
    assert "khat" not in src and "reliable" not in src
    for ext in ("png", "pdf"):
        assert f"plots/delay_time_sbgrb_channels_alpha_ce.{ext}" in src
    for text in (src, caption):
        assert "–" not in text and "—" not in text


def _load():
    from grb_classify import (
        FORMATION_CHANNEL_INPUTS,
        classify_bns_2024,
        classify_formation_channels,
    )
    from grb_io import (
        DEFAULT_BHNS_PATH,
        DEFAULT_BNS_PATH,
        METALLICITY_GRID,
        filter_systems,
        load_bns_with_channels,
        verify_shared_metallicity_prior,
    )
    from grb_physics import M_TOV, cold_stable_ns_mask
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point, cosmic_z_weights

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    rng = verify_shared_metallicity_prior(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH)
    F = cosmic_sf_mass_fraction_per_grid_point(grid, rng, tng_box="TNG100-1")
    out = {}
    for s in _SEQUENCE:
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        b = load_bns_with_channels(path, expected_model=s)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
        ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
        t, w, Z = b["delay_time"][m], b["weights"][m], b["metallicity"][m]
        out[s] = dict(
            t=t,
            w=w,
            Z=Z,
            wc=cosmic_z_weights(w, Z, grid, F),
            I=ch[_I][m],
            IV=ch[_IV][m],
            top=Z == grid[-1],
        )
    return out


def _curve(d, q, wk):
    from grb_plot_style import weighted_kde_per_dex

    wv = d[wk]
    x, p = weighted_kde_per_dex(d["t"][q], wv[q], _LO, _HI, _BW)
    xg = x / 1e3
    return xg, p * wv[q].sum() / wv.sum() / (xg * np.log(10.0))


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_numbers_match_the_caption():
    a = _load()

    def share(s, c, wk):
        return a[s][wk][a[s][c]].sum() / a[s][wk].sum()

    grid_I = [share(s, "I", "w") for s in _SEQUENCE]
    assert grid_I == pytest.approx([0.976, 0.908, 0.590, 0.432, 0.394], abs=0.001)
    assert all(x > y for x, y in zip(grid_I, grid_I[1:])), "steady under grid Z"
    cos_I = [share(s, "I", "wc") for s in _SEQUENCE]
    assert cos_I == pytest.approx([0.986, 0.917, 0.526, 0.407, 0.678], abs=0.001)
    assert all(share(s, "IV", "w") > 0 for s in _SEQUENCE)

    # Without the top cell: the same ordering, with Model A moving most.
    no_top = [
        a[s]["wc"][a[s]["I"] & ~a[s]["top"]].sum() / a[s]["wc"][~a[s]["top"]].sum()
        for s in _SEQUENCE
    ]
    assert no_top == pytest.approx([0.983, 0.925, 0.629, 0.451, 0.685], abs=0.001)
    assert np.argsort(no_top).tolist() == np.argsort(cos_I).tolist()

    # alpha_CE = 10: the decomposition of the reversal.
    j = a["alpha10"]
    hi = j["Z"] > 0.0105
    above_c = j["wc"][hi].sum() / j["wc"].sum()
    assert j["w"][hi].sum() / j["w"].sum() == pytest.approx(0.074, abs=0.001)
    assert above_c == pytest.approx(0.335, abs=0.001)
    i_above = j["wc"][hi & j["I"]].sum() / j["wc"][hi].sum()
    i_below_c = j["wc"][~hi & j["I"]].sum() / j["wc"][~hi].sum()
    i_below_g = j["w"][~hi & j["I"]].sum() / j["w"][~hi].sum()
    assert i_above == pytest.approx(0.784, abs=0.001)
    assert i_below_c == pytest.approx(0.625, abs=0.001)
    assert i_below_g == pytest.approx(0.362, abs=0.001)
    assert above_c * i_above + (1 - above_c) * i_below_g == pytest.approx(0.50, abs=0.005)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_curve_shapes_match_the_caption():
    a = _load()
    for s in _SEQUENCE:
        for wk in ("w", "wc"):
            xg, p_i = _curve(a[s], a[s]["I"], wk)
            _, p_iv = _curve(a[s], a[s]["IV"], wk)
            # Channel IV rises first in every model and weighting.
            assert xg[np.argmax(p_iv > 1e-3)] < xg[np.argmax(p_i > 1e-3)], (s, wk)
            if s != "alpha10":
                assert 40.0 < xg[p_i.argmax()] * 1e3 < 48.0, (s, wk)
            else:
                assert p_i.max() < 0.3, wk

    xg, p_i = _curve(a["G"], a["G"]["I"], "w")
    _, p_iv = _curve(a["G"], a["G"]["IV"], "w")
    assert p_i[np.argmin(np.abs(xg - 1.0))] / p_iv[np.argmin(np.abs(xg - 1.0))] == pytest.approx(
        0.28, abs=0.01
    )


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_model_a_grid_curve_is_the_section_3b_panel():
    """The Section 3b construction, written out, gives the same channel I curve."""
    from grb_plot_style import weighted_kde_per_dex

    d = _load()["A"]
    q = d["I"]
    x, p = weighted_kde_per_dex(d["t"][q], d["w"][q], _LO, _HI, _BW)
    xg = x / 1e3
    panel_3b = p * (d["w"][q].sum() / d["w"].sum()) / (xg * np.log(10.0))
    np.testing.assert_allclose(_curve(d, q, "w")[1], panel_3b, rtol=1e-12, atol=1e-12)
    assert panel_3b.max() == pytest.approx(11.24, abs=0.01)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_population_is_the_sum_of_all_channels_and_only_v_iii_remain():
    a = _load()
    for s in _SEQUENCE:
        d = a[s]
        for wk in ("w", "wc"):
            rest = 1.0 - (d[wk][d["I"]].sum() + d[wk][d["IV"]].sum()) / d[wk].sum()
            assert rest <= 0.0348, (s, wk)
    assert a["F"]["w"][~a["F"]["I"] & ~a["F"]["IV"]].sum() / a["F"]["w"].sum() == pytest.approx(
        0.0347, abs=0.0002
    )


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_files_carry_the_stated_alpha_ce():
    """The value comes from each file's own common-envelope table, not the registry."""
    import h5py

    for s, alpha in zip(_SEQUENCE, (0.1, 0.5, 1.0, 2.0, 10.0)):
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        with h5py.File(path, "r") as f:
            vals = np.unique(np.round(f["commonEnvelopes"]["alphaCE"][...].squeeze(), 6))
        assert vals.tolist() == [alpha], s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_raw_files_reproduce_the_pipeline_class():
    """The class rebuilt from the HDF5 columns, without the project loader."""
    import h5py

    a = _load()
    for s in _SEQUENCE:
        with h5py.File(os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5"), "r") as f:
            d = f["doubleCompactObjects"]

            def col(name, table=d):
                return table[name][...].squeeze()

            m1, m2 = col("M1"), col("M2")
            ce = f["commonEnvelopes"]
            bad = np.unique(
                ce["randomSeed"][...].squeeze()[
                    ce["immediateRLOFAfterCEE"][...].squeeze().astype(bool)
                ]
            )
            sel = (
                col("mergesInHubbleTimeFlag").astype(bool)
                & (np.maximum(m1, m2) <= 2.2)
                & ~np.isin(col("seed"), bad)
                & (m1 + m2 < 1.2 * 2.2)
            )
            raw_t, raw_w = (col("tc") + col("tform"))[sel], col("weight")[sel]
        assert raw_t.size == a[s]["t"].size, s
        np.testing.assert_allclose(np.sort(raw_t), np.sort(a[s]["t"]))
        assert raw_w.sum() == pytest.approx(a[s]["w"].sum(), rel=1e-12), s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_shares_do_not_depend_on_how_f_i_is_built():
    """F_i rebuilt directly from the TNG table moves the shares by under 0.001."""
    import h5py
    from astropy.cosmology import Planck15

    from grb_io import METALLICITY_GRID
    from grb_rates import cosmic_z_weights

    with h5py.File(os.path.join(_DATA, "SFRMetallicityFromGasWithMetalsTNG100-1.hdf5"), "r") as f:
        z, edges, sfr = f["Redshifts"][...], f["MetalBins"][...], f["Sfr"][...]
    order = np.argsort(z)
    z, sfr = z[order], sfr[order]
    keep = z <= 10.0
    per_bin = (sfr[keep] * np.gradient(Planck15.age(z[keep]).value)[:, None]).sum(0)
    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    cell = np.r_[-np.inf, 0.5 * (np.log(grid[:-1]) + np.log(grid[1:])), np.inf]
    lb = np.log(edges)
    F = np.zeros(grid.size)
    for lo, hi, amount in zip(lb[:-1], lb[1:], per_bin):
        F += (
            amount
            * np.clip(np.minimum(hi, cell[1:]) - np.maximum(lo, cell[:-1]), 0, None)
            / (hi - lo)
        )
    F /= F.sum()
    a = _load()
    for s in _SEQUENCE:
        d = a[s]
        wc = cosmic_z_weights(d["w"], d["Z"], grid, F)
        assert wc[d["I"]].sum() / wc.sum() == pytest.approx(
            d["wc"][d["I"]].sum() / d["wc"].sum(), abs=0.001
        ), s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_share_sampling_errors_and_robustness_match_the_caption():
    from grb_classify import (
        FORMATION_CHANNEL_INPUTS,
        classify_bns_2024,
        classify_formation_channels,
    )
    from grb_io import METALLICITY_GRID, filter_systems, load_bns_with_channels
    from grb_physics import M_TOV, cold_stable_ns_mask
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point, cosmic_z_weights

    a = _load()
    rng = np.random.default_rng(4)
    for s in _SEQUENCE:
        d = a[s]
        for wk in ("w", "wc"):
            for c in ("I", "IV"):
                vals = []
                for _ in range(60):
                    j = rng.integers(0, d["t"].size, d["t"].size)
                    vals.append(d[wk][j][d[c][j]].sum() / d[wk][j].sum())
                assert np.std(vals) < 0.0055, (s, wk, c)

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid, (float(grid[0]), float(grid[-1])), tng_box="TNG100-1"
    )
    expect_kept = (0.981, 0.739, 0.342, 0.328, 0.675)
    expect_edge = (0.987, 0.926, 0.541, 0.394, 0.654)
    for s, kept, edge in zip(_SEQUENCE, expect_kept, expect_edge):
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        b = load_bns_with_channels(path, expected_model=s, drop_failed_ce=False)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
        ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
        wc = cosmic_z_weights(b["weights"][m], b["metallicity"][m], grid, F)
        assert wc[ch[_I][m]].sum() / wc.sum() == pytest.approx(kept, abs=0.001), s

        b = load_bns_with_channels(path, expected_model=s)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
        assert (
            classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV, hmns_factor=1.15)[
                "sbGRB + blue KN"
            ].sum()
            == 0
        ), s
        m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV, hmns_factor=1.25)["sbGRB + blue KN"]
        wc = cosmic_z_weights(b["weights"][m], b["metallicity"][m], grid, F)
        assert wc[ch[_I][m]].sum() / wc.sum() == pytest.approx(edge, abs=0.001), s


def _alpha_scipy(t, w, t_lo, t_hi=_HI):
    """Weighted truncated power-law MLE written out, without grb_rates."""
    from scipy.optimize import minimize_scalar

    s = (t >= t_lo) & (t <= t_hi)
    log_t, ws = np.log(t[s]), w[s]

    def nll(a):
        q = a + 1.0
        return -(ws * (a * log_t - np.log((t_hi**q - t_lo**q) / q))).sum()

    return minimize_scalar(nll, bounds=(-9.0, 1.0), method="bounded", options={"xatol": 1e-6}).x


def _line(t, w, t_lo, t_hi=_HI, dex=0.1):
    """Log-log line through weighted 0.1 dex bins, written out, without grb_rates."""
    n = max(int(round(np.log10(t_hi / t_lo) / dex)), 3)
    e = np.geomspace(t_lo, t_hi, n + 1)
    h = np.histogram(t, e, weights=w)[0]
    k = h > 0
    return np.polyfit(np.log10(np.sqrt(e[:-1] * e[1:]))[k], np.log10(h[k] / np.diff(e)[k]), 1)[0]


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_windowed_indices_match_the_caption_and_an_independent_fit():
    """Every drawn index from a likelihood written out with scipy, and the log-log check."""
    from grb_rates import powerlaw_indices_in_windows

    expected = {  # (0.1 to 1 Gyr grid, cosmic), (1 to 14.1 Gyr grid, cosmic)
        ("alpha0p1", None): ((-1.145, -1.155), (-1.427, -1.080)),
        ("F", None): ((-1.089, -1.399), (-0.639, -0.737)),
        ("A", None): ((-1.195, -0.939), (-1.189, -1.401)),
        ("G", None): ((-1.333, -1.064), (-1.327, -1.122)),
        ("alpha10", None): ((-0.600, -0.241), (-0.956, -1.008)),
        ("alpha0p1", "I"): ((-1.136, -1.148), (-1.425, -1.078)),
        ("F", "I"): ((-1.123, -1.469), (-0.600, -0.698)),
        ("A", "I"): ((-1.100, -0.910), (-1.065, -1.434)),
        ("G", "I"): ((-1.693, -1.434), (-1.132, -0.883)),
        ("alpha10", "I"): ((-0.493, 0.034), (-0.992, -1.068)),
        ("alpha0p1", "IV"): ((-1.432, -1.463), (-1.637, -1.685)),
        ("F", "IV"): ((-1.008, -1.077), (-1.427, -1.495)),
        ("A", "IV"): ((-1.266, -0.963), (-1.399, -1.369)),
        ("G", "IV"): ((-1.178, -0.932), (-1.383, -1.209)),
        ("alpha10", "IV"): ((-0.671, -0.713), (-0.935, -0.845)),
    }
    _, caption = _section_cells()
    a = _load()
    for (s, c), by_window in expected.items():
        d = a[s]
        q = np.ones(d["t"].size, dtype=bool) if c is None else d[c]
        for j, wk in enumerate(("w", "wc")):
            fits = powerlaw_indices_in_windows(d["t"][q], d[wk][q])
            for k, (lo, hi) in enumerate(((100.0, 1e3), (1e3, _HI))):
                want = by_window[k][j]
                assert fits[k]["alpha"] == pytest.approx(want, abs=0.0006), (s, c, wk, k)
                assert _alpha_scipy(d["t"][q], d[wk][q], lo, hi) == pytest.approx(
                    fits[k]["alpha"], abs=1e-5
                ), (s, c, wk, k)
                assert _line(d["t"][q], d[wk][q], lo, hi) == pytest.approx(
                    fits[k]["alpha_loglog"], abs=1e-9
                ), (s, c, wk, k)
                if c is None:  # the caption tabulates the whole-class windows only
                    assert f"${want:+.3f}$" in caption, (s, c, wk, k)
                assert fits[k]["ess"] >= 100.0, "every window drawn holds a real sample"
                limit = 0.032 if c is None else (0.035 if c == "I" else 0.139)
                assert fits[k]["sigma"] <= limit + 0.0005, (s, c, wk, k)
                # The line agrees closely for the population, least where a channel rises.
                gap = abs(fits[k]["alpha"] - fits[k]["alpha_loglog"])
                assert gap <= (0.07 if c is None else 0.166), (s, c, wk, k)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_peak_start_checks_match_the_caption():
    from grb_plot_style import weighted_kde_per_dex

    expected = {  # MLE from the peak, line from the peak, grid and cosmic
        "alpha0p1": ((-1.287, -1.046), (-1.303, -1.041)),
        "F": ((-0.849, -1.023), (-0.866, -0.995)),
        "A": ((-1.311, -1.130), (-1.247, -1.150)),
        "G": ((-1.407, -1.164), (-1.371, -1.141)),
        "alpha10": ((-0.724, -0.626), (-0.652, -0.516)),
    }
    a = _load()
    for s, (mle, line) in expected.items():
        d = a[s]
        for j, wk in enumerate(("w", "wc")):
            x, p = weighted_kde_per_dex(d["t"], d[wk], _LO, _HI, _BW)
            t_pk = x[np.argmax(p / x)]
            assert _alpha_scipy(d["t"], d[wk], t_pk) == pytest.approx(mle[j], abs=0.002), (s, wk)
            assert _line(d["t"], d[wk], t_pk) == pytest.approx(line[j], abs=0.002), (s, wk)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_alpha_ce_ten_channel_slope_change_flips_with_the_fit_start():
    """Channel I starts at 48 and 464 Myr, so the peak-start change is not physical."""
    from grb_plot_style import weighted_kde_per_dex

    d = _load()["alpha10"]
    q = d["I"]
    peak, starts = [], []
    for wk in ("w", "wc"):
        x, p = weighted_kde_per_dex(d["t"][q], d[wk][q], _LO, _HI, _BW)
        starts.append(x[np.argmax(p / x)])
        peak.append(_alpha_scipy(d["t"][q], d[wk][q], starts[-1]))
    assert starts == pytest.approx([48.2, 464.3], abs=0.5)
    assert peak == pytest.approx([-0.741, -0.912], abs=0.002)
    fixed = [_alpha_scipy(d["t"][q], d[wk][q], 100.0) for wk in ("w", "wc")]
    assert fixed == pytest.approx([-0.792, -0.680], abs=0.002)
    assert peak[1] < peak[0] and fixed[1] > fixed[0]
    iv = [_alpha_scipy(d["t"][d["IV"]], d[wk][d["IV"]], 100.0) for wk in ("w", "wc")]
    assert iv == pytest.approx([-0.817, -0.776], abs=0.002), "Figure 3e cites this too"


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_refinding_the_peak_adds_error_a_fixed_window_does_not_have():
    from grb_plot_style import weighted_kde_per_dex
    from grb_rates import powerlaw_index_from_dpdt_peak, powerlaw_indices_in_windows

    rng = np.random.default_rng(31)
    d = _load()["A"]
    q = d["IV"]
    t, w = d["t"][q], d["wc"][q]
    x, p = weighted_kde_per_dex(t, w, _LO, _HI, _BW)
    quoted = powerlaw_index_from_dpdt_peak(t, w, x, p, _HI)["sigma"]
    assert quoted == pytest.approx(0.004, abs=0.001)
    peak, window = [], []
    for _ in range(50):
        j = rng.integers(0, t.size, t.size)
        x, p = weighted_kde_per_dex(t[j], w[j], _LO, _HI, _BW)
        peak.append(powerlaw_index_from_dpdt_peak(t[j], w[j], x, p, _HI)["alpha"])
        window.append([f["alpha"] for f in powerlaw_indices_in_windows(t[j], w[j])])
    assert np.std(peak) > 5.0 * quoted, "the two nearly equal maxima trade places"
    assert np.std(window, axis=0) == pytest.approx(
        [f["sigma"] for f in powerlaw_indices_in_windows(t, w)], rel=0.4
    )


def _zone_yield(d, c, lo, hi, grid):
    sel = (d["Z"] >= lo) & (d["Z"] < hi)
    return d["w"][sel & d[c]].sum() / np.sum((grid >= lo) & (grid < hi))


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_grid_cosmic_parting_follows_where_channel_iv_yield_sits():
    """The caption's account of the alpha_CE = 10 parting, zone by zone."""
    from grb_io import METALLICITY_GRID
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point, cosmic_z_weights

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    a = _load()

    def share(s, wk):
        return a[s][wk][a[s]["I"]].sum() / a[s][wk].sum()

    change = [share(s, "wc") - share(s, "w") for s in _SEQUENCE]
    assert change == pytest.approx([0.010, 0.009, -0.064, -0.025, 0.284], abs=0.001)

    # Channel split per cell is the same for both weightings, by construction.
    j = a["alpha10"]
    cells = np.unique(j["Z"])
    per_cell = [
        j["w"][(j["Z"] == z) & j["I"]].sum() / j["w"][j["Z"] == z].sum()
        - j["wc"][(j["Z"] == z) & j["I"]].sum() / j["wc"][j["Z"] == z].sum()
        for z in cells
    ]
    assert np.abs(per_cell).max() < 1e-12

    # Channel IV moves to low metallicity from alpha_CE = 2 to 10.
    two, ten = a["G"], a["alpha10"]
    low = _zone_yield(ten, "IV", 0.0, 0.001, grid) / _zone_yield(two, "IV", 0.0, 0.001, grid)
    assert low == pytest.approx(2.3, abs=0.05)
    high = _zone_yield(two, "IV", 0.021, 1.0, grid) / _zone_yield(ten, "IV", 0.021, 1.0, grid)
    assert high == pytest.approx(10.5, abs=0.2)
    for lo, hi in ((0.001, 0.0105), (0.0105, 0.021)):
        assert _zone_yield(ten, "IV", lo, hi, grid) < _zone_yield(two, "IV", lo, hi, grid)

    # Class weight by zone, grid and cosmic.
    def zone_share(d, wk, lo, hi):
        sel = (d["Z"] >= lo) & (d["Z"] < hi)
        return d[wk][sel].sum() / d[wk].sum()

    assert zone_share(ten, "w", 0.0, 0.001) == pytest.approx(0.622, abs=0.001)
    assert zone_share(ten, "wc", 0.0, 0.001) == pytest.approx(0.071, abs=0.001)
    assert zone_share(a["A"], "wc", 0.021, 1.0) == pytest.approx(0.246, abs=0.001)
    assert zone_share(ten, "wc", 0.021, 1.0) == pytest.approx(0.016, abs=0.001)

    # All three TNG tables keep the separation from grid Z.
    rng = (float(grid[0]), float(grid[-1]))
    vals = []
    for box in ("TNG50-1", "TNG100-1", "TNG300-1"):
        F = cosmic_sf_mass_fraction_per_grid_point(grid, rng, tng_box=box)
        wc = cosmic_z_weights(j["w"], j["Z"], grid, F)
        vals.append(wc[j["I"]].sum() / wc.sum())
    assert vals == pytest.approx([0.693, 0.678, 0.652], abs=0.001)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_missing_metallicities_are_zero_yield_not_missing_runs():
    """G and H have no merging BNS at six grid metallicities, but the runs reached them."""
    import h5py

    from grb_io import METALLICITY_GRID

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    for s in ("alpha0p1", "F"):
        with h5py.File(os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5"), "r") as f:
            bns = np.unique(f["doubleCompactObjects"]["Metallicity1"][...].squeeze())
        with h5py.File(os.path.join(_DATA, f"COMPASCompactOutput_BHNS_{s}.h5"), "r") as f:
            bhns = f["doubleCompactObjects"]["Metallicity1"][...].squeeze()
        missing = [z for z in grid if not np.isclose(bns, z, rtol=1e-6).any()]
        assert len(missing) == 6, s
        assert max(missing) < 2e-4, "only the lowest metallicities"
        for z in missing:
            assert np.isclose(bhns, z, rtol=1e-6).sum() > 100, (s, z)


_PANEL_GRID = {
    "alpha0p1": (0.9758, 0.0241),
    "F": (0.9081, 0.0572),
    "A": (0.5896, 0.4018),
    "G": (0.4322, 0.5553),
    "alpha10": (0.3939, 0.5872),
}
_PANEL_COSMIC = {
    "alpha0p1": (0.9858, 0.0140),
    "F": (0.9167, 0.0733),
    "A": (0.5260, 0.4708),
    "G": (0.4068, 0.5894),
    "alpha10": (0.6783, 0.2982),
}


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_share_panel_from_raw_rlof_without_the_project_classifier():
    """Channels rebuilt from the raw RLOF rows, ordered by time rather than by the
    loader's event counter, and class, cut and weights read directly from the file."""
    import h5py

    from grb_io import (
        DEFAULT_BHNS_PATH,
        DEFAULT_BNS_PATH,
        METALLICITY_GRID,
        verify_shared_metallicity_prior,
    )
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid,
        verify_shared_metallicity_prior(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH),
        tng_box="TNG100-1",
    )
    for s in _SEQUENCE:
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        with h5py.File(path, "r") as f:
            d = f["doubleCompactObjects"]
            m1, m2 = d["M1"][...].squeeze(), d["M2"][...].squeeze()
            w, Z = d["weight"][...].squeeze(), d["Metallicity1"][...].squeeze()
            seed = d["seed"][...].squeeze()
            merges = d["mergesInHubbleTimeFlag"][...].squeeze().astype(bool)
            dbl = d["doubleCommonEnvelopeFlag"][...].squeeze().astype(bool)
            ce = f["commonEnvelopes"]
            ce_seed = ce["randomSeed"][...].squeeze()
            bad = np.unique(ce_seed[ce["immediateRLOFAfterCEE"][...].squeeze().astype(bool)])
            r = f["RLOF"]
            r_seed, r_time = r["randomSeed"][...].squeeze(), r["time"][...].squeeze()
            flag1 = r["flagRLOF1"][...].squeeze().astype(bool)
            flag2 = r["flagRLOF2"][...].squeeze().astype(bool)
            flag_ce = r["flagCEE"][...].squeeze().astype(bool)
            k1, k2 = r["type1Prev"][...].squeeze(), r["type2Prev"][...].squeeze()
        cls = merges & (np.maximum(m1, m2) <= 2.2) & ~np.isin(seed, bad) & (m1 + m2 < 1.2 * 2.2)
        order = np.lexsort((np.arange(r_seed.size), r_time, r_seed))
        uniq, first, count = np.unique(r_seed[order], return_index=True, return_counts=True)
        pos = np.searchsorted(uniq, seed)
        assert np.all(uniq[pos] == seed), s
        one = order[first[pos]]
        has_two = count[pos] >= 2
        two = order[np.minimum(first[pos] + 1, r_seed.size - 1)]
        channel_i = (
            flag1[one]
            & ~flag_ce[one]
            & (k1[one] >= 2)
            & (k1[one] <= 6)
            & (k2[one] <= 1)
            & has_two
            & flag2[two]
            & (k2[two] < 7)
            & flag_ce[two]
        )
        channel_iv = (
            flag1[one]
            & flag_ce[one]
            & (k1[one] >= 3)
            & (k1[one] <= 6)
            & (k2[one] >= 3)
            & (k2[one] <= 6)
        )
        cell = np.searchsorted(grid, Z)
        wc = w * F[cell]
        got = (w[cls & channel_i].sum() / w[cls].sum(), w[cls & channel_iv].sum() / w[cls].sum())
        assert got == pytest.approx(_PANEL_GRID[s], abs=1e-4), s
        got = (
            wc[cls & channel_i].sum() / wc[cls].sum(),
            wc[cls & channel_iv].sum() / wc[cls].sum(),
        )
        assert got == pytest.approx(_PANEL_COSMIC[s], abs=1e-4), s
        # Two checks against COMPAS's own records, which the channels do not read.
        assert not np.any(cls & channel_i & channel_iv), s
        assert np.all(dbl[cls & channel_iv]), s
        assert not np.any(dbl[cls & channel_i]), s
        assert np.all(np.isin(seed[cls & channel_i], ce_seed)), s


@pytest.mark.requires_data
def test_section_3f_share_panel_matches_the_section_11_scan_cache():
    """The cached crosstab holds P(class | channel), so it is multiplied back by the
    channel fractions before the sbGRB column is read as P(channel | class)."""
    path = os.path.join(_REPO_ROOT, "plots", "grid_scan_results.npz")
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    scan = np.load(path, allow_pickle=True)
    suffixes = [str(x) for x in scan["suffixes"]]
    keys = [str(x) for x in scan["ch_keys"]]
    col = [str(x) for x in scan["bns_class_keys"]].index("sbGRB + blue KN")
    for s, want in _PANEL_GRID.items():
        j = suffixes.index(s)
        joint = scan["crosstab_bns"][j][:, col] * scan["chfrac_bns"][j]
        assert joint[keys.index(_I)] / joint.sum() == pytest.approx(want[0], abs=2e-3), s
        assert joint[keys.index(_IV)] / joint.sum() == pytest.approx(want[1], abs=2e-3), s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_all_bns_delays_against_the_literature_comparison():
    """All BNS, for the caption's comparison with Broekgaarden+ 2022 and POSYDON."""
    from grb_io import (
        DEFAULT_BHNS_PATH,
        DEFAULT_BNS_PATH,
        METALLICITY_GRID,
        filter_systems,
        load_bns,
        verify_shared_metallicity_prior,
    )
    from grb_physics import M_TOV, cold_stable_ns_mask
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point, cosmic_z_weights

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid,
        verify_shared_metallicity_prior(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH),
        tng_box="TNG100-1",
    )
    expected = {
        "alpha0p1": (0.155, -2.67, 0.206, 0.381),
        "F": (1.448, -2.46, 0.553, 0.471),
        "A": (0.123, -2.65, 0.209, 0.307),
        "G": (0.117, -2.91, 0.156, 0.265),
        "alpha10": (1.452, -3.12, 0.571, 0.592),
    }
    for s, (median, log_z, late_grid, late_cosmic) in expected.items():
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        b = load_bns(path, expected_model=s)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        t, w, Z = b["delay_time"], b["weights"], b["metallicity"]
        order = np.argsort(t)
        got = t[order][np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.5)] / 1e3
        assert got == pytest.approx(median, abs=0.002), s
        assert np.average(np.log10(Z), weights=w) == pytest.approx(log_z, abs=0.006), s
        wc = cosmic_z_weights(w, Z, grid, F)
        assert w[t > 1000.0].sum() / w.sum() == pytest.approx(late_grid, abs=0.001), s
        assert wc[t > 1000.0].sum() / wc.sum() == pytest.approx(late_cosmic, abs=0.001), s


_TABLES = {
    # Channel I and IV shares and population index, 0.1 to 1 Gyr and 1 to 14.1 Gyr.
    "TNG50-1": {
        "alpha0p1": (0.988, 0.012, -1.104, -1.037),
        "F": (0.910, 0.081, -1.423, -0.763),
        "A": (0.500, 0.497, -0.917, -1.400),
        "G": (0.398, 0.599, -1.033, -1.095),
        "alpha10": (0.693, 0.283, -0.210, -1.003),
    },
    "TNG100-1": {
        "alpha0p1": (0.986, 0.014, -1.155, -1.080),
        "F": (0.917, 0.073, -1.399, -0.737),
        "A": (0.526, 0.471, -0.939, -1.401),
        "G": (0.407, 0.589, -1.064, -1.122),
        "alpha10": (0.678, 0.298, -0.241, -1.008),
    },
    "TNG300-1": {
        "alpha0p1": (0.984, 0.016, -1.157, -1.096),
        "F": (0.915, 0.073, -1.378, -0.731),
        "A": (0.529, 0.468, -0.951, -1.388),
        "G": (0.408, 0.588, -1.078, -1.136),
        "alpha10": (0.652, 0.324, -0.289, -1.006),
    },
}


def _direct_f(box, grid):
    """F_i written out from the TNG file, without the project's helper."""
    import h5py
    from astropy.cosmology import Planck15

    path = os.path.join(_DATA, f"SFRMetallicityFromGasWithMetals{box}.hdf5")
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    with h5py.File(path, "r") as f:
        z, edges, sfr = f["Redshifts"][...], f["MetalBins"][...], f["Sfr"][...]
    order = np.argsort(z)
    z, sfr = z[order], sfr[order]
    keep = z <= 10.0
    per_bin = (sfr[keep] * np.gradient(Planck15.age(z[keep]).value)[:, None]).sum(0)
    cell = np.r_[-np.inf, 0.5 * (np.log(grid[:-1]) + np.log(grid[1:])), np.inf]
    lb = np.log(edges)
    F = np.zeros(grid.size)
    for lo, hi, amount in zip(lb[:-1], lb[1:], per_bin):
        F += (
            amount
            * np.clip(np.minimum(hi, cell[1:]) - np.maximum(lo, cell[:-1]), 0, None)
            / (hi - lo)
        )
    return F / F.sum()


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_three_tng_tables_match_the_caption_and_a_direct_rebuild():
    """Shares and population indices per table, from an independently rebuilt F_i."""
    from grb_io import METALLICITY_GRID
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point, cosmic_z_weights

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    rng = (float(grid[0]), float(grid[-1]))
    a = _load()
    for box, rows in _TABLES.items():
        F = cosmic_sf_mass_fraction_per_grid_point(grid, rng, tng_box=box)
        F_direct = _direct_f(box, grid)
        for s, (share_i, share_iv, alpha_low, alpha_high) in rows.items():
            d = a[s]
            wc = cosmic_z_weights(d["w"], d["Z"], grid, F)
            wd = cosmic_z_weights(d["w"], d["Z"], grid, F_direct)
            assert wc[d["I"]].sum() / wc.sum() == pytest.approx(share_i, abs=0.001), (box, s)
            assert wc[d["IV"]].sum() / wc.sum() == pytest.approx(share_iv, abs=0.001), (box, s)
            assert wd[d["I"]].sum() / wd.sum() == pytest.approx(share_i, abs=0.002), (box, s)
            assert _alpha_scipy(d["t"], wc, 100.0, 1e3) == pytest.approx(alpha_low, abs=0.002), (
                box,
                s,
            )
            assert _alpha_scipy(d["t"], wc, 1e3) == pytest.approx(alpha_high, abs=0.002), (box, s)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_table_differences_follow_the_metallicity_zones():
    """TNG50-1 weights high Z most, so channel IV's share in A falls from TNG50 to TNG300;
    TNG300-1 weights low Z most, so channel IV's share at alpha_CE = 10 rises the same way."""
    from grb_io import METALLICITY_GRID
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point, cosmic_z_weights

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    rng = (float(grid[0]), float(grid[-1]))
    a = _load()
    boxes = ("TNG50-1", "TNG100-1", "TNG300-1")

    def zone(s, lo, hi):
        d = a[s]
        out = []
        for box in boxes:
            wc = cosmic_z_weights(
                d["w"], d["Z"], grid, cosmic_sf_mass_fraction_per_grid_point(grid, rng, tng_box=box)
            )
            sel = (d["Z"] >= lo) & (d["Z"] < hi)
            out.append(wc[sel].sum() / wc.sum())
        return out

    assert zone("A", 0.021, 1.0) == pytest.approx([0.301, 0.246, 0.231], abs=0.001)
    assert zone("alpha10", 0.0, 0.001) == pytest.approx([0.049, 0.071, 0.110], abs=0.001)
    for s in _SEQUENCE:
        d = a[s]
        curves = []
        for box in ("TNG50-1", "TNG300-1"):
            wc = cosmic_z_weights(
                d["w"], d["Z"], grid, cosmic_sf_mass_fraction_per_grid_point(grid, rng, tng_box=box)
            )
            curves.append(_curve({**d, "wc": wc}, np.ones(d["t"].size, dtype=bool), "wc")[1])
        sel = (curves[0] > 1e-2) & (curves[1] > 1e-2)
        assert (
            np.max(np.maximum(curves[0][sel] / curves[1][sel], curves[1][sel] / curves[0][sel]))
            < 1.34
        ), s


# Broekgaarden+ 2026 repository, Formation_Channels_Local_Rates_NSNS_xyz_312.csv:
# channel I and IV shares of all BNS at z = 0, by paper-II letter.
_B26_XYZ312 = {
    "alpha0p1": (0.9978, 0.0020),
    "F": (0.9049, 0.0883),
    "A": (0.2620, 0.7320),
    "G": (0.2215, 0.7736),
    "alpha10": (0.5743, 0.3260),
    "B": (0.9269, 0.0),
    "C": (0.9800, 0.0004),
    "D": (0.5025, 0.4902),
}


def _shares_w312(s):
    """Channel I and IV of all merging BNS on the file's w_312, kept and with failed CE dropped."""
    import h5py

    from grb_classify import FORMATION_CHANNEL_INPUTS, classify_formation_channels
    from grb_io import load_bns_with_channels

    path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    with h5py.File(path, "r") as f:
        w = f["weights_intrinsic"]["w_312"][...].squeeze()
        d = f["doubleCompactObjects"]
        seed = d["seed"][...].squeeze()
        merges = d["mergesInHubbleTimeFlag"][...].squeeze().astype(bool)
        ce = f["commonEnvelopes"]
        failed = ce["randomSeed"][...].squeeze()[
            ce["immediateRLOFAfterCEE"][...].squeeze().astype(bool)
        ]
    if w.size != merges.sum():
        w = w[merges]
    b = load_bns_with_channels(path, expected_model=s, drop_failed_ce=False)
    ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
    good = ~np.isin(seed[merges], failed)
    out = []
    for keep in (np.ones(w.size, dtype=bool), good):
        out.append(
            (w[keep & ch[_I]].sum() / w[keep].sum(), w[keep & ch[_IV]].sum() / w[keep].sum())
        )
    return out


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_channels_reproduce_broekgaarden_2026_shares_only_with_the_failed_ce_cut():
    for s, published in _B26_XYZ312.items():
        kept, dropped = _shares_w312(s)
        assert dropped == pytest.approx(published, abs=0.035), s
        if s in ("F", "A", "D"):
            assert abs(kept[0] - published[0]) > 0.1, s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_every_merging_bns_has_a_ce_and_channel_iv_is_near_equal_mass():
    """Broekgaarden+ 2026 Sec. 4.1 and Sec. 2.3, on the public files after the failed-CE cut."""
    import h5py

    from grb_classify import FORMATION_CHANNEL_INPUTS, classify_formation_channels
    from grb_io import filter_systems, load_bns_with_channels
    from grb_physics import M_TOV, cold_stable_ns_mask

    for s in (*_SEQUENCE, "B", "C", "D"):
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        with h5py.File(path, "r") as f:
            d = f["doubleCompactObjects"]
            seed = d["seed"][...].squeeze()
            merges = d["mergesInHubbleTimeFlag"][...].squeeze().astype(bool)
            ce_seed = f["commonEnvelopes"]["randomSeed"][...].squeeze()
            bad = f["commonEnvelopes"]["immediateRLOFAfterCEE"][...].squeeze().astype(bool)
        keep = merges & ~np.isin(seed, ce_seed[bad])
        assert np.all(np.isin(seed[keep], ce_seed)), s
        if s in _SEQUENCE:
            b = load_bns_with_channels(path, expected_model=s)
            b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
            iv = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})[_IV]
            q = np.minimum(b["m1zams"], b["m2zams"]) / np.maximum(b["m1zams"], b["m2zams"])
            assert q[iv].min() >= 0.925 - 1e-3, s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_population_misses_the_steep_fits_over_these_windows_but_not_every_local_slope():
    """From each published minimum delay (Gao 10 Myr, Wanderman and Piran 20, Pracchia and
    Salafia 30 and 40, Zevin 184) and over both windows the population stays shallower than
    the steep intervals, whose nearest edge is -1.48.  A window on the fall after the peak
    does reach them, as the caption says."""
    a = _load()
    for s in _SEQUENCE:
        d = a[s]
        for wk in ("w", "wc"):
            for lo, hi in (
                (10.0, _HI),
                (20.0, _HI),
                (30.0, _HI),
                (40.0, _HI),
                (184.0, _HI),
                (100.0, 1e3),
                (1e3, _HI),
            ):
                assert _alpha_scipy(d["t"], d[wk], lo, hi) > -1.48, (s, wk, lo, hi)
    assert _alpha_scipy(a["G"]["t"], a["G"]["w"], 40.0) == pytest.approx(-1.414, abs=0.002)
    moved = {  # 70 to 700 Myr, 150 to 1500 Myr, grid then cosmic
        "alpha0p1": ((-1.150, -1.177), (-1.195, -1.049)),
        "F": ((-1.293, -1.673), (-0.874, -1.034)),
        "A": ((-1.352, -0.979), (-1.079, -0.933)),
        "G": ((-1.429, -1.149), (-1.303, -1.041)),
        "alpha10": ((-0.529, -0.152), (-0.655, -0.347)),
    }
    for s, (near, far) in moved.items():
        for j, wk in enumerate(("w", "wc")):
            assert _alpha_scipy(a[s]["t"], a[s][wk], 70.0, 700.0) == pytest.approx(
                near[j], abs=0.002
            ), (s, wk)
            assert _alpha_scipy(a[s]["t"], a[s][wk], 150.0, 1500.0) == pytest.approx(
                far[j], abs=0.002
            ), (s, wk)
    from_own = {  # 20 and 184 Myr, grid then cosmic
        "alpha0p1": ((-1.136, -0.956), (-1.320, -0.984)),
        "F": ((-0.816, -0.959), (-0.669, -0.731)),
        "A": ((-1.209, -1.039), (-1.141, -1.199)),
        "G": ((-1.252, -1.080), (-1.329, -1.091)),
        "alpha10": ((-0.721, -0.622), (-0.843, -0.767)),
    }
    for s, (twenty, zevin) in from_own.items():
        for j, wk in enumerate(("w", "wc")):
            assert _alpha_scipy(a[s]["t"], a[s][wk], 20.0) == pytest.approx(twenty[j], abs=0.002), (
                s,
                wk,
            )
            assert _alpha_scipy(a[s]["t"], a[s][wk], 184.0) == pytest.approx(zevin[j], abs=0.002), (
                s,
                wk,
            )

    # Who meets Wanderman and Piran from 20 Myr depends on the estimator.
    def inside(fit, wk):
        return [s for s in _SEQUENCE if -1.06 <= fit(a[s]["t"], a[s][wk], 20.0) <= -0.57]

    assert inside(_alpha_scipy, "w") == ["F", "alpha10"]
    assert inside(_alpha_scipy, "wc") == ["alpha0p1", "F", "A", "alpha10"]
    assert inside(_line, "w") == ["alpha0p1", "F", "alpha10"]
    assert inside(_line, "wc") == ["alpha0p1", "F", "A", "G"]


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_window_error_matches_a_bootstrap():
    """The sandwich error against resampled systems, every curve and weighting."""
    from grb_rates import powerlaw_indices_in_windows

    rng = np.random.default_rng(12)
    a = _load()
    for s in _SEQUENCE:
        d = a[s]
        for wk in ("w", "wc"):
            for q, name in (
                (np.ones(d["t"].size, dtype=bool), "population"),
                (d["I"], "I"),
                (d["IV"], "IV"),
            ):
                t, w = d["t"][q], d[wk][q]
                fits = powerlaw_indices_in_windows(t, w)
                boots = []
                for _ in range(60):
                    j = rng.integers(0, t.size, t.size)
                    boots.append([f["alpha"] for f in powerlaw_indices_in_windows(t[j], w[j])])
                assert [f["sigma"] for f in fits] == pytest.approx(
                    np.std(boots, axis=0), rel=0.4
                ), (s, wk, name)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_injected_slopes_with_the_real_weights_are_recovered_and_the_bars_are_sized():
    """The real weight arrays, including the sparsest channel IV window, on known slopes."""
    from grb_rates import powerlaw_index_mle

    rng = np.random.default_rng(41)
    a = _load()
    for s, c, wk in (("A", None, "wc"), ("alpha0p1", "IV", "wc"), ("F", "IV", "w")):
        d = a[s]
        q = np.ones(d["t"].size, dtype=bool) if c is None else d[c]
        t, w = d["t"][q], d[wk][q]
        for lo, hi in ((100.0, 1e3), (1e3, _HI)):
            ww = w[(t >= lo) & (t <= hi)]
            for alpha in (-0.7, -1.2, -1.7):
                b = alpha + 1.0
                fits = []
                for _ in range(120):
                    u = rng.random(ww.size)
                    fits.append(
                        powerlaw_index_mle((lo**b + u * (hi**b - lo**b)) ** (1.0 / b), ww, lo, hi)
                    )
                fits = np.array(fits)
                assert abs(fits[:, 0].mean() - alpha) < 0.03, (s, c, lo, alpha)
                assert 0.5 < np.mean(np.abs(fits[:, 0] - alpha) < fits[:, 1]) < 0.85, (
                    s,
                    c,
                    lo,
                    alpha,
                )


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_one_power_law_per_window_fits_as_the_caption_says():
    """Weighted KS distance, D sqrt(ESS), written out against each window's fitted law."""
    from grb_rates import kish_effective_sample_size, powerlaw_indices_in_windows

    a = _load()
    values = {}
    for s in _SEQUENCE:
        d = a[s]
        for wk in ("w", "wc"):
            for k, f in enumerate(powerlaw_indices_in_windows(d["t"], d[wk])):
                m = (d["t"] >= f["t_lo"]) & (d["t"] <= f["t_hi"])
                o = np.argsort(d["t"][m])
                b = f["alpha"] + 1.0
                model = (d["t"][m][o] ** b - f["t_lo"] ** b) / (f["t_hi"] ** b - f["t_lo"] ** b)
                data = np.cumsum(d[wk][m][o]) / d[wk][m].sum()
                n_eff = kish_effective_sample_size(d[wk][m])
                values[(s, wk, k)] = np.abs(data - model).max() * np.sqrt(n_eff)
    assert min(values.values()) == pytest.approx(0.8, abs=0.05)
    assert max(values.values()) == pytest.approx(4.1, abs=0.05)
    assert values[("alpha10", "wc", 1)] == max(values.values())
    assert values[("F", "wc", 0)] == pytest.approx(3.7, abs=0.05)
    assert sum(v > 1.36 for v in values.values()) >= 11, "most windows"


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_channel_iv_values_lean_on_few_systems_but_stay_in_the_intervals():
    d = _load()["alpha0p1"]
    q = d["IV"] & (d["t"] >= 1e3)
    for wk, full, reduced in (("w", -1.637, -1.782), ("wc", -1.685, -1.805)):
        t, w = d["t"][q], d[wk][q]
        assert _alpha_scipy(t, w, 1e3) == pytest.approx(full, abs=0.002), wk
        influence = np.abs(w * (np.log(t) - np.average(np.log(t), weights=w)))
        keep = np.ones(t.size, dtype=bool)
        keep[np.argsort(influence)[-5:]] = False
        without = _alpha_scipy(t[keep], w[keep], 1e3)
        assert without == pytest.approx(reduced, abs=0.002), wk
        assert -2.22 < without < -1.48, "Zevin et al."
        assert -2.48 < without < -1.56, "Gao"


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_population_indices_without_the_top_cell_match_the_caption():
    a = _load()
    _, caption = _section_cells()
    expected = {
        "alpha0p1": (-1.219, -1.171),
        "F": (-1.406, -0.733),
        "A": (-0.980, -1.412),
        "G": (-1.117, -1.169),
        "alpha10": (-0.242, -1.005),
    }
    largest = 0.0
    for s, (low, high) in expected.items():
        d = a[s]
        m = ~d["top"]
        assert _alpha_scipy(d["t"][m], d["wc"][m], 100.0, 1e3) == pytest.approx(low, abs=0.002), s
        assert _alpha_scipy(d["t"][m], d["wc"][m], 1e3) == pytest.approx(high, abs=0.002), s
        largest = max(
            largest,
            abs(_alpha_scipy(d["t"], d["wc"], 1e3) - high),
            abs(_alpha_scipy(d["t"], d["wc"], 100.0, 1e3) - low),
        )
    assert largest == pytest.approx(0.091, abs=0.002)
    d = a["alpha0p1"]
    window = d["t"] >= 1e3
    assert d["wc"][window & d["top"]].sum() / d["wc"][window].sum() == pytest.approx(0.32, abs=0.01)
