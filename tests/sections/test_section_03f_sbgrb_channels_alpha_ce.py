"""Section 3f: sbGRB channels I and IV along the alpha_CE sequence.

Source-level checks on the cell, and data-bound checks of the numbers its caption
quotes, including a cross-check of the grid-Z curve against an independent per-dex KDE.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from grb_rates import Z_FIRST_SF_LEVINA26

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
    assert "_COL_3f = {_I_3f: C_SEQ_CHANNEL_I, _IV_3f: C_SEQ_CHANNEL_IV}" in src
    assert "CH_COLORS" not in src, "the sequence figures use their own channel colours"
    # The share panel is the share of the z = 0 merger rate, and its label says so.
    assert "per_system_rate_weights(0.0" in src and "fiducial_rate_inputs(" in src
    assert "_share_3f(_f3[_s], _c, 'wr')" in src
    assert "Share of sbGRB $\\mathcal{R}(z = 0)$" in src
    assert "merger rate at $z = 0$" in caption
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
        assert f"plots/05_delay_times/delay_times_07_sbgrb_channels_alpha_ce.{ext}" in src
    for text in (src, caption):
        assert "–" not in text and "—" not in text


def _load():
    from grb_classify import (
        FORMATION_CHANNEL_INPUTS,
        classify_bns,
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
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid, rng, max_redshift=Z_FIRST_SF_LEVINA26, tng_box="TNG100-1"
    )
    out = {}
    for s in _SEQUENCE:
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        b = load_bns_with_channels(path, expected_model=s)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        m = classify_bns(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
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
    assert grid_I == pytest.approx([0.980, 0.903, 0.487, 0.326, 0.385], abs=0.001)
    # Channel IV catches and passes channel I from alpha_CE = 0.1 to 2 (caption).
    assert all(x > y for x, y in zip(grid_I[:4], grid_I[1:4])), "falls to alpha_CE = 2"
    cos_I = [share(s, "I", "wc") for s in _SEQUENCE]
    assert cos_I == pytest.approx([0.988, 0.928, 0.524, 0.362, 0.638], abs=0.001)
    grid_IV = [share(s, "IV", "w") for s in _SEQUENCE]
    cos_IV = [share(s, "IV", "wc") for s in _SEQUENCE]
    assert grid_IV == pytest.approx([0.020, 0.063, 0.499, 0.655, 0.579], abs=0.001)
    assert cos_IV == pytest.approx([0.012, 0.062, 0.469, 0.631, 0.330], abs=0.001)
    assert all(share(s, "IV", "w") > 0 for s in _SEQUENCE)

    # Without the top cell: the same ordering, with Model A moving most.
    no_top = [
        a[s]["wc"][a[s]["I"] & ~a[s]["top"]].sum() / a[s]["wc"][~a[s]["top"]].sum()
        for s in _SEQUENCE
    ]
    assert no_top == pytest.approx([0.986, 0.934, 0.611, 0.393, 0.642], abs=0.001)
    assert np.argsort(no_top).tolist() == np.argsort(cos_I).tolist()

    # alpha_CE = 10: the decomposition of the reversal.
    j = a["alpha10"]
    hi = j["Z"] > 0.0105
    above_c = j["wc"][hi].sum() / j["wc"].sum()
    assert j["w"][hi].sum() / j["w"].sum() == pytest.approx(0.053, abs=0.001)
    assert above_c == pytest.approx(0.245, abs=0.001)
    i_above = j["wc"][hi & j["I"]].sum() / j["wc"][hi].sum()
    i_below_c = j["wc"][~hi & j["I"]].sum() / j["wc"][~hi].sum()
    i_below_g = j["w"][~hi & j["I"]].sum() / j["w"][~hi].sum()
    assert i_above == pytest.approx(0.794, abs=0.001)
    assert i_below_c == pytest.approx(0.588, abs=0.001)
    assert i_below_g == pytest.approx(0.361, abs=0.001)
    assert above_c * i_above + (1 - above_c) * i_below_g == pytest.approx(0.468, abs=0.005)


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
            else:  # the sharp channel I peak is gone (caption)
                assert p_i.max() < 1.0, wk

    xg, p_i = _curve(a["G"], a["G"]["I"], "w")
    _, p_iv = _curve(a["G"], a["G"]["IV"], "w")
    assert p_i[np.argmin(np.abs(xg - 1.0))] / p_iv[np.argmin(np.abs(xg - 1.0))] == pytest.approx(
        0.184, abs=0.01
    )


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_model_a_grid_curve_matches_a_per_dex_kde():
    """A per-dex KDE rescaled to dp/dt in Gyr^-1 gives the same channel I curve."""
    from grb_plot_style import weighted_kde_per_dex

    d = _load()["A"]
    q = d["I"]
    x, p = weighted_kde_per_dex(d["t"][q], d["w"][q], _LO, _HI, _BW)
    xg = x / 1e3
    per_dex = p * (d["w"][q].sum() / d["w"].sum()) / (xg * np.log(10.0))
    np.testing.assert_allclose(_curve(d, q, "w")[1], per_dex, rtol=1e-12, atol=1e-12)
    assert per_dex.max() == pytest.approx(8.33, abs=0.01)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_population_is_the_sum_of_all_channels_and_only_v_iii_remain():
    a = _load()
    for s in _SEQUENCE:
        d = a[s]
        for wk in ("w", "wc"):
            rest = 1.0 - (d[wk][d["I"]].sum() + d[wk][d["IV"]].sum()) / d[wk].sum()
            assert rest <= 0.0366, (s, wk)
    j = a["alpha10"]
    assert j["w"][~j["I"] & ~j["IV"]].sum() / j["w"].sum() == pytest.approx(0.0365, abs=0.0002)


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
                & (m1 + m2 >= 1.12 * 2.2)  # Chen and Gottlieb 2026, Table 1: k_VL
                & (m1 + m2 < 1.36 * 2.2)  # and k_LS, times M_TOV = 2.2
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
    keep = z <= 14.0  # star formation from z = 14, Levina et al. 2026, v2, Sec. IV.1.1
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
        classify_bns,
        classify_formation_channels,
    )
    from grb_io import METALLICITY_GRID, filter_systems, load_bns_with_channels
    from grb_physics import K_CG26_SIGMA, K_VL_CG26, M_TOV, cold_stable_ns_mask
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
                assert np.std(vals) < 0.0035, (s, wk, c)

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid,
        (float(grid[0]), float(grid[-1])),
        max_redshift=Z_FIRST_SF_LEVINA26,
        tng_box="TNG100-1",
    )
    expect_kept = (0.983, 0.774, 0.339, 0.299, 0.637)
    # k_VL + 1 sigma (1.24): cosmic-Z channel I share and the class weight kept.
    expect_edge = (0.995, 0.947, 0.443, 0.251, 0.607)
    expect_left = (0.133, 0.142, 0.173, 0.309, 0.373)
    k_lo = K_VL_CG26 - K_CG26_SIGMA["k_vl"][0]
    k_hi = K_VL_CG26 + K_CG26_SIGMA["k_vl"][1]
    for s, kept, edge, left in zip(_SEQUENCE, expect_kept, expect_edge, expect_left):
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        b = load_bns_with_channels(path, expected_model=s, drop_failed_ce=False)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        m = classify_bns(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
        ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
        wc = cosmic_z_weights(b["weights"][m], b["metallicity"][m], grid, F)
        assert wc[ch[_I][m]].sum() / wc.sum() == pytest.approx(kept, abs=0.001), s

        b = load_bns_with_channels(path, expected_model=s)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
        fid = classify_bns(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
        # No merging BNS here is lighter than k_VL M_TOV, so lowering k_VL changes nothing.
        low = classify_bns(b["m1"], b["m2"], m_tov=M_TOV, k_vl=k_lo)["sbGRB + blue KN"]
        assert np.array_equal(low, fid), s
        m = classify_bns(b["m1"], b["m2"], m_tov=M_TOV, k_vl=k_hi)["sbGRB + blue KN"]
        assert b["weights"][m].sum() / b["weights"][fid].sum() == pytest.approx(left, abs=0.001), s
        wc = cosmic_z_weights(b["weights"][m], b["metallicity"][m], grid, F)
        assert wc[ch[_I][m]].sum() / wc.sum() == pytest.approx(edge, abs=0.001), s
    # The trend to alpha_CE = 2 and the reversal at 10 survive the higher edge.
    assert expect_edge[0] > expect_edge[1] > expect_edge[2] > expect_edge[3] < expect_edge[4]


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
        ("alpha0p1", None): ((-1.208, -1.209), (-1.416, -1.063)),
        ("F", None): ((-0.930, -1.146), (-0.744, -0.898)),
        ("A", None): ((-1.255, -0.989), (-1.214, -1.358)),
        ("G", None): ((-1.341, -1.089), (-1.385, -1.190)),
        ("alpha10", None): ((-0.690, -0.647), (-1.002, -1.068)),
        ("alpha0p1", "I"): ((-1.203, -1.205), (-1.414, -1.061)),
        ("F", "I"): ((-0.927, -1.160), (-0.715, -0.876)),
        ("A", "I"): ((-1.082, -0.934), (-1.064, -1.347)),
        ("G", "I"): ((-1.665, -1.373), (-1.126, -0.952)),
        ("alpha10", "I"): ((-0.756, -0.652), (-1.136, -1.170)),
        ("alpha0p1", "IV"): ((-1.393, -1.430), (-1.571, -1.647)),
        ("F", "IV"): ((-1.100, -1.096), (-1.317, -1.451)),
        ("A", "IV"): ((-1.361, -1.039), (-1.448, -1.372)),
        ("G", "IV"): ((-1.242, -0.994), (-1.444, -1.272)),
        ("alpha10", "IV"): ((-0.665, -0.657), (-0.936, -0.903)),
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
                limit = 0.027 if c is None else (0.029 if c == "I" else 0.110)
                assert fits[k]["sigma"] <= limit + 0.0005, (s, c, wk, k)
                # The line agrees closely for the population, least where a channel rises.
                gap = abs(fits[k]["alpha"] - fits[k]["alpha_loglog"])
                assert gap <= (0.03 if c is None else 0.065), (s, c, wk, k)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_peak_start_checks_match_the_caption():
    from grb_plot_style import weighted_kde_per_dex

    expected = {  # MLE from the peak, line from the peak, grid and cosmic
        "alpha0p1": ((-1.354, -1.094), (-1.346, -1.079)),
        "F": ((-0.841, -0.987), (-0.852, -0.972)),
        "A": ((-1.322, -1.145), (-1.272, -1.160)),
        "G": ((-1.424, -1.189), (-1.398, -1.177)),
        "alpha10": ((-0.782, -0.723), (-0.727, -0.623)),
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
def test_section_3f_alpha_ce_ten_channel_i_peak_start_and_fixed_start_agree():
    """Channel I's dp/dt maximum sits at 35 Myr (grid) and 84 Myr (cosmic); from the peak
    and from a fixed 100 Myr the cosmic-Z index is the shallower one."""
    from grb_plot_style import weighted_kde_per_dex

    d = _load()["alpha10"]
    q = d["I"]
    peak, starts = [], []
    for wk in ("w", "wc"):
        x, p = weighted_kde_per_dex(d["t"][q], d[wk][q], _LO, _HI, _BW)
        starts.append(x[np.argmax(p / x)])
        peak.append(_alpha_scipy(d["t"][q], d[wk][q], starts[-1]))
    assert starts == pytest.approx([35.3, 84.4], abs=0.5)
    assert peak == pytest.approx([-0.877, -0.848], abs=0.002)
    fixed = [_alpha_scipy(d["t"][q], d[wk][q], 100.0) for wk in ("w", "wc")]
    assert fixed == pytest.approx([-0.946, -0.851], abs=0.002)
    assert peak[1] > peak[0] and fixed[1] > fixed[0]
    iv = [_alpha_scipy(d["t"][d["IV"]], d[wk][d["IV"]], 100.0) for wk in ("w", "wc")]
    assert iv == pytest.approx([-0.824, -0.794], abs=0.002)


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
    assert quoted == pytest.approx(0.003, abs=0.001)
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
    assert change == pytest.approx([0.008, 0.025, 0.037, 0.036, 0.253], abs=0.001)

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
    assert low == pytest.approx(1.76, abs=0.05)
    high = _zone_yield(two, "IV", 0.021, 1.0, grid) / _zone_yield(ten, "IV", 0.021, 1.0, grid)
    assert high == pytest.approx(12.1, abs=0.2)
    for lo, hi in ((0.001, 0.0105), (0.0105, 0.021)):
        assert _zone_yield(ten, "IV", lo, hi, grid) < _zone_yield(two, "IV", lo, hi, grid)

    # Class weight by zone, grid and cosmic.
    def zone_share(d, wk, lo, hi):
        sel = (d["Z"] >= lo) & (d["Z"] < hi)
        return d[wk][sel].sum() / d[wk].sum()

    assert zone_share(ten, "w", 0.0, 0.001) == pytest.approx(0.576, abs=0.001)
    assert zone_share(ten, "wc", 0.0, 0.001) == pytest.approx(0.069, abs=0.001)
    assert zone_share(a["A"], "wc", 0.021, 1.0) == pytest.approx(0.214, abs=0.001)
    assert zone_share(ten, "wc", 0.021, 1.0) == pytest.approx(0.009, abs=0.001)

    # All three TNG tables keep the separation from grid Z.
    rng = (float(grid[0]), float(grid[-1]))
    vals = []
    for box in ("TNG50-1", "TNG100-1", "TNG300-1"):
        F = cosmic_sf_mass_fraction_per_grid_point(
            grid, rng, max_redshift=Z_FIRST_SF_LEVINA26, tng_box=box
        )
        wc = cosmic_z_weights(j["w"], j["Z"], grid, F)
        vals.append(wc[j["I"]].sum() / wc.sum())
    assert vals == pytest.approx([0.652, 0.638, 0.616], abs=0.001)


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
    "alpha0p1": (0.9801, 0.0198),
    "F": (0.9027, 0.0627),
    "A": (0.4866, 0.4987),
    "G": (0.3260, 0.6545),
    "alpha10": (0.3850, 0.5785),
}
_PANEL_COSMIC = {
    "alpha0p1": (0.9879, 0.0117),
    "F": (0.9279, 0.0616),
    "A": (0.5236, 0.4691),
    "G": (0.3618, 0.6312),
    "alpha10": (0.6382, 0.3301),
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
        max_redshift=Z_FIRST_SF_LEVINA26,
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
        # sbGRB + blue KN: k_VL M_TOV <= M_tot < k_LS M_TOV (Chen and Gottlieb 2026, Table 1).
        cls = (
            merges
            & (np.maximum(m1, m2) <= 2.2)
            & ~np.isin(seed, bad)
            & (m1 + m2 >= 1.12 * 2.2)
            & (m1 + m2 < 1.36 * 2.2)
        )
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
    path = os.path.join(_REPO_ROOT, "plots", "cache", "grid_scan_results.npz")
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
        max_redshift=Z_FIRST_SF_LEVINA26,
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
        "alpha0p1": (0.990, 0.010, -1.158, -1.021),
        "F": (0.923, 0.067, -1.180, -0.913),
        "A": (0.505, 0.489, -0.963, -1.356),
        "G": (0.361, 0.633, -1.062, -1.158),
        "alpha10": (0.652, 0.317, -0.634, -1.059),
    },
    "TNG100-1": {
        "alpha0p1": (0.988, 0.012, -1.209, -1.063),
        "F": (0.928, 0.062, -1.146, -0.898),
        "A": (0.524, 0.469, -0.989, -1.358),
        "G": (0.362, 0.631, -1.089, -1.190),
        "alpha10": (0.638, 0.330, -0.647, -1.068),
    },
    "TNG300-1": {
        "alpha0p1": (0.987, 0.013, -1.213, -1.079),
        "F": (0.926, 0.062, -1.129, -0.890),
        "A": (0.522, 0.470, -1.003, -1.347),
        "G": (0.359, 0.634, -1.102, -1.204),
        "alpha10": (0.616, 0.351, -0.656, -1.065),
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
    keep = z <= 14.0  # star formation from z = 14, Levina et al. 2026, v2, Sec. IV.1.1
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
        F = cosmic_sf_mass_fraction_per_grid_point(
            grid, rng, max_redshift=Z_FIRST_SF_LEVINA26, tng_box=box
        )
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
                d["w"],
                d["Z"],
                grid,
                cosmic_sf_mass_fraction_per_grid_point(
                    grid, rng, max_redshift=Z_FIRST_SF_LEVINA26, tng_box=box
                ),
            )
            sel = (d["Z"] >= lo) & (d["Z"] < hi)
            out.append(wc[sel].sum() / wc.sum())
        return out

    assert zone("A", 0.021, 1.0) == pytest.approx([0.268, 0.214, 0.201], abs=0.001)
    assert zone("alpha10", 0.0, 0.001) == pytest.approx([0.052, 0.069, 0.101], abs=0.001)
    for s in _SEQUENCE:
        d = a[s]
        curves = []
        for box in ("TNG50-1", "TNG300-1"):
            wc = cosmic_z_weights(
                d["w"],
                d["Z"],
                grid,
                cosmic_sf_mass_fraction_per_grid_point(
                    grid, rng, max_redshift=Z_FIRST_SF_LEVINA26, tng_box=box
                ),
            )
            curves.append(_curve({**d, "wc": wc}, np.ones(d["t"].size, dtype=bool), "wc")[1])
        sel = (curves[0] > 1e-2) & (curves[1] > 1e-2)
        assert (
            np.max(np.maximum(curves[0][sel] / curves[1][sel], curves[1][sel] / curves[0][sel]))
            < 1.38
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
    assert _alpha_scipy(a["G"]["t"], a["G"]["w"], 40.0) == pytest.approx(-1.424, abs=0.002)
    moved = {  # 70 to 700 Myr, 150 to 1500 Myr, grid then cosmic
        "alpha0p1": ((-1.239, -1.242), (-1.238, -1.100)),
        "F": ((-1.149, -1.432), (-0.763, -0.847)),
        "A": ((-1.385, -1.032), (-1.155, -0.981)),
        "G": ((-1.414, -1.133), (-1.321, -1.092)),
        "alpha10": ((-0.649, -0.708), (-0.732, -0.580)),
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
        "alpha0p1": ((-1.215, -1.012), (-1.333, -0.994)),
        "F": ((-0.813, -0.934), (-0.713, -0.797)),
        "A": ((-1.222, -1.065), (-1.183, -1.196)),
        "G": ((-1.296, -1.112), (-1.366, -1.156)),
        "alpha10": ((-0.779, -0.727), (-0.898, -0.852)),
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
    assert inside(_alpha_scipy, "wc") == ["alpha0p1", "F", "alpha10"]
    assert inside(_line, "w") == ["alpha0p1", "F", "alpha10"]
    assert inside(_line, "wc") == ["alpha0p1", "F", "A", "alpha10"]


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
    assert min(values.values()) == pytest.approx(0.66, abs=0.05)
    assert max(values.values()) == pytest.approx(4.82, abs=0.05)
    assert values[("alpha10", "wc", 1)] == max(values.values())
    assert values[("F", "wc", 0)] == pytest.approx(4.02, abs=0.05)
    assert sum(v > 1.36 for v in values.values()) >= 11, "most windows"


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_channel_iv_values_lean_on_few_systems_but_stay_in_the_intervals():
    d = _load()["alpha0p1"]
    q = d["IV"] & (d["t"] >= 1e3)
    for wk, full, reduced in (("w", -1.571, -1.698), ("wc", -1.647, -1.779)):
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
        "alpha0p1": (-1.267, -1.144),
        "F": (-1.148, -0.896),
        "A": (-1.032, -1.361),
        "G": (-1.130, -1.244),
        "alpha10": (-0.648, -1.067),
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
    assert largest == pytest.approx(0.081, abs=0.002)
    d = a["alpha0p1"]
    window = d["t"] >= 1e3
    assert d["wc"][window & d["top"]].sum() / d["wc"][window].sum() == pytest.approx(0.30, abs=0.01)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3f_z0_rate_shares_match_the_caption():
    """Channel I and IV shares of the sbGRB R(z = 0), as the share panel and table give them."""
    from grb_io import DEFAULT_BHNS_PATH, DEFAULT_BNS_PATH
    from grb_rates import fiducial_rate_inputs, per_system_rate_weights

    a = _load()
    _, caption = _section_cells()
    fid = fiducial_rate_inputs(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH, z_first_SF=Z_FIRST_SF_LEVINA26)
    keys = ("redshifts", "times", "time_first_SF", "n_formed", "p_draw", "dPdlogZ", "metallicities")
    want = {"alpha0p1": (0.996, 0.004), "F": (0.946, 0.048), "A": (0.552, 0.441),
            "G": (0.362, 0.635), "alpha10": (0.652, 0.308)}  # fmt: skip
    for s, (i_sh, iv_sh) in want.items():
        d = a[s]
        wr = per_system_rate_weights(0.0, COMPAS_Z=d["Z"], COMPAS_delay_times=d["t"],
                                     COMPAS_weights=d["w"], **{k: fid[k] for k in keys})  # fmt: skip
        got = (wr[d["I"]].sum() / wr.sum(), wr[d["IV"]].sum() / wr.sum())
        assert got == pytest.approx((i_sh, iv_sh), abs=0.0006), s
        assert f"/ {i_sh:.3f} |" in caption and f"/ {iv_sh:.3f} |" in caption, s
