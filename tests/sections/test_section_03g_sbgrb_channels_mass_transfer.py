"""Section 3g: sbGRB channels I and IV across the mass-transfer models A, B, C, D.

Source-level checks on the cell, and data-bound checks of the caption's numbers,
including a rebuild from the raw HDF5 tables without the project classifier.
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
_MODELS = ("A", "B", "C", "D")
_LO, _HI, _BW = 3.0, 14100.0, 0.04
_GRID_SHARES = {
    "A": (0.5896, 0.4018),
    "B": (0.9596, 0.0000),
    "C": (0.9611, 0.0015),
    "D": (0.5546, 0.4271),
}
_COSMIC_SHARES = {
    "A": (0.5260, 0.4708),
    "B": (0.9477, 0.0000),
    "C": (0.9846, 0.0028),
    "D": (0.7066, 0.2890),
}


def _section_cells():
    with open(_NB_PATH) as fh:
        cells = json.load(fh)["cells"]
    i = next(k for k, c in enumerate(cells) if "".join(c["source"]).startswith("## 3g."))
    code, caption = cells[i + 1], cells[i + 2]
    assert code["cell_type"] == "code"
    assert "".join(caption["source"]).startswith("**Figure 3g.**")
    return "".join(code["source"]), "".join(caption["source"])


@pytest.mark.unit
def test_section_3g_cell_keeps_the_conventions_of_3f():
    src, caption = _section_cells()
    assert "KDE_BW_DEX_3g = 0.04" in src
    assert "cold_stable_ns_mask" in src
    assert "tng_box='TNG100-1'" in src
    assert "drop_failed_ce=False" in src, "the failed-CE sensitivity is printed"
    for name in ("DTD_CHANNEL_LINES", "DTD_POPULATION_LINES"):
        assert name in src, "line patterns are shared, each with one meaning"
    # The style and the fit of Figure 3f: no fit lines on the panels, cosmic Z filled
    # and grid Z open in the bottom panel, fixed-window maximum likelihood for the index.
    assert "DTD_FIT_LINES" not in src and "powerlaw_fit_line" not in src
    assert "powerlaw_indices_in_windows" in src
    assert "draw_dtd_window_indices(ax_al" in src
    assert "ax_al.axvline(_i + 0.5, color=C_GUIDE, lw=0.6, ls=':', zorder=0)" in src
    assert "for _i in range(_nm_3g - 1):" in src
    assert (
        "(_mk_3g(0, True), _mk_3g(1, True))" in src
        and "(_mk_3g(0, False), _mk_3g(1, False))" in src
    )
    assert (
        "marker='s', ms=3.2, mfc='0.6'" not in src and "marker='s', ms=3.2, mfc='white'" not in src
    )
    assert "'Channel ' + _pretty_ch(_I_3g)" in src and "'Channel ' + _pretty_ch(_V_3g)" in src
    assert (
        "label_dtd_literature_groups(ax_al, _lit_x_3g, SGRB_DTD_POWERLAW_LITERATURE, C_GUIDE, C_TEXT)"
        in src
    )
    assert "errorbar" not in src and "capped bars" not in caption, "the indices carry no bars"
    assert "cosmic Z (filled)" in src and "grid Z (open)" in src
    assert "peak to 14.1 Gyr" not in src, "the drawn index does not start at the peak"
    assert "for s in 'BCD'" in src, "the share line joins only the fixed-beta models"
    assert "_DRAW_3g = (_I_3g, _IV_3g, _V_3g)" in src, "channel V fills the left side at low beta"
    assert "first_rlof_stability" in src, "the stability rule is tested in the cell"
    for ext in ("png", "pdf"):
        assert f"plots/delay_time_sbgrb_channels_mass_transfer.{ext}" in src
    for text in (src, caption):
        assert "–" not in text and "—" not in text


def _grid_and_shares():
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
    return grid, F


def _raw_class(s):
    """Class and channels I and IV from the raw tables, RLOF rows ordered by time."""
    import h5py

    path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    with h5py.File(path, "r") as f:
        d = f["doubleCompactObjects"]
        m1, m2 = d["M1"][...].squeeze(), d["M2"][...].squeeze()
        w, Z = d["weight"][...].squeeze(), d["Metallicity1"][...].squeeze()
        t = d["tc"][...].squeeze() + d["tform"][...].squeeze()
        seed = d["seed"][...].squeeze()
        merges = d["mergesInHubbleTimeFlag"][...].squeeze().astype(bool)
        dbl = d["doubleCommonEnvelopeFlag"][...].squeeze().astype(bool)
        ce = f["commonEnvelopes"]
        bad = np.unique(
            ce["randomSeed"][...].squeeze()[ce["immediateRLOFAfterCEE"][...].squeeze().astype(bool)]
        )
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
    two = order[np.minimum(first[pos] + 1, r_seed.size - 1)]
    has_two = count[pos] >= 2
    ch_i = (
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
    ch_iv = (
        flag1[one]
        & flag_ce[one]
        & (k1[one] >= 3)
        & (k1[one] <= 6)
        & (k2[one] >= 3)
        & (k2[one] <= 6)
    )
    return dict(cls=cls, I=ch_i, IV=ch_iv, w=w, Z=Z, t=t, dbl=dbl, n_dbl=int(dbl.sum()))


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3g_shares_and_double_core_flag_from_the_raw_files():
    from grb_rates import cosmic_z_weights

    grid, F = _grid_and_shares()
    flag_rows = {"A": 197081, "B": 0, "C": 24, "D": 223486}
    for s in _MODELS:
        r = _raw_class(s)
        c = r["cls"]
        w = r["w"][c]
        wc = cosmic_z_weights(w, r["Z"][c], grid, F)
        got = (w[r["I"][c]].sum() / w.sum(), w[r["IV"][c]].sum() / w.sum())
        assert got == pytest.approx(_GRID_SHARES[s], abs=1e-4), s
        got = (wc[r["I"][c]].sum() / wc.sum(), wc[r["IV"][c]].sum() / wc.sum())
        assert got == pytest.approx(_COSMIC_SHARES[s], abs=1e-4), s
        assert r["n_dbl"] == flag_rows[s], s
        assert np.all(r["dbl"][c & r["IV"]]), s
        assert not np.any(r["dbl"][c & r["I"]]), s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3g_indices_match_an_independent_line_and_likelihood():
    """Windowed indices and checks from np.polyfit and scipy, on the raw class."""
    from scipy.optimize import minimize_scalar

    from grb_plot_style import weighted_kde_per_dex
    from grb_rates import cosmic_z_weights, powerlaw_indices_in_windows

    def mle(t, w, lo, hi=_HI):
        s = (t >= lo) & (t <= hi)
        log_t, ws = np.log(t[s]), w[s]

        def nll(a):
            q = a + 1.0
            return -(ws * (a * log_t - np.log((hi**q - lo**q) / q))).sum()

        return minimize_scalar(nll, bounds=(-9.0, 1.0), method="bounded", options={"xatol": 1e-6}).x

    def line(t, w, lo, hi=_HI):
        n = max(int(round(np.log10(hi / lo) / 0.1)), 3)
        e = np.geomspace(lo, hi, n + 1)
        h = np.histogram(t, e, weights=w)[0]
        k = h > 0
        return np.polyfit(np.log10(np.sqrt(e[:-1] * e[1:]))[k], np.log10(h[k] / np.diff(e)[k]), 1)[
            0
        ]

    expected = {  # MLE 0.1 to 1, 1 to 14.1 Gyr; line in those windows; MLE and line from the peak
        "A": (
            (-1.195, -0.939),
            (-1.189, -1.401),
            (-1.184, -0.941),
            (-1.180, -1.388),
            (-1.311, -1.130),
            (-1.247, -1.150),
        ),
        "B": (
            (-1.197, -1.127),
            (-0.757, -0.812),
            (-1.149, -1.118),
            (-0.759, -0.815),
            (-1.404, -1.078),
            (-1.179, -1.050),
        ),
        "C": (
            (-1.010, -0.879),
            (-0.927, -1.033),
            (-1.013, -0.885),
            (-0.925, -1.033),
            (-1.354, -0.969),
            (-1.076, -0.956),
        ),
        "D": (
            (-1.092, -0.943),
            (-0.983, -1.014),
            (-1.088, -0.945),
            (-0.981, -1.011),
            (-1.114, -1.040),
            (-1.102, -1.037),
        ),
    }
    moved = {  # 70 to 700, 150 to 1500 Myr
        "A": ((-1.352, -0.979), (-1.079, -0.933)),
        "B": ((-1.851, -1.261), (-0.944, -1.061)),
        "C": ((-1.124, -0.982), (-0.904, -0.824)),
        "D": ((-1.169, -1.057), (-1.048, -0.894)),
    }
    from_own = {  # 20 and 184 Myr
        "A": ((-1.209, -1.039), (-1.141, -1.199)),
        "B": ((-1.298, -1.027), (-0.818, -0.898)),
        "C": ((-1.277, -0.911), (-0.868, -0.904)),
        "D": ((-1.029, -0.958), (-1.047, -1.003)),
    }
    _, caption = _section_cells()
    grid, F = _grid_and_shares()
    for s, (low, high, line_low, line_high, peak_mle, peak_line) in expected.items():
        r = _raw_class(s)
        c = r["cls"]
        t, w = r["t"][c], r["w"][c]
        wc = cosmic_z_weights(w, r["Z"][c], grid, F)
        for j, wv in enumerate((w, wc)):
            fits = powerlaw_indices_in_windows(t, wv)
            assert fits[0]["alpha"] == pytest.approx(low[j], abs=0.0006), s
            assert fits[1]["alpha"] == pytest.approx(high[j], abs=0.0006), s
            assert f"${low[j]:+.3f}$" in caption and f"${high[j]:+.3f}$" in caption, s
            assert mle(t, wv, 100.0, 1e3) == pytest.approx(low[j], abs=0.002), s
            assert mle(t, wv, 1e3) == pytest.approx(high[j], abs=0.002), s
            assert line(t, wv, 100.0, 1e3) == pytest.approx(line_low[j], abs=0.002), s
            assert line(t, wv, 1e3) == pytest.approx(line_high[j], abs=0.002), s
            x, p = weighted_kde_per_dex(t, wv, _LO, _HI, _BW)
            t_pk = x[np.argmax(p / x)]
            assert mle(t, wv, t_pk) == pytest.approx(peak_mle[j], abs=0.002), s
            assert line(t, wv, t_pk) == pytest.approx(peak_line[j], abs=0.002), s
            assert mle(t, wv, 70.0, 700.0) == pytest.approx(moved[s][0][j], abs=0.002), s
            assert mle(t, wv, 150.0, 1500.0) == pytest.approx(moved[s][1][j], abs=0.002), s
            assert mle(t, wv, 20.0) == pytest.approx(from_own[s][0][j], abs=0.002), s
            assert mle(t, wv, 184.0) == pytest.approx(from_own[s][1][j], abs=0.002), s
            for start in (10.0, 20.0, 30.0, 40.0, 184.0):
                assert mle(t, wv, start) > -1.48, (s, start)
            assert fits[0]["alpha"] > -1.48 and fits[1]["alpha"] > -1.48, s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3g_share_sampling_error_is_small():
    from grb_rates import cosmic_z_weights

    grid, F = _grid_and_shares()
    rng = np.random.default_rng(6)
    for s in _MODELS:
        r = _raw_class(s)
        c = r["cls"]
        w = r["w"][c]
        wc = cosmic_z_weights(w, r["Z"][c], grid, F)
        for wv in (w, wc):
            for q in (r["I"][c], r["IV"][c]):
                vals = []
                for _ in range(60):
                    j = rng.integers(0, w.size, w.size)
                    vals.append(wv[j][q[j]].sum() / wv[j].sum())
                assert np.std(vals) < 0.006, s


@pytest.mark.requires_data
def test_section_3g_rate_anchors_rise_with_beta():
    """Broekgaarden+ 2022 Sec. 3.2: NSNS rates increase with beta across B, C, D."""
    from grb_io import read_expected_local_rate

    rates = {}
    for s in _MODELS:
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        rates[s] = read_expected_local_rate(path)
    assert rates["B"] < rates["C"] < rates["D"]
    assert rates["B"] == pytest.approx(17.9, abs=0.1)
    assert rates["C"] == pytest.approx(19.0, abs=0.1)
    assert rates["D"] == pytest.approx(55.6, abs=0.1)
    assert rates["A"] == pytest.approx(33.4, abs=0.1)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3g_stability_rule_decides_the_first_mass_transfer():
    """zeta_RL >= zeta_donor reproduces every recorded outcome; ties are exact and few."""
    from grb_io import first_rlof_stability

    expected = {  # N, ties, unstable share, median zeta_RL
        "A": (197036, 1, 1.0, 0.452),
        "B": (7370, 0, 0.0, -0.084),
        "C": (909, 0, 0.0242, 0.096),
        "D": (223448, 1, 1.0, 0.277),
    }
    medians = []
    for s, (n, ties, unstable, zeta) in expected.items():
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        r = first_rlof_stability(path)
        e = r["star1"] & (r["K1"] >= 3) & (r["K1"] <= 6) & (r["K2"] >= 3) & (r["K2"] <= 6)
        assert e.sum() == n, s
        assert np.sum(r["zeta_rl"][e] == r["zeta_star1"][e]) == ties, s
        np.testing.assert_array_equal(r["zeta_rl"][e] >= r["zeta_star1"][e], r["ce"][e], err_msg=s)
        assert r["ce"][e].mean() == pytest.approx(unstable, abs=2e-4), s
        medians.append(np.median(r["zeta_rl"][e]))
        assert medians[-1] == pytest.approx(zeta, abs=0.001), s
    assert medians[1] < medians[2] < medians[3] < medians[0], "B < C < D < A"


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3g_channel_v_route_fills_the_left_side_of_model_b():
    """The bump below 25 Myr in B is the stable-first route, inside channel V, not channel IV."""
    import h5py

    from grb_classify import (
        FORMATION_CHANNEL_INPUTS,
        classify_bns_2024,
        classify_formation_channels,
    )
    from grb_io import filter_systems, load_bns_with_channels
    from grb_physics import M_TOV, cold_stable_ns_mask
    from grb_plot_style import dpdt_share_gyr

    path = os.path.join(_DATA, "COMPASCompactOutput_BNS_B.h5")
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    b = load_bns_with_channels(path, expected_model="B")
    b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
    m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
    ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
    evolved = (
        b["mt1_star1"]
        & (b["mt1_K1"] >= 3)
        & (b["mt1_K1"] <= 6)
        & (b["mt1_K2"] >= 3)
        & (b["mt1_K2"] <= 6)
    )
    route = evolved & ~b["mt1_CE"] & b["mt2_star2"] & b["mt2_CE"]
    t, w = b["delay_time"], b["weights"]
    assert (m & route).sum() == 942
    assert np.all(ch["V   Other"][m & route])
    assert not np.any(b["dblCE"][m & route].astype(bool))
    early = m & (t < 25.0)
    assert w[early & route].sum() / w[early].sum() == pytest.approx(0.940, abs=0.001)
    assert w[m & route].sum() / w[m].sum() == pytest.approx(0.0172, abs=0.0001)
    assert not (m & ch["IV  Double-core CE"]).any()

    x, whole = dpdt_share_gyr(t[m], w[m], np.ones(m.sum(), dtype=bool), _LO, _HI, _BW)
    part = dpdt_share_gyr(t[m], w[m], ch["V   Other"][m], _LO, _HI, _BW)[1]
    for tt in (0.015, 0.018, 0.022):
        i = np.argmin(np.abs(x - tt))
        assert part[i] / whole[i] > 0.9, tt

    # The CE table agrees on what these CEs are, and on the DCO double-core flag.
    with h5py.File(path, "r") as f:
        d = f["doubleCompactObjects"]
        ce = f["commonEnvelopes"]
        ce_seed = ce["randomSeed"][...].squeeze()
        flag = ce["doubleCoreCommonEnvelopeFlag"][...].squeeze().astype(bool)
        type1 = ce["stellarType1"][...].squeeze()
        seed = d["seed"][...].squeeze()
        dco_flag = d["doubleCommonEnvelopeFlag"][...].squeeze().astype(bool)
    assert not flag.any()
    assert np.array_equal(dco_flag, np.isin(seed, ce_seed[flag]))
    assert np.isin(type1, (7, 8, 13)).mean() > 0.5


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3g_population_indices_without_the_top_cell_match_the_caption():
    from grb_rates import cosmic_z_weights, powerlaw_indices_in_windows

    grid, F = _grid_and_shares()
    _, caption = _section_cells()
    without_top = {
        "A": (-0.980, -1.412),
        "B": (-1.021, -0.826),
        "C": (-0.995, -1.051),
        "D": (-0.974, -0.979),
    }
    for s in _MODELS:
        r = _raw_class(s)
        c = r["cls"]
        t, w, z = r["t"][c], r["w"][c], r["Z"][c]
        wc = cosmic_z_weights(w, z, grid, F)
        m = z != grid[-1]
        fits = powerlaw_indices_in_windows(t[m], wc[m])
        assert [f["alpha"] for f in fits] == pytest.approx(without_top[s], abs=0.002), s
    assert without_top["D"][0] - without_top["D"][1] == pytest.approx(0.005, abs=0.001)
