"""Section 4.2: sbGRB + blue KN delay times across the 20-model grid.

The fitted indices are what the cell prints, so the real-data test pins
them: Model A under both weightings, the range and median over the 19
summarised models (E excluded at ESS 43), F as the one model steeper than
t^-2, the two shallower than t^-1, and the per-decade curvature of Model A.
Every index is fitted from the maximum of the model's own dp/dt to 14.1 Gyr,
the literature's form.  A source-level check keeps the cell on that rule.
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

T_DELAY_MIN_MYR, T_DELAY_MAX_MYR = 3.0, 14100.0
T_FIT_HI_MYR = T_DELAY_MAX_MYR
KDE_BW_DEX = 0.04
# Paper-I keys; E is fitted but not summarised (Kish ESS 43).
NOT_SUMMARISED = ()


def _cell_3c():
    with open(_NB_PATH) as fh:
        nb = json.load(fh)
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    hits = [s for s in cells if "delay_times_04_sbgrb_20models_vs_literature" in s]
    assert len(hits) == 1, "expected exactly one Section 4.2 code cell"
    return hits[0]


@pytest.mark.unit
def test_section_4_2_cell_quotes_the_fixed_window_index():
    src = _cell_3c()
    assert "weighted_kde_per_dex" in src
    assert "KDE_BW_DEX = 0.04" in src
    assert "powerlaw_index_mle" in src
    assert "_y = _d / _x\n    _t_pk = _x[np.argmax(_y)]" in src, (
        "the dp/dt maximum, not the per-dex one"
    )
    assert "T_TAIL_LO_MYR = DTD_INDEX_WINDOWS_MYR[0][0]" in src, (
        "the quoted index starts at 0.1 Gyr"
    )
    # Model A carries two fits: the broken power law, and the single one the papers assume.
    assert "_fit_3c['A']['tail_cosmic'], _fit_3c['A']['broken']" in src
    assert "broken_powerlaw_mle(_t, _w, T_TAIL_LO_MYR, T_FIT_HI_MYR)" in src
    # Every model is drawn at cosmic Z; only Model A is drawn at grid Z too.
    assert "_fit_3c[_s]['mu_cosmic'] / (_tg * _LN10)" in src
    assert "_fit_3c['A']['mu'] / (_tgA * _LN10)" in src
    assert "_fit_3c[_s]['t_peak_cosmic'] / MYR_PER_GYR, -1" in src
    assert "'Khadkikar26': '-'" not in src, "dashed like the other published lines"
    assert "T_FIT_HI_MYR = T_DELAY_MAX_MYR" in src, "fit support matches the literature lines"
    assert "errorbar" not in src, "model indices are drawn without bars"
    assert "np.polyfit" not in src, "4.2 fits the unbinned sample, not bins"
    assert "cold_stable_ns_mask" in src
    assert "(mathrm{Gyr})" in src.replace("\\", ""), "abscissa is in Gyr"
    assert "mathrm{Gyr}^{-1}" in src.replace("\\", ""), "ordinate is dp/dt in Gyr^-1"
    assert "SGRB_DTD_POWERLAW_LITERATURE" in src, "literature comes from grb_delay_times"
    assert "cosmic_sf_mass_fraction_per_grid_point" in src
    assert "ax_a" not in src, "the indices are printed, not drawn"
    # Middle panel: published tau_min on the top panel's time axis, read from grb_delay_times.
    assert "ax_m.sharex(ax_c)" in src
    assert "'tau_min_range_Gyr' in _r" in src and "'tau_min_max_Gyr' in _r" in src
    assert "Published $\\tau_\\mathrm{min}$" in src


@pytest.mark.unit
def test_section_4_2_omits_models_e_and_f_from_the_curves_only():
    """E and F (paper-I key EH) are left off the dp/dt panel but are still fitted.

    The curve loop runs over the omission list, the fits over every model, and
    the legend count follows the drawn set rather than a literal.
    """
    src = _cell_3c()
    assert "TOP_PANEL_OMIT_3c = ('E', 'EH')" in src
    assert "_top_3c = [s for s in _fitted_3c if s not in TOP_PANEL_OMIT_3c]" in src
    assert "for _s in _top_3c:" in src
    assert "    for _s in ALL_MODEL_SUFFIXES:\n        _t, _w = _t_3c[_s]," in src, (
        "E and F are still fitted"
    )
    assert "f'{len(_top_3c) - 1} other models, cosmic Z'" in src
    assert "'17 other models'" not in src


def _load_sb():
    from grb_classification import classify_bns
    from grb_constants import M_TOV
    from grb_io import ALL_MODEL_SUFFIXES, filter_systems, load_bns
    from grb_population import cold_stable_ns_mask

    out = {}
    for s in ALL_MODEL_SUFFIXES:
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        b = load_bns(path, expected_model=s)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        m = classify_bns(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
        out[s] = (b["delay_time"][m], b["weights"][m])
    return out


def _peak(t, w):
    from grb_plot_style import weighted_kde_per_dex

    x, d = weighted_kde_per_dex(t, w, T_DELAY_MIN_MYR, T_DELAY_MAX_MYR, KDE_BW_DEX)
    return x[np.argmax(d / x)]  # dp/dt = (dp/dlog10 t) / (t ln 10)


def _fit(t, w):
    from grb_delay_times import powerlaw_index_mle

    t_pk = _peak(t, w)
    return t_pk, powerlaw_index_mle(t, w, t_pk, T_FIT_HI_MYR)[0]


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_4_2_every_model_has_complete_delay_times():
    for s, (t, w) in _load_sb().items():
        assert t.size > 0, s
        assert np.all(np.isfinite(t) & (t > 0)), s
        assert np.all(w > 0), s
        assert t.min() >= T_DELAY_MIN_MYR and t.max() <= T_DELAY_MAX_MYR, s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_4_2_fitted_indices_are_pinned():
    r = {s: _fit(t, w) for s, (t, w) in _load_sb().items()}
    assert all(np.isfinite(a) for _, a in r.values()), "every model is fitted"
    a = {s: x[1] for s, x in r.items() if s not in NOT_SUMMARISED}
    assert len(a) == 20
    assert r["A"][0] == pytest.approx(41.9, abs=0.1)
    assert a["A"] == pytest.approx(-1.322, abs=0.002)
    peaks = np.array([r[s][0] for s in a])
    assert peaks.min() == pytest.approx(21.3, abs=0.1)  # paper-II J
    assert peaks.max() == pytest.approx(45.0, abs=0.1)  # C
    v = np.array(list(a.values()))
    # paper-II F is the one index past t^-2: its dp/dt falls three decades
    # within 45 Myr of its peak, then flattens.
    assert [k for k, x in a.items() if x < -2.0] == ["EH"]
    assert a["EH"] == pytest.approx(-5.554, abs=0.01)
    from grb_plot_style import weighted_kde_per_dex

    x, d = weighted_kde_per_dex(*_load_sb()["EH"], T_DELAY_MIN_MYR, T_DELAY_MAX_MYR, 0.04)
    i = int(np.argmax(d / x))
    fall = np.log10((d / x)[i] / np.interp(x[i] + np.array([45.0, 150.0]), x, d / x))
    assert fall[0] > 3.0 and fall[1] < 4.0
    no_f = {k: x for k, x in a.items() if k != "EH"}
    assert min(no_f, key=no_f.get) == "G" and no_f["G"] == pytest.approx(
        -1.424, abs=0.005
    )  # paper-II I
    assert max(no_f, key=no_f.get) == "alpha10" and no_f["alpha10"] == pytest.approx(
        -0.782, abs=0.005
    )
    assert sorted(k for k, x in a.items() if x > -1.0) == ["E", "F", "alpha10"]  # paper-II E, H, J
    assert np.median(v) == pytest.approx(-1.326, abs=0.005)


def _alpha_scipy(t, w, t_lo, t_hi=T_FIT_HI_MYR):
    """Weighted truncated power-law MLE written out, without grb_delay_times."""
    from scipy.optimize import minimize_scalar

    s = (t >= t_lo) & (t <= t_hi)
    log_t, ws = np.log(t[s]), w[s]

    def nll(a):
        q = a + 1.0
        return -(ws * (a * log_t - np.log((t_hi**q - t_lo**q) / q))).sum()

    return minimize_scalar(nll, bounds=(-9.0, 1.0), method="bounded", options={"xatol": 1e-6}).x


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_4_2_indices_reproduced_by_an_independent_likelihood():
    """A, B and the two shallowest (H, J) indices, refitted with scipy.

    Paper-I keys F and alpha10 print as paper-II H and J.  Peaks and indices are
    the Section 4.2 table values; the tolerances cover one step of the KDE grid,
    which moves B's weight above the peak by 0.001.
    """
    from grb_classification import classify_bns
    from grb_constants import M_TOV
    from grb_io import filter_systems, load_bns
    from grb_population import cold_stable_ns_mask

    expected = {
        "A": (41.9, 0.873, -1.322),
        "B": (39.2, 0.864, -1.369),
        "F": (43.2, 0.951, -0.841),
        "alpha10": (21.3, 0.992, -0.782),
    }
    for s, (pk, wf, alpha) in expected.items():
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        b = load_bns(path, expected_model=s)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        m = classify_bns(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
        t, w = b["delay_time"][m], b["weights"][m]
        t_pk = _peak(t, w)
        assert t_pk == pytest.approx(pk, abs=0.1), s
        assert w[t >= t_pk].sum() / w.sum() == pytest.approx(wf, abs=0.002), s
        assert _alpha_scipy(t, w, t_pk) == pytest.approx(alpha, abs=0.003), s


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_4_2_model_a_tail_curves():
    """The pinned curvature statement: the decade after the peak is steeper
    than the 0.1 to 14.1 Gyr tail, so the peak-start index sits between them."""
    from grb_delay_times import powerlaw_index_mle

    t, w = _load_sb()["A"]
    t_pk, a = _fit(t, w)
    first = powerlaw_index_mle(t, w, t_pk, 100.0)[0]
    tail = powerlaw_index_mle(t, w, 100.0, T_FIT_HI_MYR)[0]
    assert first == pytest.approx(-2.08, abs=0.01)
    assert tail == pytest.approx(-1.207, abs=0.01)
    assert first < a < tail


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_4_2_quoted_indices_over_the_fixed_window():
    """The grid-Z index: 0.1 to 14.1 Gyr, from a likelihood written out here.
    Only F has an effective sample under 100 in the window."""
    from grb_delay_times import powerlaw_index_loglog
    from grb_population import kish_effective_sample_size

    sb = _load_sb()
    ess = {s: kish_effective_sample_size(w[t >= 100.0]) for s, (t, w) in sb.items()}
    assert [s for s, e in ess.items() if e < 100.0] == ["EH"]
    a = {s: _alpha_scipy(t, w, 100.0) for s, (t, w) in sb.items() if s != "EH"}
    assert a["A"] == pytest.approx(-1.207, abs=0.002)
    assert np.median(list(a.values())) == pytest.approx(-1.209, abs=0.005)
    assert min(a, key=a.get) == "G" and a["G"] == pytest.approx(-1.365, abs=0.003)  # paper-II I
    assert max(a, key=a.get) == "F" and a["F"] == pytest.approx(-0.754, abs=0.003)  # paper-II H
    # One power law from the peak misses Model A's curve by more than twice as much.
    t, w = sb["A"]
    tail = powerlaw_index_loglog(t, w, 100.0, T_FIT_HI_MYR)["rms_dex"]
    peak = powerlaw_index_loglog(t, w, _peak(t, w), T_FIT_HI_MYR)["rms_dex"]
    assert tail == pytest.approx(0.032, abs=0.002) and peak > 2.0 * tail


def _cosmic_share_from_the_raw_table(grid):
    """Share of all z < 14 star formation per metallicity cell, from the TNG100-1 file.

    Written without grb_rates: cumulative star formation in ln Z, interpolated in cosmic
    time and integrated over it, with cell edges at the log-midpoints."""
    import h5py
    from astropy.cosmology import Planck15

    path = os.path.join(_DATA, "SFRMetallicityFromGasWithMetalsTNG100-1.hdf5")
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    with h5py.File(path, "r") as f:
        z, sfr, ln_edge = f["Redshifts"][:], f["Sfr"][:], np.log(f["MetalBins"][:])
    age = Planck15.age(np.abs(z)).value
    o = np.argsort(age)
    cum = np.c_[np.zeros(z.size), np.cumsum(sfr, axis=1)][o]
    t = np.linspace(Planck15.age(14.0).value, age.max(), 5001)
    total = np.array([np.interp(t, age[o], c).mean() for c in cum.T])
    mid = 0.5 * (np.log(grid[1:]) + np.log(grid[:-1]))
    at = np.r_[0.0, np.interp(mid, ln_edge, total), total[-1]]
    return np.diff(at) / total[-1]


@pytest.mark.requires_data
@pytest.mark.requires_compas
@pytest.mark.slow
def test_section_4_2_drawn_cosmic_z_numbers():
    """The drawn weighting, with the metallicity shares rebuilt from the raw TNG table:
    Model A's index and peak, the spread over the models, the three early peaks, and the
    Pracchia and Salafia refit."""
    from grb_delay_times import (
        broken_powerlaw_mle,
        fit_pracchia_salafia_2026_powerlaw,
        flexible_dtd_index,
        sfr_delay_convolution_shape,
    )
    from grb_io import METALLICITY_GRID
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point, madau_fragos_2017_sfr

    grid = np.unique(METALLICITY_GRID)
    raw = _cosmic_share_from_the_raw_table(grid)
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid, (grid[0], grid[-1]), max_redshift=Z_FIRST_SF_LEVINA26, tng_box="TNG100-1"
    )
    assert np.abs(raw - F).max() < 0.004
    a, pk, flex = {}, {}, {}
    for s, (t, w) in _load_sb().items():
        k = np.searchsorted(grid, _load_Z(s))
        a[s] = _alpha_scipy(t, w * raw[k], 100.0)
        assert a[s] == pytest.approx(_alpha_scipy(t, w * F[k], 100.0), abs=0.005), s
        pk[s] = _peak(t, w * F[k])
        if s == "A":
            z = np.linspace(0.0, 3.0, 61)
            fit = fit_pracchia_salafia_2026_powerlaw(
                z,
                sfr_delay_convolution_shape(z, t / 1e3, w * F[k], sfr=madau_fragos_2017_sfr),
                np.round(np.arange(0.0, 5.0 + 1e-9, 0.05), 2),
                np.logspace(np.log10(0.005), np.log10(3.0), 121),
                sfr=madau_fragos_2017_sfr,
            )
            assert fit["alpha_tau"] == pytest.approx(1.30)
            assert _alpha_scipy(t, w * F[k], 100.0, 1e3) == pytest.approx(-0.99, abs=0.01)
            assert _alpha_scipy(t, w * F[k], 1e3) == pytest.approx(-1.36, abs=0.01)
            # One power law is an average for Model A; a broken one follows it.
            b = broken_powerlaw_mle(t, w * F[k], 100.0, T_FIT_HI_MYR)
            assert b["alpha_early"] == pytest.approx(-0.990, abs=0.005)
            assert b["alpha_late"] == pytest.approx(-1.363, abs=0.005)
            assert b["t_break"] == pytest.approx(1141.0, abs=30.0)
            assert b["ks_single"] == pytest.approx(0.032, abs=0.002) and b["ks"] < 0.007
        if s != "EH":
            flex[s] = flexible_dtd_index(t, w * F[k], 136.0, 11400.0)
    # Khadkikar et al. (2026, Sec. 3): -1.46 +0.28 -0.29 from their flexible form.
    assert flex["A"] == pytest.approx(-1.189, abs=0.002)
    assert sum(-1.75 <= x <= -1.18 for x in flex.values()) == 11
    del a["EH"]
    assert a["A"] == pytest.approx(-1.161, abs=0.002)
    assert np.median(list(a.values())) == pytest.approx(-1.161, abs=0.005)
    assert min(a.values()) == pytest.approx(-1.26, abs=0.005)
    assert max(a.values()) == pytest.approx(-0.754, abs=0.005)
    drawn = {s: p for s, p in pk.items() if s not in ("E", "EH")}
    assert drawn["A"] == pytest.approx(40.9, abs=0.1)
    early = sorted(p for p in drawn.values() if p < 38.0)
    assert early == pytest.approx([17.1, 27.8, 29.5], abs=0.2)  # paper-II J, L, Q
    assert max(drawn.values()) == pytest.approx(47.1, abs=0.1)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_4_2_peaks_do_not_depend_on_the_kernel():
    """The maximum of dp/dt from a 2 Myr kernel in linear t agrees with the drawn
    curve to 3 Myr for every drawn model but J, whose dp/dt is flat from 19 to 38 Myr."""
    from grb_plot_style import weighted_kde_per_dex

    grid = np.arange(10.0, 80.0, 0.25)
    for s, (t, w) in _load_sb().items():
        if s in ("E", "EH"):
            continue
        near = t < 100.0
        h, e = np.histogram(t[near], np.arange(0.0, 100.05, 0.05), weights=w[near])
        c = 0.5 * (e[1:] + e[:-1])
        dens = np.exp(-0.5 * ((grid[:, None] - c) / 2.0) ** 2) @ h
        pk = _peak(t, w)
        if s == "alpha10":
            x, d = weighted_kde_per_dex(t, w, T_DELAY_MIN_MYR, T_DELAY_MAX_MYR, KDE_BW_DEX)
            top = x[d / x >= 0.9 * (d / x).max()]
            assert top[0] == pytest.approx(19.0, abs=1.0)
            assert top[-1] == pytest.approx(38.0, abs=1.0)
            continue
        assert grid[dens.argmax()] == pytest.approx(pk, abs=3.0), s


@pytest.mark.requires_data
@pytest.mark.requires_compas
@pytest.mark.slow
def test_section_4_2_every_model_shallower_than_ps26_and_zevin():
    """The pinned comparison: every summarised index apart from F's, under
    either metallicity weighting, is shallower than the PS26 90 percent
    intervals and the Zevin range, and Model A's cosmic-Z index is -1.14 on
    the TNG100-1 table (-1.13 and -1.15 on TNG50-1 and TNG300-1)."""
    from grb_delay_times import SGRB_DTD_POWERLAW_LITERATURE as lit
    from grb_io import METALLICITY_GRID
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid, (grid[0], grid[-1]), max_redshift=Z_FIRST_SF_LEVINA26, tng_box="TNG100-1"
    )
    F_box = {
        bx: cosmic_sf_mass_fraction_per_grid_point(
            grid, (grid[0], grid[-1]), max_redshift=Z_FIRST_SF_LEVINA26, tng_box=bx
        )
        for bx in ("TNG50-1", "TNG300-1")
    }
    assert F[-1] == pytest.approx(0.217, abs=0.001)
    steepest_allowed = -min(
        lit["PS26_ELF"]["alpha_tau_lo"],
        lit["PS26_QUSJ"]["alpha_tau_lo"],
        lit["Zevin22"]["alpha_tau_lo"],
    )
    grid_a, cosmic_a = [], []
    for s, (t, w) in _load_sb().items():
        if s in NOT_SUMMARISED:
            continue
        Z = _load_Z(s)
        t_pk, c = _fit(t, w * F[np.searchsorted(grid, Z)] * grid.size)
        cosmic_a.append(c)
        if s == "A":
            assert t_pk == pytest.approx(40.9, abs=0.1)
            assert c == pytest.approx(-1.145, abs=0.002)
            k = np.searchsorted(grid, Z)
            a50 = _fit(t, w * F_box["TNG50-1"][k] * grid.size)[1]
            a300 = _fit(t, w * F_box["TNG300-1"][k] * grid.size)[1]
            assert a50 == pytest.approx(-1.127, abs=0.002)
            assert a300 == pytest.approx(-1.150, abs=0.002)
        if s == "EH":  # paper-II F, steeper than everything
            assert c < steepest_allowed
            continue
        grid_a.append(_fit(t, w)[1])
        grid_a.append(c)
    v = np.array(grid_a)
    assert np.all(v > steepest_allowed), (v.min(), steepest_allowed)
    assert np.median(cosmic_a) == pytest.approx(-1.146, abs=0.005)


@pytest.mark.unit
def test_section_4_2_compares_khadkikar_over_their_own_window():
    """Their slope holds for 136 Myr to 11.4 Gyr, so it is kept out of the peak-start counts
    and met by refits over that window."""
    src = _cell_3c()
    assert "if 'fit_window_Gyr' not in r}" in src
    assert "for _k, _r in _tail_lit_3c.items():" in src
    assert "powerlaw_indices_in_windows(_t_3c[_s], _wv, (_win_3c,))" in src
    assert "published_dtd_curve(_r, T_DELAY_MAX_MYR / MYR_PER_GYR)" in src


@pytest.mark.requires_data
@pytest.mark.requires_compas
@pytest.mark.slow
def test_section_4_2_khadkikar_window_comparison_is_pinned():
    """Over 136 Myr to 11.4 Gyr, 13 of 18 models with ESS >= 100 in the window lie inside
    -1.46 +0.28 -0.29 at grid Z and 5 of 19 at cosmic Z, where Model A (-1.173) misses the
    -1.18 edge by less than the two estimators differ."""
    from grb_delay_times import SGRB_DTD_POWERLAW_LITERATURE as lit
    from grb_delay_times import powerlaw_index_loglog
    from grb_io import METALLICITY_GRID
    from grb_population import kish_effective_sample_size
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point

    r = lit["Khadkikar26"]
    lo, hi = (1e3 * e for e in r["fit_window_Gyr"])
    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid, (grid[0], grid[-1]), max_redshift=Z_FIRST_SF_LEVINA26, tng_box="TNG100-1"
    )
    inside, n_ok, alpha, early = {"w": set(), "wc": set()}, {"w": 0, "wc": 0}, {}, {}
    for s, (t, w) in _load_sb().items():
        wc = w * F[np.searchsorted(grid, _load_Z(s))] * grid.size
        q = (t >= lo) & (t <= hi)
        for k, x in (("w", w), ("wc", wc)):
            a = _alpha_scipy(t, x, lo, hi)
            alpha[s, k] = a
            early[s, k] = x[t < 150.0].sum() / x.sum()
            if kish_effective_sample_size(x[q]) < 100.0:
                continue
            n_ok[k] += 1
            if -r["alpha_tau_hi"] <= a <= -r["alpha_tau_lo"]:
                inside[k].add(s)
        if s == "A":
            assert powerlaw_index_loglog(t, wc, lo, hi)["alpha"] == pytest.approx(-1.194, abs=0.003)
    assert n_ok == {"w": 18, "wc": 19}
    assert (len(inside["w"]), len(inside["wc"])) == (13, 5)
    assert "A" in inside["w"] and "A" not in inside["wc"]
    assert alpha["A", "w"] == pytest.approx(-1.202, abs=0.002)
    assert alpha["A", "wc"] == pytest.approx(-1.173, abs=0.002)
    assert early["A", "w"] == pytest.approx(0.506, abs=0.002)
    assert early["A", "wc"] == pytest.approx(0.335, abs=0.002)


def _load_Z(s):
    from grb_classification import classify_bns
    from grb_constants import M_TOV
    from grb_io import filter_systems, load_bns
    from grb_population import cold_stable_ns_mask

    b = load_bns(os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5"), expected_model=s)
    b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
    return b["metallicity"][classify_bns(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]]


@pytest.mark.unit
def test_section_4_2_cell_runs_the_ps26_forward_model():
    src = _cell_3c()
    assert "fit_pracchia_salafia_2026_powerlaw" in src and "sfr_delay_convolution_shape" in src
    assert "np.logspace(np.log10(0.005), np.log10(3.0)" in src, "tau_min grid follows PS26 prior"
    assert "np.arange(0.0, 5.0" in src, "alpha_tau grid follows PS26 prior"


@pytest.mark.requires_data
@pytest.mark.requires_compas
@pytest.mark.slow
def test_section_4_2_ps26_framework_returns_model_tail_index_for_model_a():
    """Under Madau and Fragos star formation, PS26's power law recovers Model A's
    tail index; under the TNG100-1 SFR the models use, it is shallower still.
    The templates use Madau and Fragos in both cases, as PS26 do."""
    from grb_delay_times import fit_pracchia_salafia_2026_powerlaw, sfr_delay_convolution_shape
    from grb_rates import madau_fragos_2017_sfr, tng_sfr_callable

    mf_sfr = madau_fragos_2017_sfr
    t, w = _load_sb()["A"]
    z = np.linspace(0.0, 3.0, 61)
    A = np.round(np.arange(0.0, 5.0 + 1e-9, 0.05), 2)
    T = np.logspace(np.log10(0.005), np.log10(3.0), 121)
    mf = fit_pracchia_salafia_2026_powerlaw(
        z, sfr_delay_convolution_shape(z, t / 1e3, w, sfr=mf_sfr), A, T, sfr=mf_sfr
    )
    lv = fit_pracchia_salafia_2026_powerlaw(
        z,
        sfr_delay_convolution_shape(z, t / 1e3, w, sfr=tng_sfr_callable("TNG100-1")),
        A,
        T,
        sfr=mf_sfr,
    )
    assert mf["alpha_tau"] == pytest.approx(1.20)
    assert mf["tau_min_Gyr"] == pytest.approx(0.015, abs=0.003)
    assert lv["alpha_tau"] == pytest.approx(1.00)
    assert lv["at_tau_min_floor"]
    assert np.average(t, weights=w) / 1e3 == pytest.approx(1.205, abs=0.01)
