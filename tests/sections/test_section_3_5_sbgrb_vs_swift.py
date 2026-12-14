"""Section 3.5: sbGRB + blue KN rate against the Swift short-GRB sample.

Two kinds of check.  Source-level checks on ``grb_main.ipynb`` pin the
conventions the figure depends on, each of which has been wrong before:
the Du et al. (2025) Table 5 rate is an observed rate and takes no beaming
factor; the two beamed bands carry the same jet-angle range, and the
Pracchia and Salafia (2026) R_0 interval is never stacked on top of it; the
LVK bar folds in Model A's sbGRB share of the z = 0 merger *rate*, not of the
formation weight; detected jets are averaged with weight 1 / f_b.  Numeric checks recompute
the plotted values from the published constants, independently of the cell.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
_NB_PATH = os.path.join(_REPO_ROOT, "grb_main.ipynb")
_CACHE_6C = os.path.join(_REPO_ROOT, "plots", "cache", "section6c_sb_rate_per_model.npz")
_CACHE_11 = os.path.join(_REPO_ROOT, "plots", "cache", "grid_scan_results.npz")


def _cell_6c():
    with open(_NB_PATH) as fh:
        nb = json.load(fh)
    cells = [
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code" and "_binned_R_obs_6c" in "".join(c["source"])
    ]
    assert len(cells) == 1, f"expected exactly one Section 3.5 code cell, found {len(cells)}"
    return cells[0]


def _f_b(theta_deg):
    return 1.0 - np.cos(np.radians(theta_deg))


# ---------------------------------------------------------------------------
# Conventions in the cell source
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_du25_marker_takes_the_cosmology_rescale_only():
    """Table 5 is an observed rate; Du's 9.8 deg jet angle only enters their
    intrinsic conversion, so reprojecting it onto our angle is wrong."""
    src = _cell_6c()
    assert "_du25_R_median = _du25_R_median_raw * _du25_cosmo_scale\n" in src
    assert "_du25_fb_fid" not in src
    assert "lolims=True" in src.split("_du25_x_6c = 0.10")[1].split("_lvk_x_6c")[0]


@pytest.mark.unit
@pytest.mark.unit
def test_du25_cosmology_is_their_sec_1_choice():
    """Du et al. (2025) Sec. 1 adopt H0 = 70 and Omega_M = 0.3; the 3.5 marker
    is rescaled from that cosmology."""
    src = _cell_6c()
    assert "_du25_H0_paper = 70.0   # Du et al. 2025, Sec. 1 (H0 = 70, Omega_M = 0.3)" in src


def test_bands_share_the_jet_angle_range_and_r0_is_not_stacked():
    src = _cell_6c()
    for edge in ("lo", "fid", "hi"):
        assert f"_ps26_beamed_{edge} = _ps26_curve_6c['R_best'] * _f_beam_{edge}_6c" in src
    # The R_0 interval is printed, never beamed on top of the angle band.
    assert "R_rate_lo'] * _f_beam" not in src
    assert "R_rate_hi'] * _f_beam" not in src


@pytest.mark.unit
def test_lvk_bar_folds_the_rate_fraction_and_the_fiducial_beaming():
    src = _cell_6c()
    assert "_frac_sb_A_6c = float(_R_int_sb_6c[_iz0_6c] / _R_A_6c['All BNS'][_iz0_6c])" in src
    assert "w_bns[cls24" not in src.split("_frac_sb_A_6c =")[1].split("\n")[0]
    assert "_lvk_bns['R_lo'] * _frac_sb_A_6c * _f_beam_fid_6c" in src
    assert "_lvk_bns['R_hi'] * _frac_sb_A_6c * _f_beam_fid_6c" in src


@pytest.mark.unit
def test_swift_points_use_the_exact_volume_integral():
    src = _cell_6c()
    assert "quad(lambda z: _dVc_dz_Gpc3(z) / (1.0 + z), lo, hi)" in src
    assert "R = N / denom" in src
    assert "(1.0 + zbar) / denom" not in src


@pytest.mark.unit
def test_display_curves_are_smoothed_and_the_pracchia_curve_is_not():
    src = _cell_6c()
    assert "smooth_rate_curve(_ps26" not in src
    assert "smooth_rate_curve(_R_A_beam_fid_6c, edge='linear')" in src


@pytest.mark.unit
def test_pracchia_salafia_values_at_z0():
    from grb_rates import CLASS_THETA_J, pracchia_salafia_2026_Rz

    th = CLASS_THETA_J["sbGRB"]
    c = pracchia_salafia_2026_Rz(np.array([0.0]))
    r0 = float(c["R_best"][0])
    assert r0 == pytest.approx(10**1.92, rel=1e-9)
    # Beamed: best-fit R_0 over 2.9, 6.1, 15.4 deg.
    np.testing.assert_allclose(
        [r0 * _f_b(th["lo"]), r0 * _f_b(th["fid"]), r0 * _f_b(th["hi"])],
        [0.10652, 0.47094, 2.98640],
        rtol=1e-3,
    )
    # The Table 2 90 percent CR, unbeamed.
    np.testing.assert_allclose(
        [c["R_rate_lo"][0], c["R_rate_hi"][0]], [10**1.00, 10**3.42], rtol=1e-9
    )


def _sb_rate_at_z0():
    c = np.load(_CACHE_6C, allow_pickle=False)
    iz0 = int(np.argmin(np.abs(c["redshifts"])))
    return [str(s) for s in c["suffixes"]], c["R_sb_int"][:, iz0]


@pytest.mark.skipif(
    not (os.path.exists(_CACHE_6C) and os.path.exists(_CACHE_11)),
    reason="Section 3.5 or 3.4 cache not built",
)
def test_lvk_bar_endpoints_from_the_model_a_rate_fraction():
    """f_sb(0) = R_sb(0) / R_BNS(0) = 0.898 (Chen and Gottlieb 2026 classes,
    star formation from z = 14) and f_b(6.1 deg) = 0.00566 put the LVK
    bar at [0.02592, 0.78616], with Model A's 0.1297 inside it."""
    from grb_rates import CLASS_THETA_J, LVK_GWTC5_LOCAL_RATES

    suffixes, r_sb = _sb_rate_at_z0()
    g = np.load(_CACHE_11, allow_pickle=False)
    r_sb0 = float(r_sb[suffixes.index("A")])
    f_sb0 = r_sb0 / float(g["R0_bns"][[str(s) for s in g["suffixes"]].index("A")])
    f_b = _f_b(CLASS_THETA_J["sbGRB"]["fid"])
    lvk = LVK_GWTC5_LOCAL_RATES["BNS"]

    assert f_sb0 == pytest.approx(0.8975245, rel=1e-5)
    assert f_b == pytest.approx(0.0056621, rel=1e-4)
    lo, hi = lvk["R_lo"] * f_sb0 * f_b, lvk["R_hi"] * f_sb0 * f_b
    np.testing.assert_allclose([lo, hi], [0.025918, 0.786160], rtol=1e-4)
    assert lo <= r_sb0 * f_b <= hi


# ---------------------------------------------------------------------------
# Plotted values recomputed from the published constants
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_bright_points_recompute_from_fong22_redshifts():
    """69 measured-z classical bursts, 4 equal-count bins, 17.1 yr, 1.40 sr."""
    from scipy.integrate import quad

    from grb_constants import COSMOLOGY
    from grb_offsets import (
        FONG22_SGRB_ASSUMED_Z1,
        FONG22_SGRB_NAMES,
        FONG22_SGRB_REDSHIFTS,
        SGRB_RECLASSIFIED_AS_LGRB_KN,
    )
    from grb_rates import F_SKY_BAT, T_SWIFT_BRIGHT_YR

    keep = [
        z
        for n, z in zip(FONG22_SGRB_NAMES, FONG22_SGRB_REDSHIFTS)
        if n not in FONG22_SGRB_ASSUMED_Z1 and n not in SGRB_RECLASSIFIED_AS_LGRB_KN
    ]
    z = np.sort(np.asarray(keep))
    assert z.size == 69

    cosmo = COSMOLOGY

    def dv_over_1pz(x):
        return 4 * np.pi * cosmo.differential_comoving_volume(x).value / 1e9 / (1 + x)

    parts = np.array_split(z, 4)
    edges = [z[0]] + [0.5 * (parts[i][-1] + parts[i + 1][0]) for i in range(3)] + [z[-1]]
    rates = [
        len(p) / (quad(dv_over_1pz, lo, hi)[0] * T_SWIFT_BRIGHT_YR * F_SKY_BAT)
        for p, lo, hi in zip(parts, edges[:-1], edges[1:])
    ]
    np.testing.assert_allclose(rates, [0.5400, 0.3962, 0.1409, 0.0321], rtol=2e-3)


@pytest.mark.unit
def test_du25_marker_values():
    from grb_constants import COSMOLOGY
    from grb_rates import DU25_LOCAL_RATES_SWIFT_BAT

    vals = np.array([v[0] for v in DU25_LOCAL_RATES_SWIFT_BAT.values()])
    errs = np.array([v[1] for v in DU25_LOCAL_RATES_SWIFT_BAT.values()])
    scale = (COSMOLOGY.H0.value / 70.0) ** 3
    got = np.array([np.median(vals), (vals - errs).min(), (vals + errs).max()]) * scale
    np.testing.assert_allclose(got, [0.5437, 0.3625, 1.1146], rtol=1e-3)


def _needed_angles():
    """Smallest angle per model and BRIGHT bin, recomputed from the cache: the
    model rate averaged over the bin with weight dV_c / (1 + z), the observed
    rate and its counting error."""
    from scipy.integrate import quad

    from grb_constants import COSMOLOGY
    from grb_io import BROEKGAARDEN22_PAPER_II_LETTERS
    from grb_offsets import (
        FONG22_SGRB_ASSUMED_Z1,
        FONG22_SGRB_NAMES,
        FONG22_SGRB_REDSHIFTS,
        SGRB_RECLASSIFIED_AS_LGRB_KN,
    )
    from grb_rates import F_SKY_BAT, T_SWIFT_BRIGHT_YR, jet_angle_to_match

    drop = set(FONG22_SGRB_ASSUMED_Z1) | set(SGRB_RECLASSIFIED_AS_LGRB_KN)
    z = np.sort([q for n, q in zip(FONG22_SGRB_NAMES, FONG22_SGRB_REDSHIFTS) if n not in drop])
    parts = np.array_split(z, 4)
    edges = [z[0]] + [0.5 * (a[-1] + b[0]) for a, b in zip(parts, parts[1:])] + [z[-1]]

    def weight(x):
        return 4 * np.pi * COSMOLOGY.differential_comoving_volume(x).value / 1e9 / (1 + x)

    c = np.load(_CACHE_6C, allow_pickle=False)
    letters = [BROEKGAARDEN22_PAPER_II_LETTERS[str(s)] for s in c["suffixes"]]
    out = []
    for part, lo, hi in zip(parts, edges, edges[1:]):
        obs = len(part) / (quad(weight, lo, hi)[0] * T_SWIFT_BRIGHT_YR * F_SKY_BAT)
        err = obs / np.sqrt(len(part))
        model = [
            quad(lambda x: np.interp(x, c["redshifts"], r) * weight(x), lo, hi, epsrel=1e-5)[0]
            / quad(weight, lo, hi)[0]
            for r in c["R_sb_int"]
        ]
        out.append([jet_angle_to_match(np.array([obs - err, obs, obs + err]), m) for m in model])
    return letters, np.array(out)


@pytest.mark.skipif(not os.path.exists(_CACHE_6C), reason="Section 3.5 cache not built")
def test_smallest_jet_angle_per_model():
    """The jet-angle figure: Model A 9.8 deg (8.6 to 10.9), grid median 9.8, and
    which models the measured angles reach."""
    from grb_rates import (
        CLASS_THETA_J,
        ROUCO23_JET_ANGLES_DEG,
        ROUCO23_WIDE_JETS_DEG,
        THETA_J_FONG15_DEG,
        mean_beaming_angle,
    )

    letters, need = _needed_angles()
    # The nearest bin asks for the widest jet in every model.
    assert np.all(need[0, :, 1] > need[1:, :, 1].max(axis=0))
    lo, mid, hi = need[0].T
    a = letters.index("A")
    np.testing.assert_allclose([lo[a], mid[a], hi[a]], [8.6, 9.8, 10.9], atol=0.06)
    assert np.median(mid) == pytest.approx(9.8, abs=0.06)
    got = {m: mid[letters.index(m)] for m in "QJILE"}
    np.testing.assert_allclose(list(got.values()), [4.8, 6.0, 6.5, 25.2, 87.1], atol=0.06)

    def reached(angle):
        return {m for m, x in zip(letters, lo) if x <= angle}

    jets = [t[0] for t in ROUCO23_JET_ANGLES_DEG.values()]
    assert reached(mean_beaming_angle([*jets, *ROUCO23_WIDE_JETS_DEG])) == {"Q"}
    assert reached(CLASS_THETA_J["sbGRB"]["fid"]) == {"I", "J", "Q"}
    for wide in (CLASS_THETA_J["sbGRB"]["hi"], THETA_J_FONG15_DEG):
        assert set(letters) - reached(wide) == {"E", "L"}
    from grb_rates import THETA_J_BURNS26_DEG

    assert set(letters) - reached(THETA_J_BURNS26_DEG) == {"E", "L"}


@pytest.mark.skipif(not os.path.exists(_CACHE_6C), reason="Section 3.5 cache not built")
def test_model_a_angles_for_the_burns_2026_on_axis_rate():
    """1 - cos theta_j = R_Burns / R_sbGRB(0): 9.9 deg for the low end of the bright rate,
    12.1 to 16.6 deg for the best fits.  At 6.1 deg only J and Q reach the range."""
    from grb_io import BROEKGAARDEN22_PAPER_II_LETTERS
    from grb_rates import BURNS26_ON_AXIS_RATES

    with np.load(_CACHE_6C, allow_pickle=False) as c:
        i0 = int(np.argmin(c["redshifts"]))
        r0 = {
            BROEKGAARDEN22_PAPER_II_LETTERS[str(s)]: c["R_sb_int"][i, i0]
            for i, s in enumerate(c["suffixes"])
        }
    b = BURNS26_ON_AXIS_RATES["bright"]
    need = [np.degrees(np.arccos(1.0 - x / r0["A"])) for x in (b["range"][0], *b["best"])]
    np.testing.assert_allclose(need, [9.9, 12.1, 16.6], atol=0.06)
    assert {m for m, r in r0.items() if r * _f_b(6.1) >= b["range"][0]} == {"J", "Q"}


@pytest.mark.requires_data
@pytest.mark.slow
def test_supernova_kicks_of_model_a():
    """The kick table of Section 3.5 and the methods, recomputed from the COMPAS files.

    The method is checked on Model P, run with sigma 100 km/s: Model A taken to that sigma
    gives its rates to 10 percent, and the pulsar kicks of Disberg and Mandel (2025) give
    the same answer from either model.
    """
    import grb_io
    from grb_population import cold_stable_bhns_mask, cold_stable_ns_mask, supernova_kick_weights
    from grb_rates import Z_FIRST_SF_LEVINA26, fiducial_rate_inputs, per_system_rate_weights

    if not os.path.exists(grb_io.DEFAULT_BNS_PATH):
        pytest.skip("COMPAS files not present")
    f = fiducial_rate_inputs(
        grb_io.DEFAULT_BNS_PATH, grb_io.DEFAULT_BHNS_PATH, z_first_SF=Z_FIRST_SF_LEVINA26
    )
    keys = ("redshifts", "times", "time_first_SF", "n_formed", "p_draw", "dPdlogZ", "metallicities")

    def load(pop, suffix):
        bns = pop == "BNS"
        path = grb_io.DEFAULT_BNS_PATH if bns else grb_io.DEFAULT_BHNS_PATH
        path = path.replace("_A.h5", f"_{suffix}.h5")
        b = (grb_io.load_bns if bns else grb_io.load_bhns)(path=path, expected_model=suffix)
        keep = (
            cold_stable_ns_mask(b["m1"], b["m2"])
            if bns
            else cold_stable_bhns_mask(b["M_BH"], b["M_NS"])
        )
        r = per_system_rate_weights(
            0.0, *(f[k] for k in keys), b["metallicity"], b["delay_time"], b["weights"]
        )
        return r * keep, grb_io.load_supernova_kicks(path)

    a = {pop: load(pop, "A") for pop in ("BNS", "BHNS")}
    p = {pop: load(pop, "M") for pop in ("BNS", "BHNS")}

    def rate(run, sigma, **kw):
        return [
            (r * supernova_kick_weights(sn, sigma, **kw)).sum()
            for r, sn in (run["BNS"], run["BHNS"])
        ]

    assert rate(a, 265.0) == pytest.approx([25.5, 71.0], abs=0.05)
    assert rate(a, 265.0, core_collapse=100.0) == pytest.approx(rate(p, 100.0), rel=0.10)
    assert rate(a, 265.0, core_collapse=100.0) == pytest.approx([41.1, 181.3], abs=0.1)
    pulsars = dict(core_collapse="disberg25")
    assert rate(a, 265.0, **pulsars) == pytest.approx([27.3, 111.6], abs=0.1)
    assert rate(p, 100.0, **pulsars) == pytest.approx(rate(a, 265.0, **pulsars), rel=0.04)
    assert rate(a, 265.0, core_collapse=217.0) == pytest.approx([28.5, 88.4], abs=0.1)
    for kw, want in (
        (dict(USSN=10.0), 25.8),
        (dict(USSN=50.0), 24.6),
        (dict(ECSN=10.0), 33.9),
        (dict(ECSN=50.0), 19.2),
    ):
        assert rate(a, 265.0, **kw)[0] == pytest.approx(want, abs=0.06), kw

    # The jet angle goes with the sbGRB rate of the nearest Swift bin, z = 0.122 to 0.45.
    from astropy.cosmology import Planck15

    from grb_classification import classify_bns

    b = grb_io.load_bns(path=grb_io.DEFAULT_BNS_PATH, expected_model="A")
    sb = cold_stable_ns_mask(b["m1"], b["m2"])
    sb &= classify_bns(b["m1"], b["m2"])["sbGRB + blue KN"]
    z = np.arange(0.13, 0.451, 0.02)
    dv = Planck15.differential_comoving_volume(z).value / (1.0 + z)
    in_bin = sum(
        w
        * per_system_rate_weights(
            zi,
            *(f[k] for k in keys),
            b["metallicity"][sb],
            b["delay_time"][sb],
            b["weights"][sb],
        )
        for zi, w in zip(z, dv, strict=True)
    )
    sn_sb = {k: v[:, sb] for k, v in a["BNS"][1].items()}
    letters, need = _needed_angles()
    f_b_run = 1.0 - np.cos(np.radians(need[0, letters.index("A"), 1]))
    for kw, want in ((pulsars, 9.6), (dict(ECSN=10.0), 8.4), (dict(ECSN=50.0), 11.5)):
        gain = (in_bin * supernova_kick_weights(sn_sb, 265.0, **kw)).sum() / in_bin.sum()
        angle = np.degrees(np.arccos(1.0 - f_b_run / gain))
        assert angle == pytest.approx(want, abs=0.06), kw

    r, sn = a["BNS"]
    kind = sn["kind"]
    share = [r[m].sum() / r.sum() for m in (kind[1] == "USSN", kind[0] == "ECSN")]
    assert share == pytest.approx([0.948, 0.480], abs=0.001)
    assert r[(kind == "CC").any(axis=0)].sum() / r.sum() == pytest.approx(0.549, abs=0.001)
    assert np.median(sn["fallback"][kind == "CC"]) == pytest.approx(0.23, abs=0.005)
    assert (a["BHNS"][1]["kind"] == "CC").any(axis=0).all()
