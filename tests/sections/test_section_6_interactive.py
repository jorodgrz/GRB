"""Section 6 of grb_main.ipynb: the 3.4 and 2.3 figures with sliders.

The precomputed grid has to agree with the Section 3.4 scan at the fiducial position,
an EOS has to act through M_TOV and R_1.4 the way the classifiers do, and every control
has to change the picture or the table it is labelled with.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import grb_interactive as gi
from grb_classification import A_BH_FID, EOS_FID, EOS_MODELS, foucart_disk_mass, ns_radius
from grb_io import BROEKGAARDEN22_PAPER_II_LETTERS

_ROOT = Path(__file__).resolve().parents[2]
_RATES, _PLANE = _ROOT / gi.RATES_CACHE, _ROOT / gi.MASS_PLANE_CACHE
pytestmark = pytest.mark.section_6

ALL = {"BNS": gi.ALL_MERGERS, "BHNS": gi.ALL_MERGERS}


@pytest.fixture(scope="module")
def grid():
    if not (_RATES.exists() and _PLANE.exists()):
        pytest.skip("the Section 6 grid is not present")
    return gi.load_interactive_grid(str(_RATES), str(_PLANE))


@pytest.fixture(scope="module")
def fid(grid):
    return gi.position(grid)


def test_sliders_close_the_notebook():
    cells = json.loads((_ROOT / "grb_main.ipynb").read_text())["cells"]
    # An empty cell left at the end is no section.
    src = [x for c in cells if (x := "".join(c["source"])).strip()]
    assert [s.splitlines()[0] for s in src[-5:] if s.startswith("#")] == [
        "## 6. Interactive figures",
        "### 6.1 Rates per model, class and channel",
        "### 6.2 Mass plane",
    ]
    assert "rate_explorer(" in src[-3] and "mass_plane_explorer(" in src[-1]


def test_grid_covers_the_sliders(grid, fid):
    assert grid["z"][0] == 0.0 and grid["z"][-1] == 6.0
    assert grid["spin"][fid.spin] == pytest.approx(A_BH_FID)
    assert grid["boxes"] == ["TNG50-1", "TNG100-1", "TNG300-1"]
    assert grid["eos"][fid.eos] == EOS_FID
    for pop in ("bns", "bhns"):
        assert np.all(np.isfinite(grid[pop])) and grid[pop].min() >= 0.0
        # The axis is fixed over the controls, so nothing may leave it at the top.
        assert grid[pop].sum((-1, -2)).max() < gi.RATE_YMAX[pop.upper()]


def test_fiducial_position_is_the_section_3_4_scan(grid, fid):
    from grb_io import BROEKGAARDEN22_PAPER_II_LETTERS

    d = np.load(_ROOT / "plots" / "cache" / "grid_scan_results.npz", allow_pickle=False)
    letters = [BROEKGAARDEN22_PAPER_II_LETTERS[str(s)] for s in d["suffixes"]]
    order = [letters.index(m) for m in gi.COLUMNS]
    panels = gi.rate_panels(grid, fid, ALL)
    for pop, kind in (("BNS", "bns"), ("BHNS", "bhns")):
        R = d[f"R0_{kind}"][order]
        np.testing.assert_allclose(panels[pop]["total"], R, rtol=1e-6)
        channels = np.column_stack(list(panels[pop]["channels"].values()))
        want = R[:, None] * d[f"r0chfrac_{kind}"][order]
        np.testing.assert_allclose(channels, want, rtol=1e-6, atol=1e-9)
        classes = gi.class_rates(grid, fid)[pop].sum(-1)
        want = R[:, None] * d[f"r0frac_{kind}"][order]
        np.testing.assert_allclose(classes, want, rtol=1e-6, atol=1e-9)
    # The BHNS lbGRB rate at every spin the scan shares with the slider.
    for a, share in zip(d["spin_grid"], d["r0lb_spin"].T, strict=True):
        at = gi.position(grid, spin=float(a))
        lb = gi.rate_panels(grid, at, ALL)["BHNS"]["classes"]["lbGRB (disk)"][0]
        np.testing.assert_allclose(lb, (d["R0_bhns"] * share)[order], rtol=1e-6, atol=1e-9)


def test_eos_acts_through_m_tov_and_radius(grid):
    """A larger M_TOV keeps more BNS systems, and at fixed M_TOV a larger star leaves more
    BHNS disk mass."""
    by_mtov = sorted(EOS_MODELS, key=lambda k: EOS_MODELS[k]["m_tov"])
    kept = np.stack([grid["bns"][:, grid["eos"].index(k)].sum((-1, -2)) for k in by_mtov])
    assert np.all(np.diff(kept, axis=0) >= -1e-6 * kept[1:])
    i = grid["eos"].index
    np.testing.assert_array_equal(grid["bns"][:, i(EOS_FID)], grid["bns"][:, i("APR")])
    no_grb = grid["bhns"][..., 2, :].sum(-1)
    assert np.all(no_grb[:, i("APR")] >= no_grb[:, i(EOS_FID)] * (1 - 1e-6))
    m_ns = np.linspace(1.2, 1.9, 8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        disk = [
            foucart_disk_mass(
                np.full(m_ns.size, 5.0),
                m_ns,
                A_BH_FID,
                R_NS_km=ns_radius(m_ns, R_1p4_km=r, M_TOV_local=2.10),
            )
            for r in (11.75, 12.42, 13.23)
        ]
    assert np.all(np.diff(disk, axis=0) >= 0) and np.all(disk[-1][:3] > disk[0][:3])


@pytest.mark.requires_data
@pytest.mark.slow
@pytest.mark.parametrize("eos", ["SLy", "DD2"])
def test_stability_cut_of_a_tabulated_eos_from_the_raw_masses(grid, eos):
    """The cut written out here, NS <= M_TOV < BH, on the Model A systems gives the grid's
    z = 0 totals."""
    from grb_io import DEFAULT_BHNS_PATH, DEFAULT_BNS_PATH, load_bhns, load_bns
    from grb_rates import Z_FIRST_SF_LEVINA26, fiducial_rate_inputs, per_system_rate_weights

    if not (_ROOT / DEFAULT_BNS_PATH).exists():
        pytest.skip("COMPAS files not present")
    f = fiducial_rate_inputs(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH, z_first_SF=Z_FIRST_SF_LEVINA26)
    keys = ("redshifts", "times", "time_first_SF", "n_formed", "p_draw", "dPdlogZ", "metallicities")
    fin = [f[k] for k in keys]
    m_tov = EOS_MODELS[eos]["m_tov"]
    bns = load_bns(path=DEFAULT_BNS_PATH, expected_model="A")
    bhns = load_bhns(path=DEFAULT_BHNS_PATH, expected_model="A")
    want = gi.rate_shares(grid, gi.position(grid, eos=eos), "A")
    for pop, p, keep in (
        ("BNS", bns, (bns["m1"] <= m_tov) & (bns["m2"] <= m_tov)),
        ("BHNS", bhns, (bhns["M_NS"] <= m_tov) & (bhns["M_BH"] > m_tov)),
    ):
        r = per_system_rate_weights(0.0, *fin, p["metallicity"], p["delay_time"], p["weights"])
        assert r[keep].sum() == pytest.approx(want[pop]["R"], rel=1e-6), pop


def test_mass_plane_holds_the_rate_of_every_model_and_eos(grid):
    """Density times cell area sums to the rate after the cut of each EOS, so every M_TOV
    is a cell edge.  BHNS loses only the rate above M_BH = 25 Msun."""
    ns = np.diff(grid["ns_edges"])
    for eos in grid["eos"]:
        assert np.isclose(grid["ns_edges"], EOS_MODELS[eos]["m_tov"]).any()
        for z in (0.0, 2.0, 6.0):
            at = gi.position(grid, z=z, eos=eos)
            rate = gi.class_rates(grid, at)
            for m, model in enumerate(gi.COLUMNS):
                cells, logd = gi.mass_plane_cells(grid, at, model)["bns"]
                area = ns[cells[:, 0]] * ns[cells[:, 1]]
                area = area * np.where(cells[:, 0] == cells[:, 1], 0.5, 1.0)
                assert (10.0**logd * area).sum() == pytest.approx(rate["BNS"][m].sum(), rel=3e-4)
                assert -3e-4 < gi.off_axis_share(grid, at, model) < 0.05, (eos, z, model)


def test_packed_density_round_trip():
    logd = np.array([-np.inf, -5.0, -4.0, 0.0, 1.23456, 6.05])
    back = gi.unpack_log_density(gi.pack_log_density(logd))
    assert np.all(np.isneginf(back[:2]))
    np.testing.assert_allclose(back[2:], logd[2:], atol=8.1e-5)
    with pytest.raises(ValueError, match="packed range"):
        gi.pack_log_density(np.array([7.0]))


def test_picked_class_splits_its_own_rate(grid, fid):
    for pop, picks in gi.CLASS_PICKS.items():
        for name in picks:
            panel = gi.rate_panels(grid, fid, {**ALL, pop: name})[pop]
            dots = np.sum(list(panel["channels"].values()), axis=0)
            np.testing.assert_allclose(dots, panel["classes"][name][0], rtol=1e-9)


def test_only_grb_classes_are_upper_limits(grid, fid):
    """One arrow per star on or above the floor, none on a class without a GRB."""

    def arrows(pick):
        ax = gi.rate_figure(grid, fid, {**ALL, "BHNS": pick}).axes[1]
        return sum(getattr(t, "arrow_patch", None) is not None for t in ax.texts)

    assert arrows("No GRB") == arrows(gi.ALL_MERGERS) == 18
    assert arrows("Faint lbGRB") > 18


def test_local_intervals_show_at_z0_only(grid, fid):
    def legend(fig):
        return {t.get_text() for lg in fig.legends for t in lg.get_texts()}

    local = {
        "GWTC-5.0 joint 90% CI",
        "PS26 short-GRB rate 90% CI",
        "PS26 structured jet 90% CI",
    }
    assert local <= legend(gi.rate_figure(grid, fid, ALL))
    assert not local & legend(gi.rate_figure(grid, gi.position(grid, z=1.0), ALL))

    # GWTC-5.0 is a band across each panel; only Cao et al. is a bar in the margin.
    def margin(fig):
        return {t.get_text() for t in fig.axes[0].texts} & {"GWTC-5.0", "Cao26"}

    assert margin(gi.rate_figure(grid, fid, ALL)) == {"Cao26"}
    assert not margin(gi.rate_figure(grid, gi.position(grid, z=1.0), ALL))


def test_eos_status_is_shown_in_the_table(grid):
    heading = {e: ": ".join(gi._eos_note(e)) for e in grid["eos"]}
    assert {e for e, h in heading.items() if "EOS disfavoured" in h} == {"DD2"}
    assert {e for e, h in heading.items() if "inside every 95%" in h} == {EOS_FID, "DSH"}
    for e in ("SLy", "SFHo"):
        assert "Koehn et al. (2025) set C" in heading[e]
    assert {e for e, h in heading.items() if "Romani" in h} == {"SLy", "SFHo", "BLh"}


@pytest.mark.requires_data
@pytest.mark.slow
def test_sbgrb_share_drops_above_m_tov_2p27():
    """The sbGRB share against M_TOV: Model A, z = 0.  COMPAS puts 53 percent of
    the rate at M_tot = 2.538 and 2.555 Msun, and the lower edge 1.12 M_TOV passes them
    at M_TOV = 2.27 and 2.28."""
    from grb_classification import K_VL_CG26, bns_display_classes
    from grb_io import DEFAULT_BHNS_PATH, DEFAULT_BNS_PATH, filter_systems, load_bns
    from grb_population import cold_stable_ns_mask
    from grb_rates import Z_FIRST_SF_LEVINA26, fiducial_rate_inputs, per_system_rate_weights

    if not (_ROOT / DEFAULT_BNS_PATH).exists():
        pytest.skip("COMPAS files not present")
    f = fiducial_rate_inputs(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH, z_first_SF=Z_FIRST_SF_LEVINA26)
    keys = ("redshifts", "times", "time_first_SF", "n_formed", "p_draw", "dPdlogZ", "metallicities")
    fin = [f[k] for k in keys]
    full = load_bns(path=DEFAULT_BNS_PATH, expected_model="A")
    want = {
        2.05: 83.8, 2.08: 85.7, 2.10: 86.6, 2.20: 89.8, 2.26: 91.0, 2.27: 63.6, 2.29: 36.2,
        2.35: 27.2, 2.39: 22.1, 2.41: 19.9,
    }  # fmt: skip
    for m_tov, share in want.items():
        b = filter_systems(full, cold_stable_ns_mask(full["m1"], full["m2"], m_tov=m_tov))
        r = per_system_rate_weights(0.0, *fin, b["metallicity"], b["delay_time"], b["weights"])
        sb = bns_display_classes(b["m1"], b["m2"], m_tov=m_tov)["sbGRB + blue KN"]
        assert 100 * r[sb].sum() / r.sum() == pytest.approx(share, abs=0.06), m_tov
        if m_tov == 2.20:
            m_tot = b["m1"] + b["m2"]
            for mass, part in ((2.5376, 27.4), (2.5552, 25.5)):
                spike = np.abs(m_tot - mass) < 0.0005
                assert 100 * r[spike].sum() / r.sum() == pytest.approx(part, abs=1.0)
                assert 2.26 < mass / K_VL_CG26 < 2.29


@pytest.mark.requires_data
@pytest.mark.slow
def test_sbgrb_share_drop_holds_in_18_of_20_models():
    """The Section 6 text: between M_TOV = 2.20 and 2.29 Msun the z = 0 sbGRB share falls
    from over 70 percent to about half or less in every model but E and L."""
    from grb_classification import bns_display_classes
    from grb_io import DEFAULT_BHNS_PATH, DEFAULT_BNS_PATH, filter_systems, load_bns
    from grb_population import cold_stable_ns_mask
    from grb_rates import Z_FIRST_SF_LEVINA26, fiducial_rate_inputs, per_system_rate_weights

    if not (_ROOT / DEFAULT_BNS_PATH).exists():
        pytest.skip("COMPAS files not present")
    f = fiducial_rate_inputs(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH, z_first_SF=Z_FIRST_SF_LEVINA26)
    keys = ("redshifts", "times", "time_first_SF", "n_formed", "p_draw", "dPdlogZ", "metallicities")
    fin = [f[k] for k in keys]
    share = {}
    for suffix, letter in BROEKGAARDEN22_PAPER_II_LETTERS.items():
        path = DEFAULT_BNS_PATH.replace("_A.h5", f"_{suffix}.h5")
        full = load_bns(path=path, expected_model=suffix)
        share[letter] = []
        for m_tov in (2.20, 2.29):
            b = filter_systems(full, cold_stable_ns_mask(full["m1"], full["m2"], m_tov=m_tov))
            r = per_system_rate_weights(0.0, *fin, b["metallicity"], b["delay_time"], b["weights"])
            sb = bns_display_classes(b["m1"], b["m2"], m_tov=m_tov)["sbGRB + blue KN"]
            share[letter].append(100 * r[sb].sum() / r.sum())
    assert {m for m, (low, high) in share.items() if low > 70 and high < 52} == set(share) - {
        "E",
        "L",
    }
    assert share["E"] == pytest.approx([74.8, 76.3], abs=0.06)
    assert share["L"] == pytest.approx([15.7, 5.8], abs=0.06)


def test_own_edges_move_classes_and_keep_the_total(grid):
    """Own edges reshuffle the BNS classes after the same cold-stability cut, and leave the
    fiducial EOS as it is."""
    np.testing.assert_allclose(grid["bns"].sum(-2), grid["bns_own"].sum(-2), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(grid["bns"][:, 0], grid["bns_own"][:, 0])
    # Model A, z = 0: the percentages quoted in the Section 6 text.
    want = {
        "SLy": (83.8, 71.9),
        "SFHo": (84.5, 73.4),
        "BLh": (86.6, 78.7),
        "DSH": (89.2, 22.5),
        "APR": (89.8, 22.0),
        "DSH large Mmax": (90.0, 16.2),
        "DD2": (18.9, 4.3),
    }
    hmns = {
        "SLy": (5.7, 11.9),
        "SFHo": (5.3, 12.2),
        "BLh": (3.9, 10.0),
        "DSH": (2.9, 2.8),
        "APR": (3.0, 0.3),
        "DSH large Mmax": (3.2, 5.7),
        "DD2": (1.9, 2.2),
    }
    for eos in want:
        for i, own in enumerate((False, True)):
            share = gi.rate_shares(grid, gi.position(grid, eos=eos, own_edges=own), "A")["BNS"]
            sb, short = (share["share"][k] for k in ("sbGRB + blue KN", "lbGRB + red KN (HMNS)"))
            assert 100 * sb == pytest.approx(want[eos][i], abs=0.06), (eos, own)
            assert 100 * short == pytest.approx(hmns[eos][i], abs=0.06), (eos, own)


def test_eos_table_of_the_notebook(grid):
    """Every row of the Section 6 table, against the values the figures use."""
    from grb_classification import EOS_OWN_EDGES

    cells = json.loads((_ROOT / "grb_main.ipynb").read_text())["cells"]
    text = next(s for c in cells if (s := "".join(c["source"])).startswith("## 6. "))
    rows = [[v.strip() for v in r.strip("|").split("|")] for r in text.splitlines() if r[:1] == "|"]
    assert [r[0] for r in rows[2:]] == grid["eos"]
    for name, m_tov, radius, edges, share, _, verdict in rows[2:]:
        eos = EOS_MODELS[name]
        assert (float(m_tov), float(radius)) == (eos["m_tov"], eos["R_1p4_km"])
        own = EOS_OWN_EDGES.get(name)
        assert (
            edges == "none"
            if own is None
            else [float(k) for k in edges.split(",")] == [*own.values()]
        )
        for value, flag in zip(share.split("/"), (False, True), strict=False):
            at = gi.position(grid, eos=name, own_edges=flag)
            want = 100 * gi.rate_shares(grid, at, "A")["BNS"]["share"]["sbGRB + blue KN"]
            assert float(value) == pytest.approx(want, abs=0.051), name
        topic, note = gi._eos_note(name)
        assert ("agrees" in verdict) == ("inside every" in note), name
        assert ("disfavoured" in verdict) == ("disfavoured" in topic), name


def test_own_edges_are_drawn_and_named(grid):
    for eos, text in (("SLy", ("1.19", "1.3", "1.36")), ("DD2", ("1.21", "1.3", "1.35"))):
        at = gi.position(grid, eos=eos, own_edges=True)
        legend = gi.mass_plane_figure(grid, at, "A").axes[0].get_legend().get_texts()
        shown = " ".join(t.get_text() for t in legend)
        heading = gi._readout(grid, at, "A")
        for k in text:
            mass = f"{float(k) * EOS_MODELS[eos]['m_tov']:.2f}"
            assert f"${k}\\," in shown and mass in shown and mass in heading
        assert "own edges, Section 6 table" in heading
    assert "no own edges" in gi._readout(grid, gi.position(grid, own_edges=True), "A")


@pytest.mark.requires_data
@pytest.mark.slow
def test_sbgrb_share_over_the_k_vl_interval():
    """The shares quoted in the Section 6 text: Model A, z = 0, with the lower mass edge at
    the ends of its 68 percent interval (Chen and Gottlieb 2026, v2, Table 1)."""
    from grb_classification import K_CG26_SIGMA, K_VL_CG26, bns_display_classes
    from grb_io import DEFAULT_BHNS_PATH, DEFAULT_BNS_PATH, filter_systems, load_bns
    from grb_population import cold_stable_ns_mask
    from grb_rates import Z_FIRST_SF_LEVINA26, fiducial_rate_inputs, per_system_rate_weights

    if not (_ROOT / DEFAULT_BNS_PATH).exists():
        pytest.skip("COMPAS files not present")
    f = fiducial_rate_inputs(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH, z_first_SF=Z_FIRST_SF_LEVINA26)
    keys = ("redshifts", "times", "time_first_SF", "n_formed", "p_draw", "dPdlogZ", "metallicities")
    fin = [f[k] for k in keys]
    full = load_bns(path=DEFAULT_BNS_PATH, expected_model="A")
    minus, plus = K_CG26_SIGMA["k_vl"]
    for eos, want in ((EOS_FID, (89.8, 89.8, 11.7)), ("DD2", (94.2, 18.9, 5.4))):
        m_tov = EOS_MODELS[eos]["m_tov"]
        b = filter_systems(full, cold_stable_ns_mask(full["m1"], full["m2"], m_tov=m_tov))
        r = per_system_rate_weights(0.0, *fin, b["metallicity"], b["delay_time"], b["weights"])
        for k, share in zip((K_VL_CG26 - minus, K_VL_CG26, K_VL_CG26 + plus), want, strict=True):
            sb = bns_display_classes(b["m1"], b["m2"], m_tov=m_tov, k_vl=k)["sbGRB + blue KN"]
            assert 100 * r[sb].sum() / r.sum() == pytest.approx(share, abs=0.06), (eos, k)
        if eos == EOS_FID:
            sb = bns_display_classes(b["m1"], b["m2"], m_tov=m_tov, k_vl=1.2)["sbGRB + blue KN"]
            assert 100 * r[sb].sum() / r.sum() == pytest.approx(22.4, abs=0.06)


def test_sbgrb_range_is_the_section_3_4_scan(grid, fid):
    """The range quoted beside every sbGRB share, against the cached k_vl interval."""
    with np.load(_ROOT / "plots/cache/grid_scan_results.npz", allow_pickle=False) as scan:
        suffixes, want = [str(v) for v in scan["suffixes"]], scan["r0sb_kvl"]
    suffix_of = {v: k for k, v in BROEKGAARDEN22_PAPER_II_LETTERS.items()}
    for letter in gi.COLUMNS:
        suffix = suffix_of[letter]
        got = gi.sbgrb_edge_range(grid, fid, letter)
        assert got == pytest.approx(sorted(want[suffixes.index(suffix)]), abs=1e-6), letter
    for eos, shares in ((EOS_FID, (11.7, 89.8)), ("DD2", (5.4, 94.2))):
        got = gi.sbgrb_edge_range(grid, gi.position(grid, eos=eos), "A")
        assert [100 * v for v in got] == pytest.approx(shares, abs=0.06), eos


def test_extrapolated_share_matches_the_methods(grid):
    """Model A, z = 0: the values test_share_of_the_bhns_classes_outside_the_foucart_range
    computes from the COMPAS file."""
    disk, faint = "lbGRB + red KN (BHNS disk)", "Faint lbGRB (BHNS)"
    for spin, key, want in (
        (0.5, disk, 0.03),
        (0.5, faint, 10.8),
        (0.7, disk, 8.8),
        (0.9, disk, 49.7),
    ):
        got = gi.extrapolated_shares(grid, gi.position(grid, spin=spin), "A")
        assert 100 * got[key] == pytest.approx(want, abs=0.06), (spin, key)
        # The range is in the masses, so the share of all BHNS does not move with spin.
        assert 100 * got["all"] == pytest.approx(68.9, abs=0.06), spin
    assert (grid["bhns_extrap"] <= grid["bhns"].sum(-1) * (1 + 1e-5)).all()


def test_readout_states_what_the_numbers_rest_on(grid, fid):
    text = gi._readout(grid, fid, "I")
    for part in (
        "Model I (\u03b1<sub>CE</sub> = 2)",
        "z = 0, TNG100-1",
        "2.46 to 2.99",
        "upper limits",
        "(1.04 to 1.24 M<sub>TOV</sub>)",
        "Foucart et al. (2018)",
        "N<sub>eff</sub>",
    ):
        assert part in text, part
    assert "12% to 90%" in gi._readout(grid, fid, "A")
    # With an EOS's own edges the Chen and Gottlieb interval does not apply.
    assert "68%" not in gi._readout(grid, gi.position(grid, eos="SLy", own_edges=True), "I")


def test_readout_never_rounds_a_rate_or_share_away():
    assert [
        gi._rate_text(*v) for v in ((1.667, 37.7), (0.02, 37.7), (0.0, 37.7), (1.667, 5.0))
    ] == [
        "1.7",
        "&lt; 0.1",
        "0.0",
        "1.67",
    ]
    assert [gi._percent(v) for v in (0.0, 0.0003, 0.497, 0.997, 1.0)] == [
        "0%",
        "under 1%",
        "50%",
        "over 99%",
        "100%",
    ]


def test_every_position_has_a_readout(grid):
    """No division by an empty population anywhere on the grid."""
    for model in gi.COLUMNS:
        for z in (0, len(grid["z"]) - 1):
            for eos in range(len(grid["eos"])):
                for spin in (0, len(grid["spin"]) - 1):
                    at = gi.Position(z, spin, 1, eos, False)
                    assert "nan" not in gi._readout(grid, at, model).lower(), (model, at)


def test_mass_plane_edges_follow_the_eos(grid):
    for eos, m_tov in (("SLy", 2.05), ("DD2", 2.42)):
        ax = gi.mass_plane_figure(grid, gi.position(grid, eos=eos), "Q").axes[0]
        assert ax.get_xlim()[1] == pytest.approx(m_tov + 0.04)
        text = " ".join(t.get_text() for t in ax.get_legend().get_texts())
        for k in (1.12, 1.36, 1.43):
            assert f"{k * m_tov:.2f}" in text


def test_m_bh_axis_drops_to_the_light_bhs_of_model_m(grid, fid):
    """m_NS,max = 2 Msun leaves BHs between M_TOV = 2.2 and 2.5 Msun in Model M alone."""
    low = {m: gi.mass_plane_figure(grid, fid, m).axes[1].get_ylim()[0] for m in gi.COLUMNS}
    assert low.pop("M") == pytest.approx(2.2)
    assert set(low.values()) == {2.5}


def test_stale_grid_is_refused(grid, tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="build_interactive_grid"):
        gi.load_interactive_grid(str(tmp_path / "none.npz"))
    monkeypatch.setitem(EOS_MODELS, EOS_FID, {"m_tov": 2.3, "R_1p4_km": 12.0})
    with pytest.raises(ValueError, match="other physics values"):
        gi.load_interactive_grid(str(_RATES), str(_PLANE))


@pytest.mark.parametrize("make", [gi.rate_explorer, gi.mass_plane_explorer])
def test_every_control_drives_the_figure(grid, make):
    pytest.importorskip("ipywidgets")
    ex = make(grid)
    moves = dict(
        z=5,
        spin=9,
        box=0,
        eos=len(EOS_MODELS) - 1,
        own_edges=True,
        bns="sbGRB",
        bhns="No GRB",
        model="Q",
    )
    assert len(ex.controls["model"].options) == 20
    table_only = "bns" in ex.controls  # In 6.1 the model picker drives the table alone.
    # The fiducial EOS has no edges of its own, so that switch only says so.
    fiducial, sly = (ex.controls["eos"].value, 1)
    assert fiducial == 0
    for name, control in ex.controls.items():
        ex.controls["eos"].value = sly if name == "own_edges" else fiducial
        start, picture, table = control.value, bytes(ex.image.value), ex.readout.value
        assert picture.startswith(b"\x89PNG")
        control.value = moves[name]
        assert (bytes(ex.image.value) != picture) == (name != "model" or not table_only), name
        assert (ex.readout.value != table) == (name not in ("bns", "bhns")), name
        control.value = start
        assert bytes(ex.image.value) == picture and ex.readout.value == table, name


def test_rate_bands_span_the_published_intervals(grid, fid):
    """The bands and the margin bar of the 20-model figure, in data units: LVK (2026)
    Table 2, Pracchia and Salafia (2026) Table 2 and Cao et al. (2026) Sec. 3."""
    from matplotlib.patches import Rectangle

    axes = gi.rate_figure(grid, fid, ALL).axes

    def spans(ax):
        boxes = [p for p in ax.patches if isinstance(p, Rectangle)]
        return sorted((p.get_y(), p.get_y() + p.get_height()) for p in boxes)

    bns = [(5.1, 154.7), (10.0, 10**3.42), (12.0, 37.6), (10**1.75, 10**2.78)]
    np.testing.assert_allclose(spans(axes[0]), bns, rtol=1e-6)
    np.testing.assert_allclose(spans(axes[1]), [(6.7, 32.8)], rtol=1e-6)
