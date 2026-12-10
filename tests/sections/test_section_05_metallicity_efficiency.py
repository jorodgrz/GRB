"""Section 5 of grb_main.ipynb: Metallicity Dependence of GRB Formation Efficiency.

Smoke-level invariants on the data plumbing the per-class plot consumes
and on how the figure represents the bins it cannot measure well.

The figure bins the whole 53-point COMPAS grid and draws every populated
bin as an ordinary point, ungated and with no error bar or limit, which is
what Broekgaarden+ 2021 Fig. 5 and Broekgaarden+ 2022 Fig. 1 do with the
same quantity; Broekgaarden+ 2021 Sec. 2.7 evaluate the STROOPWAFEL
sampling uncertainty on this yield and then decline to quote it anywhere.
Sparsity is reported as raw counts in the cell output and in the caption
instead.  One per-bin rule still changes how a bin is drawn:
``Z >= Z_CE_LAMBDA_BIFURCATION``, the Broekgaarden+ 2022 common-envelope
lambda artefact, flagged and drawn faded but never cut, since it holds
21 percent of the BNS weight and supplies most of the local rate the later
sections integrate.

These tests pin the per-point reductions the figure consumes and check them
on the real Model A sample, so a refactor that leaves a curve with an
unexpected empty point or goes back to deleting points on metallicity
grounds fails loudly.

Reference: Broekgaarden et al. (2021), arXiv:2103.02608 Sec. 4
(formation efficiency definition); Gottlieb et al. (2024),
arXiv:2411.13657 (four-class scheme used here).
"""

from __future__ import annotations

import numpy as np
import pytest

from grb_classify import bns_display_classes, classify_bhns
from grb_io import METALLICITY_GRID, filter_systems, load_bhns, load_bns
from grb_physics import (
    M_TOV,
    cold_stable_bhns_mask,
    cold_stable_ns_mask,
)
from grb_rates import (
    Z_CE_LAMBDA_BIFURCATION,
    formation_efficiency_binned,
    simulation_star_forming_mass,
)

Z_SUN = 0.0142
from grb_physics import A_BH_FID  # noqa: E402  (single source of truth)


def test_section_5_bins_the_whole_grid_and_only_flags_the_artefact():
    """Every native metallicity is kept; the CE-lambda range is flagged, not cut.

    Cutting at Zsun instead would drop seven grid points carrying 13 percent of
    the BNS weight, and cutting at the CE-lambda step a further fifth.
    """
    grid = np.asarray(METALLICITY_GRID, dtype=float)
    grid = grid[np.concatenate(([True], np.diff(grid) != 0))]
    Z_all = np.repeat(grid, 500)
    res = formation_efficiency_binned(
        grid,
        Z_all,
        np.ones_like(Z_all),
        mean_mass_evolved=1e9,
        Z_cut=Z_CE_LAMBDA_BIFURCATION,
    )
    assert int(res["n_raw"]["total"].sum()) == Z_all.size, "binning lost systems"
    assert res["Z"].size == grid.size == 53
    np.testing.assert_array_equal(res["artifact"], grid >= Z_CE_LAMBDA_BIFURCATION)
    assert int(res["artifact"].sum()) == 10


@pytest.mark.requires_data
def test_section_5_draws_every_bin_ungated_on_modelA(bns_a_path, bhns_a_path):
    """Section 5's caption claims are true of the sample it plots.

    The figure is drawn on the native 53-point grid and ungated: every
    populated metallicity is an ordinary point and the sparsity is quoted
    as raw counts instead of a gate or a limit, following Broekgaarden+
    2021 Sec. 2.7, who evaluate the STROOPWAFEL sampling uncertainty on
    this yield and then decline to quote it, and their Fig. 5 /
    Broekgaarden+ 2022 Fig. 1, which plot every simulated grid point
    ungated.  An ungated curve renders an exact zero as a line gap, so the
    caption has to be able to say where the gaps are: none on the BNS
    panel, and on the BHNS panel only above solar, inside the CE-lambda
    band where the yield has already collapsed.

    The sample here is the notebook's: raw COMPAS masses with the
    cold-stability cut, no Alsing remap, which is the fiducial treatment.
    """
    grid = np.asarray(METALLICITY_GRID, dtype=float)
    grid = grid[np.concatenate(([True], np.diff(grid) != 0))]
    eta_kw = dict(Z_cut=Z_CE_LAMBDA_BIFURCATION)

    bns = load_bns(bns_a_path, expected_model="A", expected_ns_max=2.5)
    bns = filter_systems(bns, cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=M_TOV))
    cls = bns_display_classes(bns["m1"], bns["m2"])
    res_bns = formation_efficiency_binned(
        grid, bns["metallicity"], bns["weights"], dict(cls), mean_mass_evolved=1e9, **eta_kw
    )

    bhns = load_bhns(bhns_a_path, expected_model="A", expected_ns_max=2.5)
    bhns = filter_systems(bhns, cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV))
    cbh = classify_bhns(bhns["M_BH"], bhns["M_NS"], a_BH=A_BH_FID)
    res_bhns = formation_efficiency_binned(
        grid,
        bhns["metallicity"],
        bhns["weights"],
        {k: v for k, v in cbh.items() if k != "M_disk"},
        mean_mass_evolved=1e9,
        **eta_kw,
    )

    for label, res in (("BNS", res_bns), ("BHNS", res_bhns)):
        for key, n in res["n_raw"].items():
            assert n.size == grid.size, (label, key)

    # Under the Chen and Gottlieb (2026) classes sbGRB + blue KN is populated at
    # every simulated metallicity; the heavier classes are empty at the lowest Z.
    expect_empty = {
        "sbGRB + blue KN": 0,
        "lbGRB + red KN (HMNS)": 5,
        "lbGRB + red KN (disk)": 10,
        "No/faint GRB (BNS)": 10,
    }
    for key, n in res_bns["n_raw"].items():
        n_empty = int((n == 0).sum())
        assert n_empty == expect_empty.get(key, 0), (key, n_empty)

    # BHNS does have gaps.  They are allowed, but only where the caption says
    # they are: above solar, inside the CE-lambda band, on the collapsed tail.
    for key, n in res_bhns["n_raw"].items():
        empty = n == 0
        assert int(empty.sum()) <= 2, f"BHNS {key}: {int(empty.sum())} empty metallicities"
        assert res_bhns["artifact"][empty].all(), (
            f"BHNS {key}: an empty metallicity outside the CE-lambda band.  The "
            "caption confines every gap to Z > Zsun."
        )
        assert (res_bhns["Z"][empty] > Z_SUN).all()

    # Thinnest points.  The disk class is the one with empty metallicities.
    assert min(int(n.min()) for k, n in res_bns["n_raw"].items() if k != "total") == 0
    assert int(res_bns["n_raw"]["sbGRB + blue KN"].min()) == 30
    assert int(res_bns["n_raw"]["total"].min()) == 31
    assert int(res_bhns["n_raw"]["total"].min()) == 1


@pytest.mark.requires_data
def test_cold_stability_cut_tilts_eta_rather_than_rescaling_it(bns_a_path, bhns_a_path):
    """The Section 5 caption quotes how far the cut reshapes the curve.

    ``eta`` counts systems surviving the cold-stability cut while
    ``M_evolved`` covers every row in the file, so the numerator and the
    denominator are different populations.  That is the right bookkeeping
    for a cold-stable-NS yield per unit star formation, but the cut is
    metallicity dependent, so it changes the shape of ``eta(Z)`` and not
    just its level.  It is also why this is not the quantity in the BHNS
    panel of Broekgaarden+ 2022 Fig. 1, which applies no M_TOV cut.
    """
    from grb_physics import M_TOV, cold_stable_bhns_mask, cold_stable_ns_mask

    grid = np.asarray(METALLICITY_GRID, dtype=float)
    grid = grid[np.concatenate(([True], np.diff(grid) != 0))]

    bns = load_bns(bns_a_path, expected_model="A", expected_ns_max=2.5)
    bhns = load_bhns(bhns_a_path, expected_model="A", expected_ns_max=2.5)
    cases = {
        "BNS": (
            bns["metallicity"],
            bns["weights"],
            cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=M_TOV),
            0.935,
            0.033,
        ),
        "BHNS": (
            bhns["metallicity"],
            bhns["weights"],
            cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV),
            0.761,
            0.185,
        ),
    }
    for label, (Z, w, keep, surv_min, overall) in cases.items():
        surv = np.array([w[(Z == z) & keep].sum() / w[Z == z].sum() for z in grid])
        assert surv.max() == pytest.approx(1.0, abs=1e-12), (
            f"{label}: the caption says the cut removes nothing at some metallicity"
        )
        assert surv.min() == pytest.approx(surv_min, abs=0.005), (
            f"{label}: surviving fraction floor moved; the caption quotes {surv_min}"
        )
        assert 1 - w[keep].sum() / w.sum() == pytest.approx(overall, abs=0.005)
        # A pure normalisation shift would be flat.  It is not, and the
        # suppression is concentrated at low Z, against the reported trend.
        assert surv[0] < surv[-1], f"{label}: cut no longer bites hardest at low Z"


@pytest.mark.requires_data
def test_bhns_high_z_collapse_is_compas_not_the_cold_stability_cut(bhns_a_path):
    """The BHNS cliff above solar is in the simulation, not in our filter.

    Broekgaarden+ 2022 Fig. 1 shows every one of its twenty BHNS curves
    plunging near log10 Z = -1.7.  The caption attributes ours to the same
    cause, so pin that the cut is not doing it.
    """
    from grb_physics import M_TOV, cold_stable_bhns_mask

    Z_SUN = 0.0142
    bhns = load_bhns(bhns_a_path, expected_model="A", expected_ns_max=2.5)
    Z, w = bhns["metallicity"], bhns["weights"]
    keep = cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV)

    grid = np.unique(Z)
    before = grid[np.argmin(np.abs(grid / Z_SUN - 1.39))]
    after = grid[np.argmin(np.abs(grid / Z_SUN - 1.55))]
    n_before, n_after = int((Z == before).sum()), int((Z == after).sum())

    assert n_before / n_after > 30, "the high-Z BHNS cliff is gone from the sample"
    assert w[Z == before].sum() / w[Z == after].sum() > 10
    removed = 1 - w[(Z == after) & keep].sum() / w[Z == after].sum()
    assert removed == pytest.approx(0.0, abs=1e-12), (
        "the cut now removes weight at the cliff, so the caption's attribution "
        "of the collapse to COMPAS alone no longer holds"
    )


# ─────────────────────────────────────────────────────────────────────
# Absolute scale of eta(Z), the quantity Section 5 compares to the
# published formation-efficiency figures.
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_data
def test_total_efficiency_absolute_scale_on_modelA(bns_a_path, bhns_a_path):
    """Peak height and position of the total eta(Z) on the native 53-point grid.

    Every other test in this file is scale-free: they pass
    ``mean_mass_evolved=1.0`` or ``1e9`` and check partitions, additivity
    and shape, all of which are invariant under the denominator.  That
    left the one number the section is actually read for unpinned.  The
    ordinate of Section 5 is compared point by point against Broekgaarden
    et al. (2021) Fig. 5 and Broekgaarden et al. (2022) Fig. 1, and that
    comparison only means anything if the absolute normalisation is right.

    The denominator is ``simulation_star_forming_mass()``: 53 grid points x
    about 1e6 binaries x 79.11 Msun of Universe star formation per
    simulated binary, split equally over the grid because Broekgaarden et
    al. (2021) Table 1 draw the same number of binaries at every Z_i.
    Nothing is fitted, so the peak height below is a prediction rather
    than a calibration.

    Two claims are pinned:

    1. The BHNS yield peaks at Z = Zsun/4.7, which is the Z_i ~ Zsun/5
       peak Broekgaarden et al. (2021) quote in their Sec. 3.3.  The
       curve is drawn on the native grid, so the peak sits on a simulated
       metallicity and cannot be displaced by a binning choice.
    2. The peak heights, 9.4e-6 (BHNS) and 2.8e-6 (BNS) mergers per Msun,
       which are the values Section 5 states in prose.

    A drift here means the star-forming-mass normalisation, the
    equal-mass-per-grid-point split, or the cold-stability cut changed,
    any of which moves the whole panel off the published ordinate.
    """
    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    m_sf = simulation_star_forming_mass(n_metallicities=grid.size)
    eta_kw = dict(Z_cut=Z_CE_LAMBDA_BIFURCATION)

    def _total_eta(data, mask):
        data = filter_systems(data, mask)
        res = formation_efficiency_binned(
            grid,
            data["metallicity"],
            data["weights"],
            {"total": np.ones(data["weights"].size, dtype=bool)},
            mean_mass_evolved=m_sf,
            **eta_kw,
        )
        eta = res["eta"]["total"]
        j = int(np.nanargmax(eta))
        return float(eta[j]), float(res["Z"][j])

    bns = load_bns(path=bns_a_path)
    eta_bns, z_bns = _total_eta(bns, cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=M_TOV))
    bhns = load_bhns(path=bhns_a_path)
    eta_bhns, z_bhns = _total_eta(
        bhns, cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV)
    )

    # Broekgaarden+ 2021 Sec. 3.3: the BHNS formation efficiency peaks near
    # Z_i ~ Zsun/5.  Accept Zsun/4 to Zsun/6, which spans several native
    # grid points either side of the quoted value.
    assert Z_SUN / 6.0 <= z_bhns <= Z_SUN / 4.0, (
        f"BHNS eta(Z) peaks at Z = {z_bhns:.5g} = Zsun/{Z_SUN / z_bhns:.1f}, "
        f"outside the Zsun/5 peak Broekgaarden+ 2021 Sec. 3.3 report "
        f"(accepted Zsun/6 to Zsun/4)."
    )
    # With failed CE ejections dropped the BNS maximum sits just above the
    # CE lambda step at Z = 0.0105, not at low metallicity.
    assert z_bns == pytest.approx(0.01269, rel=1e-3)

    # Peak heights, 2 percent regression band on the values Section 5 quotes.
    assert eta_bhns == pytest.approx(9.4e-6, rel=0.02), (
        f"BHNS peak eta = {eta_bhns:.4g} /Msun drifted from the 9.4e-6 "
        f"Section 5 quotes.  Check simulation_star_forming_mass, the "
        f"equal-mass-per-grid-point split, and the cold-stability cut."
    )
    assert eta_bns == pytest.approx(2.8e-6, rel=0.02), (
        f"BNS peak eta = {eta_bns:.4g} /Msun drifted from the 2.8e-6 Section 5 quotes."
    )
