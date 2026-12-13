"""End-to-end notebook validation against the cited literature.

Part C of the physical-validation plan.  Reproduces the numerical
reductions printed by ``grb_main.ipynb`` Sections 3.1 to 3.5 (cosmic
integration, classification, rates, beaming, EOS sweep, offsets) by
calling the same ``grb_*.py`` helpers the notebook calls, then anchors
the resulting numbers to published values from:

- Broekgaarden et al. (2021) arXiv:2103.02608 (calibration anchor;
  ``weights_intrinsic/w_000``);
- Abbott et al. (2023) ApJ 949, 76 (LIGO O4 BNS / BHNS local-rate
  posteriors);
- Wanderman and Piran (2015) MNRAS 448, 3026 (observed sGRB R(z));
- Ghirlanda et al. (2016) A&A 594, A84 (observed sGRB local rate);
- Fong and Berger (2013) ApJ 776, 18 (observed sGRB host offsets);
- Gottlieb et al. (2023) arXiv:2309.00038, (2024) arXiv:2411.13657
  (BHNS disk-mass thresholds, BNS classification fractions);
- Bauswein et al. (2013) PRL 111, 131101 (EOS-dependent prompt-collapse
  threshold);
- Rouco Escorial et al. (2023) ApJ 959, 13 (sGRB jet half-opening angle for
  beaming).

A single module-scoped fixture builds the BNS A + BHNS A pipeline once
without spinning up a Jupyter kernel; tests are individually
``@pytest.mark.requires_data`` (and ``@pytest.mark.requires_compas``
for those that need the upstream cosmic-integration helpers).
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def notebook_pipeline(bns_a_path, bhns_a_path):
    """Reproduce ``grb_main.ipynb`` Sections 3.1 to 3.5 numerical pipeline.

    Loads BNS A + BHNS A on the raw COMPAS masses, applies the Section 1.1
    cold-stability cut, runs the Gottlieb 2024 BNS classifier and the
    Foucart 2018 BHNS disk-mass classifier at fiducial ``a_BH = 0.5``,
    normalises by the shared run-configuration star-forming mass, and
    computes ``compute_merger_rate`` at ``smooth_sigma=0``.

    Unsmoothed is not an optimisation, it is the only correct setting for
    a test that reads R(z = 0) off the array.  The production
    ``smooth_sigma=30`` kernel reflects at the z = 0 boundary and folds the
    rising side of R(z) back onto the first bin, inflating the local rate by
    about 30 percent; the notebook smooths a display copy only and quotes
    every number from the unsmoothed array.  Comparing a smoothed R(z = 0)
    against a literature band tests the smoothing kernel, not the model.

    Returns a dict mirroring the variables the notebook prints; tests
    consume the exact same numbers.
    """
    fci = pytest.importorskip(
        "compas_python_utils.cosmic_integration.FastCosmicIntegration",
        reason="compas_python_utils not installed",
    )
    from astropy.cosmology import Planck15

    from grb_classification import bns_display_classes, classify_bhns
    from grb_constants import M_TOV
    from grb_io import (
        DEFAULT_BHNS_PATH,
        DEFAULT_BNS_PATH,
        METALLICITY_GRID,
        filter_systems,
        load_bhns_with_kicks,
        load_bns_with_channels,
        load_bns_with_kicks,
        read_expected_local_rate,
        verify_shared_metallicity_prior,
    )
    from grb_population import cold_stable_bhns_mask, cold_stable_ns_mask
    from grb_rates import (
        MISALIGNMENT_SYSTEMATIC_FACTOR,
        Z_FIRST_SF_LEVINA26,
        apply_bhns_misalignment,
        compute_merger_rate,
        cosmic_sf_mass_fraction_per_grid_point,
        cosmic_z_weights,
        dPdlogZ_binned_to_grid,
        simulation_star_forming_mass,
    )

    # ------------------------------------------------------------------
    # BNS load and cold-stability cut (notebook Section 1.1).  Raw COMPAS
    # gravitational masses, no quantile remap, and every component above
    # M_TOV leaves the sample before any classifier sees it.
    # ------------------------------------------------------------------
    bns_ch = load_bns_with_channels(path=bns_a_path)
    bns_k = load_bns_with_kicks(path=bns_a_path)
    _keep_bns = cold_stable_ns_mask(bns_ch["m1"], bns_ch["m2"], m_tov=M_TOV)
    bns_ch = filter_systems(bns_ch, _keep_bns)
    bns_k = filter_systems(bns_k, _keep_bns)

    m1_bns, m2_bns = bns_ch["m1"], bns_ch["m2"]
    w_bns = bns_ch["weights"]
    Z_bns = bns_ch["metallicity"]
    delay_bns = bns_ch["delay_time"]

    cls24 = bns_display_classes(m1_bns, m2_bns)
    sbGRB_blue = cls24["sbGRB + blue KN"]
    lbGRB_hmns = cls24["lbGRB + red KN (HMNS)"]
    lbGRB_disk = cls24["lbGRB + red KN (disk)"]
    bns_faint_lb = cls24["No/faint GRB (BNS)"]

    # ------------------------------------------------------------------
    # BHNS load and Foucart 2018 disk-mass classification at a_BH=0.5.
    # ------------------------------------------------------------------
    bhns = load_bhns_with_kicks(path=bhns_a_path)
    bhns = filter_systems(bhns, cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV))
    BH, NS_bh = bhns["M_BH"], bhns["M_NS"]
    w_bhns = bhns["weights"]
    Z_bhns = bhns["metallicity"]
    delay_bhns = bhns["delay_time"]

    cbhns = classify_bhns(BH, NS_bh, a_BH=0.5)
    bhns_no_grb = cbhns["No GRB"]
    bhns_short = cbhns["Faint lbGRB (BHNS)"]
    bhns_long = cbhns["lbGRB + red KN (BHNS disk)"]

    # ------------------------------------------------------------------
    # Cosmic integration (notebook Section 3.1).
    # ------------------------------------------------------------------
    from grb_rates import fine_metallicity_grid, tng_sfr_and_dPdlogZ

    redshifts, _, times, time_first_SF, _, _ = fci.calculate_redshift_related_params(
        max_redshift=10.0, redshift_step=0.01, cosmology=Planck15
    )

    if bns_a_path == DEFAULT_BNS_PATH and bhns_a_path == DEFAULT_BHNS_PATH:
        Z_range = verify_shared_metallicity_prior(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH)
    else:
        Z_range = (float(min(Z_bns.min(), Z_bhns.min())), float(max(Z_bns.max(), Z_bhns.max())))

    # Notebook fiducial: the TNG100-1 S(Z, z) table, no analytic MSSFR.
    metallicities, p_draw = fine_metallicity_grid(*Z_range)
    sfr, dPdlogZ = tng_sfr_and_dPdlogZ(redshifts, metallicities, box="TNG100-1")

    expected_rate_bns = read_expected_local_rate(bns_a_path)
    expected_rate_bhns = read_expected_local_rate(bhns_a_path)

    # COMPAS ClassMSSFR bin convention (notebook Section 3.1): the top grid
    # point absorbs the 22.1 percent of z = 0 star formation above the
    # Z = 0.03 ceiling, which the pointwise lookup assigns to nothing.
    Z_grid_53 = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    dPdlogZ = dPdlogZ_binned_to_grid(dPdlogZ, metallicities, Z_grid_53, p_draw)
    f_cosmic = cosmic_sf_mass_fraction_per_grid_point(
        Z_grid_53, Z_range, max_redshift=Z_FIRST_SF_LEVINA26, tng_box="TNG100-1"
    )

    # Run-configuration star-forming mass, shared by both populations.  The
    # published w_000 anchors above stay reference values: with this
    # normalisation and the binning above the rate path has no free
    # parameter, so reproducing them is a result rather than an input.
    mean_mass_bns = mean_mass_bhns = simulation_star_forming_mass(n_metallicities=Z_grid_53.size)
    n_formed_BNS = sfr / mean_mass_bns
    n_formed_BHNS = sfr / mean_mass_bhns

    # ------------------------------------------------------------------
    # Per-class BNS rates (notebook Section 3.3).
    # ------------------------------------------------------------------
    bns_class_masks = {
        "sbGRB + blue KN": sbGRB_blue,
        "lbGRB (HMNS)": lbGRB_hmns,
        "lbGRB (disk)": lbGRB_disk,
        "No/faint GRB (BNS)": bns_faint_lb,
        "All BNS": np.ones(len(delay_bns), dtype=bool),
    }
    merger_rates_BNS = {
        label: compute_merger_rate(
            redshifts,
            times,
            time_first_SF,
            n_formed_BNS,
            p_draw,
            dPdlogZ,
            metallicities,
            Z_bns[mask],
            delay_bns[mask],
            w_bns[mask],
            smooth_sigma=0,
        )
        for label, mask in bns_class_masks.items()
    }

    # ------------------------------------------------------------------
    # All-BHNS rate at the fiducial a_BH = 0.5 (notebook Section 3.3).
    # ------------------------------------------------------------------
    rate_bhns_all = compute_merger_rate(
        redshifts,
        times,
        time_first_SF,
        n_formed_BHNS,
        p_draw,
        dPdlogZ,
        metallicities,
        Z_bhns,
        delay_bhns,
        w_bhns,
        smooth_sigma=0,
    )
    rate_bhns_all_misaligned = apply_bhns_misalignment(rate_bhns_all)

    rate_bhns_long = compute_merger_rate(
        redshifts,
        times,
        time_first_SF,
        n_formed_BHNS,
        p_draw,
        dPdlogZ,
        metallicities,
        Z_bhns[bhns_long],
        delay_bhns[bhns_long],
        w_bhns[bhns_long],
        smooth_sigma=0,
    )

    iz0 = int(np.argmin(np.abs(redshifts)))

    return {
        "redshifts": redshifts,
        "iz0": iz0,
        "merger_rates_BNS": merger_rates_BNS,
        "rate_bhns_all": rate_bhns_all,
        "rate_bhns_all_misaligned": rate_bhns_all_misaligned,
        "rate_bhns_long": rate_bhns_long,
        "misalignment_factor": MISALIGNMENT_SYSTEMATIC_FACTOR,
        "cls24_masks": {
            k: v for k, v in cls24.items() if isinstance(v, np.ndarray) and v.dtype == bool
        },
        "bhns_class_masks": {
            "No GRB": bhns_no_grb,
            "Faint lbGRB (BHNS)": bhns_short,
            "lbGRB + red KN (BHNS disk)": bhns_long,
        },
        "w_bns": w_bns,
        "w_bhns": w_bhns,
        "w_off_bns": cosmic_z_weights(w_bns, Z_bns, Z_grid_53, f_cosmic),
        "w_off_bhns": cosmic_z_weights(w_bhns, bhns["metallicity"], Z_grid_53, f_cosmic),
        "delay_bns": delay_bns,
        "delay_bhns": delay_bhns,
        "v_sys_bns": bns_k["v_sys"],
        "v_sys_bhns": bhns["v_sys"],
        "v_sys_1_bns": bns_k["v_sys_1"],
        "v_sys_1_bhns": bhns["v_sys_1"],
        "t_leg1_bns": bns_k["t_sn2"] - bns_k["t_sn1"],
        "t_leg1_bhns": bhns["t_sn2"] - bhns["t_sn1"],
        "t_insp_bns": bns_k["t_inspiral"],
        "t_insp_bhns": bhns["t_inspiral"],
        "m1_bns": m1_bns,
        "m2_bns": m2_bns,
        "BH": BH,
        "NS_bh": NS_bh,
        "sbGRB_blue": sbGRB_blue,
        "lbGRB_hmns": lbGRB_hmns,
        "expected_rate_bns": expected_rate_bns,
        "expected_rate_bhns": expected_rate_bhns,
    }


# ─────────────────────────────────────────────────────────────────────
# LIGO O4 envelope: Abbott et al. (2023) ApJ 949, 76 (GWTC-3 BNS / BHNS).
# [no literature/ entry; the published rate posteriors are cited below.]
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_data
@pytest.mark.requires_compas
def test_bns_modelA_R0_within_LIGO_O4_BNS_band(notebook_pipeline):
    """All-BNS intrinsic R(z=0) sits inside the LVK GWTC-5.0 BNS 90 percent CR.

    ``LVK_GWTC5_LOCAL_RATES["BNS"]`` carries the intrinsic source-frame
    merger-rate density at z = 0 from the GWTC-5.0 population analysis
    (LVK 2026, arXiv:2605.27226, Table 2 "Joint" row): 5.1 to 154.7
    Gpc^-3 yr^-1.  This supersedes the GWTC-3 envelope of 10 to 1700 the
    test used to quote, which is roughly ten times wider and could not
    fail for any drift this pipeline is capable of.

    Both sides are intrinsic rates at z = 0, so the comparison is direct:
    no beaming factor and no misalignment factor, per the GW-rate
    convention in CLAUDE.md.  Model A lands at about 47 Gpc^-3 yr^-1,
    inside the band with a factor of roughly 3 of headroom either way.
    """
    from grb_rates import LVK_GWTC5_LOCAL_RATES

    pipe = notebook_pipeline
    R0 = float(pipe["merger_rates_BNS"]["All BNS"][pipe["iz0"]])
    assert R0 > 0
    band = LVK_GWTC5_LOCAL_RATES["BNS"]
    lo, hi = band["R_lo"], band["R_hi"]
    assert lo <= R0 <= hi, (
        f"All-BNS R(z=0) = {R0:.2f} Gpc^-3 yr^-1 is outside the LVK "
        f"GWTC-5.0 BNS 90 percent CR [{lo}, {hi}].  Either the "
        f"star-forming-mass normalisation broke, the metallicity binning "
        f"drifted, or the sample is no longer Model A."
    )


@pytest.mark.requires_data
@pytest.mark.requires_compas
def test_bhns_modelA_R0_within_LIGO_O4_BHNS_band(notebook_pipeline):
    """All-BHNS intrinsic R(z=0) overshoots the GWTC-5.0 NSBH band, by the documented factor.

    Two separate claims, both of which the earlier form of this test got
    wrong by comparing a misalignment-corrected rate against a GW band
    inside an envelope wide enough to accept anything.

    First, the comparison has to be made on the *intrinsic* rate.
    ``MISALIGNMENT_SYSTEMATIC_FACTOR`` is a jet-orientation suppression;
    the GW measurement already folds in its own selection effects through
    the population analysis, so applying the jet factor as well would
    double-suppress the model by 2x against a band it is being tested on
    (the GW-rate convention in CLAUDE.md).

    Second, Model A does not sit inside the band and the notebook does not
    claim it does.  GWTC-5.0 added no new NSBH, so the NSBH band tightened
    to 6.7 to 32.8 Gpc^-3 yr^-1 while Model A predicts about 73, a factor
    of roughly 2.2 above the upper edge.  That overshoot is the finding
    Sections 3.3 and 3.4 report, so the test asserts it rather than
    hiding it inside a loose envelope.  The band on the ratio is a
    regression tripwire: it would catch a factor-of-2 drift in either
    direction while tolerating the sampling and MSSFR spread.

    The rate-level-only nature of the misalignment factor is checked here
    too, since a sample-level double-count is the classic way to halve
    this rate twice without any test noticing.
    """
    from grb_rates import LVK_GWTC5_LOCAL_RATES

    pipe = notebook_pipeline
    iz0 = pipe["iz0"]
    R0_intrinsic = float(pipe["rate_bhns_all"][iz0])
    R0_misaligned = float(pipe["rate_bhns_all_misaligned"][iz0])
    assert R0_intrinsic > 0

    # Misalignment is a scalar applied once, at the rate level.
    assert R0_misaligned == pytest.approx(R0_intrinsic * pipe["misalignment_factor"], rel=1e-12), (
        f"misalignment-corrected R(z=0) = {R0_misaligned:.4f} is not "
        f"{pipe['misalignment_factor']} x the intrinsic {R0_intrinsic:.4f}; "
        f"apply_bhns_misalignment must be rate-level only, never also a "
        f"sample-level cut."
    )

    band = LVK_GWTC5_LOCAL_RATES["NSBH"]
    ratio = R0_intrinsic / band["R_hi"]
    lo, hi = 1.5, 4.0
    assert lo <= ratio <= hi, (
        f"All-BHNS intrinsic R(z=0) = {R0_intrinsic:.2f} Gpc^-3 yr^-1 is "
        f"{ratio:.2f}x the GWTC-5.0 NSBH upper edge {band['R_hi']}, outside "
        f"the documented overshoot band [{lo}, {hi}].  Below {lo} the "
        f"headline tension in Sections 3.3 and 3.4 has gone away;  above {hi} something broke in the "
        f"normalisation or the Foucart disk-mass classification."
    )


# ─────────────────────────────────────────────────────────────────────
# Beamed-rate observed comparison (Fong 2015,
# Wanderman-Piran 2015, Ghirlanda 2016).
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_data
@pytest.mark.requires_compas
def test_bns_beamed_sbgrb_in_observed_sgrb_band(notebook_pipeline):
    """Beamed sbGRB + blue KN local rate sits in the observed sGRB band.

    The observational handles on the local, beaming-limited sGRB rate,
    as the papers actually report them:

      Wanderman and Piran (2015) MNRAS 448, 3026: R0 = 4.1 +2.3/-1.9,
        so [2.2, 6.4] Gpc^-3 yr^-1.
      Ghirlanda et al. (2016) A&A 594, A84 Sec. 7: rho_0 = 0.20 +0.04/-0.07
        for their model (a) and 0.8 +0.3/-0.15 for model (c), so
        [0.13, 1.1] across both.

    Union: [0.13, 6.4] Gpc^-3 yr^-1.  That is wide because the two papers
    disagree by more than an order of magnitude on the same quantity, not
    because the band has been padded; Model A's 1.25 lands in the gap
    between them.

    Colombo et al. (2022) used to be a third handle here at 3.6 (1.8-6.5).
    Those numbers came from their Table 1, "Assumed Detection Limits and
    Predicted Detection Rates in Our Observing Scenarios", whose "Rate" row
    is predicted detections per year for an instrument, not a rate density.
    Their actual local rate density is 347 +536/-256 Gpc^-3 yr^-1 and is an
    intrinsic NSNS merger rate, so it cannot be compared against a beamed
    sGRB rate at all.  It is now ``grb_rates.COLOMBO22_NSNS_LOCAL_RATE``.

    The intrinsic BNS sbGRB rate from Section 3.3 multiplied by f_beam =
    1 - cos(theta_j) should reach this band for some angle inside the Rouco
    Escorial et al. (2023) interval, 2.9 to 15.4 deg.  At their median, 6.1 deg,
    Model A gives 0.130, right at the lower edge of the band, and at the Fong et
    al. (2015) 16 deg it gives 0.89; Section 3.5 prints the first.

    Cited assumption: 100 percent jet launching above the disk-mass
    threshold (Gottlieb 2023); all disk-mass GRB rates are therefore
    upper bounds, and real beamed rates are at most this value.
    """
    from grb_rates import CLASS_THETA_J, beamed_rate

    pipe = notebook_pipeline
    R_sb_int = float(pipe["merger_rates_BNS"]["sbGRB + blue KN"][pipe["iz0"]])
    theta = CLASS_THETA_J["sbGRB"]
    R_lo, R_fid, R_hi = (float(beamed_rate(R_sb_int, theta[k])) for k in ("lo", "fid", "hi"))
    assert R_fid == pytest.approx(0.130, abs=0.001)

    # The union of the two papers' published intervals, used as published.
    # Two earlier forms of this were wrong in opposite directions: the band
    # had been widened to [0.10, 10.0] "to account for the upper-bound
    # caveat", and its lower edge rested on a Ghirlanda value of 0.5 that
    # the paper does not report.
    lo, hi = 0.13, 6.4
    assert R_lo <= hi and R_hi >= lo, (
        f"Beamed sbGRB R(z=0) = {R_lo:.4f} to {R_hi:.4f} Gpc^-3 yr^-1 (theta_j "
        f"= {theta['lo']} to {theta['hi']} deg) misses the observed sGRB envelope "
        f"[{lo}, {hi}] from WP15 / Ghirlanda 2016.  "
        f"Either the intrinsic sbGRB rate broke or the beaming "
        f"convention drifted from f_beam = 1 - cos(theta_j)."
    )


# ─────────────────────────────────────────────────────────────────────
# Class-fraction sanity tests (Gottlieb 2023, 2024).
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_data
def test_class_fractions_sum_to_unity(notebook_pipeline):
    """The four displayed BNS class fractions sum to 1 and are non-negative.

    ``bns_display_classes`` partitions the sample (Chen and Gottlieb 2026,
    Sec. II), so the weighted fractions sum to 1 to floating-point precision.
    A failure means overlapping or missing class masks.
    """
    pipe = notebook_pipeline
    w = pipe["w_bns"]
    masks = pipe["cls24_masks"]
    fractions = {label: float((w[m] / w.sum()).sum()) for label, m in masks.items()}
    total = sum(fractions.values())
    assert total == pytest.approx(1.0, abs=1e-9), (
        f"BNS class fractions sum to {total}, not 1.  Per-class breakdown: {fractions}"
    )
    assert all(f >= 0.0 for f in fractions.values()), (
        f"Negative class fraction encountered: {fractions}"
    )


@pytest.mark.requires_data
def test_class_fractions_dominated_by_HMNS_for_modelA(notebook_pipeline):
    """For Model A, sbGRB + lbGRB (HMNS) carry more than half of the BNS weight.

    With M_TOV = 2.2 Msun the bulk of the Model A BNS (NS masses near 1.3
    Msun) sits below prompt collapse at 1.43 M_TOV (Chen and Gottlieb 2026,
    Table 1), so the two NS-remnant classes dominate.  A drop below 50 percent
    means a threshold moved or the sample is not Model A.
    """
    pipe = notebook_pipeline
    w = pipe["w_bns"]
    sb = pipe["sbGRB_blue"]
    hmns = pipe["lbGRB_hmns"]
    f_hmns_engine = float((w[sb | hmns] / w.sum()).sum())
    assert f_hmns_engine > 0.50, (
        f"HMNS-engine fraction (sbGRB + lbGRB HMNS) = "
        f"{f_hmns_engine:.3f} is below the 0.50 expected for Model A; "
        f"check the Chen and Gottlieb (2026) edges and the sample."
    )


@pytest.mark.requires_data
def test_bhns_lbgrb_disk_fraction_matches_gottlieb_2023_band(notebook_pipeline):
    """BHNS lbGRB + red KN (BHNS disk) fraction at a_BH=0.5 sits in the documented Gottlieb 2023 band.

    Gottlieb et al. (2023) arXiv:2309.00038 Sec. 4 / Fig. 6 set the
    BHNS disk-mass thresholds.  Under the Gottlieb 2024 hybrid relabel,
    the ``M_disk >= 0.1 Msun`` class is ``lbGRB + red KN (BHNS disk)``
    (Foucart 2018 disk mass at fiducial spin); it carries a small
    fraction of the BHNS population, with the remainder mostly the
    No-GRB class (``M_disk < 0.01 Msun``, NS swallowed without
    disrupting).

    The notebook reports ~few percent of this class at ``a_BH = 0.5``
    for Model A (Broekgaarden+ 2021); the actual fraction depends on
    the BH-spin distribution and the NS-radius EOS.  Test enforces the
    fraction sits in [0.001, 0.30], a deliberately wide band: a value
    above 0.30 would indicate the disk-mass threshold collapsed (e.g.
    ``MDISK_LONG`` drift), a value below 0.001 would indicate the
    Foucart formula clipped everything.
    """
    pipe = notebook_pipeline
    w = pipe["w_bhns"]
    long_mask = pipe["bhns_class_masks"]["lbGRB + red KN (BHNS disk)"]
    f_long = float((w[long_mask] / w.sum()).sum())
    lo, hi = 0.001, 0.30
    assert lo <= f_long <= hi, (
        f"BHNS lbGRB + red KN (BHNS disk) fraction at a_BH=0.5 = "
        f"{f_long:.4f} sits outside the Gottlieb (2023) Sec. 4 band "
        f"[{lo}, {hi}].  "
        f"Check MDISK_LONG, the Foucart 2018 disk-mass formula, and "
        f"the BH-spin assumption."
    )


# ─────────────────────────────────────────────────────────────────────
# Offset CDFs against the Fong et al. 2022 and Skobe et al. 2026 samples.
# ─────────────────────────────────────────────────────────────────────
def _class_offsets(pipe, mask, population="bns"):
    """Orbit-integrate one class through the Section 5 host mixture.

    Uses the two-leg kinematics: the SN1 recoil drives the SN1-to-SN2 leg and
    the SN2 recoil is added as a vector for the inspiral, so ``t_delay_myr``
    here is the inspiral time.  Every binary is used, as in the notebook.
    """
    from grb_offsets import compute_offsets_mixed_hosts, orbits_per_system

    if mask.sum() < 100:
        pytest.skip("not enough systems in this class to AD-test")

    res = compute_offsets_mixed_hosts(
        pipe[f"v_sys_{population}"][mask],
        pipe[f"t_insp_{population}"][mask],
        weights=pipe[f"w_off_{population}"][mask],
        v_sys_1_km=pipe[f"v_sys_1_{population}"][mask],
        t_leg1_myr=pipe[f"t_leg1_{population}"][mask],
        n_orbits=orbits_per_system(mask.sum()),
    )
    finite = np.isfinite(res["mixed_offsets"])
    if finite.sum() < 10:
        pytest.skip("offset integration produced too few finite samples")
    return res["mixed_offsets"][finite], res["mixed_weights"][finite]


@pytest.mark.requires_data
@pytest.mark.slow
def test_offset_cdf_ad_pvalue_sgrb_engine_above_threshold(notebook_pipeline):
    """The short-GRB engine is consistent with the classical short-GRB offsets.

    Notebook Section 5 orbit-integrates BNS systems through a Hernquist
    (1990) potential with a 75/25 SF/elliptical host mix and compares each
    class against the observed sample its predicted signature belongs to.
    ``sbGRB + blue KN`` is the only class that predicts a short burst, so it
    is the only one entitled to face the classical short-GRB sample: the Fong
    et al. (2022) BRIGHT catalogue (ApJ 940, 56) less the bursts Skobe et al.
    (2026) reclassify as merger-driven long.  Comparing an lbGRB class here
    would test the model against observations it says those systems cannot
    produce.

    The test mirrors the notebook: a Monte-Carlo-calibrated one-sample
    Anderson-Darling goodness-of-fit test (``ad_gof_weighted``), which treats
    the weighted STROOPWAFEL model as the reference distribution and the
    ~80-burst catalogue as the observed sample, since the model outnumbers the
    data by a factor of order 1000.  A p-value above 0.01 means the observed
    offsets are not distinguishable from the model at the 1 percent level.
    """
    from grb_offsets import OBSERVED_SGRB_OFFSETS_CLASSICAL_KPC, ad_gof_weighted

    offsets, weights = _class_offsets(notebook_pipeline, notebook_pipeline["sbGRB_blue"])
    statistic, pvalue = ad_gof_weighted(
        offsets, OBSERVED_SGRB_OFFSETS_CLASSICAL_KPC, weights=weights
    )
    assert pvalue > 0.01, (
        f"One-sample AD p-value of the classical sGRB sample against the "
        f"sbGRB + blue KN model offset CDF = {pvalue:.4f} (A2 = {statistic:.3f}) "
        f"is below the 0.01 consistency threshold.  Check the host mixture "
        f"(HOST_MODELS), the Hernquist scale radius, or the v_sys "
        f"distribution for drift."
    )


@pytest.mark.requires_data
@pytest.mark.slow
def test_lgrb_engines_are_consistent_with_the_kilonova_selected_long_grbs(
    notebook_pipeline,
):
    """The lbGRB classes match the observed long-GRB kilonova offsets.

    Section 5 puts the five lbGRB engines against ``OBSERVED_LGRB_KN_OFFSETS_KPC``
    (Skobe et al. 2026 Table 2) rather than against the short-GRB samples.  At
    N = 4 the test has essentially no power, so this pins the weaker claim the
    notebook actually makes: none of the lbGRB classes is grossly inconsistent
    with that sample.  A failure here means the predicted offsets have moved far
    enough that even four events can see it.
    """
    from grb_offsets import OBSERVED_LGRB_KN_OFFSETS_KPC, ad_gof_weighted

    pipe = notebook_pipeline
    lgrb_engines = [
        (label, pipe["cls24_masks"][label], "bns")
        for label in ("lbGRB + red KN (HMNS)", "lbGRB + red KN (disk)", "No/faint GRB (BNS)")
    ] + [
        (label, pipe["bhns_class_masks"][label], "bhns")
        for label in ("Faint lbGRB (BHNS)", "lbGRB + red KN (BHNS disk)")
    ]

    for label, mask, population in lgrb_engines:
        offsets, weights = _class_offsets(pipe, mask, population)
        _, pvalue = ad_gof_weighted(offsets, OBSERVED_LGRB_KN_OFFSETS_KPC, weights=weights)
        assert pvalue > 0.05, (
            f"One-sample AD p-value of the lGRB-KN sample against {label} = "
            f"{pvalue:.4f}; four events should not be able to reject a class."
        )


@pytest.mark.requires_data
@pytest.mark.slow
def test_offset_cdfs_of_the_lbgrb_mergers_overlap_the_sgrb_engine(notebook_pipeline):
    """Offsets do not separate short from long, which is why Section 5 overlays them.

    The largest vertical gap to the sbGRB curve in kpc is 0.067 for the two BNS
    lbGRB + red KN classes pooled and 0.060 for BHNS lbGRB + red KN (printed in
    Section 5.1).  The no/faint classes are not drawn, so they are not pooled.
    """
    from grb_offsets import weighted_offset_cdf

    pipe = notebook_pipeline
    grid = np.logspace(np.log10(0.3), 2.0, 400)

    def cdf(mask, population):
        off, w = _class_offsets(pipe, mask, population)
        return np.interp(grid, *weighted_offset_cdf(off, w), left=0.0)

    reference = cdf(pipe["sbGRB_blue"], "bns")
    pools = {
        "bns": [pipe["cls24_masks"][k] for k in ("lbGRB + red KN (HMNS)", "lbGRB + red KN (disk)")],
        "bhns": [pipe["bhns_class_masks"]["lbGRB + red KN (BHNS disk)"]],
    }
    for (population, masks), expected in zip(pools.items(), (0.067, 0.060), strict=True):
        share = np.array([pipe[f"w_off_{population}"][m].sum() for m in masks])
        pooled = np.average([cdf(m, population) for m in masks], axis=0, weights=share)
        gap = np.abs(pooled - reference).max()
        assert gap == pytest.approx(expected, abs=0.005), f"{population}: gap {gap:.3f}"


@pytest.mark.requires_data
@pytest.mark.slow
def test_offset_consistency_depends_on_the_host_association_cut(notebook_pipeline):
    """The Section 5 verdict depends on which edge of the classical band you read.

    With the two-leg kinematics the sbGRB engine predicts compact offsets
    (median 6.6 kpc).  It is consistent with the all-associations catalogue
    (8.4 kpc) and only marginally with the tight Gold secure-host sample
    (5.1 kpc) and the uncertainty-broadened edge (10.9 kpc): over five orbit
    seeds Section 5 prints p = 0.369 to 0.398, 0.044 to 0.049 and 0.019 to 0.022.  Anderson-Darling is tail-weighted, so broadening the observed
    sample upward is what breaks the comparison.

    The class under test is ``sbGRB + blue KN``, the only one whose predicted
    signature belongs in the classical short-GRB sample.

    Pinning broadened as the least consistent edge means a change to the kick
    or host prescription that alters the offset scale cannot quietly flip the
    reported consistency.  The Gold curve is a floor,
    not a preferred comparison: Fong et al. (2022) Sec. 6.2 read its median as a
    minimum, and the Inconclusive bursts missing from every curve are plausibly
    wider still (their Sec. 7.1).
    """
    from grb_offsets import classical_sgrb_ad_pvalues

    offsets, weights = _class_offsets(notebook_pipeline, notebook_pipeline["sbGRB_blue"])
    p = classical_sgrb_ad_pvalues(offsets, weights)
    assert p["p_sampled"] < min(p["p_observed"], p["p_gold"]), (
        f"The compact two-leg model should be least consistent with the "
        f"broadened edge, got Gold "
        f"{p['p_gold']:.4f}, all-associations {p['p_observed']:.4f}, broadened "
        f"{p['p_sampled']:.4f}."
    )
    assert p["p_observed"] > 0.05, (
        f"The all-associations comparison is expected to be consistent with this "
        f"class (p = {p['p_observed']:.4f}); the Section 5 printout says so."
    )
    # Marginal: the cosmic metallicity weights put it at 0.04.
    assert p["p_gold"] > 0.01, (
        f"The Gold secure-host comparison is expected to be consistent with this "
        f"class (p = {p['p_gold']:.4f}); if it now rejects, the model's offset "
        f"scale has shifted and the Section 5 reading needs revisiting."
    )
    assert p["p_sampled"] < 0.05, (
        f"The uncertainty-broadened edge is expected to reject the compact model "
        f"(p = {p['p_sampled']:.4f})."
    )
    assert p["p_sampled_lo"] <= p["p_sampled"] <= p["p_sampled_hi"]
