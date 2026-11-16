"""Section 3e: formation channels of the sbGRB class under cosmic metallicity.

Source-level checks on the cell and data-bound checks of the shares the caption
quotes, under the cosmic-Z and z = 0 rate weightings.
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


def _section_cells():
    with open(_NB_PATH) as fh:
        cells = json.load(fh)["cells"]
    i = next(k for k, c in enumerate(cells) if "".join(c["source"]).startswith("## 3e."))
    code, caption = cells[i + 1], cells[i + 2]
    assert code["cell_type"] == "code"
    assert "".join(caption["source"]).startswith("**Figure 3e.**")
    return "".join(code["source"]), "".join(caption["source"])


@pytest.mark.unit
def test_section_3e_cell_names_its_weightings_and_conventions():
    src, caption = _section_cells()
    assert "tng_box='TNG100-1'" in src
    assert "per_system_rate_weights" in src, "channel shares quote the z = 0 rate"
    assert "dPdlogZ_binned_to_grid" in src, "metallicity binning before any rate"
    assert "smooth_sigma=0" in src
    assert "cold_stable_ns_mask" in src
    assert "KDE_BW_DEX_3e = 0.04" in src
    assert "Planck18" not in src
    assert "CE_MODELS_3e = ('alpha0p1', 'F', 'A', 'G', 'alpha10', 'H', 'EH')" in src
    assert "('wc', '-', 'cosmic Z')" in src and "'grid Z')" in src, "both weightings are drawn"
    assert "model_grid_colors" in src, "models keep their project colours"
    assert "_f['ess'] >= ESS_MIN_3e" in src and "_fm['ess'] >= ESS_MIN_3e" in src, (
        "the gate also applies to the fit range"
    )
    for ext in ("png", "pdf"):
        assert f"plots/delay_time_sbgrb_channels_cosmic_z.{ext}" in src
    for text in (src, caption):
        assert "–" not in text and "—" not in text


def _shares():
    from grb_classify import (
        FORMATION_CHANNEL_INPUTS,
        classify_bns_2024,
        classify_formation_channels,
    )
    from grb_io import (
        ALL_MODEL_SUFFIXES,
        BROEKGAARDEN22_PAPER_II_LETTERS,
        DEFAULT_BHNS_PATH,
        DEFAULT_BNS_PATH,
        METALLICITY_GRID,
        filter_systems,
        load_bns_with_channels,
        verify_shared_metallicity_prior,
    )
    from grb_physics import M_TOV, cold_stable_ns_mask
    from grb_rates import (
        cosmic_sf_mass_fraction_per_grid_point,
        cosmic_z_weights,
        kish_effective_sample_size,
    )

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    rng = verify_shared_metallicity_prior(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH)
    F = cosmic_sf_mass_fraction_per_grid_point(grid, rng, tng_box="TNG100-1")
    out = {}
    for s in ALL_MODEL_SUFFIXES:
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        b = load_bns_with_channels(path, expected_model=s)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
        ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
        w = b["weights"][m]
        if kish_effective_sample_size(w) < 100:
            continue
        wc = cosmic_z_weights(w, b["metallicity"][m], grid, F)
        out[BROEKGAARDEN22_PAPER_II_LETTERS.get(s, s)] = tuple(
            wc[ch[c][m]].sum() / wc.sum() for c in (_I, _IV)
        )
    return out


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3e_cosmic_z_shares_match_the_caption():
    a = _shares()
    assert len(a) == 19
    assert a["A"] == pytest.approx((0.526, 0.471), abs=0.001)
    assert a["J"][0] == pytest.approx(0.678, abs=0.001)
    assert all(i + iv >= 0.9 for i, iv in a.values())
    assert [k for k, (i, iv) in a.items() if i <= iv] == ["I"]
    assert np.median([i for i, _ in a.values()]) == pytest.approx(0.608, abs=0.001)


@pytest.mark.requires_data
@pytest.mark.requires_compas
@pytest.mark.slow
def test_section_3e_model_a_rate_shares_and_top_cell():
    from astropy.cosmology import Planck15
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        calculate_redshift_related_params,
    )

    from grb_classify import (
        FORMATION_CHANNEL_INPUTS,
        classify_bns_2024,
        classify_formation_channels,
    )
    from grb_io import METALLICITY_GRID, filter_systems, load_bns_with_channels
    from grb_physics import M_TOV, cold_stable_ns_mask
    from grb_rates import (
        dPdlogZ_binned_to_grid,
        fine_metallicity_grid,
        per_system_rate_weights,
        simulation_star_forming_mass,
        tng_sfr_and_dPdlogZ,
    )

    path = os.path.join(_DATA, "COMPASCompactOutput_BNS_A.h5")
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    b = load_bns_with_channels(path, expected_model="A")
    b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
    m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
    ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    z, _, times, tfs, _, _ = calculate_redshift_related_params(
        max_redshift=10.0, redshift_step=0.01, cosmology=Planck15
    )
    mets, p_draw = fine_metallicity_grid(float(grid[0]), float(grid[-1]))
    sfr, dP = tng_sfr_and_dPdlogZ(z, mets, box="TNG100-1")
    dP = dPdlogZ_binned_to_grid(dP, mets, grid, p_draw)
    Z = b["metallicity"][m]
    wr = per_system_rate_weights(
        0.0,
        redshifts=z,
        times=times,
        time_first_SF=tfs,
        n_formed=sfr / simulation_star_forming_mass(n_metallicities=grid.size),
        p_draw=p_draw,
        dPdlogZ=dP,
        metallicities=mets,
        COMPAS_Z=Z,
        COMPAS_delay_times=b["delay_time"][m],
        COMPAS_weights=b["weights"][m],
    )
    assert wr[ch[_I][m]].sum() / wr.sum() == pytest.approx(0.534, abs=0.001)
    assert wr[ch[_IV][m]].sum() / wr.sum() == pytest.approx(0.463, abs=0.001)
    top = Z == grid[-1]
    assert wr[top].sum() / wr.sum() == pytest.approx(0.184, abs=0.001)
    assert wr[ch[_I][m] & ~top].sum() / wr[~top].sum() == pytest.approx(0.651, abs=0.001)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3e_alpha_ce_trend_holds_on_the_grid_and_breaks_at_ten_when_cosmic():
    """Paper-II G, H, A, I, J run alpha_CE = 0.1, 0.5, 1, 2, 10."""
    a = _shares()
    assert a["G"][0] > a["H"][0] > a["A"][0] > a["I"][0]
    assert a["J"][0] > a["I"][0], "cosmic Z reverses the trend at alpha_CE = 10"
    assert a["J"][0] > a["J"][1] and a["I"][1] > a["I"][0]


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3e_channel_i_lead_depends_on_the_failed_ce_cut():
    """Kept failed CE ejections fall mostly in channel IV, halving the models it trails in."""
    from grb_classify import (
        FORMATION_CHANNEL_INPUTS,
        classify_bns_2024,
        classify_formation_channels,
    )
    from grb_io import (
        ALL_MODEL_SUFFIXES,
        DEFAULT_BHNS_PATH,
        DEFAULT_BNS_PATH,
        METALLICITY_GRID,
        filter_systems,
        load_bns_with_channels,
        verify_shared_metallicity_prior,
    )
    from grb_physics import M_TOV, cold_stable_ns_mask
    from grb_rates import (
        cosmic_sf_mass_fraction_per_grid_point,
        cosmic_z_weights,
        kish_effective_sample_size,
    )

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid,
        verify_shared_metallicity_prior(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH),
        tng_box="TNG100-1",
    )
    shares = []
    for s in ALL_MODEL_SUFFIXES:
        path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        b = load_bns_with_channels(path, expected_model=s, drop_failed_ce=False)
        b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
        m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
        if kish_effective_sample_size(b["weights"][m]) < 100:
            continue
        ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
        wc = cosmic_z_weights(b["weights"][m], b["metallicity"][m], grid, F)
        shares.append((wc[ch[_I][m]].sum() / wc.sum(), wc[ch[_IV][m]].sum() / wc.sum()))
    assert len(shares) == 19
    assert sum(i > iv for i, iv in shares) == 9
    assert all(i + iv >= 0.9 for i, iv in shares)
    assert np.median([i for i, _ in shares]) == pytest.approx(0.422, abs=0.001)


def _load_3e(s):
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
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid,
        verify_shared_metallicity_prior(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH),
        tng_box="TNG100-1",
    )
    path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{s}.h5")
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    b = load_bns_with_channels(path, expected_model=s)
    b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
    m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
    ch = classify_formation_channels(**{k: b[k] for k in FORMATION_CHANNEL_INPUTS})
    t, w, Z = b["delay_time"][m], b["weights"][m], b["metallicity"][m]
    return dict(
        t=t, w=w, Z=Z, wc=cosmic_z_weights(w, Z, grid, F), I=ch[_I][m], IV=ch[_IV][m], top=grid[-1]
    )


def _peak_fit(t, w):
    from grb_plot_style import weighted_kde_per_dex
    from grb_rates import powerlaw_index_from_dpdt_peak

    x, p = weighted_kde_per_dex(t, w, 3.0, 14100.0, 0.04)
    return powerlaw_index_from_dpdt_peak(t, w, x, p, 14100.0)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3e_fit_range_gate_leaves_out_only_channel_iv_of_f_under_cosmic_z():
    from grb_rates import kish_effective_sample_size, powerlaw_index_mle

    d = _load_3e("EH")
    q = d["IV"]
    assert kish_effective_sample_size(d["wc"][q]) == pytest.approx(116, abs=1)
    assert _peak_fit(d["t"][q], d["wc"][q])["ess"] == pytest.approx(76, abs=1)
    fit = _peak_fit(d["t"][q], d["w"][q])
    assert fit["alpha"] == pytest.approx(-5.84, abs=0.01) and fit["ess"] >= 100.0
    assert fit["sigma"] == pytest.approx(0.8, abs=0.05)
    t, w = d["t"][q], d["w"][q]
    in_fit = t >= fit["t_peak"]
    assert in_fit.sum() == 125
    t, w = t[in_fit], w[in_fit]
    influence = np.abs(w * (np.log(t) - np.average(np.log(t), weights=w)))
    keep = np.ones(t.size, dtype=bool)
    keep[np.argsort(influence)[-5:]] = False
    assert powerlaw_index_mle(t[keep], w[keep], fit["t_peak"], 14100.0)[0] == pytest.approx(
        -8.27, abs=0.02
    )


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3e_refinding_the_peak_sets_the_larger_error_the_caption_quotes():
    rng = np.random.default_rng(35)
    expected = (  # model, channel, weight, the fit's own sigma, error with the peak found again
        ("alpha0p1", "IV", "wc", 0.017, 0.08),
        ("A", "IV", "wc", 0.004, 0.06),
        ("H", "IV", "wc", 0.004, 0.06),
        ("alpha10", "I", "wc", 0.005, 0.03),
        ("alpha10", "I", "w", 0.004, 0.02),
    )
    for s, c, wk, own, refound in expected:
        d = _load_3e(s)
        t, w = d["t"][d[c]], d[wk][d[c]]
        assert _peak_fit(t, w)["sigma"] == pytest.approx(own, abs=0.001), (s, c, wk)
        boots = []
        for _ in range(120):
            j = rng.integers(0, t.size, t.size)
            boots.append(_peak_fit(t[j], w[j])["alpha"])
        assert np.std(boots) == pytest.approx(refound, abs=0.02), (s, c, wk)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3e_model_k_channel_i_leans_on_the_top_cell():
    from grb_rates import kish_effective_sample_size

    a, k = _load_3e("A"), _load_3e("H")
    assert kish_effective_sample_size(a["wc"][a["I"]]) == pytest.approx(13678, abs=1)
    assert kish_effective_sample_size(k["wc"][k["I"]]) == pytest.approx(1017, abs=1)
    for d, share in ((a, 0.004), (k, 0.204)):
        in_top = d["I"] & (d["Z"] == d["top"])
        assert d["wc"][in_top].sum() / d["wc"][d["I"]].sum() == pytest.approx(share, abs=0.001)
    idx = np.where(k["I"])[0]
    heavy = idx[np.argsort(k["wc"][idx])[-30:]]
    assert np.all(k["Z"][heavy] == k["top"])
    keep = np.ones(k["t"].size, dtype=bool)
    keep[heavy] = False
    assert k["wc"][keep & k["I"]].sum() / k["wc"][keep].sum() == pytest.approx(0.572, abs=0.001)
