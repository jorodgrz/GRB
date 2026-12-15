"""Real-data audit for Section 2.3 of ``grb_main.ipynb`` (BNS + BHNS mass-plane panels).

The two Section 2.3 panels are the project's headline figures: the
Gottlieb et al. (2025) classifier underlay on the (M2, M1) BNS plane and on
the (M_NS, M_BH) BHNS plane, with a STROOPWAFEL-weighted 2D mass
histogram on top.  The tests in this file lock the
end-to-end pipeline that feeds those panels against the COMPAS Model A
HDF5 files: file identity, the cold-stability cut (raw fiducial masses,
``m_i <= M_TOV``) plus the ``m1 >= m2`` invariant, NS-mass remap
determinism (a labelled systematic, not on the notebook science path),
histogram weighting
honesty on the real sample, and the printed class fractions the summary
cell emits.

All tests are ``@pytest.mark.requires_data`` and skip on machines
without ``data/COMPASCompactOutput_{BNS,BHNS}_A.h5``.  The fiducial
sample is the raw COMPAS catalogue after the cold-stability cut; the
Alsing remap is exercised only as the reproducible sensitivity tool.
The printed class-fraction test asserts the structural invariants
(fractions in [0, 1] summing to 1, sbGRB + blue KN now a leading class)
rather than pinning exact percentages, which must be regenerated from a
notebook run under the raw fiducial.

Reference: Broekgaarden et al. (2021) arXiv:2103.02608 (Model A
configuration), Alsing, Silva and Berti (2018) MNRAS 478, 1377
(NS-mass remap target), Gottlieb et al. (2025) arXiv:2411.13657
(BNS classification), Foucart et al. (2018) PRD 98, 081501 (BHNS
disk-mass classification).
"""

from __future__ import annotations

import h5py as h5
import numpy as np
import pytest

from grb_classification import bns_display_classes, classify_bhns
from grb_constants import M_TOV
from grb_io import (
    filter_systems,
    load_bhns_with_channels,
    load_bns_with_channels,
)
from grb_population import cold_stable_bhns_mask, cold_stable_ns_mask

# ─────────────────────────────────────────────────────────────────────
# Section 2.3 panel extents (must match the literals in ``grb_main.ipynb``).
# Duplicated here so a regression in the notebook breaks this test
# rather than silently shifting the panel limits.
# ─────────────────────────────────────────────────────────────────────
_NS_MAX_BNS = 2.5  # Broekgaarden+ 2021 Model A M_NS_max
_M2_LO_BNS, _M2_HI_BNS = 1.15, 2.2
_M1_LO_BNS, _M1_HI_BNS = 1.15, 2.2

_BNS_CLASS_KEYS = [
    "sbGRB + blue KN",
    "lbGRB + red KN (HMNS)",
    "lbGRB + red KN (disk)",
    "No/faint GRB (BNS)",
]
_BHNS_CLASS_KEYS = [
    "lbGRB + red KN (BHNS disk)",
    "Faint lbGRB (BHNS)",
    "No GRB",
]


@pytest.fixture(scope="module")
def bns_modelA_fiducial(bns_a_path):
    """Section 1.1's fiducial BNS sample: raw COMPAS masses + cold-stability cut."""
    bns = load_bns_with_channels(path=bns_a_path)
    bns = filter_systems(bns, cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=M_TOV))
    return {
        "m1": bns["m1"],
        "m2": bns["m2"],
        "weights": bns["weights"],
        "model": bns.get("model"),
        "ns_max": bns.get("ns_max"),
    }


@pytest.fixture(scope="module")
def bhns_modelA_fiducial(bhns_a_path):
    """Section 1.1's fiducial BHNS sample: raw M_NS + cold-stability cut on the NS."""
    bhns = load_bhns_with_channels(path=bhns_a_path)
    bhns = filter_systems(bhns, cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV))
    return {
        "M_BH": bhns["M_BH"],
        "M_NS": bhns["M_NS"],
        "weights": bhns["weights"],
        "model": bhns.get("model"),
        "ns_max": bhns.get("ns_max"),
    }


# ─────────────────────────────────────────────────────────────────────
# File identity: catch a future ``data/`` swap to a different model.
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_data
def test_bns_a_metadata_matches_modelA(bns_a_path):
    """``load_bns_with_channels`` with ``expected_model='A'`` accepts Model A HDF5.

    Section 1.1 of ``grb_main.ipynb`` passes ``expected_model='A'`` and
    ``expected_ns_max=2.5`` to its loaders, so a file whose embedded HDF5
    attributes drift from Model A fails loudly.  This exercises that path.
    """
    out = load_bns_with_channels(path=bns_a_path, expected_model="A", expected_ns_max=_NS_MAX_BNS)
    # When the HDF5 carries the embedded ``model`` attribute (set by
    # ``tools/embed_model_metadata.py``), the loader propagates it.
    assert out.get("model") in (None, "A"), out.get("model")
    assert out.get("ns_max") in (None, _NS_MAX_BNS), out.get("ns_max")


@pytest.mark.requires_data
def test_bhns_a_metadata_matches_modelA(bhns_a_path):
    """``load_bhns_with_channels`` with ``expected_model='A'`` accepts Model A HDF5."""
    out = load_bhns_with_channels(path=bhns_a_path, expected_model="A", expected_ns_max=_NS_MAX_BNS)
    assert out.get("model") in (None, "A"), out.get("model")
    assert out.get("ns_max") in (None, _NS_MAX_BNS), out.get("ns_max")


@pytest.mark.requires_data
def test_bns_a_wrong_expected_model_raises(bns_a_path):
    """``load_bns_with_channels(expected_model='K')`` must fail on a Model A file.

    The validation guard is the whole point of the ``expected_model``
    kwarg; pin it so a future loader rewrite that downgrades the check
    to a warning breaks this test.
    """
    with h5.File(bns_a_path, "r") as f:
        embedded_model = f.attrs.get("model")
    if (
        embedded_model is None
        or isinstance(embedded_model, bytes)
        and embedded_model.decode() != "A"
    ):
        pytest.skip(
            "BNS A HDF5 does not carry an embedded 'model' attribute; "
            "run tools/embed_model_metadata.py to enable validation."
        )
    with pytest.raises(ValueError, match="model"):
        load_bns_with_channels(path=bns_a_path, expected_model="K")


@pytest.mark.requires_data
def test_bns_cut_enforces_m_tov_and_preserves_mass_ordering(bns_modelA_fiducial):
    """The cold-stability cut leaves the invariants Section 2.3 relies on.

    The Section 2.3 BNS panel bins the sample on [m_min, M_TOV]^2 with
    the top edge pinned on M_TOV; a component above M_TOV would fall
    off the grid and break the exact weight conservation.  The cut
    guarantees ``m_i <= M_TOV`` by construction, and the loader's
    ``sort_masses`` keeps ``m1 >= m2``.
    """
    m1 = bns_modelA_fiducial["m1"]
    m2 = bns_modelA_fiducial["m2"]

    assert m1.max() <= M_TOV + 1e-6, (
        f"max(m1) = {m1.max()} > M_TOV + 1e-6; the cold-stability cut "
        f"did not remove all above-M_TOV components."
    )
    assert m2.max() <= M_TOV + 1e-6, f"max(m2) = {m2.max()} > M_TOV + 1e-6; same as above for m2."
    assert (m1 >= m2).all(), (
        f"{int((m1 < m2).sum())} of {m1.size} systems have m1 < m2 "
        f"after the cut; the m1 >= m2 invariant is broken."
    )


@pytest.mark.requires_data
def test_bhns_cut_enforces_M_NS_at_m_tov(bhns_modelA_fiducial):
    """The cold-stability cut caps the BHNS NS component at M_TOV."""
    M_NS = bhns_modelA_fiducial["M_NS"]
    assert M_NS.max() <= M_TOV + 1e-6, (
        f"max(M_NS) = {M_NS.max()} > M_TOV + 1e-6; the cold-stability "
        f"cut did not remove all above-M_TOV NS components.  Section 2.3 "
        f"BHNS histogram would drop weight off the top NS bin edge."
    )
    assert M_NS.min() > 0, "Cut NS mass has non-positive entries."


# ─────────────────────────────────────────────────────────────────────
# Plot honesty: the BNS panel's histogram actually sees the STROOPWAFEL
# weights, not np.ones_like.  Easy diagnostic: the weighted and
# unweighted bin fields must differ by a measurable fraction (the
# STROOPWAFEL prior heavily up-weights low-Z systems).
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_data
def test_bns_histogram_is_actually_weighted_on_real_sample(bns_modelA_fiducial):
    """The Section 2.3 BNS histogram must change when weights are stripped.

    Section 2.3's BNS panel feeds STROOPWAFEL weights into
    ``np.histogram2d(..., weights=w_bns)``.  A careless ``np.ones_like``
    would compile and run but silently misrepresent the population.
    Build the panel's histogram twice on the real sample -- once with
    weights, once with unit weights -- and assert the two normalised
    bin fields differ by more than 5 percent in L1 norm on the
    M_TOV-anchored 0.02 Msun grid Section 2.3 uses.
    """
    m1 = bns_modelA_fiducial["m1"]
    m2 = bns_modelA_fiducial["m2"]
    w = bns_modelA_fiducial["weights"]

    _bw = 0.02
    _nb = int(np.ceil((M_TOV - _M2_LO_BNS) / _bw))
    edges = np.round(M_TOV - _bw * np.arange(_nb, -1, -1), 10)

    Hw, _, _ = np.histogram2d(m2, m1, bins=[edges, edges], weights=w)
    Hu, _, _ = np.histogram2d(m2, m1, bins=[edges, edges])

    Hw_norm = Hw / Hw.sum()
    Hu_norm = Hu / Hu.sum()
    l1 = float(np.abs(Hw_norm - Hu_norm).sum())
    assert l1 > 0.05, (
        f"Weighted and unweighted Section 2.3 BNS histograms differ by "
        f"L1 = {l1:.4f}; expected > 0.05.  If this fails, either the "
        f"STROOPWAFEL weights are uniform (which they should not be "
        f"for a Broekgaarden+ 2021 sample) or the notebook is "
        f"plotting the unweighted distribution by accident."
    )


@pytest.mark.requires_data
def test_bhns_histogram_is_actually_weighted_on_real_sample(bhns_modelA_fiducial):
    """The Section 2.3 BHNS histogram must change when weights are stripped.

    Same honesty check as the BNS counterpart, on the (M_NS, M_BH)
    plane.  STROOPWAFEL up-weights low-Z BHNS systems hard, so the
    weighted and unweighted histograms differ more in BHNS than in BNS.
    """
    NS_bh = bhns_modelA_fiducial["M_NS"]
    BH = bhns_modelA_fiducial["M_BH"]
    w = bhns_modelA_fiducial["weights"]

    _bw_ns = 0.02
    _nb_ns = int(np.ceil((M_TOV - 1.25) / _bw_ns))
    ns_edges = np.round(M_TOV - _bw_ns * np.arange(_nb_ns, -1, -1), 10)
    bh_edges = 2.5 + 0.25 * np.arange(int(np.round((18.0 - 2.5) / 0.25)) + 1)

    Hw, _, _ = np.histogram2d(NS_bh, BH, bins=[ns_edges, bh_edges], weights=w)
    Hu, _, _ = np.histogram2d(NS_bh, BH, bins=[ns_edges, bh_edges])

    Hw_norm = Hw / Hw.sum()
    Hu_norm = Hu / Hu.sum()
    l1 = float(np.abs(Hw_norm - Hu_norm).sum())
    assert l1 > 0.05, (
        f"Weighted and unweighted Section 2.3 BHNS histograms differ by L1 = {l1:.4f}; expected > 0.05."
    )


@pytest.mark.requires_data
def test_bhns_panel_contains_the_full_sample(bhns_modelA_fiducial):
    """The BHNS panel's M_BH axis reaches 40 Msun and crops nothing.

    The caption states that the heaviest BH (37.1 Msun) is on the panel and
    that 1.2 percent of the weight lies above 18 Msun.  Pin both so a data
    swap that pushed systems past the axis, or moved the tail weight, forces
    a caption update.
    """
    BH = bhns_modelA_fiducial["M_BH"]
    w = bhns_modelA_fiducial["weights"]
    assert BH.max() <= 40.0, (
        f"Heaviest BH is {BH.max():.1f} Msun, above the 40 Msun panel edge; "
        f"raise M1_HI_BHNS and update the caption."
    )
    tail = float(w[BH > 18.0].sum() / w.sum())
    assert 0.010 <= tail <= 0.015, (
        f"Weight fraction above M_BH = 18 Msun is {tail:.4f}; "
        f"expected in [0.010, 0.015] as the caption states."
    )


# ─────────────────────────────────────────────────────────────────────
# Structural invariants of the printed class fractions on the raw
# fiducial (cold-stability-cut) sample.  Exact per-class percentages are
# deliberately not pinned here: the switch to the raw fiducial is a
# science change, so any hardcoded target would have to come from a
# fresh notebook run.  The inversion the change predicts is that
# sbGRB + blue KN (low total mass, long-lived HMNS) becomes a leading
# class, because the raw COMPAS total-mass distribution peaks lower than
# the Alsing-remapped one that previously pushed systems into the HMNS
# and prompt-collapse regimes.
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_data
def test_class_fractions_on_fiducial_sample_are_valid_and_sbGRB_rises(
    bns_modelA_fiducial, bhns_modelA_fiducial
):
    """BNS / BHNS class fractions are valid probabilities; sbGRB rises on raw.

    Reproduce Section 1.1's weighted reduction on the raw fiducial sample.
    The four BNS class fractions must lie in [0, 1] and sum to 1, and
    the sbGRB + blue KN (long-lived HMNS) fraction must be substantial
    (> 0.35): the raw COMPAS total-mass distribution peaks lower than
    the old Alsing-remapped one, so more systems fall below the HMNS
    split and this class rises well above its former ~0.24.  A loose
    lower bound is used deliberately; the exact percentage must come
    from a notebook run under the raw fiducial.  The three BHNS
    fractions must likewise be valid and sum to 1.
    """
    m1 = bns_modelA_fiducial["m1"]
    m2 = bns_modelA_fiducial["m2"]
    w = bns_modelA_fiducial["weights"]
    cls = bns_display_classes(m1, m2)
    fracs = {k: float((cls[k] * w).sum() / w.sum()) for k in _BNS_CLASS_KEYS}
    for k, f in fracs.items():
        assert 0.0 <= f <= 1.0, f"BNS class '{k}' fraction {f} outside [0, 1]"
    assert sum(fracs.values()) == pytest.approx(1.0, abs=1e-9)
    assert fracs["sbGRB + blue KN"] > 0.35, (
        f"sbGRB + blue KN fraction {fracs['sbGRB + blue KN']:.3f} did not "
        f"rise above 0.35 on the raw fiducial sample: {fracs}."
    )

    BH = bhns_modelA_fiducial["M_BH"]
    NS = bhns_modelA_fiducial["M_NS"]
    w_bhns = bhns_modelA_fiducial["weights"]
    cls_bhns = classify_bhns(BH, NS, a_BH=0.5)
    bfracs = {k: float((cls_bhns[k] * w_bhns).sum() / w_bhns.sum()) for k in _BHNS_CLASS_KEYS}
    for k, f in bfracs.items():
        assert 0.0 <= f <= 1.0, f"BHNS class '{k}' fraction {f} outside [0, 1]"
    assert sum(bfracs.values()) == pytest.approx(1.0, abs=1e-9)


# ─────────────────────────────────────────────────────────────────────
# Observed GW events lie inside the Section 2.3 BNS panel.
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_data
def test_observed_gw_events_fall_inside_grid_panel():
    """GW170817 and GW190425 fit inside the BNS panel's plotted [M2, M1] box.

    Light sanity check.  Section 2.3 annotates star markers at the
    Abbott+ 2019/2020 low-spin representative points (which sit inside
    the published 90% CRs); if the panel extent drifts below the M_TOV
    cap (or above the GW190425 secondary mass), the annotations would
    sit on the panel edge or off-panel entirely.
    The literature anchor is in
    ``tests/anchors/test_literature_anchors.py``; this test pins the
    *placement* inside the plotted extent.
    """
    from grb_io import OBSERVED_GW_EVENTS

    for name, event in OBSERVED_GW_EVENTS.items():
        m2 = event["M2"]
        m1 = event["M1"]
        assert _M2_LO_BNS <= m2 <= _M2_HI_BNS, (
            f"{name}: M2 = {m2} falls outside the Section 2.3 BNS panel "
            f"M2 extent [{_M2_LO_BNS}, {_M2_HI_BNS}]."
        )
        assert _M1_LO_BNS <= m1 <= _M1_HI_BNS, (
            f"{name}: M1 = {m1} falls outside the Section 2.3 BNS panel "
            f"M1 extent [{_M1_LO_BNS}, {_M1_HI_BNS}]."
        )


@pytest.mark.requires_data
@pytest.mark.slow
def test_share_of_the_bhns_classes_outside_the_foucart_range(bns_a_path, bhns_a_path):
    """The extrapolated shares quoted in the methods: Model A, z = 0.  Foucart et al. (2018)
    simulations cover Q up to 7 and C_NS from 0.13 to 0.182, and quote 15 percent accuracy
    for M_rem below about 0.3 of the NS baryon mass."""
    from grb_classification import (
        _compactness,
        foucart_disk_mass,
        foucart_remnant_mass,
        ns_baryon_mass,
        ns_radius,
    )
    from grb_io import load_bhns
    from grb_rates import Z_FIRST_SF_LEVINA26, fiducial_rate_inputs, per_system_rate_weights

    f = fiducial_rate_inputs(str(bns_a_path), str(bhns_a_path), z_first_SF=Z_FIRST_SF_LEVINA26)
    keys = ("redshifts", "times", "time_first_SF", "n_formed", "p_draw", "dPdlogZ", "metallicities")
    d = load_bhns(path=str(bhns_a_path), expected_model="A")
    d = filter_systems(d, cold_stable_bhns_mask(d["M_BH"], d["M_NS"]))
    fin = [f[k] for k in keys]
    r = per_system_rate_weights(0.0, *fin, d["metallicity"], d["delay_time"], d["weights"])
    r = r / r.sum()
    m_bh, m_ns = d["M_BH"], d["M_NS"]
    radius = ns_radius(m_ns)
    c_ns = np.asarray(_compactness(m_ns, radius))
    high_q, compact = m_bh / m_ns > 7.0, c_ns > 0.182
    assert c_ns.min() > 0.13
    assert 100 * r[high_q].sum() == pytest.approx(31.3, abs=0.05)
    assert 100 * r[compact].sum() == pytest.approx(52.0, abs=0.05)
    assert 100 * r[high_q | compact].sum() == pytest.approx(68.9, abs=0.05)
    assert m_ns[compact].min() == pytest.approx(1.48, abs=0.005)
    want = {0.5: (0.03, 10.8), 0.7: (8.8, None), 0.9: (49.7, None)}
    of_rate = {0.5: 4.4, 0.7: 15.9, 0.9: 61.8}
    for spin, (disk_share, faint_share) in want.items():
        with pytest.warns(UserWarning, match="Q > 7"):
            disk = foucart_disk_mass(m_bh, m_ns, spin, R_NS_km=radius)
            remnant = foucart_remnant_mass(m_bh, m_ns, spin, R_NS_km=radius)
        assert np.max(remnant / ns_baryon_mass(m_ns)) < 0.3, spin
        massive, light = disk >= 0.1, (disk >= 0.01) & (disk < 0.1)
        outside = high_q | compact
        share = 100 * r[massive & outside].sum() / r[massive].sum()
        assert share == pytest.approx(disk_share, abs=0.06), spin
        # The table of the Section 2.3 text.
        assert 100 * r[massive].sum() == pytest.approx(of_rate[spin], abs=0.05), spin
        if spin == 0.9:
            assert 100 * r[massive & ~outside].sum() == pytest.approx(31.1, abs=0.05)
        if faint_share is not None:
            assert not (high_q & (disk >= 0.01)).any()
            share = 100 * r[light & outside].sum() / r[light].sum()
            assert share == pytest.approx(faint_share, abs=0.06)

    # The Section 3.3 text and Figure 5: the upper edge of each spin band, against redshift.
    spins = (0.0, 0.3, 0.5, 0.7, 0.9)
    with pytest.warns(UserWarning, match="Q > 7"):
        disks = {a: foucart_disk_mass(m_bh, m_ns, a, R_NS_km=radius) for a in spins}
    masks = {
        "disk": {a: x >= 0.1 for a, x in disks.items()},
        "faint": {a: (x >= 0.01) & (x < 0.1) for a, x in disks.items()},
    }
    for z in np.arange(0.0, 13.6, 0.5):
        r = per_system_rate_weights(z, *fin, d["metallicity"], d["delay_time"], d["weights"])
        edge, fiducial = {}, {}
        for name, by_spin in masks.items():
            top = max(spins, key=lambda a: r[by_spin[a]].sum())
            for out, spin in ((edge, top), (fiducial, 0.5)):
                total = r[by_spin[spin]].sum()
                out[name] = r[by_spin[spin] & outside].sum() / total if total > 0 else 0.0
        assert fiducial["disk"] < 0.002, z
        if z <= 2.0:
            assert 0.46 < edge["disk"] < 0.50 and 0.46 < edge["faint"] < 0.53, z
        if z == 0.0:
            assert fiducial["faint"] == pytest.approx(0.11, abs=0.005)
        if z == 6.0:
            assert edge["disk"] == pytest.approx(0.77, abs=0.006)
            assert edge["faint"] > 0.999
            assert fiducial["faint"] == pytest.approx(0.36, abs=0.005)
