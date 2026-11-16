"""Section 3b of grb_main.ipynb: delay-time PDF per GRB class, split by channel.

The figure normalises each per-channel weighted PDF by the class in-range
weight, so within every class the populated channels must reconstruct the
per-class total curve.  These tests pin that within-class additivity on the
live Model A pipeline plus the underlying mask-partition fact, mirroring the
in-cell construction in [grb_main.ipynb] Section 3b.

Marked ``requires_data``: skips cleanly without the Model A HDF5s.  The
weighted-PDF helper itself is unit-tested in
[tests/unit](tests/unit); this file checks the notebook-level composition.

References: Gottlieb et al. (2024), arXiv:2411.13657 (four-class scheme);
Broekgaarden et al. (2021), arXiv:2103.02608, Sec. 3.1 (channels I-V).
"""

from __future__ import annotations

import numpy as np
import pytest

from grb_classify import (
    FORMATION_CHANNEL_INPUTS,
    classify_bhns,
    classify_bns_2024,
    classify_formation_channels,
)
from grb_io import load_bhns_with_channels, load_bns_with_channels

# Same bin grid as the Section 3 / 3b cells.
_BINS_DELAY = np.logspace(np.log10(3.0), np.log10(14000), 30)


def _channels(d: dict) -> dict:
    return classify_formation_channels(**{k: d[k] for k in FORMATION_CHANNEL_INPUTS})


@pytest.mark.requires_data
@pytest.mark.parametrize("population", ["BNS", "BHNS"])
def test_section_03b_channel_iv_is_the_compas_double_core_flag(population, bns_a_path, bhns_a_path):
    """Channel IV and COMPAS's own doubleCommonEnvelopeFlag select the same systems.

    Broekgaarden+ 2021 define IV by the stellar types at the first RLOF (donor
    and companion both giants, unstable).  COMPAS sets the flag independently
    at CE onset, so the two must agree.  On Model A every IV system carries the
    flag and 99.96 (BNS) and 100 (BHNS) percent of flagged weight lands in IV.
    """
    if population == "BNS":
        d = load_bns_with_channels(bns_a_path, expected_model="A", expected_ns_max=2.5)
    else:
        d = load_bhns_with_channels(bhns_a_path, expected_model="A", expected_ns_max=2.5)
    iv = _channels(d)["IV  Double-core CE"]
    flag = np.asarray(d["dblCE"]).astype(bool)
    w = d["weights"]
    assert w[iv & ~flag].sum() == 0.0
    assert w[iv & flag].sum() / w[flag].sum() > 0.999


_BNS_CLASSES = (
    "sbGRB + blue KN",
    "lbGRB + red KN (HMNS)",
    "lbGRB + red KN (disk)",
    "Faint lbGRB",
)
_BHNS_CLASSES = ("No GRB", "Faint lbGRB (BHNS)", "lbGRB + red KN (BHNS disk)")


def _kde_additivity(data, w, class_masks, channel_masks):
    from grb_plot_style import weighted_kde_per_dex

    for cl_label, cl_mask in class_masks.items():
        x, total = weighted_kde_per_dex(data[cl_mask], w[cl_mask], 3.0, 14100.0, 0.04)
        channel_sum = np.zeros_like(total)
        for cm in channel_masks.values():
            s = cl_mask & cm
            if s.any():
                d = weighted_kde_per_dex(data[s], w[s], 3.0, 14100.0, 0.04)[1]
                channel_sum += d * w[s].sum() / w[cl_mask].sum()
        assert np.abs(channel_sum - total).max() < 1e-12 * total.max(), cl_label


@pytest.mark.requires_data
def test_section_03b_kde_channels_sum_to_the_class_total(bns_a_path, bhns_a_path):
    from grb_io import filter_systems
    from grb_physics import M_TOV, cold_stable_bhns_mask, cold_stable_ns_mask

    bns = load_bns_with_channels(bns_a_path, expected_model="A", expected_ns_max=2.5)
    bns = filter_systems(bns, cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=M_TOV))
    cls = classify_bns_2024(bns["m1"], bns["m2"])
    cls = {k: cls[k] for k in _BNS_CLASSES}
    _kde_additivity(bns["delay_time"], bns["weights"], cls, _channels(bns))

    bhns = load_bhns_with_channels(bhns_a_path, expected_model="A", expected_ns_max=2.5)
    bhns = filter_systems(bhns, cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV))
    cb = classify_bhns(bhns["M_BH"], bhns["M_NS"], a_BH=0.5)
    cb = {k: cb[k] for k in _BHNS_CLASSES}
    _kde_additivity(bhns["delay_time"], bhns["weights"], cb, _channels(bhns))


@pytest.mark.requires_data
def test_section_03b_sparse_channels_left_out_match_the_caption(bns_a_path, bhns_a_path):
    """Ten curves fall under the ESS gate; the largest share is V of the HMNS lbGRB."""
    from grb_io import filter_systems
    from grb_physics import M_TOV, cold_stable_bhns_mask, cold_stable_ns_mask
    from grb_rates import kish_effective_sample_size

    bns = load_bns_with_channels(bns_a_path, expected_model="A", expected_ns_max=2.5)
    bns = filter_systems(bns, cold_stable_ns_mask(bns["m1"], bns["m2"], m_tov=M_TOV))
    bhns = load_bhns_with_channels(bhns_a_path, expected_model="A", expected_ns_max=2.5)
    bhns = filter_systems(bhns, cold_stable_bhns_mask(bhns["M_BH"], bhns["M_NS"], m_tov=M_TOV))
    out = {}
    for d, cls, names in (
        (bns, classify_bns_2024(bns["m1"], bns["m2"]), _BNS_CLASSES),
        (bhns, classify_bhns(bhns["M_BH"], bhns["M_NS"], a_BH=0.5), _BHNS_CLASSES),
    ):
        w = d["weights"]
        for cl in names:
            cm = cls[cl]
            for ch, chm in _channels(d).items():
                s = cm & chm
                if s.any() and kish_effective_sample_size(w[s]) < 100:
                    out[(cl, ch)] = w[s].sum() / w[cm].sum()
    assert len(out) == 10
    top = max(out, key=out.get)
    assert top[0] == "lbGRB + red KN (HMNS)" and top[1].startswith("V")
    assert out[top] == pytest.approx(0.0407, abs=0.0002)
