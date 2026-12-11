"""Section 1.1 of grb_main.ipynb: load Model A, drop failed CE ejections, cold-stability cut.

Source-level checks that the cell takes the cut from ``grb_population`` and does
no classification, plus the sample sizes and dropped weights the cell prints.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_NB_PATH = os.path.join(_REPO_ROOT, "grb_main.ipynb")


def _cell():
    with open(_NB_PATH) as fh:
        cells = json.load(fh)["cells"]
    i = next(
        k
        for k, c in enumerate(cells)
        if c["cell_type"] == "code" and "keep_bns = cold_stable_ns_mask(" in "".join(c["source"])
    )
    assert "".join(cells[i - 1]["source"]).startswith("### 1.1 ")
    return "".join(cells[i]["source"])


@pytest.mark.unit
def test_section_1_1_cell_applies_the_population_cuts():
    src = _cell()
    assert "from grb_population import cold_stable_ns_mask, cold_stable_bhns_mask" in src
    assert "cold_stable_bhns_mask(bhns_ch['M_BH'], bhns_ch['M_NS'], m_tov=M_TOV)" in src
    # The channel and kick arrays are cut together so their rows stay paired.
    for pop in ("bns", "bhns"):
        assert f"{pop}_ch = filter_systems({pop}_ch, keep_{pop})" in src
        assert f"{pop}_k = filter_systems({pop}_k, keep_{pop})" in src
    # Every Model A array goes through the failed-CE drop.
    assert "drop_failed_ce=False" not in src
    # Classification lives in Section 2.
    assert "classify_" not in src and "grb_classification" not in src


@pytest.mark.requires_data
def test_section_1_1_sample_sizes(bns_a_path, bhns_a_path):
    from grb_constants import M_TOV
    from grb_io import load_bhns_with_channels, load_bns_with_channels
    from grb_population import cold_stable_bhns_mask, cold_stable_ns_mask

    b = load_bns_with_channels(bns_a_path, expected_model="A")
    keep = cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV)
    assert (keep.size, int(keep.sum())) == (140263, 137482)
    assert 1.0 - b["weights"][keep].sum() / b["weights"].sum() == pytest.approx(0.0328, abs=5e-5)
    assert b["failed_ce_frac"] == pytest.approx(0.3378, abs=5e-5)
    assert bool(np.all(b["m1"] >= b["m2"]))

    h = load_bhns_with_channels(bhns_a_path, expected_model="A")
    keep = cold_stable_bhns_mask(h["M_BH"], h["M_NS"], m_tov=M_TOV)
    assert (keep.size, int(keep.sum())) == (1521875, 1197779)
    assert 1.0 - h["weights"][keep].sum() / h["weights"].sum() == pytest.approx(0.1835, abs=5e-5)
    assert h["failed_ce_frac"] == pytest.approx(0.0118, abs=5e-5)
