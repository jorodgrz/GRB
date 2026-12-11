"""Section 2.1 of grb_main.ipynb: GRB classes for Model A.

Source-level checks that the cell classifies with ``grb_classification`` only,
plus the weighted class shares it prints.
"""

from __future__ import annotations

import json
import os

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_NB_PATH = os.path.join(_REPO_ROOT, "grb_main.ipynb")


def _cell():
    with open(_NB_PATH) as fh:
        cells = json.load(fh)["cells"]
    i = next(
        k
        for k, c in enumerate(cells)
        if c["cell_type"] == "code" and "cbhns = classify_bhns(" in "".join(c["source"])
    )
    assert "".join(cells[i - 1]["source"]).startswith("### 2.1 ")
    return "".join(cells[i]["source"])


@pytest.mark.unit
def test_section_2_1_cell_classifies_from_the_module():
    src = _cell()
    assert "from grb_classification import" in src
    assert "cls_bns = bns_display_classes(m1_bns, m2_bns)" in src
    assert "cbhns = classify_bhns(BH, NS_bh, a_BH=A_BH_FID)" in src
    assert "M_VL, M_LS, M_PC = K_VL_CG26 * M_TOV, K_LS_CG26 * M_TOV, K_PC_CG26 * M_TOV" in src
    # Loading and cuts live in Section 2.3.
    assert "load_" not in src and "cold_stable" not in src


def _shares(masks, w):
    return [round(100.0 * w[m].sum() / w.sum(), 1) for m in masks]


@pytest.mark.requires_data
def test_section_2_1_weighted_class_shares(bns_a_path, bhns_a_path):
    from grb_classification import A_BH_FID, BNS_NO_GRB, bns_display_classes, classify_bhns
    from grb_constants import M_TOV
    from grb_io import filter_systems, load_bhns, load_bns
    from grb_population import cold_stable_bhns_mask, cold_stable_ns_mask

    b = load_bns(bns_a_path, expected_model="A")
    b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
    c = bns_display_classes(b["m1"], b["m2"])
    keys = ("sbGRB + blue KN", "lbGRB + red KN (HMNS)", "lbGRB + red KN (disk)", BNS_NO_GRB)
    assert _shares([c[k] for k in keys], b["weights"]) == [75.4, 5.3, 12.1, 7.2]

    h = load_bhns(bhns_a_path, expected_model="A")
    h = filter_systems(h, cold_stable_bhns_mask(h["M_BH"], h["M_NS"], m_tov=M_TOV))
    c = classify_bhns(h["M_BH"], h["M_NS"], a_BH=A_BH_FID)
    keys = ("lbGRB + red KN (BHNS disk)", "Faint lbGRB (BHNS)", "No GRB")
    assert _shares([c[k] for k in keys], h["weights"]) == [3.5, 14.2, 82.3]
