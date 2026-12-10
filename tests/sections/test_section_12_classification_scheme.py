"""Section 12 of grb_main.ipynb: the classification decision tree.

The figure is a schematic with no COMPAS data, so the risk is drift between
what the boxes say and what the classifiers do.  These tests pin:

- the threshold constants the boxes print, against Chen and Gottlieb (2026,
  arXiv:2506.18151v2) Table 1 medians k_1 = 1.12, k_2 = 1.36, k_3 = 1.43
  and Sec. 2 (q_low = 1.2, q_high = 3), and the BHNS disk masses of
  Gottlieb et al. (2023, arXiv:2309.00038v2) Sec. IV.1 and its scenario
  table (sbGRB BH engine M_d <~ 1e-2 Msun, lbGRB engine M_d ~ 1e-1 Msun);
- that a system placed inside each box is assigned that box's class by
  ``classify_bns_chen_gottlieb`` / ``bns_display_classes`` /
  ``classify_bhns``, with the closed side of each interval as the column
  text draws it;
- the caption's claim that q_high = 3 never binds after the cold-stability
  cut (q <= 1 / (k_3 - 1) = 2.33);
- that every box title resolves through ``GRID_CLASS_LABELS`` ->
  ``CLASS_LABELS`` -> ``CLASS_LABELS_SHORT``, as the cell builds it.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from grb_classify import (
    BNS_NO_GRB,
    GRID_CLASS_LABELS,
    bns_display_classes,
    classify_bhns,
    classify_bns_chen_gottlieb,
)
from grb_physics import (
    K_LS_CG26,
    K_PC_CG26,
    K_VL_CG26,
    M_TOV,
    MDISK_LONG,
    MDISK_SHORT,
    Q_LOW_CG26,
)
from grb_plot_style import CLASS_LABELS, CLASS_LABELS_SHORT

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
_NB_PATH = os.path.join(_REPO_ROOT, "grb_main.ipynb")

M_VL, M_LS, M_PC = K_VL_CG26 * M_TOV, K_LS_CG26 * M_TOV, K_PC_CG26 * M_TOV


def _cell_12():
    with open(_NB_PATH) as fh:
        nb = json.load(fh)
    cells = [
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code" and "classification_01_decision_tree" in "".join(c["source"])
    ]
    assert len(cells) == 1, f"expected one Section 12 code cell, found {len(cells)}"
    return cells[0]


def test_thresholds_match_chen_gottlieb_table_1_and_gottlieb_2023():
    assert (K_VL_CG26, K_LS_CG26, K_PC_CG26) == (1.12, 1.36, 1.43)
    assert Q_LOW_CG26 == 1.2
    assert M_TOV == 2.2
    assert (MDISK_SHORT, MDISK_LONG) == (0.01, 0.1)
    np.testing.assert_allclose((M_VL, M_LS, M_PC), (2.464, 2.992, 3.146), atol=1e-12)


def test_q_high_never_binds_after_the_cold_stability_cut():
    """Both masses <= M_TOV and M_tot >= k_3 M_TOV give m_light >= (k_3 - 1) M_TOV."""
    q_max = 1.0 / (K_PC_CG26 - 1.0)
    assert q_max == pytest.approx(2.3256, abs=1e-4)
    assert q_max < 3.0
    # Extreme corner: heaviest allowed primary, lightest prompt-collapse secondary.
    m1, m2 = M_TOV, M_PC - M_TOV
    assert m1 / m2 == pytest.approx(q_max)


# (m1, m2) inside each BNS box, plus points on each edge to check closure.
# The column text draws [M_VL, M_LS), [M_LS, M_PC), M_tot >= M_PC, q >= q_low.
_EPS = 1e-6
_BNS_BOXES = [
    # (m1, m2, chen_gottlieb class, display class, GRID_CLASS_LABELS id)
    (1.20, 1.20, "No/faint GRB (very long-lived NS)", BNS_NO_GRB, 1),
    (1.40, 1.35, "sbGRB + blue KN", "sbGRB + blue KN", 3),
    (M_VL / 2, M_VL / 2, "sbGRB + blue KN", "sbGRB + blue KN", 3),
    (1.55, 1.50, "lbGRB + red KN (HMNS)", "lbGRB + red KN (HMNS)", 2),
    (M_LS / 2, M_LS / 2, "lbGRB + red KN (HMNS)", "lbGRB + red KN (HMNS)", 2),
    (1.90, 1.40, "lbGRB + red KN (disk)", "lbGRB + red KN (disk)", 4),
    (1.65, 1.60, "No/faint GRB (prompt collapse)", BNS_NO_GRB, 1),
    (M_PC / 2 + _EPS, M_PC / 2 + _EPS, "No/faint GRB (prompt collapse)", BNS_NO_GRB, 1),
]


@pytest.mark.parametrize("m1, m2, cg_class, disp_class, grid_id", _BNS_BOXES)
def test_each_bns_box_is_the_class_the_classifier_assigns(m1, m2, cg_class, disp_class, grid_id):
    cg = classify_bns_chen_gottlieb(np.array([m1]), np.array([m2]))
    hits = [k for k, v in cg.items() if v[0]]
    assert hits == [cg_class], (m1, m2, hits)
    disp = bns_display_classes(np.array([m1]), np.array([m2]))
    assert [k for k, v in disp.items() if v[0]] == [disp_class]
    assert CLASS_LABELS[disp_class] == GRID_CLASS_LABELS[grid_id]


def test_bns_q_low_edge_is_closed_on_the_disk_side():
    m2 = 1.45
    m1 = Q_LOW_CG26 * m2
    assert m1 + m2 >= M_PC
    cg = classify_bns_chen_gottlieb(np.array([m1, m1 - 1e-6]), np.array([m2, m2]))
    assert cg["lbGRB + red KN (disk)"].tolist() == [True, False]
    assert cg["No/faint GRB (prompt collapse)"].tolist() == [False, True]


def test_bns_classes_partition_the_plane():
    rng = np.random.default_rng(12)
    m1 = rng.uniform(1.0, M_TOV, 20000)
    m2 = rng.uniform(1.0, M_TOV, 20000)
    cg = classify_bns_chen_gottlieb(m1, m2)
    n_hit = np.sum(np.stack(list(cg.values())), axis=0)
    assert np.all(n_hit == 1)


def test_bhns_boxes_follow_the_disk_mass_cuts():
    """[MDISK_SHORT, MDISK_LONG) is the faint box, >= MDISK_LONG the massive one."""
    m_bh = np.geomspace(3.0, 30.0, 400)
    m_ns = np.full_like(m_bh, 1.35)
    out = {}
    for a in (0.0, 0.5, 0.9):
        out[a] = classify_bhns(m_bh, m_ns, a_BH=a)
        md = out[a]["M_disk"]
        assert np.array_equal(out[a]["No GRB"], md < MDISK_SHORT)
        assert np.array_equal(out[a]["Faint lbGRB (BHNS)"], (md >= MDISK_SHORT) & (md < MDISK_LONG))
        assert np.array_equal(out[a]["lbGRB + red KN (BHNS disk)"], md >= MDISK_LONG)
    # The sweep reaches all three boxes, so the check is not vacuous.
    for key in ("No GRB", "Faint lbGRB (BHNS)", "lbGRB + red KN (BHNS disk)"):
        assert any(out[a][key].any() for a in out), key
    assert CLASS_LABELS["Faint lbGRB (BHNS)"] == GRID_CLASS_LABELS[5]
    assert CLASS_LABELS["lbGRB + red KN (BHNS disk)"] == GRID_CLASS_LABELS[6]


def test_every_box_title_resolves_to_a_short_label():
    short_by_display = {CLASS_LABELS[k]: CLASS_LABELS_SHORT[k] for k in CLASS_LABELS}
    for i, label in GRID_CLASS_LABELS.items():
        assert label in short_by_display, (i, label)


def test_cell_draws_thresholds_from_grb_physics_not_literals():
    src = _cell_12()
    assert "M_VL, M_LS, M_PC = K_VL_CG26 * M_TOV, K_LS_CG26 * M_TOV, K_PC_CG26 * M_TOV" in src
    for literal in ("2.46", "2.99", "3.15", "3.146", "0.01,", "0.1,"):
        assert literal not in src.replace("pad=0.012", ""), literal
    # Five BNS boxes (ids 1, 3, 2, 4, 1) and three BHNS boxes (0, 5, 6).
    for x, cid in (
        ("BNS_X[0]", 1),
        ("BNS_X[1]", 3),
        ("BNS_X[2]", 2),
        ("BNS_X[3]", 4),
        ("BNS_X[4]", 1),
        ("BHNS_X[1]", 5),
        ("BHNS_X[2]", 6),
    ):
        assert f"class_box(ax, {x}, " in src
        line = src.split(f"class_box(ax, {x}, ")[1].split("\n")[0]
        assert f", {cid}, " in line, (x, line)
    assert 'savefig(f"plots/01_classification/classification_01_decision_tree.{ext}"' in src
