"""Edge cases of the Chen and Gottlieb (2026) five-class BNS scheme."""

from __future__ import annotations

import numpy as np
import pytest

from grb_classify import (
    BNS_DISPLAY_CLASSES,
    BNS_NO_GRB,
    BNS_SCHEME_DEFAULT,
    BNS_SCHEMES,
    bns_boundary_lines_chen_gottlieb,
    bns_display_classes,
    classify_bns,
    classify_bns_2024,
    classify_bns_chen_gottlieb,
)
from grb_physics import K_LS_CG26, K_PC_CG26, K_VL_CG26, M_TOV, Q_LOW_CG26


def _masses(M_tot, q):
    M_tot, q = np.asarray(M_tot, float), np.asarray(q, float)
    m2 = M_tot / (1.0 + q)
    return q * m2, m2


def test_classes_partition_the_plane():
    rng = np.random.default_rng(0)
    m1 = rng.uniform(1.0, 2.2, 20_000)
    m2 = rng.uniform(1.0, 2.2, 20_000)
    cls = classify_bns_chen_gottlieb(m1, m2)
    stack = np.stack(list(cls.values()))
    assert (stack.sum(axis=0) == 1).all()


@pytest.mark.parametrize(
    ("ratio", "q", "label"),
    [
        (K_VL_CG26 - 1e-6, 1.0, "No/faint GRB (very long-lived NS)"),
        (K_VL_CG26, 1.0, "sbGRB + blue KN"),
        (K_LS_CG26 - 1e-6, 1.0, "sbGRB + blue KN"),
        (K_LS_CG26, 1.0, "lbGRB + red KN (HMNS)"),
        (K_PC_CG26 - 1e-6, 1.0, "lbGRB + red KN (HMNS)"),
        (K_PC_CG26, Q_LOW_CG26, "lbGRB + red KN (disk)"),
        (K_PC_CG26, Q_LOW_CG26 - 1e-6, "No/faint GRB (prompt collapse)"),
    ],
)
def test_edges_follow_the_paper_inequalities(ratio, q, label):
    """Sec. 2: M_VL <= M_tot < M_LS is sGRB, M_LS <= M_tot < M_PC is lGRB, M_tot >= M_PC is prompt."""
    m1, m2 = _masses(ratio * M_TOV * (1 + 1e-12), q)
    cls = classify_bns_chen_gottlieb(m1, m2)
    assert cls[label]
    assert sum(bool(v) for v in cls.values()) == 1


def test_mass_order_does_not_matter():
    m1, m2 = _masses([2.6, 3.05, 3.3], [1.1, 1.3, 1.5])
    a = classify_bns_chen_gottlieb(m1, m2)
    b = classify_bns_chen_gottlieb(m2, m1)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_thresholds_move_with_m_tov():
    m1, m2 = _masses(2.55, 1.0)
    assert classify_bns_chen_gottlieb(m1, m2, m_tov=2.2)["sbGRB + blue KN"]
    assert classify_bns_chen_gottlieb(m1, m2, m_tov=2.4)["No/faint GRB (very long-lived NS)"]


@pytest.mark.parametrize(
    ("k_vl", "k_ls", "k_pc"), [(1.0, 1.3, 1.4), (1.3, 1.2, 1.4), (1.1, 1.45, 1.4)]
)
def test_unordered_thresholds_raise(k_vl, k_ls, k_pc):
    with pytest.raises(ValueError, match="1 < k_vl < k_ls < k_pc"):
        classify_bns_chen_gottlieb([1.3], [1.3], k_vl=k_vl, k_ls=k_ls, k_pc=k_pc)


def test_dispatcher_defaults_to_chen_gottlieb_and_rejects_unknown_names():
    m1, m2 = _masses([2.5, 2.7, 2.9, 3.3], [1.0, 1.1, 1.3, 1.05])
    assert BNS_SCHEME_DEFAULT == "chen_gottlieb26"
    ref = classify_bns_chen_gottlieb(m1, m2)
    got = classify_bns(m1, m2)
    assert got.keys() == ref.keys()
    for k in ref:
        np.testing.assert_array_equal(got[k], ref[k])
    old = classify_bns(m1, m2, scheme="gottlieb24")
    assert old.keys() == classify_bns_2024(m1, m2).keys()
    assert set(BNS_SCHEMES) == {"gottlieb24", "chen_gottlieb26"}
    with pytest.raises(ValueError, match="unknown BNS scheme"):
        classify_bns(m1, m2, scheme="perna25")


def test_display_classes_merge_both_no_grb_outcomes_and_partition():
    rng = np.random.default_rng(1)
    m1 = rng.uniform(1.1, 2.2, 5000)
    m2 = rng.uniform(1.1, 2.2, 5000)
    full = classify_bns_chen_gottlieb(m1, m2)
    disp = bns_display_classes(m1, m2)
    assert tuple(disp) == BNS_DISPLAY_CLASSES
    np.testing.assert_array_equal(
        disp[BNS_NO_GRB],
        full["No/faint GRB (very long-lived NS)"] | full["No/faint GRB (prompt collapse)"],
    )
    assert (np.stack(list(disp.values())).sum(axis=0) == 1).all()


def test_boundary_lines_sit_on_the_class_edges():
    m2 = np.linspace(1.0, 2.2, 400)
    b = bns_boundary_lines_chen_gottlieb(m2)
    for key, k in (("VL", K_VL_CG26), ("LS", K_LS_CG26), ("PC", K_PC_CG26)):
        x, y = b[key]
        assert x.size and np.allclose(x + y, k * M_TOV)
        assert (y >= x).all()
    xq, yq = b["q"]
    assert np.allclose(yq, Q_LOW_CG26 * xq) and (xq + yq >= K_PC_CG26 * M_TOV).all()
