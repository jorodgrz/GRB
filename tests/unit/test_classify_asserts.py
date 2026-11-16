"""Hard runtime asserts in ``grb_classify``.

A typo such as ``ns_max=2.4`` or a caller passing both ``k_thresh`` and
an inconsistent ``m_thresh`` would silently misclassify the entire BNS
or BHNS boundary, or the prompt-collapse threshold; both are hard errors.
"""

import pytest

from grb_classify import (
    _resolve_m_thresh,
)


def test_resolve_m_thresh_consistent_pair_returns_derived():
    val = _resolve_m_thresh(m_tov=2.2, m_thresh=2.794, k_thresh=1.27)
    assert val == pytest.approx(2.794, rel=1e-6)


def test_resolve_m_thresh_inconsistent_pair_raises():
    with pytest.raises(ValueError, match="Inconsistent prompt-collapse"):
        _resolve_m_thresh(m_tov=2.2, m_thresh=2.9, k_thresh=1.3)


def test_resolve_m_thresh_only_k_thresh_returns_product():
    val = _resolve_m_thresh(m_tov=2.0, m_thresh=None, k_thresh=1.3)
    assert val == pytest.approx(2.6, rel=1e-9)


def test_resolve_m_thresh_only_m_thresh_passes_through():
    assert _resolve_m_thresh(m_tov=2.2, m_thresh=2.8, k_thresh=None) == 2.8
