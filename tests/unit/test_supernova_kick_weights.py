"""Reweighting a population from the kicks it was run with to other kicks."""

import numpy as np
import pytest

from grb_population import KICK_LOGNORMAL_DISBERG25, supernova_kick_weights


def _kicks(n=400_000, sigma=265.0, kind="CC", fallback=0.0, is_bh=False):
    rng = np.random.default_rng(3)
    draw = np.linalg.norm(rng.normal(0.0, sigma, (3, 2, n)), axis=0)
    return {
        "draw": draw,
        "fallback": np.full((2, n), fallback),
        "kind": np.full((2, n), kind),
        "is_bh": np.full((2, n), is_bh),
    }


def _median(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, 0.5 * c[-1])]


def test_no_change_and_the_run_s_own_sigma_leave_every_system_at_one():
    sn = _kicks(n=100)
    np.testing.assert_array_equal(supernova_kick_weights(sn, 265.0), 1.0)
    np.testing.assert_allclose(supernova_kick_weights(sn, 265.0, core_collapse=265.0), 1.0)


def test_reweighted_kicks_follow_the_new_maxwellian():
    sn = _kicks()
    w = supernova_kick_weights(sn, 265.0, core_collapse=200.0)
    assert w.mean() == pytest.approx(1.0, abs=0.01)
    assert _median(sn["draw"][0], w) == pytest.approx(1.5382 * 200.0, rel=0.01)


@pytest.mark.parametrize(("applied", "is_bh"), [(True, False), (False, False), (True, True)])
def test_pulsar_kicks_are_the_applied_speed_of_a_neutron_star_only(applied, is_bh):
    sn = _kicks(fallback=0.25, is_bh=is_bh)
    w = supernova_kick_weights(sn, 265.0, core_collapse="disberg25", applied=applied)
    speed = sn["draw"][0] * (0.75 if applied and not is_bh else 1.0)
    assert _median(speed, w) == pytest.approx(np.exp(KICK_LOGNORMAL_DISBERG25[0]), rel=0.02)


def test_each_supernova_type_moves_alone():
    sn = _kicks(n=1000, sigma=30.0, kind="USSN")
    assert np.all(supernova_kick_weights(sn, 265.0, core_collapse=100.0, ECSN=10.0) == 1.0)
    assert np.any(supernova_kick_weights(sn, 265.0, USSN=10.0) != 1.0)
    with pytest.raises(TypeError, match="unknown supernova type"):
        supernova_kick_weights(sn, 265.0, AIC=10.0)


def test_a_zero_draw_is_left_alone():
    sn = _kicks(n=4)
    sn["draw"][:] = 0.0
    np.testing.assert_array_equal(supernova_kick_weights(sn, 265.0, core_collapse="disberg25"), 1.0)
