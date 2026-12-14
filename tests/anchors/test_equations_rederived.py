"""The published equations, written out a second time from the papers.

Each test codes the formula from the cited equation without the project's helpers and
compares it with the function the notebook uses, so a typo in either one shows.
"""

import numpy as np
import pytest
from astropy import constants, units
from astropy.cosmology import Planck15
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

import grb_classification as gc
import grb_delay_times as gd
import grb_offsets as go
import grb_rates as gr

_RNG = np.random.default_rng(1)


def _bhns(n=3000):
    return _RNG.uniform(2.5, 15.0, n), _RNG.uniform(1.1, 2.2, n), _RNG.uniform(0.0, 0.9, n)


def _compactness(m_ns):
    radius = np.where(m_ns < 1.4, 12.0, 12.0 * (1 - 0.15 * ((m_ns - 1.4) / 0.8) ** 3))
    x = constants.G * m_ns * constants.M_sun / (radius * units.km * constants.c**2)
    return x.decompose().value


def _isco(a):
    """Bardeen, Press and Teukolsky (1972), Eq. 2.21, prograde for a >= 0."""
    z1 = 1 + np.cbrt(1 - a * a) * (np.cbrt(1 + a) + np.cbrt(1 - a))
    z2 = np.sqrt(3 * a * a + z1**2)
    return 3 + z2 - np.where(a >= 0, 1, -1) * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def test_isco():
    a = np.linspace(-0.95, 0.95, 39)
    np.testing.assert_allclose(gc.r_isco(a), _isco(a), rtol=1e-12)


def test_remnant_mass_and_ejecta():
    """Foucart et al. (2018) Eqs. 4 and 6; Kruger and Foucart (2020) Eq. 9 and the text
    below it; baryon mass of Gao et al. (2020) Eq. 4 with A = 0.080."""
    m_bh, m_ns, a = _bhns()
    q, c = m_bh / m_ns, _compactness(m_ns)
    eta, baryon, r = q / (1 + q) ** 2, m_ns + 0.080 * m_ns**2, _isco(a)
    rem = 0.406 * (1 - 2 * c) / np.cbrt(eta) - 0.139 * r * c / eta + 0.255
    rem = np.maximum(rem, 0.0) ** 1.761 * baryon
    dyn = 0.007116 * q**0.8636 * (1 - 2 * c) / c - 0.001436 * q**1.6840 * r - 0.02762
    dyn = np.maximum(dyn, 0.0) * baryon
    # 5e-4 Msun: the two sets of physical constants differ in the fourth digit.
    np.testing.assert_allclose(gc.foucart_remnant_mass(m_bh, m_ns, a_BH=a), rem, atol=5e-4)
    np.testing.assert_allclose(gc.bhns_dynamical_ejecta(m_bh, m_ns, a), dyn, atol=5e-4)
    disk = np.maximum(rem - dyn, 0.0)
    got = gc.classify_bhns(m_bh, m_ns, a_BH=a)
    assert np.mean(got["lbGRB + red KN (BHNS disk)"] == (disk >= 0.1)) > 0.998
    assert np.mean(got["No GRB"] == (disk < 0.01)) > 0.998


def test_bns_classes():
    """Chen and Gottlieb (2026) Sec. 2 with the fiducial row of Table 1."""
    m = np.sort(_RNG.uniform(1.1, 2.2, (2, 8000)), axis=0)
    t, q = m.sum(0) / 2.2, m[1] / m[0]
    got = gc.classify_bns(m[1], m[0])
    np.testing.assert_array_equal(got["sbGRB + blue KN"], (t >= 1.12) & (t < 1.36))
    np.testing.assert_array_equal(got["lbGRB + red KN (HMNS)"], (t >= 1.36) & (t < 1.43))
    np.testing.assert_array_equal(got["lbGRB + red KN (disk)"], (t >= 1.43) & (q >= 1.2))


def test_star_forming_mass_per_binary():
    """Kroupa (2001) Eq. 2 over the sampling of Broekgaarden et al. (2021) Table 1."""

    def imf(m):
        return m**-0.3 if m < 0.08 else 0.08 * m**-1.3 if m < 0.5 else 0.04 * m**-2.3

    def integral(f, *edges):
        return sum(quad(f, a, b)[0] for a, b in zip(edges[:-1], edges[1:], strict=True))

    stars = integral(imf, 0.01, 0.08, 0.5, 200.0)
    mean = integral(lambda m: m * imf(m), 0.01, 0.08, 0.5, 200.0) / stars
    drawn = integral(lambda m: imf(m) * (1 - 0.1 / m), 5.0, 150.0) / stars
    assert gr.star_forming_mass_per_binary() == pytest.approx(1.5 * mean / drawn, rel=1e-6)
    assert 1.5 * mean / drawn == pytest.approx(79.11, abs=0.005)


def test_pracchia_salafia_2026_rate_curve():
    """Their Eqs. 7, 9 and 10 with the ELF power-law row of Table 2.  Eq. 9 prints psi(z)
    inside the integral; the star formation belongs at z', or there is no convolution."""
    grid = np.linspace(0.0, 15.0, 20001)
    look_back = Planck15.lookback_time(grid).value

    def rate(z):
        t = np.interp(z, grid, look_back)
        tau = np.geomspace(0.03, look_back[-1] - t, 20000)
        x = 1 + np.interp(t + tau, look_back, grid)
        return np.trapezoid(tau**-3.20 * x**2.6 / (1 + (x / 3.2) ** 6.2), tau)

    z = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    got = gr.pracchia_salafia_2026_Rz(z, row="ELF_powerlaw")["R_best"]
    assert got[0] == pytest.approx(10**1.92)
    np.testing.assert_allclose(got / got[0], [rate(x) / rate(0.0) for x in z], rtol=2e-3)


def test_power_law_index_maximises_the_weighted_likelihood():
    t = 42.0 * np.exp(_RNG.exponential(1.8, 4000))
    w = _RNG.uniform(0.1, 3.0, t.size)
    m = t <= 14100.0

    def cost(alpha):
        q = alpha + 1
        norm = np.log((14100.0**q - 42.0**q) / q)
        return norm - alpha * np.average(np.log(t[m]), weights=w[m])

    best = minimize_scalar(cost, bounds=(-4.0, -1.0001), method="bounded").x
    assert gd.powerlaw_index_mle(t, w, 42.0, 14100.0)[0] == pytest.approx(best, abs=1e-4)


def test_beaming():
    """Rouco Escorial et al. (2023) Sec. 5.4: f_b = 1 - cos(theta_j), R_true = R_obs / f_b."""
    f_b = 1 - np.cos(np.radians(6.1))
    assert gr.beamed_rate(100.0, 6.1) == pytest.approx(100.0 * f_b)
    assert gr.jet_angle_to_match(100.0 * f_b, 100.0) == pytest.approx(6.1)


def test_hernquist_profile():
    """Hernquist (1990): R_e / a of Eq. 38 from the projected Eq. 2, and the dispersion of
    Eq. 10 for a galaxy without a halo."""

    def light_inside(x):
        outside = quad(
            lambda r: 2 * r / (1 + r) ** 3 * np.sqrt(1 - (x / r) ** 2), x, np.inf, limit=400
        )
        return 1 - outside[0]

    assert brentq(lambda x: light_inside(x) - 0.5, 1, 3) == pytest.approx(1.8153, abs=1e-4)
    mass, a = 10**10.5 * go.MSUN_G, 5 * go.KPC_CM / 1.8153
    host = go.make_host_potential(mass, 5 * go.KPC_CM, with_halo=False)
    x = np.array([0.2, 1.0, 3.0])
    poly = 25 + 52 * x + 42 * x**2 + 12 * x**3
    s2 = 12 * x * (1 + x) ** 3 * np.log(1 + 1 / x) - x / (1 + x) * poly
    want = np.sqrt(go.G_CGS * mass / (12 * a) * s2)
    np.testing.assert_allclose(go.jeans_sigma_r(x * a, host), want, rtol=1e-6)


@pytest.mark.parametrize("name", list(go.HOST_MODELS))
def test_halo_of_each_host(name):
    """Behroozi et al. (2013) Eqs. 3 and 4 with the Sec. 5 parameters, Dutton and Maccio
    (2014) Eqs. 7, 10 and 11, the virial mass of Bryan and Norman (1998), and the force of Hernquist (1990) Eq. 3 plus the Navarro et
    al. (1997) profile."""
    host, z = go.HOST_MODELS[name], go.HALO_FIDUCIAL_Z
    s = 1 / (1 + z) - 1
    nu = np.exp(-4 / (1 + z) ** 2)
    m1 = 11.514 + (-1.793 * s - 0.251 * z) * nu
    eps = -1.777 - 0.006 * s * nu - 0.119 * s
    alpha = -1.412 + 0.731 * s * nu
    delta = 3.508 + (2.608 * s - 0.043 * z) * nu
    gamma = 0.316 + (1.319 * s + 0.279 * z) * nu

    def f(x):
        bend = np.log10(1 + np.exp(x)) ** gamma / (1 + np.exp(10**-x))
        return -np.log10(10 ** (alpha * x) + 1) + delta * bend

    stellar = np.log10(host["M_gal"] / go.MSUN_G)
    halo = brentq(lambda m: eps + m1 + f(m - m1) - f(0.0) - stellar, 9.5, 15)
    got = go.halo_mass_from_stellar_mass(host["M_gal"], z) / go.MSUN_G
    assert np.log10(got) == pytest.approx(halo, abs=1e-5)

    zero = 0.520 + (0.905 - 0.520) * np.exp(-0.617 * z**1.21)
    c = 10 ** (zero + (-0.101 + 0.026 * z) * np.log10(10**halo * Planck15.h / 1e12))
    assert go.concentration_dutton_maccio(10**halo * go.MSUN_G, z) == pytest.approx(c, rel=1e-9)

    def mu(x):
        return np.log(1 + x) - x / (1 + x)

    # Virial mass to M200: Bryan and Norman (1998) Eq. 6 and the same NFW halo.
    x = Planck15.Om(z) - 1
    delta = 18 * np.pi**2 + 82 * x - 39 * x * x
    m200 = go.m200_from_virial_mass(10**halo * go.MSUN_G, z)
    c = go.concentration_dutton_maccio(m200, z)
    rho_c = Planck15.critical_density(z).value
    r200 = (3 * m200 / (800 * np.pi * rho_c)) ** (1 / 3)
    r_vir = (3 * 10**halo * go.MSUN_G / (4 * np.pi * delta * rho_c)) ** (1 / 3)
    assert m200 * mu(r_vir * c / r200) / mu(c) == pytest.approx(10**halo * go.MSUN_G, rel=1e-8)
    assert 0.90 < m200 / (10**halo * go.MSUN_G) < 0.93
    r = np.geomspace(0.3, 80, 12) * go.KPC_CM
    stars = host["M_gal"] / (r + host["R_e"] / 1.8153) ** 2
    want = -go.G_CGS * (stars + m200 * mu(r * c / r200) / mu(c) / r**2)
    got = go.total_acceleration(r, go.make_host_potential(host["M_gal"], host["R_e"]))
    np.testing.assert_allclose(got, want, rtol=1e-4)
