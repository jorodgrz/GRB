"""
Physical host-galaxy offset predictions for compact binary mergers.

Integrates the post-supernova systemic velocities through a Hernquist (1990)
stellar potential with an NFW halo, in two legs (first to second supernova,
then the inspiral), to predict projected galactocentric offsets at merger,
following the approach of Bloom et al. (1999) and Fong & Berger (2013).  The
potential, force, density and enclosed mass of both components are evaluated
by galpy (Bovy 2015, ApJS 216, 29).  Also holds the observed offset catalogues
and the goodness-of-fit test against them.
"""

from dataclasses import dataclass, field

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from galpy.potential import HernquistPotential, NFWPotential
from scipy.integrate import quad
from scipy.optimize import brentq

from grb_constants import COSMOLOGY

# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════
G_CGS = 6.674e-8  # cm^3 g^-1 s^-2
MSUN_G = 1.989e33  # g
KPC_CM = 3.0857e21  # cm
MYR_S = 3.1557e13  # s
KM_CM = 1e5  # cm

# Default host for direct calls and unit tests; the notebook always passes the
# HOST_MODELS mixture below.  CODE HEURISTIC: round values, not taken from
# Fong & Berger (2013), whose median host r_e is ~3.6 kpc (their Sec. 3.2).
DEFAULT_M_GAL = 10**10.5 * MSUN_G  # stellar mass [g]
DEFAULT_R_E = 5.0 * KPC_CM  # effective radius [cm]

# Representative host galaxy types.  Per-type stellar masses sit inside
# the sGRB host ranges of Leibler & Berger (2010), ApJ 725, 1202, Sec. 4
# and Tables 2 and 3: single-age fits give early-type hosts
# (2 to 40) x 1e10 Msun and late-type hosts (0.06 to 2) x 1e10 Msun, the
# latter biased low by their young populations.  Nugent et al. (2022),
# ApJ 940, 57 (Fong+ 2022 hosts II) give a SF-host median of
# log M*/Msun = 9.69 +0.75/-0.65 from 69 sGRB hosts.  Effective radii:
# Fong & Berger (2013) Sec. 3.2 give a median r_e ~ 3.6 kpc; the 31
# classical BRIGHT bursts with an r_e in Fong et al. (2022) Table 4 give
# 3.8 kpc (16th to 84th percentile 2.2 to 5.5 kpc).  The 5 and 8 kpc of
# SF_massive and Elliptical are CODE HEURISTIC.  The 75/25
# SF/elliptical mixture is Fong & Berger (2013) Sec. 4; the 50/25 split
# between SF_disk and SF_massive is a CODE HEURISTIC consistent with
# the bimodal stellar-mass distribution in Leibler & Berger 2010.
HOST_MODELS = {
    "SF_disk": {
        "M_gal": 10**9.8 * MSUN_G,
        "R_e": 3.6 * KPC_CM,
        "weight": 0.50,
    },
    "SF_massive": {
        "M_gal": 10**10.5 * MSUN_G,
        "R_e": 5.0 * KPC_CM,
        "weight": 0.25,
    },
    "Elliptical": {
        "M_gal": 10**11.0 * MSUN_G,
        "R_e": 8.0 * KPC_CM,
        "weight": 0.25,
    },
}


NUGENT22_SF_HOST_FRACTION = 0.84
"""Star-forming share of short-GRB hosts, Nugent et al. (2022) Abstract and Fig. 1
(about 6 percent of the rest are transitioning and 10 percent quiescent)."""


def host_models_with_sf_fraction(sf_fraction, host_models=None):
    """``HOST_MODELS`` with the star-forming templates rescaled to ``sf_fraction``.

    The split between the two star-forming templates is kept and the elliptical
    takes the remainder; only the mixture weights change.
    """
    if not 0.0 <= sf_fraction <= 1.0:
        raise ValueError(f"sf_fraction must lie in [0, 1], got {sf_fraction}")
    if host_models is None:
        host_models = HOST_MODELS
    sf_now = sum(h["weight"] for name, h in host_models.items() if name != "Elliptical")
    return {
        name: {
            **h,
            "weight": 1.0 - sf_fraction
            if name == "Elliptical"
            else h["weight"] * sf_fraction / sf_now,
        }
        for name, h in host_models.items()
    }


SF_HOST_TRANSITION_T_MYR = 3000.0
"""Delay-time threshold [Myr] separating star-forming and elliptical hosts.

CODE HEURISTIC.  Systems with delay time below this value are routed to
``SF_disk`` / ``SF_massive`` hosts; longer-delay systems go to
``Elliptical``.  Leibler & Berger (2010), ApJ 725, 1202, Sec. 5.3, estimate
progenitor ages of 0.8 to 4.4 Gyr (median about 3 Gyr) in early-type hosts
and delays of 0.03 to 0.5 Gyr (median about 0.25 Gyr) after the latest
star formation in late-type hosts, and quote typical delays of about 3 and
0.2 Gyr; the 3 Gyr fiducial is their early-type median.
"""

SF_DISK_FRAC_OF_SF_HOSTS = 0.67
"""Probability of routing a SF-classified system to ``SF_disk``.

CODE HEURISTIC.  Within the SF-host subset, this fraction goes to the
low-mass disk template and the remainder to the more massive SF
template.  The 2:1 split (0.67 vs 0.33) lines up with the project-wide
``HOST_MODELS`` weights (``SF_disk`` 0.50, ``SF_massive`` 0.25), which
together cover the 0.75 SF fraction from Fong & Berger (2013) Sec. 4.
"""


# ═══════════════════════════════════════════════════════════════════════════
# Dark-matter halo: stellar-to-halo mass, concentration, and NFW parameters
# ═══════════════════════════════════════════════════════════════════════════
# Behroozi, Wechsler & Conroy (2013), ApJ 770, 57 (arXiv:1207.6105), Eq. 3-4.
# The forward relation M_*(M_h) is a five-parameter fit whose coefficients
# evolve with scale factor a = 1/(1+z) through nu = exp(-4 a^2).  Values are
# the intrinsic-relation best fits quoted in their Section 5 (their published
# parameter listing).  We invert M_*(M_h) numerically for M_h(M_*).  M_h is the virial
# mass of Bryan and Norman (1998) (their Sec. 2.2.1).
BEHROOZI13_PARAMS = {
    "log10_M1_0": 11.514,
    "log10_M1_a": -1.793,
    "log10_M1_z": -0.251,
    "log10_eps_0": -1.777,
    "log10_eps_a": -0.006,
    "log10_eps_z": -0.000,
    "log10_eps_a2": -0.119,
    "alpha_0": -1.412,
    "alpha_a": 0.731,
    "delta_0": 3.508,
    "delta_a": 2.608,
    "delta_z": -0.043,
    "gamma_0": 0.316,
    "gamma_a": 1.319,
    "gamma_z": 0.279,
}

# Dutton & Maccio (2014), MNRAS 441, 3359 (arXiv:1402.7073), Eq. 8/10/11:
# the NFW c200-M200 relation in the Planck cosmology,
# log10 c200 = a + b log10(M200 / [1e12 h^-1 Msun]) with a, b evolving in z.
DUTTON14_C200 = {
    "b_0": -0.101,
    "b_z": 0.026,
    "a_0": 0.520,
    "a_inf_offset": 0.905 - 0.520,  # a(z=0) - a(z->inf)
    "z_scale": 0.617,
    "z_index": 1.21,
}

# Velocity-Verlet control.  The step count per system is set from the local
# orbital period so each revolution is resolved with a fixed sampling; the
# symplectic scheme then keeps the per-orbit energy error bounded rather than
# growing with orbit count (Verlet 1967; Leimkuhler & Reich 2004).  The phase
# cap applies only to bound orbits: a bound orbit randomises its radial phase
# within a few tens of radial periods, so a bound system whose delay time
# exceeds VERLET_MAX_ORBITS radial periods is integrated over that capped,
# phase-randomised baseline instead of its full (and unresolvably long)
# lifetime, which also removes any residual delay-time correlation in the
# integration error.  Unbound systems have no radial period and no phase to
# mix, so they are integrated for their full delay time; when the step count
# hits VERLET_MAX_STEPS the star is already far outside the host and nearly
# free, so the remaining time is completed ballistically.
VERLET_STEPS_PER_ORBIT = 120
VERLET_MAX_ORBITS = 40
VERLET_MIN_STEPS = 256
VERLET_MAX_STEPS = 32768

# Birth-radius cut for the compact edge of the Section 5 band, in units of the
# host's projected half-light radius.  CODE HEURISTIC; no paper prescribes it.
# It stands for "compact binaries form in the star-forming body rather than
# along the full stellar light", and 5 R_e encloses 81.1 percent of a Hernquist
# profile, so it is a deliberately generous version of that statement.  The
# fiducial (``r_birth_max_re=None``) applies no cut at all.
R_BIRTH_MAX_RE_COMPACT = 5.0


# ═══════════════════════════════════════════════════════════════════════════
# Hernquist potential
# ═══════════════════════════════════════════════════════════════════════════
# Projected half-light radius in units of the Hernquist scale radius: the
# numerical solution of the Abel-transformed surface-brightness integral
# (Hernquist 1990, Eq. 38).  Named because the birth-radius truncation below
# expresses its cut in R_e and has to convert.
HERNQUIST_RE_OVER_A = 1.8153


def hernquist_scale_radius(R_e):
    """Convert projected half-light radius to Hernquist scale radius.

    For the Hernquist (1990) profile the *projected* half-light radius
    satisfies R_e / a ~ 1.8153 (numerical solution of the Abel-
    transformed surface-brightness integral; Hernquist 1990, Eq. 38).
    This differs from the 3-D half-mass relation r_half = a*(1+sqrt(2))
    (Eq. 4).  Observational effective radii from Sersic fits (e.g.
    Fong & Berger 2013 HST data) are projected half-light radii, so
    the projected relation is the correct one to use here.
    """
    return R_e / HERNQUIST_RE_OVER_A


_R_CAP_FACTOR = 1000.0
"""Hard cap on radii expressed as a multiple of the Hernquist scale
radius ``a``.  Used by ``hernquist_birth_radius`` and the orbit integrators
to bound the rare tail of the Hernquist profile (Hernquist 1990).

For the inverse-CDF sample r = a*sqrt(u)/(1 - sqrt(u)), the fraction
clipped at ``f * a`` is (1 - f/(1+f))^2.  Setting f = 1000 gives a
pile-up of (1/1001)^2 ~ 1e-6, which is negligible for the offset CDF
(Fong & Berger 2013 observed range tops out near 75 kpc, well below
1000*a even for compact SF hosts).  The previous 20*a cap clipped
~9.3% of draws into a delta function at 20*a, biasing the offset tail.
"""


def hernquist_birth_radius(a, rng=None, size=1, r_cap_factor=_R_CAP_FACTOR, r_max_re=None):
    """Draw birth radii from the Hernquist stellar density profile.

    The enclosed mass fraction is M(<r)/M_tot = (r/(r+a))^2 (Hernquist 1990, Eq. 3), so the
    inverse CDF gives r = a * sqrt(u) / (1 - sqrt(u)) for uniform
    u in [0, 1).  Capped at ``r_cap_factor * a`` (default 1000*a)
    to bound numerical edge cases without significantly distorting
    the distribution.

    Parameters
    ----------
    a : float
        Hernquist scale radius [same units as output].
    rng : np.random.Generator, optional
    size : int
        Number of samples.
    r_cap_factor : float, optional
        Multiplier of ``a`` for the upper cap.  See ``_R_CAP_FACTOR``
        for the rationale; the default yields a pileup fraction
        ~1e-6.

    Returns
    -------
    r_birth : array of shape (size,)
    """
    if rng is None:
        rng = np.random.default_rng()
    u_max = 1.0
    if r_max_re is not None:
        # Truncate rather than clip.  M(<r)/M = (r/(r+a))^2, so drawing u
        # uniform on [0, F(r_max)) and inverting renormalises the profile
        # inside r_max; np.minimum would instead pile every rejected draw onto
        # the cap, which is 19 percent of the population at r_max = 5 R_e.
        r_max = r_max_re * HERNQUIST_RE_OVER_A * a
        u_max = (r_max / (r_max + a)) ** 2
    u = rng.uniform(0, u_max, size=size)
    su = np.sqrt(u)
    r = a * su / (1.0 - su)
    return np.minimum(r, r_cap_factor * a)


# ═══════════════════════════════════════════════════════════════════════════
# Composite potential: Hernquist stars + NFW dark-matter halo
# ═══════════════════════════════════════════════════════════════════════════
# The stellar-only Hernquist potential understates the escape speed at large
# radius, so kicked systems that would stay bound in a realistic galaxy fly
# out and inflate the wide-offset tail.  A cold-dark-matter NFW halo (Navarro,
# Frenk & White 1997) sized from the host stellar mass closes that gap.
#
# Both components are galpy potentials, built in galpy's dimensionless internal
# units with the length unit set to 1 kpc and the velocity unit to 1 km/s.  The
# amplitudes are converted with this module's own G_CGS and KPC_CM, so galpy
# supplies the functional forms and no second set of physical constants enters.
_GALPY_PHI_CGS = KM_CM**2  # (km/s)^2 -> cm^2/s^2
_GALPY_ACC_CGS = KM_CM**2 / KPC_CM  # (km/s)^2/kpc -> cm/s^2
_GALPY_GM_CGS = KPC_CM * KM_CM**2  # kpc (km/s)^2 -> cm^3/s^2


@dataclass(frozen=True)
class HostPotential:
    """Composite host potential: Hernquist stars plus an optional NFW halo.

    M_star, a
        Hernquist stellar mass [g] and scale radius [cm].
    Mc, r_s
        NFW characteristic mass [g] and scale radius [cm].  ``Mc = 0`` marks a
        halo-free (stellar-only) potential.  ``Mc`` is the normalisation
        M200 / (ln(1+c) - c/(1+c)), so that M_NFW(<r) = Mc [ln(1+r/r_s) -
        (r/r_s)/(1+r/r_s)].
    components
        The galpy potentials, stars first.  galpy writes the Hernquist profile
        as a two-power density with amplitude 2 G M (``HernquistPotential``
        docstring), and the NFW amplitude is G Mc.
    """

    M_star: float
    a: float
    Mc: float
    r_s: float
    components: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        comps = [
            HernquistPotential(amp=2.0 * G_CGS * self.M_star / _GALPY_GM_CGS, a=self.a / KPC_CM)
        ]
        if self.Mc > 0.0:
            comps.append(NFWPotential(amp=G_CGS * self.Mc / _GALPY_GM_CGS, a=self.r_s / KPC_CM))
        object.__setattr__(self, "components", tuple(comps))


def rho_crit_z(z):
    """Critical density [g/cm^3] at redshift z for the project cosmology."""
    return COSMOLOGY.critical_density(z).to_value("g / cm3")


def _behroozi_log10_mstar(log10_Mh, z):
    """Behroozi+2013 Eq. 3: log10 M_*(M_h) [Msun in, Msun out], median relation."""
    p = BEHROOZI13_PARAMS
    a = 1.0 / (1.0 + z)
    nu = np.exp(-4.0 * a * a)
    log10_M1 = p["log10_M1_0"] + (p["log10_M1_a"] * (a - 1.0) + p["log10_M1_z"] * z) * nu
    log10_eps = (
        p["log10_eps_0"]
        + (p["log10_eps_a"] * (a - 1.0) + p["log10_eps_z"] * z) * nu
        + p["log10_eps_a2"] * (a - 1.0)
    )
    alpha = p["alpha_0"] + (p["alpha_a"] * (a - 1.0)) * nu
    delta = p["delta_0"] + (p["delta_a"] * (a - 1.0) + p["delta_z"] * z) * nu
    gamma = p["gamma_0"] + (p["gamma_a"] * (a - 1.0) + p["gamma_z"] * z) * nu

    def f(x):
        return -np.log10(10.0 ** (alpha * x) + 1.0) + delta * (
            np.log10(1.0 + np.exp(x)) ** gamma
        ) / (1.0 + np.exp(10.0 ** (-x)))

    x = log10_Mh - log10_M1
    return log10_eps + log10_M1 + f(x) - f(0.0)


def halo_mass_from_stellar_mass(M_star_g, z):
    """Invert Behroozi+2013 for the virial halo mass [g] of a given M_* [g].

    The mass is the virial one of Bryan and Norman (1998) (Behroozi et al. 2013,
    Sec. 2.2.1), not M200; see ``m200_from_virial_mass``.

    The published relation gives the median M_* for a halo; we root-find the
    log10 halo mass that reproduces the target log10 M_* (Behroozi+2013 note
    the inverse is not the mean halo mass at fixed M_*, but for a fiducial
    template galaxy the median mapping is the appropriate one).
    """
    target = np.log10(M_star_g / MSUN_G)
    root = brentq(lambda lm: _behroozi_log10_mstar(lm, z) - target, 9.0, 15.5, xtol=1e-6)
    return 10.0**root * MSUN_G


def concentration_dutton_maccio(M200_g, z):
    """NFW c200 from Dutton & Maccio 2014 (Planck), M200 [g] in."""
    c = DUTTON14_C200
    h = COSMOLOGY.h
    m200_hinv = (M200_g / MSUN_G) * h  # h^-1 Msun
    b = c["b_0"] + c["b_z"] * z
    a_dm = c["a_0"] + c["a_inf_offset"] * np.exp(-c["z_scale"] * z ** c["z_index"])
    return 10.0 ** (a_dm + b * np.log10(m200_hinv / 1e12))


def virial_overdensity(z):
    """Mean density of a virialised halo over the critical density at redshift z.

    Bryan and Norman (1998), Eq. 6, for a flat universe with a cosmological constant:
    18 pi^2 + 82 x - 39 x^2 with x = Omega_m(z) - 1.  Dutton and Maccio (2014, Table 3)
    list 104.2, 138.4 and 156.9 at z = 0, 0.5 and 1 for their Planck cosmology.
    """
    x = COSMOLOGY.Om(z) - 1.0
    return 18.0 * np.pi**2 + 82.0 * x - 39.0 * x**2


def m200_from_virial_mass(M_vir_g, z):
    """M200 [g] of the NFW halo whose virial mass is ``M_vir_g`` [g].

    With mu(y) = ln(1 + y) - y / (1 + y), an NFW halo of concentration c200 has
    M(r) / M200 = mu(r / r_s) / mu(c200) (Navarro et al. 1997, Eq. 3).  Its virial radius
    c_vir r_s is where the mean density is ``virial_overdensity`` times critical,

        mu(c_vir) / c_vir^3 = (Delta_vir / 200) mu(c200) / c200^3,

    and c200 is that of M200 (``concentration_dutton_maccio``), so M200 is found by root
    finding.
    """

    def mu(y):
        return np.log1p(y) - y / (1.0 + y)

    density_ratio = virial_overdensity(z) / 200.0

    def excess(log_ratio):
        c200 = concentration_dutton_maccio(10.0**log_ratio * M_vir_g, z)
        target = density_ratio * mu(c200) / c200**3
        c_vir = brentq(lambda y: mu(y) / y**3 - target, 0.1 * c200, 10.0 * c200)
        return log_ratio + np.log10(mu(c_vir) / mu(c200))

    return 10.0 ** brentq(excess, -1.0, 0.5, xtol=1e-10) * M_vir_g


def make_host_potential(M_gal, R_e, z=None, with_halo=True):
    """Build a ``HostPotential`` from stellar mass [g] and effective radius [cm].

    With ``with_halo=False`` (or a resolved halo mass of zero) the NFW piece is
    switched off and the container describes a pure Hernquist galaxy, so the
    ``total_*`` helpers reproduce the stellar-only model exactly.

    The halo is the Navarro, Frenk and White (1997) profile, with M(r) proportional to
    ln(1 + r/r_s) - (r/r_s) / (1 + r/r_s), which is how the concentration enters their Eq. 3.

    Behroozi et al. (2013) give the virial mass; ``m200_from_virial_mass`` turns it into
    the M200 of the Dutton and Maccio (2014) concentration.
    """
    a = hernquist_scale_radius(R_e)
    if not with_halo:
        return HostPotential(M_star=M_gal, a=a, Mc=0.0, r_s=1.0)
    if z is None:
        z = HALO_FIDUCIAL_Z
    M200 = m200_from_virial_mass(halo_mass_from_stellar_mass(M_gal, z), z)
    c = concentration_dutton_maccio(M200, z)
    r200 = (3.0 * M200 / (4.0 * np.pi * 200.0 * rho_crit_z(z))) ** (1.0 / 3.0)
    r_s = r200 / c
    Mc = M200 / (np.log(1.0 + c) - c / (1.0 + c))
    return HostPotential(M_star=M_gal, a=a, Mc=Mc, r_s=r_s)


def _galpy_radius(r):
    """Radius [cm] -> (R, z) in galpy units, on the z = 0 plane.

    Both potentials are spherical, so the cylindrical R at z = 0 is the
    spherical radius and the R force is the radial force.
    """
    x = np.asarray(r, dtype=float) / KPC_CM
    return x, np.zeros_like(x)


def total_potential(r, host):
    """Composite Phi(r) [cm^2/s^2], summed over the galpy components."""
    x, z = _galpy_radius(r)
    return sum(p(x, z, use_physical=False) for p in host.components) * _GALPY_PHI_CGS


def total_acceleration(r, host):
    """Composite radial acceleration [cm/s^2], inward (negative).

    galpy's NFW force is 0/0 at r = 0; callers keep r above a small floor.
    """
    x, z = _galpy_radius(r)
    return sum(p.Rforce(x, z, use_physical=False) for p in host.components) * _GALPY_ACC_CGS


def total_enclosed_mass(r, host):
    """Composite enclosed mass [g] (Hernquist stellar + NFW halo)."""
    x, _ = _galpy_radius(r)
    return sum(p.mass(x, use_physical=False) for p in host.components) * _GALPY_GM_CGS / G_CGS


def stellar_density(r, host):
    """Hernquist (1990) Eq. 2 stellar mass density [g/cm^3]."""
    x, z = _galpy_radius(r)
    return host.components[0].dens(x, z, use_physical=False) * KM_CM**2 / (G_CGS * KPC_CM**2)


def jeans_sigma_r(r, host, r_max_factor=1e4):
    """Isotropic 1D velocity dispersion sigma_r(r) [cm/s] of the Hernquist
    tracer density in the composite potential.

    Solves the isotropic spherical Jeans equation

        sigma_r^2(r) = (1/rho_*) int_r^inf rho_*(r') dPhi_tot/dr' dr',

    with the Hernquist stellar density as the tracer and the composite
    (stars + halo) potential providing the force.  With the halo off this
    reduces to the closed-form Hernquist (1990) Eq. 10 dispersion; with a halo
    the tracers are hotter, so the population is launched in equilibrium in the
    total potential rather than in the stellar potential alone.
    """
    r = np.atleast_1d(np.asarray(r, dtype=float))
    r_upper = r_max_factor * host.a

    # Integrate in log radius: the integrand rho_* dPhi/dr spans many decades
    # and is sharply peaked near the lower limit, so a linear-range quad
    # under-resolves it.  With u = ln r' the measure becomes r' du and the
    # tail (~ r'^-4 du) is well behaved out to r_upper.
    def integrand_u(u):
        rp = np.exp(u)
        return stellar_density(rp, host) * (-total_acceleration(rp, host)) * rp

    out = np.empty_like(r)
    for i, ri in enumerate(r):
        integral, _ = quad(integrand_u, np.log(ri), np.log(r_upper), limit=200)
        out[i] = integral / stellar_density(ri, host)
    return np.sqrt(np.maximum(out, 0.0))


def _sigma_r_interpolator(host, n_grid=160):
    """Log-spaced sigma_r(r) interpolant for one host, built once and reused.

    Returns a callable r [cm] -> sigma_r [cm/s].  Sampling the Jeans integral
    on a grid and interpolating keeps the per-system cost negligible at
    population scale.
    """
    log_r = np.linspace(np.log10(1e-3 * host.a), np.log10(1e3 * host.a), n_grid)
    r_grid = 10.0**log_r
    sig = jeans_sigma_r(r_grid, host)
    log_sig = np.log10(np.maximum(sig, 1.0))

    def interp(r):
        r = np.asarray(r, dtype=float)
        lr = np.log10(np.clip(r, r_grid[0], r_grid[-1]))
        return 10.0 ** np.interp(lr, log_r, log_sig)

    return interp


# ═══════════════════════════════════════════════════════════════════════════
# Orbit integration (velocity-Verlet, composite potential)
# ═══════════════════════════════════════════════════════════════════════════
def _apocenter_composite(E, L, r0, host, r_cap, n_iter=64):
    """Vectorized outer turning point of a bound orbit in the composite potential.

    Solves ``0.5 L^2 / r^2 + Phi_tot(r) = E`` for the outer root by bisection on
    ``[r0, r_cap]``.  The radial kinetic term ``g(r) = E - 0.5 L^2/r^2 -
    Phi_tot(r)`` satisfies ``g(r0) = 0.5 v_r0^2 >= 0`` (whatever the sign of the
    radial velocity) and ``g(r_cap) = E < 0`` for a bound orbit, so the bracket
    always contains the apocenter.  Bisection rather than Newton because the
    bracket is guaranteed and the vectorized update stays branch-free.
    """
    lo = np.array(r0, dtype=float, copy=True)
    hi = np.full_like(lo, r_cap)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        g = E - 0.5 * L * L / (mid * mid) - total_potential(mid, host)
        # g >= 0 inside the orbit, g < 0 beyond the apocenter.
        inside = g >= 0.0
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    return 0.5 * (lo + hi)


def _vectorized_orbit_composite(v_cm, t_s, host, rng, sigma_interp=None, r_birth_max_re=None):
    """Batch orbit integrator for the composite potential (velocity-Verlet).

    Single-leg integrator, for samples without the post-SN1 state.  Symplectic
    because a bound orbit that survives for hundreds of
    radial periods accumulates secular energy drift under a non-symplectic
    scheme, and the number of periods grows with delay time, exactly the axis
    the GRB-class offsets differ along; velocity-Verlet keeps the energy error
    bounded instead.

    Bound and unbound systems are treated differently, gated on the launch
    speed against the local escape speed in the *total* potential:

    - Bound orbits oscillate between a pericentre and an apocentre with a finite
      radial period ``P_r``.  Once the delay time exceeds ``VERLET_MAX_ORBITS``
      radial periods the merger phase is effectively uniform, so the orbit is
      integrated over a capped, phase-randomised baseline ``(VERLET_MAX_ORBITS
      + U[0,1]) * P_r`` rather than its full lifetime.  The cap uses the radial
      period (from a vectorised apocentre solve), not the circular period at the
      birth radius, so an eccentric orbit is phase-mixed over its true period.
    - Unbound systems have no radial period and escape monotonically, so they
      are integrated for their full delay time.  When the required step count
      would exceed ``VERLET_MAX_STEPS`` the star is already far outside the host
      and nearly free, so the remaining time is finished ballistically from the
      integrated state.

    Integration is in 2D Cartesian coordinates in the (conserved) orbital
    plane rather than the reduced 1D radial equation: the effective radial
    potential carries a centrifugal barrier L^2/2r^2 whose force diverges at
    small r, which a fixed-step scheme cannot resolve for the near-radial
    orbits isotropic kicks produce.  In Cartesian phase space the force is the
    ordinary gravitational acceleration, finite everywhere (both the Hernquist
    and NFW M(<r) ~ r^2 near the centre), so a near-radial orbit simply passes
    through small r without a coordinate singularity and the symplectic step
    stays stable.

    Parameters
    ----------
    v_cm, t_s : (N,) arrays
        Kick speeds [cm/s] and delay times [s].
    host : HostPotential
        Composite potential; ``host.Mc = 0`` gives the stellar-only limit.
    rng : np.random.Generator
        Birth radius, kick direction, and pre-kick dispersion draws.
    sigma_interp : callable or None
        ``r [cm] -> sigma_r [cm/s]``.  When given, each system also receives an
        isotropic progenitor velocity drawn from N(0, sigma_r(r0)) per axis
        (the isotropic-model equilibrium), added to the supernova kick.  None
        disables the pre-kick term.

    Returns
    -------
    r_3d : (N,) array
        Galactocentric distance at merger [cm], capped at ``_R_CAP_FACTOR*a``.
    """
    a = host.a
    r_cap = _R_CAP_FACTOR * a

    v_cm = np.asarray(v_cm, dtype=float)
    t_s = np.asarray(t_s, dtype=float)
    N = v_cm.size
    if N == 0:
        return np.zeros(0)

    # Birth radii trace the stellar light regardless of the halo.
    r0 = hernquist_birth_radius(a, rng=rng, size=N, r_max_re=r_birth_max_re)

    # Isotropic kick as a 3-vector; take r-hat = z-hat without loss of
    # generality for a spherical potential.
    kv = rng.standard_normal((N, 3))
    kv /= np.linalg.norm(kv, axis=1, keepdims=True)
    v_vec = kv * v_cm[:, None]

    if sigma_interp is not None:
        sig = np.asarray(sigma_interp(r0), dtype=float)
        v_vec = v_vec + rng.standard_normal((N, 3)) * sig[:, None]

    # Launch in the orbital plane: position along x, velocity split into the
    # radial (x) and tangential (y) components.  The plane is fixed because L
    # is conserved, so 2D Cartesian captures the full orbit.
    vr0 = v_vec[:, 2]
    vt0 = np.hypot(v_vec[:, 0], v_vec[:, 1])

    trivial = (v_cm <= 0) | (t_s <= 0)
    r_3d = np.where(trivial, r0, np.nan)

    integrate = ~trivial
    if integrate.any():
        idx = np.where(integrate)[0]
        r_3d[idx] = _advance_planar_composite(
            r0[idx], vr0[idx], vt0[idx], t_s[idx], host, rng, phase_cap=True
        )

    return np.where(np.isfinite(r_3d), r_3d, r_cap)


def _advance_planar_composite(
    r_init, vr_init, vt_init, t_s, host, rng, phase_cap=True, return_state=False
):
    """Advance planar orbits in the composite potential and return final |r|.

    Given each system's initial galactocentric radius ``r_init``, radial speed
    ``vr_init`` and tangential speed ``vt_init``, integrate for ``t_s`` and
    return the final galactocentric distance [cm], capped at
    ``_R_CAP_FACTOR * host.a``.  This is the shared body of the single- and
    two-leg composite paths; the launch state is supplied by the caller so an
    arbitrary planar state can be handed in (a later leg rotates its Cartesian
    state onto the ``+x`` axis first, which is exact for a spherical potential
    because only ``|r|`` is returned).

    Bound orbits are phase-mixed over their radial period when ``phase_cap`` is
    True; the first (pre-second-supernova) leg passes ``phase_cap=False`` so its
    short baseline is integrated in full and it draws no random numbers.

    With ``return_state`` the return value is ``(r, v_r, v_t)``, the final radius
    and the signed radial and tangential speeds, so that a later leg can
    continue the same orbit.
    """
    a = host.a
    a_eps = 1e-3 * a
    r_cap = _R_CAP_FACTOR * a

    r0_i = np.asarray(r_init, dtype=float)
    vr0_i = np.asarray(vr_init, dtype=float)
    vt0_i = np.asarray(vt_init, dtype=float)
    t_i = np.asarray(t_s, dtype=float)
    if r0_i.size == 0:
        return (np.zeros(0),) * 3 if return_state else np.zeros(0)

    r0_safe = np.maximum(r0_i, a_eps)

    # Bound/unbound split from the launch speed against the escape speed in
    # the TOTAL potential (halo included).  phi0 < 0, so v_esc^2 = -2 phi0.
    phi0 = total_potential(r0_safe, host)
    v_tot2 = vr0_i * vr0_i + vt0_i * vt0_i
    bound = v_tot2 < (-2.0 * phi0)

    # Circular dynamical time at r0, the step-size scale for unbound systems
    # (which have no radial period).
    m_enc0 = total_enclosed_mass(r0_safe, host)
    t_dyn = 2.0 * np.pi * np.sqrt(r0_safe**3 / (G_CGS * m_enc0))

    # Radial period of the bound orbits from the apocentre solve; unbound
    # entries fall back to t_dyn (unused for the cap, since only bound orbits
    # are phase-mixed).
    E = 0.5 * v_tot2 + phi0
    L = r0_i * vt0_i
    period = t_dyn.copy()
    if bound.any():
        bmask = bound
        r_apo = _apocenter_composite(E[bmask], L[bmask], r0_i[bmask], host, r_cap)
        r_mean = 0.5 * (r0_i[bmask] + r_apo)
        r_mean = np.maximum(r_mean, a_eps)
        m_mean = total_enclosed_mass(r_mean, host)
        period[bmask] = 2.0 * np.pi * np.sqrt(r_mean**3 / (G_CGS * m_mean))

    # Phase cap applies only to bound orbits, keyed to the radial period.
    if phase_cap:
        n_periods = t_i / period
        mixed = bound & (n_periods > VERLET_MAX_ORBITS)
        frac = rng.uniform(0.0, 1.0, size=t_i.size)
        t_eff = np.where(mixed, (VERLET_MAX_ORBITS + frac) * period, t_i)
    else:
        t_eff = t_i

    # Fine step keeps a fixed sampling of the local period for every system.
    # When the fine-resolution step count would exceed the ceiling (only the
    # long-lived unbound systems), integrate VERLET_MAX_STEPS fine steps then
    # coast ballistically for the remainder.
    dt_fine = period / VERLET_STEPS_PER_ORBIT
    n_full = np.ceil(t_eff / dt_fine).astype(np.int64)
    ceiling = n_full > VERLET_MAX_STEPS
    n_steps_arr = np.clip(n_full, VERLET_MIN_STEPS, VERLET_MAX_STEPS)
    t_step = np.where(ceiling, n_steps_arr * dt_fine, t_eff)
    t_ball = np.maximum(t_eff - t_step, 0.0)

    def accel(xx, yy):
        rr = np.maximum(np.hypot(xx, yy), a_eps)
        a_rad = total_acceleration(rr, host)  # inward (negative)
        return a_rad * xx / rr, a_rad * yy / rr

    r_out = np.empty_like(r0_i)
    vr_out = np.empty_like(r0_i)
    vt_out = np.empty_like(r0_i)
    log2n = np.ceil(np.log2(np.maximum(n_steps_arr, 1))).astype(int)
    for k in np.unique(log2n):
        bucket = np.where(log2n == k)[0]
        n_steps_b = int(2**k)
        x = r0_i[bucket].copy()
        y = np.zeros_like(x)
        vx = vr0_i[bucket].copy()
        vy = vt0_i[bucket].copy()
        # The bucket runs 2**k steps, so the step has to divide t_step by that
        # same count.  Sizing it by the unrounded n_steps_arr instead marches
        # every system whose step count is not a power of two past its own
        # merger time, by up to a factor of two.
        dt = t_step[bucket] / n_steps_b  # per-system step [s]

        ax, ay = accel(x, y)
        for _ in range(n_steps_b):
            vx += 0.5 * dt * ax
            vy += 0.5 * dt * ay
            x += dt * vx
            y += dt * vy
            ax, ay = accel(x, y)
            vx += 0.5 * dt * ax
            vy += 0.5 * dt * ay

        # Ballistic coast for the ceiling-bound (unbound, far-out) systems.
        tb = t_ball[bucket]
        x = x + vx * tb
        y = y + vy * tb
        r = np.hypot(x, y)
        r_out[bucket] = r
        r = np.maximum(r, np.finfo(float).tiny)
        vr_out[bucket] = (x * vx + y * vy) / r
        vt_out[bucket] = (x * vy - y * vx) / r

    r_out = np.minimum(r_out, r_cap)
    return (r_out, vr_out, vt_out) if return_state else r_out


def _vectorized_orbit_composite_two_leg(
    v1_cm, dv2_cm, t1_s, t2_s, host, rng, sigma_interp=None, r_birth_max_re=None
):
    """Two-leg composite-potential orbit integrator returning final |r| [cm].

    COMPAS stores, for each supernova, the recoil of the binary's centre of
    mass from that supernova alone, in the frame the binary moved in before it
    (``grb_io._match_sn_to_dco``).  The two recoils therefore add as vectors:

    - Leg 1 (SN1 -> SN2, ``t1_s``): the binary starts at its equilibrium birth
      radius with the progenitor's Jeans velocity (when ``sigma_interp`` is
      given) plus an isotropic SN1 recoil of magnitude ``v1_cm``.  The leg is
      short (median ~1 Myr) and integrated in full, without a phase cap.
    - Leg 2 (SN2 -> merger, ``t2_s``): the binary keeps the position and
      velocity it reached at SN2 and gains an isotropic SN2 recoil of magnitude
      ``dv2_cm``, then moves with the same bound/unbound, phase-cap and
      ballistic-coast treatment as the single-leg path.

    The angle between the two recoils is drawn isotropically: the supernova
    table has no common frame for them.

    The pre-SN1 interval is deliberately not integrated: before the first
    supernova the binary is an ordinary star sitting in equilibrium, so its
    position at SN1 is statistically a fresh draw from the birth-radius
    distribution, which is exactly ``r0``.
    """
    a = host.a
    r_cap = _R_CAP_FACTOR * a

    v1 = np.asarray(v1_cm, dtype=float)
    dv2 = np.asarray(dv2_cm, dtype=float)
    t1 = np.asarray(t1_s, dtype=float)
    t2 = np.asarray(t2_s, dtype=float)
    N = dv2.size
    if N == 0:
        return np.zeros(0)

    # Birth radii trace the stellar light regardless of the halo.
    r0 = hernquist_birth_radius(a, rng=rng, size=N, r_max_re=r_birth_max_re)

    # Leg-1 launch velocity, r-hat = z-hat without loss of generality.
    kv = rng.standard_normal((N, 3))
    kv /= np.linalg.norm(kv, axis=1, keepdims=True)
    v_vec = kv * v1[:, None]
    if sigma_interp is not None:
        sig = np.asarray(sigma_interp(r0), dtype=float)
        v_vec = v_vec + rng.standard_normal((N, 3)) * sig[:, None]

    # State at SN2.  A null first leg leaves the launch state untouched.
    r1 = r0.copy()
    vr1 = v_vec[:, 2].copy()
    vt1 = np.hypot(v_vec[:, 0], v_vec[:, 1])
    leg1 = t1 > 0
    if leg1.any():
        j = np.where(leg1)[0]
        r1[j], vr1[j], vt1[j] = _advance_planar_composite(
            r0[j], vr1[j], vt1[j], t1[j], host, rng, phase_cap=False, return_state=True
        )

    # SN2 recoil on the local (radial, in-plane tangential, out-of-plane) axes.
    kv2 = rng.standard_normal((N, 3))
    kv2 /= np.linalg.norm(kv2, axis=1, keepdims=True)
    dv = kv2 * dv2[:, None]
    vr2 = vr1 + dv[:, 0]
    vt2 = np.hypot(vt1 + dv[:, 1], dv[:, 2])

    r_final = r1.copy()
    leg2 = t2 > 0
    if leg2.any():
        j = np.where(leg2)[0]
        r_final[j] = _advance_planar_composite(
            r1[j], vr2[j], vt2[j], t2[j], host, rng, phase_cap=True
        )

    return np.where(np.isfinite(r_final), np.minimum(r_final, r_cap), r_cap)


def post_sn2_speed(v1_kms, dv2_kms, rng=None):
    """Systemic speed after the second supernova [km/s]: ``|v1 + dv2|``.

    The two recoils are added at an isotropic relative angle, as in the two-leg
    integrator.  One draw per system; defaults to ``default_rng(42)``.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    v1 = np.asarray(v1_kms, dtype=float)
    dv2 = np.asarray(dv2_kms, dtype=float)
    mu = rng.uniform(-1.0, 1.0, size=v1.shape)
    return np.sqrt(np.maximum(v1 * v1 + dv2 * dv2 + 2.0 * mu * v1 * dv2, 0.0))


# Cache of (HostPotential, sigma interpolant) keyed by the physical inputs, so
# the Jeans integral and SMHM inversion run once per distinct host per session.
_HOST_POTENTIAL_CACHE: dict = {}


def _host_potential_and_sigma(M_gal, R_e, z, with_halo, with_dispersion):
    """Return a cached ``(HostPotential, sigma_interp)`` for one host."""
    key = (
        float(M_gal),
        float(R_e),
        None if z is None else float(z),
        bool(with_halo),
        bool(with_dispersion),
    )
    cached = _HOST_POTENTIAL_CACHE.get(key)
    if cached is not None:
        return cached
    host = make_host_potential(M_gal, R_e, z=z, with_halo=with_halo)
    sigma_interp = _sigma_r_interpolator(host) if with_dispersion else None
    _HOST_POTENTIAL_CACHE[key] = (host, sigma_interp)
    return host, sigma_interp


def compute_offsets_population(
    v_sys_km,
    t_delay_myr,
    weights=None,
    M_gal=DEFAULT_M_GAL,
    R_e=DEFAULT_R_E,
    rng=None,
    with_halo=True,
    with_dispersion=None,
    halo_z=None,
    v_sys_1_km=None,
    t_leg1_myr=None,
    r_birth_max_re=None,
):
    """Projected host offsets [kpc] for a population of merging binaries.

    Every system is launched from a Hernquist birth radius and integrated with
    velocity-Verlet through one host potential, then projected along one
    isotropic sightline.

    Parameters
    ----------
    v_sys_km, t_delay_myr : array-like
        Systemic velocity [km/s] and drift time [Myr].  Rows that are NaN or
        non-positive are dropped.  With the two-leg inputs these are the
        recoil from SN2 alone and the inspiral time.
    weights : array-like, optional
        STROOPWAFEL weights aligned with the inputs; defaults to ones.
    M_gal, R_e : float
        Host stellar mass [g] and projected effective radius [cm].
    rng : np.random.Generator, optional
        Defaults to ``default_rng(42)``.
    with_halo : bool, optional
        Add an NFW halo sized from ``M_gal`` (Behroozi+ 2013 SMHM, Dutton and
        Maccio 2014 concentration).  False gives the stellar-only potential.
    with_dispersion : bool or None, optional
        Add the progenitor's pre-kick velocity from the Jeans dispersion of
        the potential.  ``None`` follows ``with_halo``.
    halo_z : float or None, optional
        Redshift at which the halo is built; ``None`` uses ``HALO_FIDUCIAL_Z``.
    v_sys_1_km, t_leg1_myr : array-like or None, optional
        SN1 recoil [km/s] and the SN1-to-SN2 baseline [Myr].  When both are
        given the orbit is integrated in two legs and the recoils add as vectors.
    r_birth_max_re : float or None, optional
        Truncate the birth profile at this many effective radii.

    Returns
    -------
    dict with ``offsets_kpc``, ``indices`` (into the inputs) and
    ``weights``, one entry per valid row.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    v_sys_km = np.asarray(v_sys_km, dtype=float)
    t_delay_myr = np.asarray(t_delay_myr, dtype=float)

    two_leg = v_sys_1_km is not None and t_leg1_myr is not None
    if two_leg:
        v_sys_1_km = np.asarray(v_sys_1_km, dtype=float)
        t_leg1_myr = np.asarray(t_leg1_myr, dtype=float)

    valid = np.isfinite(v_sys_km) & np.isfinite(t_delay_myr) & (v_sys_km > 0) & (t_delay_myr > 0)
    if two_leg:
        valid &= (
            np.isfinite(v_sys_1_km)
            & np.isfinite(t_leg1_myr)
            & (v_sys_1_km >= 0)
            & (t_leg1_myr >= 0)
        )
    valid_idx = np.where(valid)[0]

    if weights is not None:
        w_valid = np.asarray(weights, dtype=float)[valid_idx]
    else:
        w_valid = np.ones(len(valid_idx))

    if len(valid_idx) == 0:
        return {"offsets_kpc": np.zeros(0), "indices": valid_idx, "weights": w_valid}

    v_cm = v_sys_km[valid_idx] * KM_CM
    t_s = t_delay_myr[valid_idx] * MYR_S

    if with_dispersion is None:
        with_dispersion = with_halo
    host, sigma_interp = _host_potential_and_sigma(M_gal, R_e, halo_z, with_halo, with_dispersion)
    if two_leg:
        r_3d = _vectorized_orbit_composite_two_leg(
            v_sys_1_km[valid_idx] * KM_CM,
            v_cm,
            t_leg1_myr[valid_idx] * MYR_S,
            t_s,
            host,
            rng,
            sigma_interp=sigma_interp,
            r_birth_max_re=r_birth_max_re,
        )
    else:
        r_3d = _vectorized_orbit_composite(
            v_cm, t_s, host, rng, sigma_interp=sigma_interp, r_birth_max_re=r_birth_max_re
        )

    # One isotropic viewing angle per system, so each offset is a genuine
    # projection realization (Bloom+ 1999): mu ~ U(-1, 1), R_off = r sqrt(1-mu^2).
    # A per-system median over several draws would give the distribution of a
    # median rather than of a projected offset, which is not what the observed
    # single-sightline offsets are.
    mu = rng.uniform(-1, 1, size=len(valid_idx))
    offsets = r_3d * np.sqrt(np.maximum(0.0, 1.0 - mu * mu)) / KPC_CM

    return {"offsets_kpc": offsets, "indices": valid_idx, "weights": w_valid}


def compute_offsets_mixed_hosts(
    v_sys_km,
    t_delay_myr,
    weights=None,
    host_models=None,
    rng=None,
    with_halo=True,
    with_dispersion=None,
    halo_z=None,
    v_sys_1_km=None,
    t_leg1_myr=None,
    r_birth_max_re=None,
    t_host_myr=None,
    t_sf_max=SF_HOST_TRANSITION_T_MYR,
    n_orbits=1,
):
    """Compute offsets for a population using a mixture of host galaxy types.

    Every valid binary is flown through every host potential; nothing is
    subsampled.

    The fiducial science path (``with_halo=True``) adds an NFW dark-matter
    halo to each host and integrates with symplectic velocity-Verlet; pass
    ``with_halo=False`` for the stellar-only Hernquist edge of the Section 5
    model band.

    Parameters
    ----------
    host_models : dict, optional
        Keys are host names, values are dicts with ``M_gal``, ``R_e``,
        and ``weight`` (mixture fraction, should sum to 1).
        Defaults to ``HOST_MODELS``.
    n_orbits : int, optional
        Independent orbits (birth radius, kick directions, sightline) drawn per
        binary and host, each carrying ``1 / n_orbits`` of the weight.  Every
        valid binary is always used; small classes need more than one orbit
        each to bring the Monte Carlo noise down (``orbits_per_system``).
    rng : np.random.Generator, optional
    with_halo, with_dispersion, halo_z :
        Composite-potential controls forwarded to
        ``compute_offsets_population``.
    v_sys_1_km, t_leg1_myr : array-like or None, optional
        Two-leg kinematic inputs (SN1 recoil [km/s] and SN1-to-SN2
        baseline [Myr]).  When both are given the offsets are computed with the
        two-leg composite integrator: ``v_sys_km`` / ``t_delay_myr`` are then
        the SN2 recoil and inspiral time.
    t_host_myr : array-like or None, optional
        Delay time [Myr] used to route each system to a host type.  ``None``
        (default) gives every system the static ``HOST_MODELS`` mixture
        fractions.  Supplying it switches to the delay-time routing of
        ``host_weight_by_delay``, so a binary merging within *t_sf_max* is
        weighted into the star-forming templates and a later one into the
        elliptical.  This is the full delay time from ZAMS, not the two-leg
        drift baseline that ``t_delay_myr`` carries in two-leg mode.
    t_sf_max : float, optional
        Star-forming / elliptical boundary [Myr] for that routing.

    Returns
    -------
    dict with keys:
        'per_host' : {name: compute_offsets_population result}
        'mixed_offsets' : combined offset array [kpc]
        'mixed_offsets_re' : the same offsets divided by the effective radius
            of the host template each one was integrated in (host-normalised)
        'mixed_weights' : combined weight array (including host mixture)
        'mixed_systems' : row of the input each entry belongs to
    """
    if host_models is None:
        host_models = HOST_MODELS
    if rng is None:
        rng = np.random.default_rng(42)

    v = np.asarray(v_sys_km, dtype=float)
    t = np.asarray(t_delay_myr, dtype=float)
    valid = np.isfinite(v) & np.isfinite(t) & (v > 0) & (t > 0)

    two_leg = v_sys_1_km is not None and t_leg1_myr is not None
    if two_leg:
        v1 = np.asarray(v_sys_1_km, dtype=float)
        tl1 = np.asarray(t_leg1_myr, dtype=float)
        valid &= np.isfinite(v1) & np.isfinite(tl1) & (v1 >= 0) & (tl1 >= 0)

    if t_host_myr is not None:
        t_host = np.asarray(t_host_myr, dtype=float)
        valid &= np.isfinite(t_host) & (t_host > 0)

    valid_idx = np.where(valid)[0]
    if weights is not None:
        w_valid = np.asarray(weights, dtype=float)[valid_idx]
    else:
        w_valid = np.ones(len(valid_idx))

    # Repeating the index keeps every column of a binary together.
    if n_orbits < 1:
        raise ValueError(f"n_orbits must be at least 1, got {n_orbits}")
    valid_idx = np.repeat(valid_idx, n_orbits)
    w_valid = np.repeat(w_valid, n_orbits) / n_orbits

    leg_kw = {}
    if two_leg:
        leg_kw = {"v_sys_1_km": v1[valid_idx], "t_leg1_myr": tl1[valid_idx]}

    # Either every system carries the same host mixture fractions, or its own
    # delay time decides which templates it can be in.  Both are applied as
    # weights on the same set of integrated orbits, so the routing costs no
    # extra integration and adds no draw of its own.
    if t_host_myr is None:
        host_w = {name: hp["weight"] for name, hp in host_models.items()}
    else:
        host_w = host_weight_by_delay(t_host[valid_idx], host_models=host_models, t_sf_max=t_sf_max)

    per_host = {}
    all_off, all_off_re, all_w, all_sys = [], [], [], []
    for name, hp in host_models.items():
        res = compute_offsets_population(
            v[valid_idx],
            t[valid_idx],
            weights=w_valid,
            M_gal=hp["M_gal"],
            R_e=hp["R_e"],
            rng=rng,
            with_halo=with_halo,
            with_dispersion=with_dispersion,
            halo_z=halo_z,
            r_birth_max_re=r_birth_max_re,
            **leg_kw,
        )
        per_host[name] = res
        all_off.append(res["offsets_kpc"])
        all_off_re.append(res["offsets_kpc"] / (hp["R_e"] / KPC_CM))
        w_host = host_w[name]
        if np.ndim(w_host):
            w_host = w_host[res["indices"]]
        all_w.append(res["weights"] * w_host)
        all_sys.append(valid_idx[res["indices"]])

    return {
        "per_host": per_host,
        "mixed_offsets": np.concatenate(all_off),
        "mixed_offsets_re": np.concatenate(all_off_re),
        "mixed_weights": np.concatenate(all_w),
        "mixed_systems": np.concatenate(all_sys),
    }


ORBITS_PER_CLASS_MIN = 100_000
"""Fewest orbits per host a class is drawn with.  CODE HEURISTIC: it brings the
orbit noise of a class median to about 0.06 kpc or less."""


def orbits_per_system(n_systems):
    """Orbits per binary that give a class at least ``ORBITS_PER_CLASS_MIN`` per host."""
    if n_systems < 1:
        raise ValueError("the class is empty")
    return int(np.ceil(ORBITS_PER_CLASS_MIN / n_systems))


def bootstrap_median_error(offsets, weights, systems, n_boot=200, rng=None):
    """Standard error of a weighted median from the finite number of binaries.

    Poisson bootstrap over binaries: each gets one Poisson(1) count per draw,
    shared by all its orbits and hosts, because those are not independent
    samples of the population.  Defaults to ``default_rng(42)``.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    order = np.argsort(offsets)
    x, w = np.asarray(offsets)[order], np.asarray(weights)[order]
    unique, member = np.unique(np.asarray(systems)[order], return_inverse=True)
    medians = np.empty(n_boot)
    for k in range(n_boot):
        c = np.cumsum(w * rng.poisson(1.0, unique.size)[member])
        medians[k] = x[np.searchsorted(c, 0.5 * c[-1])]
    return float(np.std(medians, ddof=1))


def host_weight_by_delay(t_delay_myr, host_models=None, t_sf_max=SF_HOST_TRANSITION_T_MYR):
    """Host membership probability per system, from its delay time.

    A probability rather than one random assignment: a binary merging before *t_sf_max* is in a star-forming host, split
    between the two SF templates by ``SF_DISK_FRAC_OF_SF_HOSTS``, and one
    merging later is in an elliptical.  Returning the probability lets
    ``compute_offsets_mixed_hosts`` reweight orbits it has already integrated
    in every host, so the routing carries no Monte-Carlo noise of its own and
    the comparison against the static mixture moves one variable.

    Returns
    -------
    dict {host name: array of P(host | t_delay)}, summing to one per system.
    """
    if host_models is None:
        host_models = HOST_MODELS
    if set(host_models) != {"SF_disk", "SF_massive", "Elliptical"}:
        raise ValueError(
            "delay-time routing is defined for the SF_disk / SF_massive / "
            f"Elliptical templates; got {sorted(host_models)}"
        )
    sf = np.asarray(t_delay_myr, dtype=float) < t_sf_max
    return {
        "SF_disk": sf * SF_DISK_FRAC_OF_SF_HOSTS,
        "SF_massive": sf * (1.0 - SF_DISK_FRAC_OF_SF_HOSTS),
        "Elliptical": (~sf).astype(float),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Analytic upper bounds on the kick-driven displacement
# ═══════════════════════════════════════════════════════════════════════════
# Mandel, Salafia, Levan & Disberg (2026), ApJL 999, L29 (arXiv:2512.12018).
# A binary neutron star's systemic kick is capped near its orbital speed before
# the second supernova, and the gravitational-wave delay falls as the eighth
# power of that speed, so the distance travelled falls as v^-7 once the kick
# exceeds the escape speed (their Eq. 3, ~1.3 Msun components).  Eq. 4 maps
# the escape speed to host stellar mass; 5 Mpc is its low-mass ceiling.
MANDEL26_D_MAX_KPC = 5000.0
MANDEL26_HOST_D_KPC = 17.0
MANDEL26_HOST_MSTAR_PIVOT_MSUN = 1e11
MANDEL26_HOST_MSTAR_MIN_MSUN = 4e9


def mandel26_max_offset_kpc(M_star_msun):
    """Largest kick-driven offset from a host of stellar mass ``M_star`` [kpc].

    Mandel et al. (2026), Eq. 4: ``17 kpc * (M_star / 1e11 Msun)^(-7/4)`` above
    ``4e9 Msun`` and 5 Mpc below, from Eq. 3 with the escape speed scaled to
    the solar neighbourhood by ``v_esc ~ M_star^(1/4)``.  It bounds the
    distance travelled after the kick and says nothing about where the binary
    was born.
    """
    m = np.asarray(M_star_msun, dtype=float)
    bound = MANDEL26_HOST_D_KPC * (m / MANDEL26_HOST_MSTAR_PIVOT_MSUN) ** -1.75
    return np.where(m > MANDEL26_HOST_MSTAR_MIN_MSUN, bound, MANDEL26_D_MAX_KPC)


# ═══════════════════════════════════════════════════════════════════════════
# CDF helper
# ═══════════════════════════════════════════════════════════════════════════
def weighted_offset_cdf(offsets, weights):
    """Build a weighted CDF from offset and weight arrays.

    Returns
    -------
    sorted_offsets : array
        Sorted offset values.
    cdf : array
        Cumulative probability (0 to 1).
    """
    ok = np.isfinite(offsets) & (offsets > 0) & np.isfinite(weights)
    if ok.sum() < 2:
        return np.array([0.0]), np.array([0.0])

    o = offsets[ok]
    w = weights[ok]
    order = np.argsort(o)
    o_sorted = o[order]
    w_sorted = w[order]
    cdf = np.cumsum(w_sorted)
    cdf /= cdf[-1]
    return o_sorted, cdf


# Number of Rice realizations and the seed used for them.  500 is the Fong
# et al. (2022) Sec. 6.2 choice; the seed is fixed so a figure regenerates
# identically (42 and 43 are reserved for the NS-mass remap helpers).
RICE_N_SAMPLES = 500
RICE_SEED = 44


def rice_resample_offsets(offsets, errors, n_samples=RICE_N_SAMPLES, rng=None):
    """Resample projected offsets from their Rice measurement distributions.

    A projected offset is the length of a 2D vector whose two components each
    carry Gaussian astrometric error, so its measurement distribution is Rice
    rather than Gaussian: positive definite, and pushed away from zero when the
    uncertainty is comparable to the offset.  Fong et al. (2022) Sec. 6.2 draw
    500 realizations from it, in the form of Blanchard et al. (2016) Eq. 2,
    and report a sampled median of 9.82 kpc against an observed 7.92 kpc, the
    shift being driven by the 15 bursts whose uncertainty exceeds their offset.

    Sampling uses the defining construction, ``hypot`` of two normals with means
    ``(offset, 0)`` and common width ``error``, rather than ``scipy.stats.rice``,
    so no per-burst shape parameter has to be formed and ``error = 0`` degrades
    gracefully to the measured value.

    Returns
    -------
    array, shape (n_samples, len(offsets))
        One row per realization.
    """
    offsets = np.asarray(offsets, dtype=float)
    errors = np.asarray(errors, dtype=float)
    if offsets.shape != errors.shape:
        raise ValueError(
            f"offsets and errors must have the same shape, got {offsets.shape} and {errors.shape}"
        )
    if np.any(errors < 0):
        raise ValueError("offset uncertainties must be non-negative")

    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(RICE_SEED if rng is None else rng)

    shape = (int(n_samples), offsets.size)
    along = offsets + errors * rng.standard_normal(shape)
    across = errors * rng.standard_normal(shape)
    return np.hypot(along, across)


# ═══════════════════════════════════════════════════════════════════════════
# One-sample Anderson-Darling goodness-of-fit against a weighted model CDF
# ═══════════════════════════════════════════════════════════════════════════
# The STROOPWAFEL model sample outnumbers the observed offset samples by a
# factor of order 1000, so a model-vs-data comparison is a one-sample
# goodness-of-fit problem, not a two-sample one.  The one-sample Anderson
# -Darling statistic (Anderson & Darling 1954) against a reference CDF has a
# null distribution that depends only on the observed sample size N, so it can
# be calibrated exactly by Monte Carlo: under the null the probability-integral
# transform u = F_model(x) is uniform on (0, 1), and the null statistic is the
# same functional of sorted uniforms.  This avoids the effective-sample-size
# substitution into the Scholz & Stephens variance that the two-sample weighted
# test needs, and it returns p-values across the whole range rather than only
# the tabulated [0.001, 0.25].
_AD_GOF_EPS = 1e-12
_AD_GOF_NULL_SEED = 20260812
_AD_GOF_N_NULL_DEFAULT = 20000
_AD_GOF_NULL_CACHE: dict = {}


def _ad_gof_statistic_from_u(u_sorted):
    """One-sample AD statistic from PIT values ``u`` sorted ascending.

    ``u`` may be 1-D (one sample) or 2-D ``(n_samples, N)`` (each row a
    sample); the statistic is computed along the last axis.
    """
    u = np.asarray(u_sorted, dtype=float)
    n = u.shape[-1]
    u = np.clip(u, _AD_GOF_EPS, 1.0 - _AD_GOF_EPS)
    i = np.arange(1, n + 1)
    terms = (2 * i - 1) * (np.log(u) + np.log(1.0 - u[..., ::-1]))
    return -n - terms.sum(axis=-1) / n


def _ad_gof_null(n, n_null=_AD_GOF_N_NULL_DEFAULT):
    """Sorted Monte Carlo null distribution of the one-sample AD statistic.

    Distribution-free in ``n``, so cached per ``(n, n_null)`` and reused across
    every model and every Rice realization at that sample size.
    """
    key = (int(n), int(n_null))
    cached = _AD_GOF_NULL_CACHE.get(key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(_AD_GOF_NULL_SEED)
    u = np.sort(rng.random((int(n_null), int(n))), axis=1)
    null = np.sort(_ad_gof_statistic_from_u(u))
    _AD_GOF_NULL_CACHE[key] = null
    return null


def ad_gof_weighted(model_offsets, obs, weights=None, n_null=_AD_GOF_N_NULL_DEFAULT):
    """Monte-Carlo-calibrated one-sample AD goodness-of-fit p-value.

    Tests whether the observed offsets ``obs`` are consistent with being drawn
    from the weighted model offset distribution ``model_offsets`` (weights
    ``weights``).  The model CDF is the weighted empirical CDF; ``obs`` is
    transformed through it and scored with the one-sample AD statistic, whose
    null is obtained by Monte Carlo from sorted uniforms of the same size.

    Returns
    -------
    (A2, p) : tuple of float
        AD statistic and p-value ``p = (1 + #{null >= A2}) / (1 + n_null)``.
        Larger ``A2`` (smaller ``p``) means the model is less consistent with
        the data.  Both NaN if fewer than two finite observed points, or if the
        model has no positive-weight finite support.
    """
    x_model = np.asarray(model_offsets, dtype=float)
    w_model = np.ones_like(x_model) if weights is None else np.asarray(weights, dtype=float)
    ok_m = np.isfinite(x_model) & np.isfinite(w_model) & (w_model >= 0) & (x_model > 0)
    x_model, w_model = x_model[ok_m], w_model[ok_m]

    obs = np.asarray(obs, dtype=float)
    obs = np.sort(obs[np.isfinite(obs) & (obs > 0)])
    n = obs.size
    if n < 2 or x_model.size < 2 or w_model.sum() <= 0:
        return float("nan"), float("nan")

    # A stable sort is linear on the presorted model of classical_sgrb_ad_pvalues.
    order = np.argsort(x_model, kind="stable")
    xs = x_model[order]
    cw = np.cumsum(w_model[order])
    cw /= cw[-1]
    idx = np.searchsorted(xs, obs, side="right")
    u = np.where(idx > 0, cw[np.clip(idx - 1, 0, None)], 0.0)

    A2 = float(_ad_gof_statistic_from_u(u))
    null = _ad_gof_null(n, n_null)
    p = (1 + int(np.count_nonzero(null >= A2))) / (1 + null.size)
    return A2, float(p)


# ═══════════════════════════════════════════════════════════════════════════
# Angular to physical offset conversion
# ═══════════════════════════════════════════════════════════════════════════
# Published offset catalogues quote kpc under whatever cosmology their authors
# adopted, which is not the project's (``grb_constants.COSMOLOGY``).  Rescaling
# them keeps the observed samples on the same distance scale as the model, at
# the cost of no longer matching the source table verbatim; the published
# columns are kept alongside as the literature anchors.

# Both observed offset catalogs used below adopt H0 = 69.6 km/s/Mpc and
# Omega_m = 0.286, flat: Fong et al. (2022) Sec. 1 cite Bennett et al. (2014,
# ApJ 794, 135, the 1 percent concordance H0), and Skobe et al. (2026) Sec. 4.1
# cite Hinshaw et al. (2013) and Bennett et al. (2014).  Built explicitly
# because astropy's WMAP9 instance carries slightly different parameters.
CATALOG_COSMOLOGY = FlatLambdaCDM(H0=69.6, Om0=0.286)


def kpc_per_arcsec(z, cosmology=COSMOLOGY):
    """Proper transverse scale [kpc per arcsec] at redshift ``z``.

    Defaults to the project cosmology.  Accepts a scalar or an array.
    """
    scale = cosmology.kpc_proper_per_arcmin(np.asarray(z, dtype=float)).value / 60.0
    return scale if np.ndim(z) else float(scale)


def _cosmology_correction(z):
    """Ratio of transverse scales, project cosmology over the catalogs' own.

    Applied multiplicatively to the published kpc offsets rather than
    reconverting from an angular column, because the published values do not
    all follow from a Hubble-law distance.  Seven of the nine kilonova events
    reproduce to better than 0.2 percent as ``theta * kpc_per_arcsec(z)``, but
    the two lowest-redshift ones do not (170817A 2.086 against 2.125 published,
    230307A 37.95 against 38.90): at z of 0.01 to 0.07 the host distance
    carries direct measurements and peculiar-velocity corrections that a
    redshift-only inference discards.  Rescaling by the ratio keeps that
    information and changes only the cosmological parameters.
    """
    return kpc_per_arcsec(z) / kpc_per_arcsec(z, cosmology=CATALOG_COSMOLOGY)


# ═══════════════════════════════════════════════════════════════════════════
# Fong et al. (2022) BRIGHT short-GRB offset catalog
# ═══════════════════════════════════════════════════════════════════════════
# Fong et al. (2022) ApJ 940, 56 (arXiv:2206.01763) Table 4: projected
# galactocentric offsets for the 90-burst BRIGHT census of Swift short GRBs.
# Section 5 compares against this rather than the Fong & Berger (2013) sample
# above, which it supersedes: 83 bursts against 22, XRT-localized as well as
# sub-arcsecond, and a median offset 2 to 3 kpc larger (Fong et al. 2022
# Sec. 6.2).  It is also the astrometric source for the kilonova-selected
# offsets further down (Skobe et al. 2026 Sec. 4.1 take their angular and
# physical columns from this table), so both panels of the Section 5 figure
# share one astrometric system and one cosmology by construction.
#
# Note that this is *not* the sample Skobe et al. compare against: their own
# classical-sGRB curve is Palmese et al. (2017) and their long-GRB curve is
# Lyman et al. (2017).  BRIGHT is the larger and more homogeneous catalog and
# it postdates both, which is why it is used here.
#
# The one Table 4 entry omitted is GRB 081226A, an upper limit (< 4.06 kpc)
# rather than a measurement; an Anderson-Darling test has no natural way to
# carry a censored point.  Redshifts are the Table 4 values; eleven bursts have
# no redshift and Fong et al. compute their physical offsets at an assumed
# z = 1, which is reproduced here so the cosmology rescaling below is defined
# for every burst.  (Their Sec. 6.2 text says 13 such bursts, but Table 4 lists
# 12 blank redshifts, one of which is the censored 081226A.)

FONG22_SGRB_NAMES = (
    "050509B",
    "050709",
    "050724",
    "050813",
    "051210",
    "051221A",
    "060121",
    "060313",
    "060614",
    "060801",
    "061006",
    "061210",
    "070429B",
    "070707",
    "070714B",
    "070724",
    "070729",
    "070809",
    "071227",
    "080123",
    "080503",
    "080905",
    "090305",
    "090426",
    "090510",
    "090515",
    "091109",
    "100117A",
    "100206",
    "100625A",
    "101219",
    "101224",
    "111117",
    "120305",
    "120804",
    "121226A",
    "130515A",
    "130603B",
    "130716A",
    "130822A",
    "130912A",
    "131004A",
    "140129B",
    "140622A",
    "140903A",
    "140930B",
    "141212A",
    "150101B",
    "150120A",
    "150424A",
    "150728A",
    "150831A",
    "151229A",
    "160303A",
    "160408A",
    "160411A",
    "160525B",
    "160601A",
    "160624A",
    "160821B",
    "161001A",
    "161104A",
    "170127B",
    "170428A",
    "170728A",
    "170728B",
    "180418A",
    "180618A",
    "180727A",
    "180805B",
    "181123B",
    "191031D",
    "200219A",
    "200411A",
    "200522A",
    "200907B",
    "201221D",
    "210323A",
    "210726A",
    "210919A",
    "211023B",
    "211106A",
    "211211A",
)

# Bursts without a measured redshift; Fong et al. (2022) Table 4 note a
# assumes z = 1 for their physical offsets.  These 11 events are every
# entry in the code's 83-event offset sample whose Table 4 redshift column
# is "...".  Table 4 has 12 such entries in total; the 12th is 081226A,
# which carries only an offset upper limit and is deliberately excluded
# from `FONG22_SGRB_NAMES` (see the loader docstring and CLAUDE.md).  Note
# that Fong+ 2022 Sec. 6.2 text says "13 events with an assumed z = 1",
# which is an internal off-by-one against Table 4; the constant here
# tracks the authoritative Table 4 data, not the text summary.
FONG22_SGRB_ASSUMED_Z1 = (
    "060121",
    "060313",
    "070707",
    "080503",
    "090305",
    "091109",
    "130912A",
    "150424A",
    "160525B",
    "160601A",
    "211106A",
)

FONG22_SGRB_REDSHIFTS = np.array(
    [
        0.2248,
        0.1607,
        0.254,
        0.719,
        2.58,
        0.5464,
        1.0,
        1.0,
        0.125,
        1.131,
        0.461,
        0.4095,
        0.902,
        1.0,
        0.923,
        0.457,
        0.52,
        0.473,
        0.381,
        0.495,
        1.0,
        0.1218,
        1.0,
        2.609,
        0.903,
        0.403,
        1.0,
        0.914,
        0.407,
        0.452,
        0.718,
        0.454,
        2.211,
        0.225,
        0.74,
        1.37,
        0.8,
        0.3568,
        2.2,
        0.154,
        1.0,
        0.717,
        0.43,
        0.959,
        0.351,
        1.465,
        0.596,
        0.134,
        0.46,
        1.0,
        0.461,
        1.09,
        0.63,
        1.01,
        1.9,
        0.82,
        1.0,
        1.0,
        0.4842,
        0.1619,
        0.67,
        0.793,
        2.28,
        0.453,
        1.493,
        0.62,
        1.56,
        0.52,
        1.95,
        0.6612,
        1.754,
        1.93,
        0.48,
        1.93,
        0.5536,
        0.56,
        1.055,
        0.733,
        0.2244,
        0.2415,
        0.862,
        1.0,
        0.0763,
    ]
)

# Redshift at which the fiducial dark-matter halo is built for the Section 5
# offset model: the median measured redshift of the classical comparison
# sample, dropping the bursts Fong et al. 2022 place at an assumed z = 1.
_FONG22_MEASURED_Z = ~np.isin(np.asarray(FONG22_SGRB_NAMES), np.asarray(FONG22_SGRB_ASSUMED_Z1))
HALO_FIDUCIAL_Z = float(np.median(FONG22_SGRB_REDSHIFTS[_FONG22_MEASURED_Z]))

FONG22_SGRB_OFFSETS_KPC_WMAP9 = np.array(
    [
        55.19,
        3.76,
        2.74,
        43.57,
        29.08,
        2.08,
        0.97,
        2.60,
        0.70,
        10.25,
        1.39,
        15.51,
        6.00,
        3.25,
        12.33,
        5.52,
        19.72,
        34.11,
        14.74,
        53.63,
        7.31,
        18.30,
        3.49,
        0.49,
        10.51,
        76.19,
        4.22,
        1.35,
        25.28,
        2.63,
        5.48,
        12.75,
        10.52,
        18.09,
        2.30,
        2.31,
        61.22,
        5.40,
        33.08,
        60.09,
        3.90,
        0.80,
        1.76,
        32.95,
        0.90,
        9.62,
        18.75,
        7.36,
        4.77,
        3.41,
        7.52,
        12.21,
        8.16,
        15.31,
        14.13,
        1.40,
        8.61,
        1.38,
        9.63,
        15.74,
        18.54,
        1.66,
        10.37,
        7.72,
        32.25,
        6.76,
        1.30,
        9.70,
        2.56,
        24.30,
        5.08,
        13.08,
        8.30,
        41.98,
        0.93,
        2.41,
        29.35,
        5.89,
        12.26,
        51.05,
        3.84,
        0.79,
        7.92,
    ]
)

# Symmetric 1-sigma from Table 4.  Fifteen bursts carry an uncertainty larger
# than the offset itself, almost all of them XRT-localized; Fong et al. handle
# that with Rice-distribution sampling (their Sec. 6.2), which is why the
# sampled median (9.82 kpc) sits above the observed one (7.92 kpc).  Section 5
# compares against the observed offsets, so it inherits the narrower value.
FONG22_SGRB_OFFSET_ERR_KPC_WMAP9 = np.array(
    [
        12.43,
        0.056,
        0.080,
        17.37,
        16.34,
        0.19,
        0.37,
        0.55,
        0.79,
        10.92,
        0.29,
        14.36,
        13.44,
        0.24,
        0.87,
        0.18,
        14.49,
        2.75,
        0.26,
        7.67,
        0.24,
        0.18,
        0.24,
        0.24,
        2.92,
        0.16,
        0.41,
        0.32,
        13.05,
        6.77,
        6.65,
        13.51,
        1.68,
        5.25,
        1.28,
        9.15,
        13.77,
        0.20,
        14.23,
        4.90,
        1.06,
        0.22,
        1.76,
        11.25,
        0.10,
        4.30,
        12.29,
        0.072,
        6.44,
        0.32,
        20.29,
        9.77,
        6.05,
        0.90,
        1.25,
        2.30,
        8.61,
        4.06,
        6.24,
        0.03,
        6.22,
        16.60,
        13.60,
        3.39,
        3.01,
        2.06,
        0.32,
        1.69,
        5.13,
        7.49,
        1.38,
        10.69,
        5.28,
        7.48,
        0.19,
        7.78,
        24.09,
        3.68,
        2.22,
        1.92,
        2.57,
        0.29,
        0.029,
    ]
)

# Host-association robustness, Fong et al. (2022) Table 2 and Sec. 4.3.  Every
# burst with a field galaxy at P_cc,min <= 0.2 is assigned a host, graded Gold
# (P_cc,min <= 0.02), Silver (0.02 to 0.10) or Bronze (0.10 to 0.20).  The grade
# matters for the offset distribution because it is not a neutral quality flag:
# Gold is biased toward sub-arcsecond localizations, brighter hosts and smaller
# offsets, and the Bronze median sits at 32 kpc against 4.9 kpc for Gold.  Fong
# et al. expect <= 2 / 10 / 20 percent of Gold / Silver / Bronze associations to
# be spurious, about 5.8 bursts overall.
#
# Listing the two less-robust grades rather than all 83 keeps the published
# groupings readable; GRBs 150424A and 161104A are Bronze by Fong et al.'s
# judgement rather than by threshold (both have P_cc,min = 0.06, which is
# nominally Silver), so the grades cannot be re-derived from P_cc alone.
FONG22_SGRB_SILVER = (
    "051210",
    "070729",
    "080503",
    "090515",
    "100625A",
    "101219",
    "111117",
    "120305",
    "130515A",
    "130822A",
    "131004A",
    "140930B",
    "150831A",
    "151229A",
    "160303A",
    "160624A",
    "160821B",
    "161001A",
    "170127B",
    "180805B",
    "191031D",
    "210726A",
)

FONG22_SGRB_BRONZE = (
    "050813",
    "080123",
    "091109",
    "130716A",
    "130912A",
    "140622A",
    "150424A",
    "160408A",
    "161104A",
    "170728A",
    "200411A",
    "201221D",
    "210919A",
)

FONG22_SGRB_SAMPLE_GRADE = tuple(
    "Silver" if n in FONG22_SGRB_SILVER else "Bronze" if n in FONG22_SGRB_BRONZE else "Gold"
    for n in FONG22_SGRB_NAMES
)


# Skobe et al. (2026) Sec. 2 count short bursts with extended emission as
# merger-driven LGRB-KNe rather than as classical sGRBs.  Three of them sit in
# the BRIGHT short-GRB catalog, so they are dropped here: they appear in
# OBSERVED_LGRB_KN_OFFSETS_KPC below, and comparing a model against both arrays
# would double-count them.  This is a deliberate departure from Skobe et al.,
# whose own classical curve is the general sGRB population and therefore
# retains them; at 3 of 83 mid-distribution events it shifts nothing
# measurable, and it keeps our two panels disjoint in taxonomy.  The
# kilonova-selected *short* bursts (130603B, 150101B, 160821B, 200522A) stay,
# because KN selection is a cut on kilonova detection rather than a partition
# of the sGRB population.
SGRB_RECLASSIFIED_AS_LGRB_KN = ("050709", "060614", "211211A")

_FONG22_IS_CLASSICAL = np.array([n not in SGRB_RECLASSIFIED_AS_LGRB_KN for n in FONG22_SGRB_NAMES])

# Fong et al. (2022) Sec. 1 adopt the same WMAP9 parameters Skobe et al. do, so
# the comparison array is rescaled onto the project cosmology the same way.
# Unlike the kilonova-selected samples, reconverting is not an option even in
# principle: Table 4 quotes no angular offset for the bursts whose position
# comes from the enhanced XRT localization.
_FONG22_CORR = _cosmology_correction(FONG22_SGRB_REDSHIFTS)

OBSERVED_SGRB_OFFSETS_CLASSICAL_KPC = (FONG22_SGRB_OFFSETS_KPC_WMAP9 * _FONG22_CORR)[
    _FONG22_IS_CLASSICAL
]
OBSERVED_SGRB_OFFSET_ERR_CLASSICAL_KPC = (FONG22_SGRB_OFFSET_ERR_KPC_WMAP9 * _FONG22_CORR)[
    _FONG22_IS_CLASSICAL
]

# Gold-only version of the same comparison, the conservative edge of the
# Section 5 band.  Fong et al. (2022) Sec. 6.2 read their Gold median of
# 4.92 kpc as "a minimum on the short GRB median offset", so a model that
# already sits at large offsets is hardest to reconcile with this curve.
_FONG22_IS_GOLD = np.array([g == "Gold" for g in FONG22_SGRB_SAMPLE_GRADE])
_FONG22_GOLD_CLASSICAL = _FONG22_IS_GOLD & _FONG22_IS_CLASSICAL

OBSERVED_SGRB_OFFSETS_GOLD_KPC = (FONG22_SGRB_OFFSETS_KPC_WMAP9 * _FONG22_CORR)[
    _FONG22_GOLD_CLASSICAL
]

# Host-normalised offsets, Fong et al. (2022) Table 4, last two columns: offset
# and 1-sigma in units of the host effective radius r_e, for the 34 bursts whose
# host has a Sersic fit (their Sec. 6.1; observed median 1.45 r_e, Sec. 6.2).
# Keyed by name because the column is blank for the other 49 bursts.  A ratio
# of two angles, so the cosmology rescaling above does not apply.
#
# Two limits on what this column can test.  It needs a resolved host, so it
# selects against the widely separated bursts: the physical-offset median of
# these bursts is below that of the full catalog.  And r_e depends on the fit:
# for the two bursts Skobe et al. (2026) refit in F160W it moves by a factor of
# two (130603B 0.71 here against 1.62, 160821B 4.24 against 2.41).
FONG22_SGRB_HOST_NORMALISED_RE = {
    "050509B": (2.59, 0.58),
    "050709": (2.00, 0.030),
    "050724": (0.67, 0.020),
    "051210": (5.65, 3.17),
    "051221A": (0.89, 0.083),
    "060121": (0.18, 0.069),
    "060313": (1.39, 0.30),
    "060614": (0.86, 0.97),
    "061006": (0.37, 0.077),
    "070429B": (1.17, 2.62),
    "070707": (1.11, 0.083),
    "070714B": (5.17, 0.37),
    "070724": (1.49, 0.048),
    "070809": (9.34, 0.75),
    "071227": (3.08, 0.055),
    "080503": (3.46, 0.12),
    "080905": (4.61, 0.044),
    "090305": (1.19, 0.083),
    "090426": (0.29, 0.14),
    "090510": (1.66, 0.46),
    "090515": (13.98, 0.03),
    "091109": (1.93, 0.19),
    "100117A": (0.61, 0.14),
    "130603B": (0.71, 0.027),
    "130912A": (1.41, 0.38),
    "131004A": (0.25, 0.068),
    "150101B": (0.78, 0.0076),
    "150424A": (1.5, 0.14),
    "160303A": (3.42, 0.2),
    "160624A": (2.37, 1.54),
    "160821B": (4.24, 0.008),
    "200522A": (0.24, 0.048),
    "211106A": (0.49, 0.18),
    "211211A": (3.20, 0.01),
}

_FONG22_HAS_RE = np.array([n in FONG22_SGRB_HOST_NORMALISED_RE for n in FONG22_SGRB_NAMES])


def _fong22_host_normalised(select, column):
    """Table 4 host-normalised column (0 offset, 1 sigma) for the selected bursts."""
    return np.array(
        [
            FONG22_SGRB_HOST_NORMALISED_RE[n][column]
            for n, keep in zip(FONG22_SGRB_NAMES, select & _FONG22_HAS_RE, strict=True)
            if keep
        ]
    )


# Same taxonomy as the physical arrays: the three bursts counted as LGRB-KNe
# are dropped, which leaves 31 of the 34.
OBSERVED_SGRB_OFFSETS_CLASSICAL_RE = _fong22_host_normalised(_FONG22_IS_CLASSICAL, 0)
OBSERVED_SGRB_OFFSET_ERR_CLASSICAL_RE = _fong22_host_normalised(_FONG22_IS_CLASSICAL, 1)
OBSERVED_SGRB_OFFSETS_GOLD_RE = _fong22_host_normalised(_FONG22_GOLD_CLASSICAL, 0)

# Physical offsets of the same 31 bursts, to quote the selection effect.
OBSERVED_SGRB_OFFSETS_CLASSICAL_WITH_RE_KPC = (FONG22_SGRB_OFFSETS_KPC_WMAP9 * _FONG22_CORR)[
    _FONG22_IS_CLASSICAL & _FONG22_HAS_RE
]

# ═══════════════════════════════════════════════════════════════════════════
# Kilonova-selected GRB host offsets
# ═══════════════════════════════════════════════════════════════════════════
# Skobe et al. (2026) arXiv:2604.06586 analyse the nine GRBs with robust
# kilonova associations at z < 0.6 and split them at a prompt duration of
# 2 s into five sGRB-KNe and four LGRB-KNe (their Sec. 2).  The redshifts
# and the published kpc columns below are their Table 2; the
# astrometry is Table 4 of Fong et al. (2022) ApJ 940, 56.
#
# The physical offsets are the primary comparison.  The host-normalised R/r50
# column is kept beside them for the Section 5 host-normalised figure, with
# three cautions: r50 is filter-dependent (it comes from the per-band GALFIT
# fit, so 160821B spans 1.77 to 2.41 across filters), the model side has only
# the three HOST_MODELS effective radii to divide by, and Skobe et al. find
# that single-Sersic fits overestimate R/r50 when the transient sits on a host
# subcomponent.
#
# Using Fong+ 2022 astrometry throughout keeps the KN samples internally
# consistent, at the cost of small offsets from the discovery-paper values
# this module used previously (050709 3.71 -> 3.76, 060614 0.73 -> 0.70,
# 130603B 5.21 -> 5.40, 211211A 7.91 -> 7.92).  The classical-sGRB anchor
# above is deliberately left on its own Fong & Berger (2013) astrometry.
#
# Two events sit in both a KN array and the classical sGRB anchor (050709 and
# 130603B).  That is intended and matches Skobe et al., whose classical
# comparison samples also contain them: the KN arrays are a selection on
# kilonova detection, not a disjoint partition of the sGRB population.
#
# GRB 191019A (Levan et al. 2023, Nat. Astron. 7, 976) is a candidate
# dynamical / AGN-disk lGRB-merger with a near-nuclear offset of
# 78 +/- 109 pc but no confirmed kilonova counterpart, so it is excluded.

OBSERVED_SGRB_KN_NAMES = ("200522A", "170817A", "130603B", "150101B", "160821B")
OBSERVED_SGRB_KN_REDSHIFTS = np.array([0.554, 0.0098, 0.356, 0.1341, 0.1613])

OBSERVED_LGRB_KN_NAMES = ("060614", "050709", "211211A", "230307A")
OBSERVED_LGRB_KN_REDSHIFTS = np.array([0.125, 0.161, 0.0762, 0.065])

# Skobe et al. (2026) Table 2 kpc columns, verbatim under their WMAP9
# conversion.  Literature anchors: the comparison arrays below put these on the
# project cosmology instead, which raises every offset by ~1 to 3 percent.
OBSERVED_SGRB_KN_OFFSETS_KPC_WMAP9 = np.array([0.93, 2.125, 5.40, 7.35, 15.74])
OBSERVED_LGRB_KN_OFFSETS_KPC_WMAP9 = np.array([0.70, 3.76, 7.92, 38.90])


# Skobe et al. (2026) Table 2, R/r50 in the filter their Fig. 2 adopts: F160W,
# except F814W for 050709 and F150W for 230307A.  Same order as the names.
OBSERVED_SGRB_KN_OFFSETS_R50 = np.array([0.26, 0.30, 1.62, 0.58, 2.41])
OBSERVED_LGRB_KN_OFFSETS_R50 = np.array([0.94, 1.91, 3.15, 13.20])

_SGRB_KN_CORR = _cosmology_correction(OBSERVED_SGRB_KN_REDSHIFTS)
_LGRB_KN_CORR = _cosmology_correction(OBSERVED_LGRB_KN_REDSHIFTS)

OBSERVED_SGRB_KN_OFFSETS_KPC = OBSERVED_SGRB_KN_OFFSETS_KPC_WMAP9 * _SGRB_KN_CORR
OBSERVED_LGRB_KN_OFFSETS_KPC = OBSERVED_LGRB_KN_OFFSETS_KPC_WMAP9 * _LGRB_KN_CORR


# ═══════════════════════════════════════════════════════════════════════════
# Classical-sGRB comparison band
# ═══════════════════════════════════════════════════════════════════════════


def classical_sgrb_offset_band(n_samples=RICE_N_SAMPLES, rng=None):
    """Bracket the classical-sGRB offset comparison by its two systematics.

    The observed BRIGHT offset distribution is not a single curve.  Two choices
    that Fong et al. (2022) make explicitly move its median by more than the
    sampling error does, and they move it in opposite directions:

    - restricting to the most robust host associations (Gold, ``P_cc,min <=
      0.02``) lowers the median from 7.9 to 4.9 kpc, because the tenuous
      associations are preferentially the widely separated ones;
    - folding in the astrometric uncertainties raises it to 9.8 kpc, because
      15 of the 83 bursts have an uncertainty exceeding their offset.

    Quoting a comparison against the middle curve alone hides both.  The band
    below is what Section 5 shades and what the reported p-value range spans.

    Returns
    -------
    dict
        ``gold`` and ``observed`` are 1D offset arrays; ``sampled`` is the
        ``(n_samples, N)`` Rice resampling of ``observed``.
    """
    return {
        "gold": OBSERVED_SGRB_OFFSETS_GOLD_KPC,
        "observed": OBSERVED_SGRB_OFFSETS_CLASSICAL_KPC,
        "sampled": rice_resample_offsets(
            OBSERVED_SGRB_OFFSETS_CLASSICAL_KPC,
            OBSERVED_SGRB_OFFSET_ERR_CLASSICAL_KPC,
            n_samples=n_samples,
            rng=rng,
        ),
    }


def classical_sgrb_ad_pvalues(model_offsets, model_weights=None, band=None):
    """Anderson-Darling p-values of a model offset sample against the band.

    Uses the Monte-Carlo-calibrated one-sample AD goodness-of-fit test
    (``ad_gof_weighted``): the model is the reference distribution and each
    classical-sGRB array is the observed sample tested against it.  The Rice
    entry is one test per realization rather than one test against the pooled
    draws (pooling would inflate the observed sample to ``n_samples x N`` and
    manufacture significance); ``p_sampled`` is the median over realizations and
    ``p_sampled_lo`` / ``p_sampled_hi`` its 16th and 84th percentiles.
    """
    if band is None:
        band = classical_sgrb_offset_band()

    # Sort the model once: it is tested against every Rice realisation.
    model_offsets = np.asarray(model_offsets, dtype=float)
    order = np.argsort(model_offsets, kind="stable")
    model_offsets = model_offsets[order]
    if model_weights is not None:
        model_weights = np.asarray(model_weights, dtype=float)[order]

    _, p_gold = ad_gof_weighted(model_offsets, band["gold"], weights=model_weights)
    _, p_obs = ad_gof_weighted(model_offsets, band["observed"], weights=model_weights)
    p_draws = np.array(
        [ad_gof_weighted(model_offsets, draw, weights=model_weights)[1] for draw in band["sampled"]]
    )
    lo, mid, hi = np.percentile(p_draws, [16, 50, 84])
    return {
        "p_gold": float(p_gold),
        "p_observed": float(p_obs),
        "p_sampled": float(mid),
        "p_sampled_lo": float(lo),
        "p_sampled_hi": float(hi),
    }
