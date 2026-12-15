"""
Delay-time distributions (methods: delay-time distributions).

Weighted power-law index fits to delay samples (unbinned maximum likelihood,
the log-log line as a check, fits from the dp/dt peak and in fixed windows),
the published short-GRB delay-time constraints they are compared with, and the
forward model that puts a population through the Pracchia & Salafia (2026)
rate equation to recover the (alpha_tau, tau_min) their fit would return.
"""

import numpy as np

from grb_constants import lookback_time_Gyr
from grb_population import kish_effective_sample_size
from grb_rates import PRACCHIA_SALAFIA_2026_ELF_POWERLAW, PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW


# ═══════════════════════════════════════════════════════════════════════════
# Power-law index fits
# ═══════════════════════════════════════════════════════════════════════════
def _truncated_powerlaw_log_moments(beta, u):
    """Mean and variance of y = ln(t / t_lo) for dp/dt ~ t^(beta - 1) on [t_lo, t_lo e^u].

    In y the density is proportional to exp(beta y) on [0, u].  The series
    branch avoids the 1/beta cancellation near the log-uniform case.
    """
    x = beta * u
    if abs(x) < 1e-6:
        return u / 2.0 + beta * u * u / 12.0, u * u / 12.0
    with np.errstate(over="ignore"):
        mean = u / -np.expm1(-x) - 1.0 / beta
        var = 1.0 / beta**2 - u * u / (4.0 * np.sinh(x / 2.0) ** 2)
    return float(mean), float(var)


def powerlaw_index_mle(t, w, t_lo, t_hi):
    """Weighted maximum-likelihood index alpha of dp/dt ~ t^alpha on [t_lo, t_hi].

    Fits the unbinned sample, so unlike a least-squares line through histogram
    bins the result does not move with the bin grid.  The weighted score
    equation reduces to matching the weighted mean of ln t to the truncated
    power law's, which is monotonic in alpha and solved by bracketing.

    Returns ``(alpha, sigma)``.  ``sigma`` is the sandwich (robust) error of the
    weighted estimating equation sum w_i (y_i - E[y]) = 0 with y = ln(t/t_lo),

        sigma^2 = sum w_i^2 (y_i - E[y])^2 / (sum w_i * Var[y])^2,

    which is the correct sampling variance for importance-weighted data.  The
    Fisher form with a Kish effective N assumes the model is exact and the
    weights independent of y; on the Section 4.2 tails it ran 10 to 40 percent
    below a bootstrap, where the sandwich agrees with it.  It is the sampling
    error of the index only and says nothing about whether a single power law
    describes the window.  Returns ``(nan, nan)`` when fewer than three
    systems fall in the window.
    """
    from scipy.optimize import brentq

    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    if not 0.0 < t_lo < t_hi:
        raise ValueError(f"need 0 < t_lo < t_hi, got {t_lo}, {t_hi}")
    m = (t >= t_lo) & (t <= t_hi)
    if m.sum() < 3 or w[m].sum() <= 0.0:
        return np.nan, np.nan
    u = np.log(t_hi / t_lo)
    y = np.log(t[m] / t_lo)
    wm = w[m]
    y_bar = np.average(y, weights=wm)
    beta_max = 1e3 / u
    beta = brentq(lambda b: _truncated_powerlaw_log_moments(b, u)[0] - y_bar, -beta_max, beta_max)
    mean_y, var_y = _truncated_powerlaw_log_moments(beta, u)
    sigma = np.sqrt(np.sum(wm**2 * (y - mean_y) ** 2)) / (wm.sum() * var_y)
    return float(beta - 1.0), float(sigma)


def powerlaw_index_loglog(t, w, t_lo, t_hi, bin_dex=0.1):
    """Straight-line fit to dp/dt against t in log-log space on [t_lo, t_hi].

    The weighted delays go into bins of equal log width that tile the window
    exactly.  An ordinary least-squares line through log10(density) at the
    geometric bin centres gives the index, so each decade counts the same however
    many systems it holds.  A power law keeps its slope under this binning at any
    bin width.  Empty bins have no logarithm and are left out, which flattens a
    fit through a very sparse tail.

    ``sigma`` propagates the bin errors, sqrt(sum w^2) / sum w / ln 10 in dex,
    through the line; the bins are independent and it matches a bootstrap.  It is
    sampling error only.  ``rms_dex`` is the scatter of the bins about the line,
    which says how far the curve is from a single power law.  ``log10_norm`` is
    the intercept for a density normalised by the weight of the whole sample, per
    unit of ``t``.  Returns NaNs when fewer than three bins hold weight.
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    if not 0.0 < t_lo < t_hi:
        raise ValueError(f"need 0 < t_lo < t_hi, got {t_lo}, {t_hi}")
    if bin_dex <= 0.0:
        raise ValueError(f"need bin_dex > 0, got {bin_dex}")
    n_bins = max(int(round(np.log10(t_hi / t_lo) / bin_dex)), 3)
    edges = np.geomspace(t_lo, t_hi, n_bins + 1)
    # geomspace can miss the end by rounding, and histogram closes only the last edge.
    edges[0], edges[-1] = t_lo, t_hi
    s1 = np.histogram(t, edges, weights=w)[0]
    s2 = np.histogram(t, edges, weights=w**2)[0]
    ok = s1 > 0.0
    out = dict(
        alpha=np.nan,
        sigma=np.nan,
        log10_norm=np.nan,
        rms_dex=np.nan,
        n_bins=n_bins,
        n_empty=int(n_bins - ok.sum()),
    )
    if ok.sum() < 3:
        return out
    x = 0.5 * (np.log10(edges[:-1]) + np.log10(edges[1:]))[ok]
    y = np.log10(s1[ok] / np.diff(edges)[ok] / w.sum())
    d = x - x.mean()
    sxx = np.sum(d**2)
    alpha = np.sum(d * y) / sxx
    sigma_y = np.sqrt(s2[ok]) / s1[ok] / np.log(10.0)
    out.update(
        alpha=float(alpha),
        sigma=float(np.sqrt(np.sum((d / sxx) ** 2 * sigma_y**2))),
        log10_norm=float(y.mean() - alpha * x.mean()),
        rms_dex=float(np.sqrt(np.mean((y - (y.mean() + alpha * d)) ** 2))),
    )
    return out


def powerlaw_loglog_from_dpdt_peak(t, w, x, density_per_dex, t_hi, bin_dex=0.1):
    """``powerlaw_index_loglog`` from the maximum of a sample's dp/dt to ``t_hi``.

    ``x, density_per_dex`` is the sample's dp/dlog10 t curve; dp/dt is that divided
    by t ln 10.  The result also carries ``t_peak`` and ``w_frac``, the weight at or
    above the peak.
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    x = np.asarray(x, dtype=float)
    t_peak = float(x[np.argmax(np.asarray(density_per_dex, dtype=float) / x)])
    fit = powerlaw_index_loglog(t, w, t_peak, t_hi, bin_dex=bin_dex)
    return dict(fit, t_peak=t_peak, w_frac=float(w[t >= t_peak].sum() / w.sum()))


def powerlaw_index_from_dpdt_peak(t, w, x, density_per_dex, t_hi):
    """Power-law index of a delay sample from the maximum of its dp/dt to ``t_hi``.

    ``x, density_per_dex`` is the sample's dp/dlog10 t curve.  dp/dt is that
    divided by t ln 10, so its maximum is the maximum of density / x, which is
    not the per-dex maximum.  Returns ``t_peak``, ``alpha``, ``sigma`` (from
    ``powerlaw_index_mle``), ``w_frac``, the weight at or above the peak, and ``ess``,
    the effective sample inside the fit range.  ``sigma`` holds the start fixed, so it
    leaves out the error of locating the peak.
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    x = np.asarray(x, dtype=float)
    t_peak = float(x[np.argmax(np.asarray(density_per_dex, dtype=float) / x)])
    alpha, sigma = powerlaw_index_mle(t, w, t_peak, t_hi)
    return dict(
        t_peak=t_peak,
        alpha=alpha,
        sigma=sigma,
        w_frac=w[t >= t_peak].sum() / w.sum(),
        ess=kish_effective_sample_size(w[(t >= t_peak) & (t <= t_hi)]),
    )


# CODE HEURISTIC.  Delay windows (Myr) for comparing DTD slopes between models.  The
# lower edge sits above the population peaks of the sbGRB class, which is what makes
# the window independent of the kernel; the split at 1 Gyr follows the decades printed
# in Section 4.2 and the upper edge is the Hubble-time truncation.
DTD_INDEX_WINDOWS_MYR = ((100.0, 1000.0), (1000.0, 14100.0))


def powerlaw_indices_in_windows(t, w, windows=DTD_INDEX_WINDOWS_MYR):
    """Weighted maximum-likelihood index of a delay sample in each fixed window.

    One dict per window: ``t_lo``, ``t_hi``, ``alpha`` and ``sigma`` from
    ``powerlaw_index_mle``, ``alpha_loglog`` from ``powerlaw_index_loglog`` as the
    check, then ``n``, ``ess`` and ``w_frac``, the share of the sample's weight in
    the window.  With the window fixed in advance, ``sigma`` is the whole sampling
    error of the index, and it stays calibrated for capped mixture weights such as
    STROOPWAFEL's down to an ``ess`` near 100; a start read off the sample adds an
    error it does not hold.
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    total = w.sum()
    out = []
    for t_lo, t_hi in windows:
        m = (t >= t_lo) & (t <= t_hi)
        alpha, sigma = powerlaw_index_mle(t, w, t_lo, t_hi)
        out.append(
            dict(
                t_lo=t_lo,
                t_hi=t_hi,
                alpha=alpha,
                sigma=sigma,
                alpha_loglog=powerlaw_index_loglog(t, w, t_lo, t_hi)["alpha"],
                n=int(m.sum()),
                ess=kish_effective_sample_size(w[m]),
                w_frac=float(w[m].sum() / total) if total > 0.0 else np.nan,
            )
        )
    return out


# CODE HEURISTIC.  Full width, in dex, of the sliding window of ``local_powerlaw_index``: a
# factor 2.5 in delay.  Narrower follows a bend more closely but is noisier in the sparse
# channels.
LOCAL_INDEX_WIDTH_DEX = 0.4


def local_powerlaw_index(t, w, centres, width_dex=LOCAL_INDEX_WIDTH_DEX):
    """Slope of dp/dt against delay: ``powerlaw_index_mle`` in a window sliding in log t.

    A fixed window of a decade returns one number for a curve that bends inside it; this
    returns the slope at each of ``centres``, averaged only over ``width_dex``.  Neighbouring
    values share systems, so they are not independent.  Returns arrays ``alpha``, ``sigma``
    (one standard error) and ``ess`` (Kish effective sample in the window).
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    centres = np.atleast_1d(np.asarray(centres, dtype=float))
    if width_dex <= 0.0:
        raise ValueError(f"need width_dex > 0, got {width_dex}")
    order = np.argsort(t)
    t, w = t[order], w[order]
    half = 10.0 ** (width_dex / 2.0)
    out = {k: np.full(centres.size, np.nan) for k in ("alpha", "sigma", "ess")}
    for i, c in enumerate(centres):
        a, b = np.searchsorted(t, [c / half, c * half])
        out["alpha"][i], out["sigma"][i] = powerlaw_index_mle(t[a:b], w[a:b], c / half, c * half)
        out["ess"][i] = kish_effective_sample_size(w[a:b]) if b > a else 0.0
    return out


def _powerlaw_integral(alpha, a, b):
    """Integral of t^alpha from a to b."""
    q = alpha + 1.0
    return np.log(b / a) if abs(q) < 1e-9 else (b**q - a**q) / q


def broken_powerlaw_mle(t, w, t_lo, t_hi, starts=tuple(np.linspace(0.1, 0.9, 9))):
    """Weighted maximum-likelihood broken power law of a delay sample on [t_lo, t_hi].

    dp/dt ~ t^alpha_early below ``t_break`` and t^alpha_late above it, continuous at the
    break.  The fit starts from several breaks, given as fractions of the window in ln t,
    and keeps the best.  ``ks`` and ``ks_single`` are the largest gaps between the weighted
    cumulative distribution and this fit or the single power law of
    ``powerlaw_index_mle``: how good each shape is, in shares of the mergers in the window.
    ``height_at_break`` is dp/dt at the break for unit area over the window.
    """
    from scipy.optimize import minimize

    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    if not 0.0 < t_lo < t_hi:
        raise ValueError(f"need 0 < t_lo < t_hi, got {t_lo}, {t_hi}")
    m = (t >= t_lo) & (t <= t_hi)
    order = np.argsort(t[m])
    x = np.log(t[m][order])
    p = w[m][order] / w[m].sum()
    cum_p = np.concatenate([[0.0], np.cumsum(p)])
    cum_px = np.concatenate([[0.0], np.cumsum(p * x)])
    ln_lo, ln_hi = np.log(t_lo), np.log(t_hi)
    edge = 0.05 * (ln_hi - ln_lo)

    def area(early, late, t_break):
        return t_break**-early * _powerlaw_integral(early, t_lo, t_break) + (
            t_break**-late * _powerlaw_integral(late, t_break, t_hi)
        )

    def nll(q):
        early, late, ln_b = q
        if not ln_lo + edge < ln_b < ln_hi - edge:
            return np.inf
        i = np.searchsorted(x, ln_b)
        below = cum_px[i] - ln_b * cum_p[i]
        above = cum_px[-1] - cum_px[i] - ln_b * (1.0 - cum_p[i])
        return -early * below - late * above + np.log(area(early, late, np.exp(ln_b)))

    single = powerlaw_index_mle(t, w, t_lo, t_hi)[0]
    fits = [
        minimize(
            nll,
            [single + 0.1, single - 0.1, ln_lo + f * (ln_hi - ln_lo)],
            method="Nelder-Mead",
            options=dict(xatol=1e-5, fatol=1e-11, maxiter=4000),
        )
        for f in starts
    ]
    early, late, ln_b = min(fits, key=lambda r: r.fun).x
    t_break = float(np.exp(ln_b))
    norm = area(early, late, t_break)

    def ks(cdf):
        return float(max(np.abs(cum_p[1:] - cdf).max(), np.abs(cum_p[:-1] - cdf).max()))

    tt = np.exp(x)
    # np.where evaluates both branches, so each one is clipped to its own side.
    lo_side, hi_side = np.minimum(tt, t_break), np.maximum(tt, t_break)
    cdf = t_break**-early * _cumulative_powerlaw(early, t_lo, lo_side)
    cdf = (cdf + t_break**-late * _cumulative_powerlaw(late, t_break, hi_side)) / norm
    cdf_single = _cumulative_powerlaw(single, t_lo, tt) / _powerlaw_integral(single, t_lo, t_hi)
    return dict(
        alpha_early=float(early),
        alpha_late=float(late),
        t_break=t_break,
        height_at_break=float(1.0 / norm),
        ks=ks(cdf),
        ks_single=ks(cdf_single),
    )


def _cumulative_powerlaw(alpha, a, t):
    """Integral of t^alpha from a to each element of t."""
    q = alpha + 1.0
    return np.log(t / a) if abs(q) < 1e-9 else (t**q - a**q) / q


# Nodes of the flexible DTD of Khadkikar et al. (2026, Sec. 2.4): 33 and 80 Myr, then seven
# uniform in log t between 184 Myr and 13.8 Gyr.  Their first node, 1 Myr, is left out: no
# model has a merger that early.
KHADKIKAR_2026_NODES_MYR = np.concatenate([[33.0, 80.0], np.geomspace(184.0, 13800.0, 7)])


def flexible_dtd_mle(t, w, nodes=KHADKIKAR_2026_NODES_MYR):
    """ln(dp/dt) at fixed delays, with no assumed shape, by weighted maximum likelihood.

    The flexible form of Khadkikar et al. (2026, Sec. 2.4): the curve is its amplitudes at
    the nodes, joined here by straight lines in log t (they do not say how they join them).
    They add a Gaussian-process prior because 68 hosts cannot fix ten amplitudes; a model
    sample can, so there is no prior here.  Returns the amplitudes relative to the first
    node.
    """
    from scipy.optimize import minimize

    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    ln_n = np.log(np.asarray(nodes, dtype=float))
    step = np.diff(ln_n)
    m = (t >= nodes[0]) & (t <= nodes[-1])
    x = np.log(t[m])
    p = w[m] / w[m].sum()
    k = np.clip(np.searchsorted(ln_n, x) - 1, 0, step.size - 1)
    u = (x - ln_n[k]) / step[k]
    share = np.bincount(k, p * (1.0 - u), ln_n.size) + np.bincount(k + 1, p * u, ln_n.size)

    def nll_and_gradient(free):
        h = np.concatenate([[0.0], free])
        slope = np.diff(h) / step
        # ln of each segment's area and the mean position in it
        ln_area, mean_u = np.empty(step.size), np.empty(step.size)
        for i in range(step.size):
            area = _powerlaw_integral(slope[i], nodes[i], nodes[i + 1])
            ln_area[i] = h[i] - slope[i] * ln_n[i] + np.log(area)
            mean_u[i] = _truncated_powerlaw_log_moments(slope[i] + 1.0, step[i])[0] / step[i]
        top = ln_area.max()
        in_seg = np.exp(ln_area - top)
        ln_total = top + np.log(in_seg.sum())
        in_seg /= in_seg.sum()
        model = np.zeros(ln_n.size)
        model[:-1] += in_seg * (1.0 - mean_u)
        model[1:] += in_seg * mean_u
        return ln_total - (share * h).sum(), (model - share)[1:]

    # The problem is convex, so this minimum is the only one.
    start = -(ln_n[1:] - ln_n[0])
    r = minimize(nll_and_gradient, start, jac=True, method="BFGS", options=dict(gtol=1e-9))
    if np.abs(nll_and_gradient(r.x)[1]).max() > 1e-6:
        raise RuntimeError("the flexible fit did not converge")
    return np.concatenate([[0.0], r.x])


def flexible_dtd_index(t, w, t_lo, t_hi, nodes=KHADKIKAR_2026_NODES_MYR):
    """Slope of the straight line through ``flexible_dtd_mle`` in log-log on [t_lo, t_hi].

    Khadkikar et al. (2026, Sec. 3) quote a power law fitted to each draw of their flexible
    DTD over 136 Myr to 11.4 Gyr; this is that number for a model sample.
    """
    x = np.linspace(np.log(t_lo), np.log(t_hi), 400)
    return float(np.polyfit(x, np.interp(x, np.log(nodes), flexible_dtd_mle(t, w, nodes)), 1)[0])


# ═══════════════════════════════════════════════════════════════════════════
# Published short-GRB delay-time distributions
# ═══════════════════════════════════════════════════════════════════════════
# Power-law delay-time distributions dP/dtau ~ tau^-alpha_tau (tau >= tau_min)
# inferred for short GRBs, for comparison with the Section 4.2 model indices.
# ``alpha_tau`` is positive by the literature convention; the model index is
# alpha = -alpha_tau.  ``ci`` names the interval the bounds describe.  Every
# entry is read from the paper itself (literature/: Pracchia_2026, Gao_2025,
# Zevin_2022, Khadkikar_2026, DAvanzo_2014, Wanderman_2014, Maoz_2024, Chen_2024).  The two later
# summaries this table was first built from were each wrong on one point:
# Ghirlanda et al. (2016) Sec. 3 give D'Avanzo et al.'s cutoff as 20 Myr where
# the paper uses 10 Myr, and Pracchia and Salafia (2026) Sec. 1 round W15's
# 0.81 to ~1 and Zevin et al.'s 90 percent interval to "1.5 - 2.2".
SGRB_DTD_POWERLAW_LITERATURE = {
    "PS26_ELF": {
        "label": "Pracchia & Salafia 2026 (ELF)",
        "alpha_tau": PRACCHIA_SALAFIA_2026_ELF_POWERLAW["alpha_tau"],
        "alpha_tau_lo": 3.20 - 1.55,
        "alpha_tau_hi": 3.20 + 1.60,
        "ci": "90%",
        "tau_min_Gyr": PRACCHIA_SALAFIA_2026_ELF_POWERLAW["tau_min_Gyr"],
        "tau_min_range_Gyr": (
            PRACCHIA_SALAFIA_2026_ELF_POWERLAW["tau_min_Gyr"]
            - PRACCHIA_SALAFIA_2026_ELF_POWERLAW["tau_min_minus90_Gyr"],
            PRACCHIA_SALAFIA_2026_ELF_POWERLAW["tau_min_Gyr"]
            + PRACCHIA_SALAFIA_2026_ELF_POWERLAW["tau_min_plus90_Gyr"],
        ),
        "source": "primary: Table 2 (arXiv v2 = A&A 710, A267)",
    },
    "PS26_QUSJ": {
        "label": "Pracchia & Salafia 2026 (QUSJ)",
        "alpha_tau": PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW["alpha_tau"],
        "alpha_tau_lo": 3.33 - 1.59,
        "alpha_tau_hi": 3.33 + 1.48,
        "ci": "90%",
        "tau_min_Gyr": PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW["tau_min_Gyr"],
        "tau_min_range_Gyr": (
            PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW["tau_min_Gyr"]
            - PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW["tau_min_minus90_Gyr"],
            PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW["tau_min_Gyr"]
            + PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW["tau_min_plus90_Gyr"],
        ),
        "source": "primary: Table 2 (arXiv v2 = A&A 710, A267)",
    },
    "Gao25": {
        # Fermi/GBM sample with pseudo-redshifts; tau_min fixed at 10 Myr
        # (their Eq. 5 setup, following Luo+ 2022), so it is an assumption,
        # not a fit.
        "label": "Gao 2025",
        "alpha_tau": 2.04,
        "alpha_tau_lo": 2.04 - 0.48,
        "alpha_tau_hi": 2.04 + 0.44,
        "ci": "1 sigma",
        "tau_min_Gyr": 0.01,
        "source": "primary: Table 2, power-law row",
    },
    "Zevin22": {
        # 68 short-GRB host galaxies (arXiv:2206.02814, abstract): alpha =
        # -1.83 +0.35 -0.39 and t_min = 184 +67 -79 Myr, medians and 90
        # percent credible intervals; t_max > 7.95 Gyr at 99 percent.
        "label": "Zevin+ 2022",
        "alpha_tau": 1.83,
        "alpha_tau_lo": 1.83 - 0.35,
        "alpha_tau_hi": 1.83 + 0.39,
        "ci": "90%",
        "tau_min_Gyr": 0.184,
        "tau_min_range_Gyr": (0.184 - 0.079, 0.184 + 0.067),
        "source": "primary: abstract and Sec. 3",
    },
    "Khadkikar26": {
        # The 68 hosts of Zevin et al. 2022 again (their Sec. 2.1), so not an
        # independent sample.  Flexible DTD (Gaussian process at ten nodes); alpha
        # = -1.46 +0.28 -0.29, median and 90 percent, is the power law fitted to
        # each posterior draw over 136 Myr to 11.4 Gyr, where the 90 percent band
        # spans less than a factor of 10.  They find no evidence for a sharp
        # minimum delay, so there is no tau_min.  Their truncated power law on the
        # same hosts gives -1.77 +0.42 -0.41, close to Zevin et al.
        "label": "Khadkikar+ 2026 (flexible)",
        "alpha_tau": 1.46,
        "alpha_tau_lo": 1.46 - 0.28,
        "alpha_tau_hi": 1.46 + 0.29,
        "ci": "90%",
        "tau_min_Gyr": np.nan,
        "fit_window_Gyr": (0.136, 11.4),
        # Share of mergers within 150 Myr, 0.17 +0.20 -0.14 (90 percent), of a DTD
        # normalised over 1 Myr to 13.8 Gyr (Secs. 2.4 and 3).
        "early_share": {"t_Gyr": 0.15, "f": 0.17, "f_lo": 0.17 - 0.14, "f_hi": 0.17 + 0.20},
        "t_max_Gyr": 13.8,
        "source": "primary: Sec. 3 and Table 2 (arXiv:2612.08246 v1)",
    },
    "DAvanzo14": {
        # Not a fit.  Sec. 4.2.4 compares f(t) ~ t^n for n = -1.5, -1, -0.5
        # with an initial cutoff of 10 Myr against their complete Swift sample:
        # -0.5 is "firmly discarded", -1 "still acceptable", -1.5 "favoured".
        "label": "D'Avanzo+ 2014",
        "alpha_tau": 1.5,
        "alpha_tau_lo": np.nan,
        "alpha_tau_hi": np.nan,
        "alpha_tau_acceptable": 1.0,
        "ci": "favoured of three tested",
        "tau_min_Gyr": 0.01,
        "source": "primary: Sec. 4.2.4",
    },
    "WP15": {
        # Table 2, power-law delay with SFR1: f(tau) = tau^-alpha_t for
        # tau > 20 Myr (Sec. 3.1).  Their likelihood ratio for this model against
        # the preferred log-normal delay is 0.038, so it is the disfavoured
        # alternative; with SFR2 the index is 0.71 +0.21 -0.23.
        "label": "Wanderman & Piran 2015",
        "alpha_tau": 0.81,
        "alpha_tau_lo": 0.81 - 0.24,
        "alpha_tau_hi": 0.81 + 0.25,
        "ci": "1 sigma",
        "tau_min_Gyr": 0.02,
        "source": "primary: Table 2 (power-law, SFR1)",
    },
    "MN25_slow": {
        # Galactic DNS pulsars, not short GRBs (Maoz & Nakar 2025, ApJ 982, 179;
        # arXiv:2406.08630, Sec. 2): two-population fit, 1 sigma statistical
        # only.  The slow population is a minority of Hubble-time mergers.
        "label": "Maoz & Nakar 2025 (DNS, slow)",
        "alpha_tau": 1.1,
        "alpha_tau_lo": 1.1 - 0.15,
        "alpha_tau_hi": 1.1 + 0.15,
        "ci": "1 sigma",
        "tau_min_Gyr": np.nan,
        "source": "primary: abstract and Sec. 2",
    },
    "MN25_fast": {
        # Same fit: the fast population outnumbers the slow one by A ~ 10-100
        # among DNSs that merge within a Hubble time, so it is the one the
        # authors tie to short GRBs and kilonovae.
        "label": "Maoz & Nakar 2025 (DNS, fast)",
        "alpha_tau": 1.9,
        "alpha_tau_lo": 1.9 - 0.4,
        "alpha_tau_hi": 1.9 + 0.4,
        "ci": "1 sigma",
        "tau_min_Gyr": np.nan,
        "source": "primary: abstract and Sec. 2",
    },
    "Chen25": {
        # Milky Way disk-star [Eu/Fe] (arXiv:2402.03696 v3, Sec. 4): alpha <=
        # -2.0 and t_min <= 40 Myr at 90 percent confidence, under the
        # assumption that BNS mergers are the only r-process site; the paper's
        # own resolution is a second star-formation-tracking channel.
        "label": "Chen+ 2025 (r-process)",
        "alpha_tau": np.nan,
        "alpha_tau_lo": 2.0,
        "alpha_tau_hi": np.nan,
        "ci": "lower limit",
        "tau_min_Gyr": np.nan,
        "tau_min_max_Gyr": 0.04,
        "source": "primary: abstract and Sec. 4 (BNS-only enrichment)",
    },
}


def published_dtd_curve(entry, t_max_Gyr, n=200):
    """Delays [Gyr] and dp/dt [Gyr^-1] of a ``SGRB_DTD_POWERLAW_LITERATURE`` power law.

    With a ``tau_min_Gyr`` the curve has unit area between it and ``t_max_Gyr``.  An
    entry with a ``fit_window_Gyr`` instead was fitted over that window only: the curve
    spans the window, and its height puts the published share of later mergers,
    1 - ``early_share['f']``, between ``early_share['t_Gyr']`` and the entry's own
    ``t_max_Gyr``.  That height is ours, from two published numbers; the paper tabulates
    no amplitude.
    """
    q = 1.0 - entry["alpha_tau"]
    if "fit_window_Gyr" in entry:
        (lo, hi), early = entry["fit_window_Gyr"], entry["early_share"]
        area, a, b = 1.0 - early["f"], early["t_Gyr"], entry["t_max_Gyr"]
    else:
        lo = a = entry["tau_min_Gyr"]
        hi = b = t_max_Gyr
        area = 1.0
    if not (np.isfinite(q) and np.isfinite(lo)) or q == 0.0:
        raise ValueError(f"{entry['label']} has no single power law to draw")
    t = np.logspace(np.log10(lo), np.log10(hi), n)
    return t, area * q * t ** (q - 1.0) / (b**q - a**q)


# ═══════════════════════════════════════════════════════════════════════════
# Forward model of Pracchia & Salafia (2026) for a model population.  Their
# alpha_tau is not a measured delay distribution but the parameter of Eq. 9,
# rho_dot(z) ~ int psi(z') P(t_LB(z') - t_LB(z)) dt, fitted to the redshift and
# flux distribution of observed short GRBs with psi fixed to Madau and Fragos
# (2017).  Section 4.2 puts a population-synthesis model through the same
# equation and asks which (alpha_tau, tau_min) it would return.
# ═══════════════════════════════════════════════════════════════════════════

# Look-back grid for the convolution; matches pracchia_salafia_2026_Rz.
_PS26_Z_PRIME_MAX = 15.0
_PS26_TAU_MAX_GYR = 14.0


def pracchia_salafia_2026_powerlaw_shapes(z, alpha_tau, tau_min_Gyr, *, sfr, n_tau=500):
    """R(z)/R(0) of Pracchia & Salafia (2026) Eq. 9 for power-law DTDs.

    P(tau) ~ tau^-alpha_tau above ``tau_min_Gyr`` (their Eq. 7), convolved
    with ``sfr``, a callable of redshift with no default (their own choice is
    ``madau_fragos_2017_sfr``, Eq. 10), on the same tau grid as
    ``pracchia_salafia_2026_Rz``.  Takes 1-D
    grids of ``alpha_tau`` and ``tau_min_Gyr`` and returns an array shaped
    (n_alpha, n_tau_min, n_z), so a whole fitting grid costs one pass.
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    alpha = np.atleast_1d(np.asarray(alpha_tau, dtype=float))
    tmins = np.atleast_1d(np.asarray(tau_min_Gyr, dtype=float))
    zp = np.linspace(0.0, _PS26_Z_PRIME_MAX, 6000)
    tlb = lookback_time_Gyr(zp)
    t_out = np.interp(z, zp, tlb)
    out = np.empty((alpha.size, tmins.size, z.size))
    for j, tmin in enumerate(tmins):
        tau = np.logspace(np.log10(tmin), np.log10(_PS26_TAU_MAX_GYR), n_tau)
        kernel = tau[None, :] ** -alpha[:, None]  # unnormalised; cancels in R/R(0)
        for k, t0 in enumerate(t_out):
            ok = t0 + tau <= tlb[-1]
            psi = np.zeros_like(tau)
            psi[ok] = sfr(np.interp(t0 + tau[ok], tlb, zp))
            out[:, j, k] = np.trapezoid(kernel * psi[None, :], tau, axis=1)
    return out / out[:, :, :1]


def sfr_delay_convolution_shape(z, t_delay_Gyr, w, *, sfr):
    """R(z)/R(0) for a weighted sample of delay times convolved with ``sfr``.

    ``sfr`` is a callable of redshift and has no default: pass
    ``tng_sfr_callable()`` for the project's star formation history or
    ``madau_fragos_2017_sfr`` to reproduce Pracchia & Salafia (2026).

    The discrete form of Eq. 9 with the model's own delay distribution in place
    of a parametric one: each system formed at the look-back time t_LB(z) +
    t_delay contributes w * sfr there.  Systems whose formation time would
    precede z' = 15 contribute nothing.  No metallicity dependence, matching
    Pracchia & Salafia's single universal DTD.
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    t = np.asarray(t_delay_Gyr, dtype=float)
    w = np.asarray(w, dtype=float)
    zp = np.linspace(0.0, _PS26_Z_PRIME_MAX, 6000)
    tlb = lookback_time_Gyr(zp)
    rate = np.empty(z.size)
    for k, t0 in enumerate(np.interp(z, zp, tlb)):
        ok = t0 + t <= tlb[-1]
        rate[k] = np.sum(w[ok] * sfr(np.interp(t0 + t[ok], tlb, zp)))
    if rate[0] <= 0.0:
        raise ValueError("no weight contributes at z = 0")
    return rate / rate[0]


def fit_pracchia_salafia_2026_powerlaw(z, shape, alpha_tau_grid, tau_min_grid_Gyr, *, sfr):
    """(alpha_tau, tau_min) of the Eq. 9 power law that best matches ``shape``.

    Least squares in ln R(z)/R(0) over the supplied redshifts.  This fits the
    rate shape only; Pracchia & Salafia also fit luminosities and model
    detector selection, so the returned values are what their DTD family would
    need to reproduce a rate history, not a mock of their full inference.
    ``at_tau_min_floor`` flags a best fit on the lowest tau_min of the grid,
    where tau_min is unconstrained rather than measured.  ``sfr`` has no
    default (see ``sfr_delay_convolution_shape``).
    """
    y = np.log(np.asarray(shape, dtype=float))
    # A trial with tau_min longer than the cosmic time left at some z predicts
    # zero rate there; its log is -inf, so its chi2 is inf and it cannot win.
    with np.errstate(divide="ignore"):
        grid = np.log(
            pracchia_salafia_2026_powerlaw_shapes(z, alpha_tau_grid, tau_min_grid_Gyr, sfr=sfr)
        )
    chi2 = ((grid - y[None, None, :]) ** 2).sum(axis=-1)
    if not np.isfinite(chi2).any():
        raise ValueError("every (alpha_tau, tau_min) trial predicts zero rate at some z")
    i, j = np.unravel_index(int(np.argmin(chi2)), chi2.shape)
    return {
        "alpha_tau": float(np.asarray(alpha_tau_grid)[i]),
        "tau_min_Gyr": float(np.asarray(tau_min_grid_Gyr)[j]),
        "rms_lnR": float(np.sqrt(chi2[i, j] / y.size)),
        "at_tau_min_floor": j == 0,
    }


def merger_weighted_mean_delay_Gyr(t_delay_Gyr, w, *, sfr, z_max=8.0, n_z=161):
    """Mean delay of the systems merging at z = 0 and of all mergers since ``z_max``.

    For mergers at redshift z each system's weight is w * sfr at its formation
    time, so the mean delay falls with z (the young Universe has no room for
    long delays).  De Santis et al. (2026, App. H) quote this kind of average
    for population-synthesis models; it differs from the mean of the intrinsic
    delay distribution, sum(w t) / sum(w), which is what Pracchia & Salafia
    (2026) Eq. 17 define.  ``all_mergers`` weights each redshift by its merger
    rate per unit cosmic time, R(z) |dt|.  ``sfr`` is a callable of redshift
    with no default; the project's is ``tng_sfr_callable()``.
    """
    t = np.asarray(t_delay_Gyr, dtype=float)
    w = np.asarray(w, dtype=float)
    zp = np.linspace(0.0, _PS26_Z_PRIME_MAX, 6000)
    tlb = lookback_time_Gyr(zp)
    t_out = np.interp(np.linspace(0.0, z_max, n_z), zp, tlb)
    rate = np.zeros(n_z)
    mean = np.full(n_z, np.nan)
    for k, t0 in enumerate(t_out):
        ok = t0 + t <= tlb[-1]
        ww = w[ok] * sfr(np.interp(t0 + t[ok], tlb, zp))
        if ww.sum() > 0.0:
            rate[k], mean[k] = ww.sum(), np.sum(ww * t[ok]) / ww.sum()
    dt = np.abs(np.gradient(t_out))
    good = rate > 0.0
    return {
        "at_z0": float(mean[0]),
        "all_mergers": float(np.sum((mean * rate * dt)[good]) / np.sum((rate * dt)[good])),
    }
