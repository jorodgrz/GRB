"""
GRB and kilonova classification for compact binary mergers.

Implements the Gottlieb et al. (2024) hybrid four-class BNS scheme, the BHNS
disk-mass classifier (Foucart 2018 + Gottlieb 2023 disk thresholds, relabelled
to the 2024 hybrid taxonomy), and Broekgaarden-style formation channel
classification.
"""

import numpy as np

from grb_physics import (
    A_BH_FID,
    HMNS_FACTOR_DEFAULT,
    M_THRESH,
    M_TOV,
    MDISK_LONG,
    MDISK_SHORT,
    Q_THRESH_BNS,
    foucart_disk_mass,
)


def _resolve_m_thresh(m_tov, m_thresh, k_thresh):
    """Reconcile the (m_tov, m_thresh, k_thresh) kwarg triple.

    If ``k_thresh`` is given, the prompt-collapse threshold is taken as
    ``k_thresh * m_tov`` so EOS sweeps that change ``m_tov`` move both
    thresholds together.  Passing an inconsistent ``m_thresh`` alongside
    ``k_thresh`` is ambiguous and now raises ``ValueError`` (was a
    warning until 2026-05-06; the silent override silently broke EOS
    sweep coherence when the caller forgot which value applied).
    """
    if k_thresh is None:
        return m_thresh
    derived = k_thresh * m_tov
    if m_thresh is not None and not np.isclose(m_thresh, derived):
        raise ValueError(
            f"Inconsistent prompt-collapse thresholds: k_thresh={k_thresh} "
            f"with m_tov={m_tov} implies m_thresh={derived:.3f}, but the "
            f"caller passed m_thresh={m_thresh}.  Pass only one of "
            f"(m_thresh, k_thresh) so EOS sweeps remain coherent."
        )
    return derived


# ═══════════════════════════════════════════════════════════════════════════
# BNS classification: Gottlieb et al. (2024) hybrid model
# ═══════════════════════════════════════════════════════════════════════════
def classify_bns_2024(
    m1,
    m2,
    m_tov=M_TOV,
    m_thresh=M_THRESH,
    q_thresh=Q_THRESH_BNS,
    hmns_factor=HMNS_FACTOR_DEFAULT,
    k_thresh=None,
):
    """Four-class BNS scheme (Gottlieb 2024).

    .. warning::
        ``hmns_factor`` (default 1.2) is a published scale used here as a
        CODE HEURISTIC sharp edge.  It splits the long-lived HMNS (sbGRB)
        regime from the short-lived HMNS (lbGRB) regime at
        ``hmns_factor * m_tov``; the 1.2 is from Margalit and Metzger
        (2017, ApJL 850, L19, arXiv:1710.05938) and Gottlieb (2024) Fig. 3,
        neither of which draws a sharp boundary.  See
        ``grb_physics.HMNS_FACTOR_DEFAULT`` for the full discussion.

    Classes
    -------
    'sbGRB + blue KN' : Long-lived HMNS engine
        (M_tot < hmns_factor * M_TOV).
    'lbGRB + red KN (HMNS)' : Short-lived HMNS + BH engine
        (hmns_factor * M_TOV <= M_tot < M_thresh).
    'lbGRB + red KN (disk)' : Prompt collapse, massive disk
        (M_tot >= M_thresh and q >= q_thresh).
    'Faint lbGRB' : Prompt collapse, small disk
        (M_tot >= M_thresh and q < q_thresh).

    Parameters
    ----------
    m1, m2 : array-like
        Component masses (either ordering; heavier/lighter detected
        internally).
    m_tov : float, optional
        Maximum non-rotating NS mass [Msun]; default ``M_TOV`` (2.2).
    m_thresh : float, optional
        Prompt-collapse total-mass threshold [Msun]; default
        ``M_THRESH`` (~ 2.794).  Ignored if ``k_thresh`` is given.
    q_thresh : float, optional
        Mass ratio (>=1) above which the prompt-collapse remnant
        forms a massive disk; default ``Q_THRESH_BNS`` (1.2).
    hmns_factor : float, optional
        Multiplier on ``m_tov`` for the long-/short-lived HMNS split.
        Default 1.2 is used as a sharp edge (see ``HMNS_FACTOR_DEFAULT``);
        ``hmns_factor=1.0`` folds the short-lived HMNS class into
        prompt collapse entirely.
    k_thresh : float, optional
        If given, ``m_thresh`` is overridden to ``k_thresh * m_tov`` so
        that EOS sweeps move both thresholds together.

    There is no separate ``Q_NO_DISK = 1.05`` near-equal-mass "no-disk"
    boundary in Gottlieb (2023, 2024); GW170817-like systems (q ~ 1.0)
    were routed to "no GRB" in earlier revisions, which contradicts
    observations.  All prompt-collapse mergers below ``q_thresh`` now
    fall into 'Faint lbGRB'.
    """
    m1, m2 = np.asarray(m1), np.asarray(m2)
    m_heavy = np.maximum(m1, m2)
    m_light = np.minimum(m1, m2)
    M_tot = m_heavy + m_light
    q = m_heavy / m_light

    m_thresh = _resolve_m_thresh(m_tov, m_thresh, k_thresh)
    hmns_split = hmns_factor * m_tov

    return {
        "sbGRB + blue KN": (M_tot < hmns_split),
        "lbGRB + red KN (HMNS)": (M_tot >= hmns_split) & (M_tot < m_thresh),
        "lbGRB + red KN (disk)": (M_tot >= m_thresh) & (q >= q_thresh),
        "Faint lbGRB": (M_tot >= m_thresh) & (q < q_thresh),
    }


def bns_boundary_lines(
    m2,
    m_tov=M_TOV,
    m_thresh=M_THRESH,
    q_thresh=Q_THRESH_BNS,
    hmns_factor=HMNS_FACTOR_DEFAULT,
    k_thresh=None,
    m1_lim=None,
):
    """Compute the three Gottlieb (2024) BNS boundary curves on (M2, M1).

    Each line is parameterised by ``m2`` and clipped to the physically
    valid region ``m1 >= m2``.  Optional ``m1_lim = (m1_lo, m1_hi)``
    additionally clips to the figure's vertical range so callers do not
    need to repeat the masking algebra.

    Returns
    -------
    {'M_tot':   (m2_arr, m1_arr) for prompt-collapse boundary M_tot = M_thresh,
     'HMNS':    (m2_arr, m1_arr) for HMNS-lifetime split M_tot = hmns_factor * M_TOV,
     'q':       (m2_arr, m1_arr) for mass-ratio boundary m1 = q_thresh * m2,
                only where m1 + m2 >= M_thresh}
    """
    m2 = np.asarray(m2, dtype=float)
    m_thresh = _resolve_m_thresh(m_tov, m_thresh, k_thresh)
    hmns_split = hmns_factor * m_tov

    def _clip(m1, keep=True):
        ok = (m1 >= m2) & keep
        if m1_lim is not None:
            lo, hi = m1_lim
            ok &= (m1 >= lo) & (m1 <= hi)
        return m2[ok], m1[ok]

    # q separates classes only under prompt collapse; below M_thresh both sides
    # of the line are the same HMNS class, so drawing it there would be false.
    m1_q = q_thresh * m2
    return {
        "M_tot": _clip(m_thresh - m2),
        "HMNS": _clip(hmns_split - m2),
        "q": _clip(m1_q, keep=m1_q + m2 >= m_thresh),
    }


# ═══════════════════════════════════════════════════════════════════════════
# BHNS classification from disk mass
# ═══════════════════════════════════════════════════════════════════════════
def classify_bhns(
    M_BH, M_NS, a_BH=A_BH_FID, md_short=MDISK_SHORT, md_long=MDISK_LONG, **foucart_kw
):
    """Classify BHNS mergers by Foucart disk mass under the Gottlieb 2024 hybrid.

    Disk-mass thresholds (0.01, 0.1 Msun) are Gottlieb (2023) Sec. 4.1;
    the class names follow the Gottlieb (2024) engine + ejecta hybrid so they
    line up with ``GRID_CLASS_LABELS`` entries 5 and 6 and with the BNS labels
    returned by ``classify_bns_2024``.

    Returns
    -------
    dict of boolean arrays:
        'No GRB'                       : M_disk < md_short
        'Faint lbGRB (BHNS)'           : md_short <= M_disk < md_long
        'lbGRB + red KN (BHNS disk)'   : M_disk >= md_long
    Also includes 'M_disk' key with the raw disk mass array.
    """
    M_BH, M_NS = np.asarray(M_BH), np.asarray(M_NS)
    M_disk = foucart_disk_mass(M_BH, M_NS, a_BH=a_BH, **foucart_kw)
    return {
        "No GRB": (M_disk < md_short),
        "Faint lbGRB (BHNS)": (M_disk >= md_short) & (M_disk < md_long),
        "lbGRB + red KN (BHNS disk)": (M_disk >= md_long),
        "M_disk": M_disk,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Class numbering (Gottlieb 2024 hybrid)
# ═══════════════════════════════════════════════════════════════════════════
GRID_CLASS_LABELS = {
    1: "Faint lbGRB (BNS)",
    2: "lbGRB + red KN (HMNS)",
    3: "sbGRB + blue KN (HMNS)",
    4: "lbGRB + red KN (BNS disk)",
    5: "Faint lbGRB (BHNS)",
    6: "lbGRB + red KN (BHNS disk)",
}
"""Integer class -> display label, the numbering of the Section 12 decision
tree.  Classes 1 to 4 are BNS (``classify_bns_2024``), 5 and 6 BHNS
(``classify_bhns``); BHNS with no GRB carries no number."""


# ═══════════════════════════════════════════════════════════════════════════
# Formation channel classification (Broekgaarden et al.)
# ═══════════════════════════════════════════════════════════════════════════
BROEKGAARDEN21_CHANNEL_CODE = (
    "https://github.com/FloorBroekgaarden/DCO_FormationChannels/blob/"
    "2779b913b1090ea9265cd800bfb25f6cbdab114e/Scripts/formation_channels.py"
)
"""Reference implementation of the Broekgaarden+ 2021 Sec. 3.1 channels.
Pinned at the 2021-04 commit; the 2022-07 revision is identical.  The
2022-09 revision adds a Case A branch that is not part of the paper and
labels every Case A system "only stable", common envelope or not."""

FORMATION_CHANNEL_INPUTS = (
    "mt1_star1",
    "mt1_CE",
    "mt1_K1",
    "mt1_K2",
    "mt2_star2",
    "mt2_CE",
    "mt2_K2",
)
"""Loader keys ``classify_formation_channels`` reads, for
``classify_formation_channels(**{k: d[k] for k in FORMATION_CHANNEL_INPUTS})``."""

# Hurley+ 2000 stellar types; 0 and 1 are the main sequence.
_HG, _FGB, _TPAGB, _HE_MS = 2, 3, 6, 7


def classify_formation_channels(*, mt1_star1, mt1_CE, mt1_K1, mt1_K2, mt2_star2, mt2_CE, mt2_K2):
    """Broekgaarden+ 2021 (Sec. 3.1) formation channels from the first two
    mass-transfer episodes.

    Reproduces ``BROEKGAARDEN21_CHANNEL_CODE`` system by system.  Inputs are
    the first (``mt1_*``) and second (``mt2_*``) rows of the COMPAS ``RLOF``
    group: ``star1`` / ``star2`` say which star overflowed (star 1 is the
    initially more massive primary), ``CE`` whether the episode became a
    common envelope, ``K1`` / ``K2`` the Hurley types just before it.

    I classic: the primary transfers stably with a core-envelope structure
      (HG to TPAGB) onto a main-sequence secondary, then the unstripped
      secondary overflows into a CE.
    II only stable: as I, but the second episode is stable.
    III single-core CE: the first episode is a CE from a giant primary
      (FGB to TPAGB) onto a main-sequence secondary.
    IV double-core CE: the same with a giant secondary.
    V other: everything else, including Case A first transfer (their
      Sec. 3.1.5), a secondary that overflows first, a Hertzsprung-gap donor
      entering a CE, and systems with no mass transfer.

    The second episode is the second RLOF row whatever it is, so a stable
    case BB transfer before the secondary's CE also sends a system to V.
    """
    classic_mt1 = mt1_star1 & ~mt1_CE & (mt1_K1 >= _HG) & (mt1_K1 <= _TPAGB) & (mt1_K2 <= 1)
    secondary_mt2 = mt2_star2 & (mt2_K2 < _HE_MS)
    ce_mt1 = mt1_star1 & mt1_CE & (mt1_K1 >= _FGB) & (mt1_K1 <= _TPAGB)

    ch_I = classic_mt1 & secondary_mt2 & mt2_CE
    ch_II = classic_mt1 & secondary_mt2 & ~mt2_CE
    ch_III = ce_mt1 & (mt1_K2 <= 1)
    ch_IV = ce_mt1 & (mt1_K2 >= _FGB) & (mt1_K2 <= _TPAGB)
    ch_other = ~(ch_I | ch_II | ch_III | ch_IV)

    return {
        "I  Stable MT + CE": ch_I,
        "II  Stable MT only": ch_II,
        "III Single-core CE": ch_III,
        "IV  Double-core CE": ch_IV,
        "V   Other": ch_other,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Channel-by-class joint contingency
# ═══════════════════════════════════════════════════════════════════════════
def channel_class_crosstab(channel_masks, class_masks, weights, normalise=None):
    """STROOPWAFEL-weighted 5x4 (channel x GRB class) contingency table.

    Combines ``classify_formation_channels`` (Broekgaarden I to V) and
    ``classify_bns_2024`` (Gottlieb 4-class) into a single matrix
    showing which formation channels feed which GRB class.

    Parameters
    ----------
    channel_masks : dict[str, 1-D bool array]
        Output of ``classify_formation_channels`` (5 keys, length N).
    class_masks : dict[str, 1-D bool array]
        4-key Gottlieb output (e.g. from ``classify_bns_2024``).
        Non-mask keys like ``'M_disk'`` from ``classify_bhns`` are
        ignored automatically.
    weights : 1-D array, shape (N,)
        STROOPWAFEL weights aligned with the masks.
    normalise : {None, 'channel', 'class', 'total'}, optional
        Optional renormalisation of each cell:
        - None (default): raw weighted counts (sum_w over mask & class).
        - 'channel': each row sums to 1 (P(class | channel)).
        - 'class': each column sums to 1 (P(channel | class)).
        - 'total': all entries sum to 1 (joint distribution).

    Returns
    -------
    crosstab : pandas.DataFrame
        Rows are channel labels, columns are class labels.  Returned as
        a DataFrame (not a bare ndarray) so the row / column ordering
        is preserved for CSV export and heatmap labelling.
    """
    import pandas as pd

    weights = np.asarray(weights, dtype=float)
    class_keys = [
        k for k, v in class_masks.items() if isinstance(v, np.ndarray) and v.dtype == bool
    ]
    channel_keys = list(channel_masks.keys())

    matrix = np.zeros((len(channel_keys), len(class_keys)), dtype=float)
    for i, ch in enumerate(channel_keys):
        ch_mask = np.asarray(channel_masks[ch], dtype=bool)
        for j, cl in enumerate(class_keys):
            cl_mask = np.asarray(class_masks[cl], dtype=bool)
            matrix[i, j] = float(weights[ch_mask & cl_mask].sum())

    crosstab = pd.DataFrame(matrix, index=channel_keys, columns=class_keys)

    if normalise == "channel":
        row_sums = crosstab.sum(axis=1).replace(0.0, np.nan)
        crosstab = crosstab.div(row_sums, axis=0).fillna(0.0)
    elif normalise == "class":
        col_sums = crosstab.sum(axis=0).replace(0.0, np.nan)
        crosstab = crosstab.div(col_sums, axis=1).fillna(0.0)
    elif normalise == "total":
        total = crosstab.values.sum()
        if total > 0:
            crosstab = crosstab / total
    elif normalise is not None:
        raise ValueError(
            f"normalise must be None, 'channel', 'class', or 'total'; got {normalise!r}"
        )
    return crosstab
