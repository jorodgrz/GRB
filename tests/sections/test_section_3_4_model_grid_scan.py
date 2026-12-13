"""Smoke tests for Section 3.4 of ``grb_main.ipynb`` (full 20-model grid scan).

Section 3.4 loops the complete Broekgaarden et al. (2021) variation grid,
classifies each model under the Gottlieb (2024) hybrid, calibrates the local
intrinsic rate, and caches per-model summaries to
``plots/cache/grid_scan_results.npz``.  The heavy data-bound loop lives in the
notebook; this module pins the synthetic-data invariants the scan relies on
(class and channel partitions are closed; the channel x class table is a
proper conditional) and the cached-results schema the figure cells read back.

No COMPAS data is needed: the partitions are exercised on small synthetic
arrays, and the schema round-trip uses an in-memory NPZ.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from grb_io import LOADER_SELECTION
from grb_rates import Z_FIRST_SF_LEVINA26

# Class / channel keys, mirrored from the Section 3.4 scan cell.  Kept here so
# a rename in the notebook that breaks the figure cells trips a test.
BNS_CLASS_KEYS = [
    "sbGRB + blue KN",
    "lbGRB + red KN (HMNS)",
    "lbGRB + red KN (disk)",
    "No/faint GRB (BNS)",
]
BHNS_CLASS_KEYS = ["lbGRB + red KN (BHNS disk)", "Faint lbGRB (BHNS)", "No GRB"]
CH_KEYS = [
    "I  Stable MT + CE",
    "II  Stable MT only",
    "III Single-core CE",
    "IV  Double-core CE",
    "V   Other",
]

# Every array the 3.4 scan writes and the figure cells read back.  Mirrored
# here so a rename in the scan trips a test instead of a NameError mid-notebook.
GRID_SCAN_KEYS = {
    "suffixes", "families", "R0_bns", "R0_bhns",
    "frac_bns", "frac_bhns", "fracerr_bns", "fracerr_bhns",
    "bootlo_bns", "boothi_bns", "bootlo_bhns", "boothi_bhns",
    "dropped_bns", "dropped_bhns", "chfrac_bns", "chfrac_bhns",
    "crosstab_bns",
    "r0frac_bns", "r0frac_bhns", "r0chfrac_bns", "r0chfrac_bhns",
    "r0sb_kvl", "r0lb_spin", "spin_grid",
    "mbh_hist", "mtot_hist", "mbh_bins", "mtot_bins",
    "bns_class_keys", "bhns_class_keys", "norm", "ch_keys",
}  # fmt: skip


def test_bns_class_fractions_sum_to_one():
    """The four Gottlieb (2024) BNS classes partition the population.

    The scan computes weighted fractions over exactly these four mutually
    exclusive, exhaustive masks; if the partition ever stops closing, the
    class rates in the 3.4 figure would not add up to the total.
    """
    from grb_classification import bns_display_classes

    rng = np.random.default_rng(0)
    m1 = rng.uniform(1.0, 2.2, size=5000)
    m2 = rng.uniform(1.0, 2.2, size=5000)
    w = rng.uniform(0.1, 5.0, size=5000)
    cls = bns_display_classes(m1, m2)
    masks = np.stack([cls[k] for k in BNS_CLASS_KEYS])
    frac = (masks * w).sum(-1) / w.sum()
    assert frac.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(frac >= 0.0)


def test_bhns_class_fractions_sum_to_one():
    """The three BHNS disk-mass classes partition the population."""
    from grb_classification import classify_bhns

    rng = np.random.default_rng(1)
    M_BH = rng.uniform(3.0, 20.0, size=5000)
    M_NS = rng.uniform(1.0, 2.0, size=5000)
    w = rng.uniform(0.1, 5.0, size=5000)
    cls = classify_bhns(M_BH, M_NS, a_BH=0.5)
    masks = np.stack([cls[k] for k in BHNS_CLASS_KEYS])
    frac = (masks * w).sum(-1) / w.sum()
    assert frac.sum() == pytest.approx(1.0, abs=1e-12)


def test_channel_class_crosstab_rows_are_conditional_distributions():
    """``normalise='channel'`` rows sum to 1 for every non-empty channel.

    The 3.4 scan caches P(class | channel); each populated row must be a
    proper conditional distribution.
    """
    from grb_population import channel_class_crosstab

    rng = np.random.default_rng(2)
    n = 4000
    # Build five disjoint channel masks covering the whole sample.
    idx = rng.integers(0, 5, size=n)
    channel_masks = {k: (idx == i) for i, k in enumerate(CH_KEYS)}
    m1 = rng.uniform(1.0, 2.2, size=n)
    m2 = rng.uniform(1.0, 2.2, size=n)
    from grb_classification import bns_display_classes

    class_masks = bns_display_classes(m1, m2)
    w = rng.uniform(0.1, 5.0, size=n)
    ct = channel_class_crosstab(channel_masks, class_masks, w, normalise="channel")
    row_sums = ct.to_numpy().sum(axis=1)
    for ch, rs in zip(CH_KEYS, row_sums):
        # Every synthetic channel is populated, so every row must sum to 1.
        assert rs == pytest.approx(1.0, abs=1e-9), f"row {ch} sums to {rs}"


def test_grid_scan_npz_schema_roundtrip(tmp_path):
    """The cached results carry every array the Section 3.4 figure cells read.

    Builds an NPZ with the schema the 3.4 scan actually writes and asserts
    the keys and shapes are internally consistent (20 models, 4 BNS classes,
    3 BHNS classes, 5 channels).  This is the contract between the scan
    cell and the figure cells; a dropped or renamed array fails here rather
    than in the notebook.
    """
    n_models = 20
    n_bins = 45
    path = tmp_path / "grid_scan_results.npz"
    np.savez(
        path,
        suffixes=np.array([f"m{i}" for i in range(n_models)]),
        families=np.array(["fiducial"] * n_models),
        R0_bns=np.zeros(n_models),
        R0_bhns=np.zeros(n_models),
        frac_bns=np.zeros((n_models, len(BNS_CLASS_KEYS))),
        frac_bhns=np.zeros((n_models, len(BHNS_CLASS_KEYS))),
        fracerr_bns=np.zeros((n_models, len(BNS_CLASS_KEYS))),
        fracerr_bhns=np.zeros((n_models, len(BHNS_CLASS_KEYS))),
        bootlo_bns=np.zeros((n_models, len(BNS_CLASS_KEYS))),
        boothi_bns=np.zeros((n_models, len(BNS_CLASS_KEYS))),
        bootlo_bhns=np.zeros((n_models, len(BHNS_CLASS_KEYS))),
        boothi_bhns=np.zeros((n_models, len(BHNS_CLASS_KEYS))),
        dropped_bns=np.zeros(n_models),
        dropped_bhns=np.zeros(n_models),
        chfrac_bns=np.zeros((n_models, len(CH_KEYS))),
        chfrac_bhns=np.zeros((n_models, len(CH_KEYS))),
        crosstab_bns=np.zeros((n_models, len(CH_KEYS), len(BNS_CLASS_KEYS))),
        r0frac_bns=np.zeros((n_models, len(BNS_CLASS_KEYS))),
        r0frac_bhns=np.zeros((n_models, len(BHNS_CLASS_KEYS))),
        r0chfrac_bns=np.zeros((n_models, len(CH_KEYS))),
        r0chfrac_bhns=np.zeros((n_models, len(CH_KEYS))),
        r0sb_kvl=np.zeros((n_models, 2)),
        r0lb_spin=np.zeros((n_models, 5)),
        spin_grid=np.array([0.0, 0.3, 0.5, 0.7, 0.9]),
        mbh_hist=np.zeros((n_models, n_bins)),
        mtot_hist=np.zeros((n_models, n_bins)),
        mbh_bins=np.linspace(2.0, 25.0, n_bins + 1),
        mtot_bins=np.linspace(2.0, 6.0, n_bins + 1),
        bns_class_keys=np.array(BNS_CLASS_KEYS),
        bhns_class_keys=np.array(BHNS_CLASS_KEYS),
        norm=np.array(f"M_SF_SIM|TNG100-1 S(Z,z) data|{LOADER_SELECTION}"),
        ch_keys=np.array(CH_KEYS),
    )
    d = np.load(path, allow_pickle=False)
    assert GRID_SCAN_KEYS <= set(d.files)
    assert d["frac_bns"].shape == (n_models, 4)
    assert d["frac_bhns"].shape == (n_models, 3)
    assert d["crosstab_bns"].shape == (n_models, 5, 4)
    assert d["mbh_bins"].shape[0] == d["mbh_hist"].shape[1] + 1
    assert d["mtot_bins"].shape[0] == d["mtot_hist"].shape[1] + 1


def test_cached_grid_scan_on_disk_matches_the_schema():
    """The tracked npz carries the schema, not just the synthetic one above.

    The roundtrip test builds its own file, so on its own it cannot catch the
    scan writing a different set of arrays than the figure cells read.  This
    one reads the checked-in cache when it is present.
    """
    from grb_classification import BNS_SCHEME_DEFAULT

    path = Path(__file__).resolve().parents[2] / "plots" / "cache" / "grid_scan_results.npz"
    if not path.exists():
        pytest.skip("plots/cache/grid_scan_results.npz not present")
    d = np.load(path, allow_pickle=False)
    missing = GRID_SCAN_KEYS - set(d.files)
    assert not missing, f"cache is missing {sorted(missing)}"
    n = d["suffixes"].shape[0]
    assert d["frac_bns"].shape == (n, len(BNS_CLASS_KEYS))
    assert d["crosstab_bns"].shape == (n, len(CH_KEYS), len(BNS_CLASS_KEYS))
    # Section 3.4 draws share times R(z=0); each row is a partition.
    for key in ("r0frac_bns", "r0frac_bhns", "r0chfrac_bns", "r0chfrac_bhns"):
        rows = d[key][~np.isnan(d[key]).any(axis=1)]
        assert np.allclose(rows.sum(axis=1), 1.0, atol=1e-10), key
        assert np.all(rows >= 0.0), key
    # Section 3.4 rejects a cache written under the retired per-model
    # w_000 normalisation or integrated over the Levina fit instead of the
    # TNG100-1 S(Z, z) table, or with star formation from a z other than the
    # Levina et al. (2026, v2, Sec. IV.1.1) start of z = 14.
    assert str(d["norm"]) == (
        f"M_SF_SIM|TNG100-1 S(Z,z) data|{LOADER_SELECTION}|{BNS_SCHEME_DEFAULT}"
        f"|zSF={Z_FIRST_SF_LEVINA26:g}"
    )


def test_scan_suffix_order_matches_registry():
    """The scan iterates ALL_MODEL_SUFFIXES in registry order."""
    from grb_io import ALL_MODEL_SUFFIXES, BROEKGAARDEN21_MODELS

    assert ALL_MODEL_SUFFIXES == list(BROEKGAARDEN21_MODELS)
    assert ALL_MODEL_SUFFIXES[0] == "A"
    assert len(ALL_MODEL_SUFFIXES) == 20


def test_bns_channel_fractions_sum_to_one():
    """The five Broekgaarden I-V channels partition the population.

    Section 3.4 draws one rate per channel from exactly these five masks; the
    rates only add up to the total if the partition stays closed.
    """
    from grb_population import classify_formation_channels

    rng = np.random.default_rng(11)
    n = 5000
    chan = classify_formation_channels(
        mt1_star1=rng.integers(0, 2, size=n).astype(bool),
        mt1_CE=rng.integers(0, 2, size=n).astype(bool),
        mt1_K1=rng.integers(-1, 14, size=n),
        mt1_K2=rng.integers(-1, 14, size=n),
        mt2_star2=rng.integers(0, 2, size=n).astype(bool),
        mt2_CE=rng.integers(0, 2, size=n).astype(bool),
        mt2_K2=rng.integers(-1, 14, size=n),
    )
    w = rng.uniform(0.1, 5.0, size=n)
    masks = np.stack([chan[k] for k in CH_KEYS])
    frac = (masks * w).sum(-1) / w.sum()
    assert frac.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(frac >= 0.0)


def test_drop_nan_channel_rows_filters_and_stays_aligned():
    """Models with an unaligned channel group (NaN fractions) drop out.

    A NaN channel share draws no marker; the kept rows, rates, and suffix
    labels must stay row-aligned after the filter.
    """
    frac = np.array([[0.2, 0.8], [np.nan, np.nan], [0.5, 0.5]])
    R = np.array([10.0, 20.0, 30.0])
    suf = np.array(["A", "L", "K"])
    good = ~np.isnan(frac).any(axis=1)
    assert list(suf[good]) == ["A", "K"]
    assert R[good].tolist() == [10.0, 30.0]
    assert frac[good].shape == (2, 2)


def test_local_rates_against_lvk_and_pracchia_salafia():
    """The counts printed under the 3.4 figure, from the tracked cache.

    The short-GRB band is Pracchia and Salafia (2026, v2) Table 2, ELF with a
    power-law DTD: log10 R0 = 1.92 (+1.50, -0.92), 90 percent, no beaming
    factor, set against merger rates directly in their Sec. 3.3.
    """
    from grb_io import BROEKGAARDEN22_PAPER_II_LETTERS
    from grb_rates import (
        LVK_GWTC5_LOCAL_RATES,
        PRACCHIA_SALAFIA_2026_ELF_POWERLAW,
        PRACCHIA_SALAFIA_2026_QUSJ_LOGNORMAL,
    )

    path = Path(__file__).resolve().parents[2] / "plots" / "cache" / "grid_scan_results.npz"
    if not path.exists():
        pytest.skip("plots/cache/grid_scan_results.npz not present")
    d = np.load(path, allow_pickle=False)
    letters = np.array([BROEKGAARDEN22_PAPER_II_LETTERS[str(s)] for s in d["suffixes"]])
    sb = d["R0_bns"] * d["r0frac_bns"][:, 0]
    lb_bns = d["R0_bns"] * d["r0frac_bns"][:, 1:3].sum(axis=1)
    lb_bhns = d["R0_bhns"] * d["r0frac_bhns"][:, 0]

    ps = PRACCHIA_SALAFIA_2026_ELF_POWERLAW
    lo = 10.0 ** (ps["log10_R0"] - ps["log10_R0_minus90"])
    mid = 10.0 ** ps["log10_R0"]
    hi = 10.0 ** (ps["log10_R0"] + ps["log10_R0_plus90"])
    assert (lo, mid, hi) == pytest.approx((10.0, 83.2, 2630.0), rel=1e-3)
    assert set(letters[(sb < lo) | (sb > hi)]) == {"E", "L"}
    assert set(letters[sb > mid]) == {"Q"}

    def n_inside(rate, kind):
        band = LVK_GWTC5_LOCAL_RATES[kind]
        return int(((rate >= band["R_lo"]) & (rate <= band["R_hi"])).sum())

    assert n_inside(d["R0_bns"], "BNS") == 19
    assert n_inside(sb, "BNS") == 18
    assert n_inside(lb_bns, "BNS") == 5
    assert n_inside(d["R0_bhns"], "NSBH") == 7
    assert n_inside(lb_bhns, "NSBH") == 3
    assert sb.min() == pytest.approx(0.43, abs=0.01)
    assert sb.max() == pytest.approx(96.9, abs=0.1)

    # Structured-jet fit, log-normal DTD: 2.25 (+0.53, -0.50) dex.
    qj = PRACCHIA_SALAFIA_2026_QUSJ_LOGNORMAL
    q_lo = 10.0 ** (qj["log10_R0"] - qj["log10_R0_minus90"])
    q_hi = 10.0 ** (qj["log10_R0"] + qj["log10_R0_plus90"])
    assert (q_lo, q_hi) == pytest.approx((56.2, 602.6), rel=1e-3)
    assert set(letters[(sb >= q_lo) & (sb <= q_hi)]) == {"J", "Q"}

    # Lower mass edge at 1.04 and 1.24 M_TOV, the 68 percent ends of Chen and
    # Gottlieb (2026, v2) Table 1.  A higher edge can only shrink the class.
    edge = d["R0_bns"][:, None] * d["r0sb_kvl"]
    assert np.all(edge[:, 0] >= sb * (1 - 1e-12)) and np.all(edge[:, 1] <= sb * (1 + 1e-12))
    a = int(np.flatnonzero(letters == "A")[0])
    assert edge[a] == pytest.approx([22.9, 3.0], abs=0.05)
    assert [int(((e >= lo) & (e <= hi)).sum()) for e in edge.T] == [19, 3]


def test_bhns_lbgrb_rate_over_bh_spin():
    """The printed lbGRB (BHNS) rate at each BH spin; the star is a_BH = 0.5.

    A higher prograde spin shrinks the ISCO and can only add disk mass, so the
    rate rises with spin; at 0.3 and below it is under 0.1 in every model.
    """
    from grb_classification import A_BH_FID
    from grb_io import BROEKGAARDEN22_PAPER_II_LETTERS
    from grb_rates import LVK_GWTC5_LOCAL_RATES

    path = Path(__file__).resolve().parents[2] / "plots" / "cache" / "grid_scan_results.npz"
    if not path.exists():
        pytest.skip("plots/cache/grid_scan_results.npz not present")
    d = np.load(path, allow_pickle=False)
    spins, share = d["spin_grid"], d["r0lb_spin"]
    assert spins.tolist() == [0.0, 0.3, 0.5, 0.7, 0.9]
    np.testing.assert_allclose(share[:, spins == A_BH_FID][:, 0], d["r0frac_bhns"][:, 0])
    assert np.all(np.diff(share, axis=1) >= 0.0)

    rate = d["R0_bhns"][:, None] * share
    assert rate[:, spins <= 0.3].max() < 0.1
    letters = [BROEKGAARDEN22_PAPER_II_LETTERS[str(s)] for s in d["suffixes"]]
    assert rate[letters.index("A")] == pytest.approx([0.0, 0.0, 3.11, 11.3, 43.9], abs=0.06)
    assert rate[letters.index("L")][-1] == pytest.approx(157, abs=1.5)
    band = LVK_GWTC5_LOCAL_RATES["NSBH"]
    inside = ((rate >= band["R_lo"]) & (rate <= band["R_hi"])).sum(axis=0)
    assert inside.tolist() == [0, 0, 3, 11, 5]
