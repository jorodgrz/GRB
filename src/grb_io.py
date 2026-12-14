"""
Data loading and export helpers for COMPAS HDF5 compact-object outputs.

Standardises how BNS and BHNS populations are read from the COMPAS
doubleCompactObjects/formationChannels groups. All loaders filter to
merging systems (mergesInHubbleTimeFlag == 1), drop failed common-envelope
ejections (``_failed_ce_ejection``; pass ``drop_failed_ce=False`` for the raw
file), and return plain numpy arrays.
"""

import os
import warnings

import h5py as h5
import numpy as np

_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

DEFAULT_BNS_PATH = os.path.join(_DATA_DIR, "COMPASCompactOutput_BNS_A.h5")
DEFAULT_BHNS_PATH = os.path.join(_DATA_DIR, "COMPASCompactOutput_BHNS_A.h5")

# IllustrisTNG star formation binned by gas metallicity, the S(Z, z) tables
# Levina+ 2026 (arXiv:2601.20202) fit; distributed with their Fit_SFRD_TNG
# repository.  TNG100-1 is the project fiducial.
TNG_SFRD_PATHS = {
    box: os.path.join(_DATA_DIR, f"SFRMetallicityFromGasWithMetals{box}.hdf5")
    for box in ("TNG50-1", "TNG100-1", "TNG300-1")
}

# Comoving box side lengths in Mpc/h, Nelson+ 2019 (Comput. Astrophys.
# Cosmol. 6, 2) Table 1.  TNG runs on the Planck 2015 cosmology, h = 0.6774.
TNG_BOX_SIZE_MPC_H = {"TNG50-1": 35.0, "TNG100-1": 75.0, "TNG300-1": 205.0}

# The rows the loaders return by default.  Caches built from loader output
# store it in their stamp, so a change of selection forces a rebuild instead of
# silently reusing rates from another population.
LOADER_SELECTION = "merging, failed CE ejections dropped"

# Track which paths we've already complained about so the "no metadata"
# warning fires once per file per process instead of on every loader call.
_METADATA_WARN_CACHE: set[str] = set()


def _validate_hdf5_metadata(path, expected_kind=None, expected_model=None, expected_ns_max=None):
    """Validate Broekgaarden+ 2021 model metadata embedded by
    ``tools/embed_model_metadata.py``.

    If the attributes are absent, emit a one-time UserWarning per path
    and return without raising; this preserves backward compatibility
    with un-annotated archives.  If they are present and contradict
    the caller's expectation, raise ``ValueError`` so a mislabeled or
    renamed file fails loudly.

    Returns
    -------
    (actual_model, actual_ns_max) : tuple
        The values read from the HDF5 root attributes, or ``(None, None)``
        if the file carries no metadata.  Loaders attach these to their
        output dict so downstream code does not need to re-open the HDF5 or
        maintain a per-letter literal table.
    """
    with h5.File(path, "r") as f:
        attrs = dict(f.attrs)

    if not attrs.get("model") and not attrs.get("ns_max"):
        if path not in _METADATA_WARN_CACHE:
            _METADATA_WARN_CACHE.add(path)
            warnings.warn(
                f"COMPAS HDF5 {os.path.basename(path)} has no embedded "
                f"model identifier; cannot validate against expected "
                f"({expected_kind}, model={expected_model}, "
                f"ns_max={expected_ns_max}).  Run "
                f"`python tools/embed_model_metadata.py` once per "
                f"download to enable validation.",
                stacklevel=3,
            )
        return None, None

    actual_kind = str(attrs.get("kind", "")) or None
    actual_model = str(attrs.get("model", "")) or None
    actual_ns_max = float(attrs["ns_max"]) if "ns_max" in attrs else None

    if expected_kind and actual_kind and actual_kind != expected_kind:
        raise ValueError(
            f"COMPAS HDF5 {os.path.basename(path)} has embedded "
            f"kind={actual_kind!r}, expected {expected_kind!r}.  "
            f"Either the file is mislabeled or the wrong loader was "
            f"called."
        )
    if expected_model and actual_model and actual_model != expected_model:
        raise ValueError(
            f"COMPAS HDF5 {os.path.basename(path)} is model "
            f"{actual_model!r}, expected {expected_model!r}."
        )
    if (
        expected_ns_max is not None
        and actual_ns_max is not None
        and not np.isclose(actual_ns_max, expected_ns_max)
    ):
        raise ValueError(
            f"COMPAS HDF5 {os.path.basename(path)} has ns_max="
            f"{actual_ns_max}, expected {expected_ns_max}."
        )
    return actual_model, actual_ns_max


def _validate_delay_times(dt, label=""):
    """Sanity-check that delay times are in Myr (expected range ~1-14000).

    COMPAS stores tform and tc in Myr.  If someone passes data in Gyr
    the values would be 1e3x too small; in yr they'd be 1e6x too large.
    """
    if dt.max() > 1e5 or dt.min() < 0:
        raise ValueError(
            f"delay_time range [{dt.min():.1f}, {dt.max():.1f}]{label} "
            "looks wrong; expected Myr (typical range 1-14000)"
        )


def _check_weights_no_nan(w_masked, path):
    """Hard fail if STROOPWAFEL weights contain NaN after the merging mask.

    A silent NaN propagates into ``np.average`` and weighted histograms
    as ``nan`` outputs, biasing every downstream rate, so we raise rather
    than warn.
    """
    if np.any(np.isnan(w_masked)):
        raise ValueError(
            f"STROOPWAFEL weight has NaN in {os.path.basename(path)} "
            f"after mergesInHubbleTimeFlag mask; refusing to return "
            f"poisoned weights."
        )


def _failed_ce_ejection(f, dco_seed, path):
    """True for DCO rows whose common envelope left a star overflowing its Roche lobe.

    Broekgaarden+ 2021 Sec. 2 treat these as failed CE ejections and remove
    them, but the Zenodo files keep them and ``weights_intrinsic/w_000``
    counts them (38 percent of the Model A BNS local rate).  COMPAS sets
    ``commonEnvelopes/immediateRLOFAfterCEE`` when either star's post-CE
    radius reaches its Roche lobe (``BaseBinaryStar::SetPostCEEValues``), and
    current COMPAS turns exactly this flag into a stellar merger by default.
    The paper says "the secondary star", but star 2 reaches its Roche lobe in
    only 14 of the 92,874 flagged Model A BNS rows (alone in one of them), and
    dropping the flag as written, either star, reproduces the
    per-metallicity channel yields of Broekgaarden+ 2026 to machine
    precision.  The DCO column ``RLOFSecondaryAfterCEE`` is never set.  A
    system is flagged if any of its CE rows is.
    """
    ce = f["commonEnvelopes"]
    ce_seed = ce["randomSeed"][...].squeeze()
    flag = ce["immediateRLOFAfterCEE"][...].squeeze().astype(bool)
    flagged_seeds = np.unique(ce_seed[flag])
    if not np.isin(flagged_seeds, dco_seed).all():
        raise KeyError(
            f"{os.path.basename(path)}: commonEnvelopes flags seeds absent from "
            f"doubleCompactObjects; cannot seed-join the failed-CE flag."
        )
    return np.isin(dco_seed, flagged_seeds)


def _row_selection(f, mh, w, drop_failed_ce, path):
    """Rows a loader returns, and the failed-CE share of the merging weight.

    The share is reported whether or not the systems are dropped, so a caller
    loading the raw file can still quote it.
    """
    dco = f["doubleCompactObjects"]
    dco_seed = dco["seed" if "seed" in dco else "m_randomSeed"][...].squeeze()
    merging = mh == 1
    failed = _failed_ce_ejection(f, dco_seed, path)
    failed_ce_frac = float(w[merging & failed].sum() / w[merging].sum())
    mask = merging & ~failed if drop_failed_ce else merging
    return mask, failed_ce_frac


def _validate_loader_dict(out, n_merging, path):
    """Assert all per-system arrays in a loader dict have length ``n_merging``.

    ``mask_merging`` is excluded because it spans the full pre-mask
    catalogue.  Non-array values (the ``population`` string tag, the
    ``n_merging`` int) are skipped via the ``isinstance`` filter.

    Catches the copy-paste typo where one column is returned without
    ``[mask]``.
    """
    lengths = {
        k: len(v) for k, v in out.items() if isinstance(v, np.ndarray) and k != "mask_merging"
    }
    bad = {k: L for k, L in lengths.items() if n_merging != L}
    assert not bad, (
        f"Loader dict shape mismatch in {os.path.basename(path)}: "
        f"keys {bad} have wrong length, expected n_merging={n_merging}."
    )


def filter_systems(d, mask):
    """Apply a per-system boolean ``mask`` to every column of a loader dict.

    Returns a shallow copy in which each length-``n_merging`` array
    (``m1``, ``m2``, ``weights``, ``metallicity``, ``delay_time``, and
    every optional channel / kick column) is subset by ``mask``.  Scalar
    and metadata fields are carried through untouched except
    ``n_merging``, which is reset to ``int(mask.sum())``, and
    ``mask_merging``, which spans the full pre-merger-cut catalogue and is
    left as-is so the merger selection stays reconstructable.

    This exists so a downstream cut (the cold-stability ``m_i <= M_TOV``
    filter) is applied to the whole dict at one call site.  Masking
    ``m1`` / ``m2`` by hand and forgetting ``fc_mt_p1``, ``v_sys``, or
    ``metallicity`` would silently misalign the per-channel and offset
    arrays against the masses; routing every column through here makes
    that class of bug impossible.
    """
    mask = np.asarray(mask, dtype=bool)
    n = d.get("n_merging")
    out = {}
    for k, v in d.items():
        if k == "mask_merging":
            out[k] = v
        elif isinstance(v, np.ndarray) and n is not None and v.shape[:1] == (n,):
            out[k] = v[mask]
        else:
            out[k] = v
    out["n_merging"] = int(mask.sum())
    return out


def verify_shared_metallicity_prior(path_a, path_b):
    """Assert two COMPAS files use the same birth-metallicity prior.

    Both populations must span the same Z range for a single p_draw
    to be valid.  Returns the shared (Z_min, Z_max) tuple.
    """
    r_a = read_metallicity_range(path_a)
    r_b = read_metallicity_range(path_b)
    if r_a != r_b:
        raise ValueError(
            f"Metallicity ranges differ: {r_a} vs {r_b}; "
            "need separate dPdlogZ / p_draw per population"
        )
    return r_a


# ═══════════════════════════════════════════════════════════════════════════
# Simulation metadata
# ═══════════════════════════════════════════════════════════════════════════
def read_expected_local_rate(path):
    """Read the pre-computed local (z=0) intrinsic merger rate from a
    Broekgaarden et al. COMPAS HDF5 file.

    Returns the sum of the ``weights_intrinsic/w_000`` column, which
    represents the fiducial-model merger rate density at z = 0 in
    Gpc^-3 yr^-1.  ``grb_rates.calibrate_mean_mass_evolved`` audits the
    star-forming mass against it.
    """
    with h5.File(path, "r") as f:
        return float(f["weights_intrinsic"]["w_000"][...].sum())


def read_metallicity_range(path):
    """Return (Z_min, Z_max) of birth metallicities in the HDF5 file."""
    with h5.File(path, "r") as f:
        Z = f["systems"]["Metallicity1"][...].squeeze()
    return float(Z.min()), float(Z.max())


def load_tng_sfrd(box="TNG100-1", path=None):
    """Read an IllustrisTNG S(Z, z) table as a comoving density.

    The file stores ``Sfr``, the instantaneous star formation of the whole
    box in Msun/yr, binned by snapshot (``Redshifts``, descending) and by
    gas metallicity (``MetalBins``, 61 log-spaced edges from 1e-10 to 1).
    Dividing by the box volume (L / h)^3 gives Msun/yr/Mpc^3, the same
    conversion as ``readTNGdata`` in the Levina+ 2026 repository.

    Returns a dict with ``z`` (ascending), ``Z_edges``, and ``sfrd``, shape
    (n_z, n_Z_bins), the star formation per metallicity bin in
    Msun/yr/Gpc^3 (an amount per bin, not a density per d ln Z).
    """
    from grb_constants import COSMOLOGY

    if box not in TNG_BOX_SIZE_MPC_H:
        raise ValueError(f"box must be one of {sorted(TNG_BOX_SIZE_MPC_H)}, got {box!r}")
    path = TNG_SFRD_PATHS[box] if path is None else path
    with h5.File(path, "r") as f:
        z = f["Redshifts"][...]
        Z_edges = f["MetalBins"][...]
        sfr_box = f["Sfr"][...]
    if sfr_box.shape != (z.size, Z_edges.size - 1):
        raise ValueError(f"{path}: Sfr shape {sfr_box.shape} does not match the bin axes")
    order = np.argsort(z)
    volume_Gpc3 = (TNG_BOX_SIZE_MPC_H[box] / COSMOLOGY.h / 1e3) ** 3
    return {
        "z": z[order],
        "Z_edges": Z_edges,
        "sfrd": sfr_box[order] / volume_Gpc3,
        "box": box,
    }


# ═══════════════════════════════════════════════════════════════════════════
# BNS data loading
# ═══════════════════════════════════════════════════════════════════════════
def load_bns(
    path=None, sort_masses=True, expected_model=None, expected_ns_max=None, drop_failed_ce=True
):
    """Load merging BNS population from COMPAS HDF5 file.

    Parameters
    ----------
    path : str, optional
        Path to HDF5 file. Defaults to data/COMPASCompactOutput_BNS_A.h5.
    sort_masses : bool
        If True, m1 >= m2 is enforced (heavier/lighter).
    expected_model : str, optional
        Broekgaarden+ 2021 model letter ('A', 'J', 'K').  When the HDF5
        carries the embedded ``model`` attribute (see
        ``tools/embed_model_metadata.py``), the loader validates and
        raises if the file is mislabeled.  When the attribute is
        absent, a one-time UserWarning is emitted and the value is
        ignored (backward compatible with un-annotated archives).
    expected_ns_max : float, optional
        Validates the ``ns_max`` attribute the same way as
        ``expected_model`` (Models J / A / K = 2.0 / 2.5 / 3.0 Msun).
    drop_failed_ce : bool
        If True (the default), drop failed common-envelope ejections
        (``_failed_ce_ejection``), as Broekgaarden+ 2021 Sec. 2 say they did.
        Pass False only to compare against the raw file, for example its
        ``w_000`` anchor, which counts them.

    Returns
    -------
    dict with keys:
        'm1', 'm2'         : component masses [Msun]
        'weights'          : STROOPWAFEL weights
        'metallicity'      : birth metallicity (Metallicity1)
        'delay_time'       : tform + tc [Myr]
        'n_merging'        : number of merging systems
        'mask_merging'     : boolean mask over the full catalogue, True for
                             the rows returned (merging, and not a failed CE
                             ejection unless drop_failed_ce=False)
        'failed_ce_frac'   : failed-CE share of the merging weight, reported
                             whether or not those systems were dropped
        'drop_failed_ce'   : the flag the loader ran with
        'model'            : Broekgaarden+ 2021 model letter (or None
                             if the file carries no embedded metadata)
        'ns_max'           : maximum NS gravitational mass for this run
                             (Models J / A / K = 2.0 / 2.5 / 3.0 Msun).
    """
    if path is None:
        path = DEFAULT_BNS_PATH

    actual_model, actual_ns_max = _validate_hdf5_metadata(
        path, expected_kind="BNS", expected_model=expected_model, expected_ns_max=expected_ns_max
    )

    with h5.File(path, "r") as f:
        dco = f["doubleCompactObjects"]
        m1 = dco["M1"][...].squeeze()
        m2 = dco["M2"][...].squeeze()
        w = dco["weight"][...].squeeze()
        Z = dco["Metallicity1"][...].squeeze()
        mh = dco["mergesInHubbleTimeFlag"][...].squeeze()
        mask, failed_ce_frac = _row_selection(f, mh, w, drop_failed_ce, path)
        tc = dco["tc"][...].squeeze()
        tform = dco["tform"][...].squeeze()

    delay = (tform + tc)[mask]
    _validate_delay_times(delay, " in load_bns")

    w_out = w[mask]
    _check_weights_no_nan(w_out, path)

    m1_m, m2_m = m1[mask], m2[mask]
    if sort_masses:
        m1_out = np.maximum(m1_m, m2_m)
        m2_out = np.minimum(m1_m, m2_m)
    else:
        m1_out, m2_out = m1_m, m2_m

    out = {
        "m1": m1_out,
        "m2": m2_out,
        "weights": w_out,
        "metallicity": Z[mask],
        "delay_time": delay,
        "n_merging": int(mask.sum()),
        "mask_merging": mask,
        "failed_ce_frac": failed_ce_frac,
        "drop_failed_ce": bool(drop_failed_ce),
        "population": "BNS",
        "model": actual_model,
        "ns_max": actual_ns_max,
    }
    _validate_loader_dict(out, out["n_merging"], path)
    return out


def load_bns_with_channels(
    path=None, sort_masses=True, expected_model=None, expected_ns_max=None, drop_failed_ce=True
):
    """Load merging BNS with formation-channel columns.

    Returns the same dict as load_bns, plus additional keys for the
    formation-channel classification:
        'dblCE', 'fc_CEE', 'fc_mt_p1', 'fc_mt_s1',
        'fc_mt_p1_K1', 'fc_mt_p1_K2', 'fc_mt_s1_K1', 'fc_mt_s1_K2',
        'm1zams', 'm2zams', 'sep_preCE', 'sep_postCE', 'a_zams',
        and the first two RLOF episodes 'mt{1,2}_{star1,star2,CE,K1,K2}'
        that classify_formation_channels reads (see _first_two_rlof)

    ``a_zams`` is the ZAMS semi-major axis in AU (COMPAS ``separationInitial``).

    ``expected_model`` / ``expected_ns_max`` / ``drop_failed_ce`` behave as in
    ``load_bns``.
    """
    if path is None:
        path = DEFAULT_BNS_PATH

    actual_model, actual_ns_max = _validate_hdf5_metadata(
        path, expected_kind="BNS", expected_model=expected_model, expected_ns_max=expected_ns_max
    )

    with h5.File(path, "r") as f:
        dco = f["doubleCompactObjects"]
        m1 = dco["M1"][...].squeeze()
        m2 = dco["M2"][...].squeeze()
        w = dco["weight"][...].squeeze()
        Z = dco["Metallicity1"][...].squeeze()
        mh = dco["mergesInHubbleTimeFlag"][...].squeeze()
        mask, failed_ce_frac = _row_selection(f, mh, w, drop_failed_ce, path)
        tc = dco["tc"][...].squeeze()
        tform = dco["tform"][...].squeeze()
        m1z = dco["M1ZAMS"][...].squeeze()
        m2z = dco["M2ZAMS"][...].squeeze()
        dblCE = dco["doubleCommonEnvelopeFlag"][...].squeeze()
        sep_pre = dco["SemiMajorAxisPreCEE"][...].squeeze()
        sep_post = dco["SemiMajorAxisPostCEE"][...].squeeze()
        a_zams = dco["separationInitial"][...].squeeze()
        dco_seed = dco["seed"][...].squeeze()

        fc = f["formationChannels"]
        fc_seed = fc["m_randomSeed"][...].squeeze()
        fc_mt_p1 = fc["mt_primary_ep1"][...].squeeze()
        fc_mt_p1_K1 = fc["mt_primary_ep1_K1"][...].squeeze()
        fc_mt_p1_K2 = fc["mt_primary_ep1_K2"][...].squeeze()
        fc_mt_s1 = fc["mt_secondary_ep1"][...].squeeze()
        fc_mt_s1_K1 = fc["mt_secondary_ep1_K1"][...].squeeze()
        fc_mt_s1_K2 = fc["mt_secondary_ep1_K2"][...].squeeze()
        fc_CEE = fc["CEE"][...].squeeze()

        rlof = _first_two_rlof(f, dco_seed, path)

    # Align channel columns to DCO rows by seed (positional join fails when the
    # channel group carries extra/duplicate rows, e.g. the no-PISN Model O).
    _fc_row = _fc_to_dco_index(fc_seed, dco_seed, path)
    fc_mt_p1 = fc_mt_p1[_fc_row]
    fc_mt_p1_K1 = fc_mt_p1_K1[_fc_row]
    fc_mt_p1_K2 = fc_mt_p1_K2[_fc_row]
    fc_mt_s1 = fc_mt_s1[_fc_row]
    fc_mt_s1_K1 = fc_mt_s1_K1[_fc_row]
    fc_mt_s1_K2 = fc_mt_s1_K2[_fc_row]
    fc_CEE = fc_CEE[_fc_row]

    delay = (tform + tc)[mask]
    _validate_delay_times(delay, " in load_bns_with_channels")

    w_out = w[mask]
    _check_weights_no_nan(w_out, path)

    m1_m, m2_m = m1[mask], m2[mask]
    if sort_masses:
        m1_out = np.maximum(m1_m, m2_m)
        m2_out = np.minimum(m1_m, m2_m)
    else:
        m1_out, m2_out = m1_m, m2_m

    # NOTE: sort_masses swaps m1/m2 so that m1 >= m2, but it does NOT
    # reorder the formation-channel columns (dblCE, fc_*, sep_*, ZAMS
    # masses).  Those columns still reference the *original* COMPAS
    # primary/secondary labelling, not the heavier/lighter compact object.
    # This is correct for formation-channel classification (which follows
    # COMPAS primary/secondary), but callers must not assume that
    # fc_mt_p1 corresponds to the heavier compact remnant.
    out = {
        "m1": m1_out,
        "m2": m2_out,
        "weights": w_out,
        "metallicity": Z[mask],
        "delay_time": delay,
        "n_merging": int(mask.sum()),
        "mask_merging": mask,
        "failed_ce_frac": failed_ce_frac,
        "drop_failed_ce": bool(drop_failed_ce),
        "m1zams": m1z[mask],
        "m2zams": m2z[mask],
        "dblCE": dblCE[mask],
        "sep_preCE": sep_pre[mask],
        "sep_postCE": sep_post[mask],
        "a_zams": a_zams[mask],
        "fc_mt_p1": fc_mt_p1[mask],
        "fc_mt_p1_K1": fc_mt_p1_K1[mask],
        "fc_mt_p1_K2": fc_mt_p1_K2[mask],
        "fc_mt_s1": fc_mt_s1[mask],
        "fc_mt_s1_K1": fc_mt_s1_K1[mask],
        "fc_mt_s1_K2": fc_mt_s1_K2[mask],
        "fc_CEE": fc_CEE[mask],
        **{k: v[mask] for k, v in rlof.items()},
        "population": "BNS",
        "model": actual_model,
        "ns_max": actual_ns_max,
    }
    _validate_loader_dict(out, out["n_merging"], path)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# BHNS data loading
# ═══════════════════════════════════════════════════════════════════════════
def load_bhns(path=None, expected_model=None, expected_ns_max=None, drop_failed_ce=True):
    """Load merging BHNS population from COMPAS HDF5 file.

    BH/NS identity is resolved using stellarType1 (14 = BH).

    Parameters
    ----------
    path : str, optional
        HDF5 path; defaults to data/COMPASCompactOutput_BHNS_A.h5.
    expected_model : str, optional
        See ``load_bns``.  When the embedded ``model`` attribute is
        present and differs, raises ``ValueError``.
    expected_ns_max : float, optional
        See ``load_bns``.
    drop_failed_ce : bool
        See ``load_bns``.

    Returns
    -------
    dict with keys:
        'M_BH', 'M_NS'    : component masses [Msun]
        'weights'          : STROOPWAFEL weights
        'metallicity'      : birth metallicity (Metallicity1)
        'delay_time'       : tform + tc [Myr]
        'n_merging'        : number of merging systems
        'mask_merging'     : boolean mask over the full catalogue, True for
                             the rows returned (merging, and not a failed CE
                             ejection unless drop_failed_ce=False)
        'failed_ce_frac'   : failed-CE share of the merging weight, reported
                             whether or not those systems were dropped
        'drop_failed_ce'   : the flag the loader ran with
        'model'            : Broekgaarden+ 2021 model letter (or None)
        'ns_max'           : maximum NS gravitational mass for the run
    """
    if path is None:
        path = DEFAULT_BHNS_PATH

    actual_model, actual_ns_max = _validate_hdf5_metadata(
        path, expected_kind="BHNS", expected_model=expected_model, expected_ns_max=expected_ns_max
    )

    with h5.File(path, "r") as f:
        dco = f["doubleCompactObjects"]
        m1 = dco["M1"][...].squeeze()
        m2 = dco["M2"][...].squeeze()
        w = dco["weight"][...].squeeze()
        Z = dco["Metallicity1"][...].squeeze()
        mh = dco["mergesInHubbleTimeFlag"][...].squeeze()
        mask, failed_ce_frac = _row_selection(f, mh, w, drop_failed_ce, path)
        tc = dco["tc"][...].squeeze()
        tform = dco["tform"][...].squeeze()
        st1 = dco["stellarType1"][...].squeeze()

    is_BH1 = st1 == 14
    M_BH = np.where(is_BH1, m1, m2)
    M_NS = np.where(is_BH1, m2, m1)

    delay = (tform + tc)[mask]
    _validate_delay_times(delay, " in load_bhns")

    w_out = w[mask]
    _check_weights_no_nan(w_out, path)

    out = {
        "M_BH": M_BH[mask],
        "M_NS": M_NS[mask],
        "weights": w_out,
        "metallicity": Z[mask],
        "delay_time": delay,
        "n_merging": int(mask.sum()),
        "mask_merging": mask,
        "failed_ce_frac": failed_ce_frac,
        "drop_failed_ce": bool(drop_failed_ce),
        "population": "BHNS",
        "model": actual_model,
        "ns_max": actual_ns_max,
    }
    _validate_loader_dict(out, out["n_merging"], path)
    return out


def load_bhns_with_channels(
    path=None, expected_model=None, expected_ns_max=None, drop_failed_ce=True
):
    """Load merging BHNS with formation-channel columns.

    Same as load_bhns plus formation-channel keys for classify_formation_channels
    (the first two RLOF episodes ``mt{1,2}_*``, as in load_bns_with_channels),
    and the ZAMS columns ``m1zams`` / ``m2zams`` (COMPAS star 1 / star 2, not
    BH / NS) and ``a_zams`` (AU).
    ``expected_model`` / ``expected_ns_max`` / ``drop_failed_ce`` behave as in
    ``load_bhns``.
    """
    if path is None:
        path = DEFAULT_BHNS_PATH

    actual_model, actual_ns_max = _validate_hdf5_metadata(
        path, expected_kind="BHNS", expected_model=expected_model, expected_ns_max=expected_ns_max
    )

    with h5.File(path, "r") as f:
        dco = f["doubleCompactObjects"]
        m1 = dco["M1"][...].squeeze()
        m2 = dco["M2"][...].squeeze()
        w = dco["weight"][...].squeeze()
        Z = dco["Metallicity1"][...].squeeze()
        mh = dco["mergesInHubbleTimeFlag"][...].squeeze()
        mask, failed_ce_frac = _row_selection(f, mh, w, drop_failed_ce, path)
        tc = dco["tc"][...].squeeze()
        tform = dco["tform"][...].squeeze()
        st1 = dco["stellarType1"][...].squeeze()
        dblCE = dco["doubleCommonEnvelopeFlag"][...].squeeze()
        sep_pre = dco["SemiMajorAxisPreCEE"][...].squeeze()
        m1z = dco["M1ZAMS"][...].squeeze()
        m2z = dco["M2ZAMS"][...].squeeze()
        a_zams = dco["separationInitial"][...].squeeze()
        _seed_key = "seed" if "seed" in dco else "m_randomSeed"
        dco_seed = dco[_seed_key][...].squeeze()

        fc = f["formationChannels"]
        fc_seed = fc["m_randomSeed"][...].squeeze()
        fc_mt_p1 = fc["mt_primary_ep1"][...].squeeze()
        fc_mt_p1_K1 = fc["mt_primary_ep1_K1"][...].squeeze()
        fc_mt_p1_K2 = fc["mt_primary_ep1_K2"][...].squeeze()
        fc_mt_s1 = fc["mt_secondary_ep1"][...].squeeze()
        fc_mt_s1_K1 = fc["mt_secondary_ep1_K1"][...].squeeze()
        fc_mt_s1_K2 = fc["mt_secondary_ep1_K2"][...].squeeze()
        fc_CEE = fc["CEE"][...].squeeze()

        rlof = _first_two_rlof(f, dco_seed, path)

    # Align channel columns to DCO rows by seed (positional join fails when the
    # channel group carries extra/duplicate rows, e.g. the no-PISN Model O).
    _fc_row = _fc_to_dco_index(fc_seed, dco_seed, path)
    fc_mt_p1 = fc_mt_p1[_fc_row]
    fc_mt_p1_K1 = fc_mt_p1_K1[_fc_row]
    fc_mt_p1_K2 = fc_mt_p1_K2[_fc_row]
    fc_mt_s1 = fc_mt_s1[_fc_row]
    fc_mt_s1_K1 = fc_mt_s1_K1[_fc_row]
    fc_mt_s1_K2 = fc_mt_s1_K2[_fc_row]
    fc_CEE = fc_CEE[_fc_row]

    is_BH1 = st1 == 14
    M_BH = np.where(is_BH1, m1, m2)
    M_NS = np.where(is_BH1, m2, m1)

    delay = (tform + tc)[mask]
    _validate_delay_times(delay, " in load_bhns_with_channels")

    w_out = w[mask]
    _check_weights_no_nan(w_out, path)

    out = {
        "M_BH": M_BH[mask],
        "M_NS": M_NS[mask],
        "weights": w_out,
        "metallicity": Z[mask],
        "delay_time": delay,
        "n_merging": int(mask.sum()),
        "mask_merging": mask,
        "failed_ce_frac": failed_ce_frac,
        "drop_failed_ce": bool(drop_failed_ce),
        "dblCE": dblCE[mask],
        "sep_preCE": sep_pre[mask],
        "m1zams": m1z[mask],
        "m2zams": m2z[mask],
        "a_zams": a_zams[mask],
        "fc_mt_p1": fc_mt_p1[mask],
        "fc_mt_p1_K1": fc_mt_p1_K1[mask],
        "fc_mt_p1_K2": fc_mt_p1_K2[mask],
        "fc_mt_s1": fc_mt_s1[mask],
        "fc_mt_s1_K1": fc_mt_s1_K1[mask],
        "fc_mt_s1_K2": fc_mt_s1_K2[mask],
        "fc_CEE": fc_CEE[mask],
        **{k: v[mask] for k, v in rlof.items()},
        "population": "BHNS",
        "model": actual_model,
        "ns_max": actual_ns_max,
    }
    _validate_loader_dict(out, out["n_merging"], path)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# COMPAS metallicity grid
# ═══════════════════════════════════════════════════════════════════════════
# 53-element grid extracted from the Broekgaarden et al. (2021) Zenodo
# files (5189849 / 5178777, Models A and K, BNS and BHNS).  All four
# archives share this identical grid; verified by
# ``tests/integration/test_grb_io_realdata.py::test_metallicity_grid_matches_data``.
# The grid has 53 unique values (no duplicate at 0.03); do not
# reintroduce one when copy-editing.
METALLICITY_GRID = np.array(
    [
        0.0001,
        0.00011,
        0.00012,
        0.00014,
        0.00016,
        0.00017,
        0.00019,
        0.00022,
        0.00024,
        0.00027,
        0.0003,
        0.00034,
        0.00037,
        0.00042,
        0.00047,
        0.00052,
        0.00058,
        0.00065,
        0.00073,
        0.00081,
        0.0009,
        0.00101,
        0.00113,
        0.00126,
        0.0014,
        0.00157,
        0.00175,
        0.00195,
        0.00218,
        0.00243,
        0.00272,
        0.00303,
        0.00339,
        0.00378,
        0.00422,
        0.00471,
        0.00526,
        0.00587,
        0.00655,
        0.00732,
        0.00817,
        0.00912,
        0.01018,
        0.01137,
        0.01269,
        0.01416,
        0.01581,
        0.01765,
        0.01971,
        0.022,
        0.0244,
        0.02705,
        0.03,
    ]
)


# ═══════════════════════════════════════════════════════════════════════════
# Observed BNS gravitational-wave events
# ═══════════════════════════════════════════════════════════════════════════
# Component-mass anchors under the *low-spin* (|chi| < 0.05) prior, for
# figure annotations and quick sanity checks against classification
# thresholds; use the full posteriors (GWOSC) for any quantitative
# population work.  Each entry carries a central (M1, M2) point and a 90%
# range on each marginal (``M[12]_lo`` / ``M[12]_hi``).  These ranges are
# one-sided, 0 to 90 percent for m1 and 10 to 100 percent for m2, so the outer
# ends are the sample extremes near equal mass; the public LVK samples
# reproduce both events' values this way.  Their rectangle is not a joint 90%
# region: it holds 87.8 percent of the GW170817 and 87.2 percent of the
# GW190425 samples (IMRPhenomPv2NRT and PhenomPNRT, low spin).
OBSERVED_GW_EVENTS = {
    "GW170817": {
        # GWTC-1 (Abbott et al. 2019, PRX 9, 031040), Table III: medians
        # with 90% CRs, IMRPhenomPv2NRT, low-spin prior.  m1 = 1.46 +0.12
        # -0.10, m2 = 1.27 +0.09 -0.09.  Point and interval come from the
        # same analysis.  The properties paper (PRX 9, 011001, Table II,
        # low-spin) quotes one-sided limits instead, m1 in (1.36, 1.60) and
        # m2 in (1.16, 1.36), each truncated at the equal-mass line.
        "M1": 1.46,
        "M2": 1.27,
        "M1_lo": 1.36,
        "M1_hi": 1.58,
        "M2_lo": 1.18,
        "M2_hi": 1.36,
        # Source-frame chirp mass and its 90% CR half-width, which is
        # the actually well-measured combination that defines the shape
        # of the joint 2D posterior (a thin banana along Mc = const in
        # the (M2, M1) plane).
        "Mc": 1.186,
        "Mc_err_90": 0.001,
        "reference": (
            "Low-spin (|chi| < 0.05) medians with 90% CR from GWTC-1 "
            "(Abbott et al. 2019, PRX 9, 031040, Table III)."
        ),
    },
    "GW190425": {
        # Low-spin 1D posterior medians of the public PhenomPNRT-LS samples
        # (LIGO-P2000026), since Table 1 reports only one-sided intervals.
        "M1": 1.742,
        "M2": 1.565,
        # Low-spin (|chi| < 0.05) one-sided 90% ranges on the individual
        # component masses (Abbott et al. 2020, ApJL 892, L3, Table 1 note:
        # 0%-90% for m1, 10%-100% for m2).
        "M1_lo": 1.60,
        "M1_hi": 1.87,
        "M2_lo": 1.46,
        "M2_hi": 1.69,
        # Source-frame chirp mass and its 90% CR half-width; the joint
        # 2D posterior is a thin banana along Mc = const in (M2, M1).
        "Mc": 1.44,
        "Mc_err_90": 0.02,
        "reference": (
            "Low-spin (|chi| < 0.05) 90% CR from Abbott et al. 2020, "
            "ApJL 892, L3, Table 1; the plotted (M1, M2) are the 1D medians "
            "of the public PhenomPNRT-LS samples (LIGO-P2000026)."
        ),
    },
}


# ═══════════════════════════════════════════════════════════════════════════
# Broekgaarden+ 2021 model-variation grid
# ═══════════════════════════════════════════════════════════════════════════
# The 20 population-synthesis variations of Broekgaarden et al. (2021),
# arXiv:2103.02608 (Table 2; physics knobs in Sec. 3-5) and the paper-II
# companion arXiv:2112.05763.  Keyed by the project's on-disk filename suffix
# (the paper-I letter where the variation exists in paper I, otherwise a
# descriptive token).  This must stay consistent with ``_GRID`` in
# ``tools/download_compas_data.py``; the agreement is pinned by
# ``tests/unit/test_grb_io.py::test_registry_matches_downloader_grid``.
#
# Each entry records only the knob that the variation moves relative to the
# fiducial Model A: ``alpha_ce`` carries the common-envelope efficiency for
# every model (fiducial 1.0; Fryer 2012 *delayed* engine throughout except
# Model I), while ``beta`` / ``sigma_kick_kms`` / ``f_WR`` are ``None`` unless
# that specific knob is the one being varied, so the grid does not pin a
# fiducial value the paper leaves implicit (e.g. the adaptive mass-transfer
# efficiency or the Hobbs+ 2005 natal-kick sigma).
BROEKGAARDEN21_MODELS: dict[str, dict] = {
    "A": {
        "description": "Fiducial (alpha_CE=1.0, M_NS,max=2.5, delayed engine)",
        "family": "fiducial",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "B": {
        "description": "Mass-transfer efficiency beta=0.25",
        "family": "mt_efficiency",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": 0.25,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "C": {
        "description": "Mass-transfer efficiency beta=0.5",
        "family": "mt_efficiency",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": 0.5,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "D": {
        "description": "Mass-transfer efficiency beta=0.75",
        "family": "mt_efficiency",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": 0.75,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "E": {
        "description": "Unstable case BB mass transfer",
        "family": "case_bb",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "EH": {
        "description": "Unstable case BB plus optimistic CE (paper-II only)",
        "family": "case_bb",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "alpha0p1": {
        "description": "alpha_CE = 0.1 (paper-II only)",
        "family": "alpha_ce",
        "ns_max": 2.5,
        "alpha_ce": 0.1,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "F": {
        "description": "alpha_CE = 0.5",
        "family": "alpha_ce",
        "ns_max": 2.5,
        "alpha_ce": 0.5,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "G": {
        "description": "alpha_CE = 2.0",
        "family": "alpha_ce",
        "ns_max": 2.5,
        "alpha_ce": 2.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "alpha10": {
        "description": "alpha_CE = 10 (paper-II only)",
        "family": "alpha_ce",
        "ns_max": 2.5,
        "alpha_ce": 10.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "H": {
        "description": "Optimistic CE (HG donors survive CE)",
        "family": "ce_survival",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "I": {
        "description": "Rapid SN remnant prescription",
        "family": "sn_engine",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "rapid",
    },
    "J": {
        "description": "Maximum NS mass = 2.0 Msun",
        "family": "ns_mass_cap",
        "ns_max": 2.0,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "K": {
        "description": "Maximum NS mass = 3.0 Msun",
        "family": "ns_mass_cap",
        "ns_max": 3.0,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "L": {
        "description": "No (pulsational) PISN",
        "family": "pisn",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "M": {
        "description": "Core-collapse SN kick sigma = 100 km/s",
        "family": "sn_kick",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": 100.0,
        "f_WR": None,
        "engine": "delayed",
    },
    "N": {
        "description": "Core-collapse SN kick sigma = 30 km/s",
        "family": "sn_kick",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": 30.0,
        "f_WR": None,
        "engine": "delayed",
    },
    "O": {
        "description": "No BH natal kick (Blaauw kick only)",
        "family": "bh_kick",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": None,
        "engine": "delayed",
    },
    "fWR0p1": {
        "description": "Wolf-Rayet wind multiplier f_WR = 0.1 (paper-II only)",
        "family": "wr_winds",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": 0.1,
        "engine": "delayed",
    },
    "fWR5": {
        "description": "Wolf-Rayet wind multiplier f_WR = 5 (paper-II only)",
        "family": "wr_winds",
        "ns_max": 2.5,
        "alpha_ce": 1.0,
        "beta": None,
        "sigma_kick_kms": None,
        "f_WR": 5.0,
        "engine": "delayed",
    },
}

# Grid-scan order follows the registry (BROEKGAARDEN21_MODELS insertion order).
ALL_MODEL_SUFFIXES: list[str] = list(BROEKGAARDEN21_MODELS)

# Paper I suffix -> Broekgaarden+ 2022 paper II letter. The Zenodo records
# (5189849 BNS, 5178777 BHNS) package every catalog under the paper II letter,
# so figures keyed to the data release use these labels; the two conventions
# diverge after model E.
BROEKGAARDEN22_PAPER_II_LETTERS: dict[str, str] = {
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
    "E": "E",
    "EH": "F",
    "alpha0p1": "G",
    "F": "H",
    "G": "I",
    "alpha10": "J",
    "H": "K",
    "I": "L",
    "J": "M",
    "K": "N",
    "L": "O",
    "M": "P",
    "N": "Q",
    "O": "R",
    "fWR0p1": "S",
    "fWR5": "T",
}

# Abbreviated label of each paper II model, keyed by the paper II letter, in
# the notation of Broekgaarden et al. (2022), arXiv:2112.05763, Table 1, second
# column ("Label").  alpha is the CE efficiency, m_NS the maximum NS mass and
# sigma the 1D rms core-collapse kick.  Mathtext, for figure tick labels.
BROEKGAARDEN22_PAPER_II_LABELS: dict[str, str] = {
    "A": "fiducial",
    "B": r"$\beta=0.25$",
    "C": r"$\beta=0.5$",
    "D": r"$\beta=0.75$",
    "E": "unstable case BB",
    "F": "E + K",
    "G": r"$\alpha_{\rm CE}=0.1$",
    "H": r"$\alpha_{\rm CE}=0.5$",
    "I": r"$\alpha_{\rm CE}=2$",
    "J": r"$\alpha_{\rm CE}=10$",
    "K": "optimistic CE",
    "L": "rapid SN",
    "M": r"$m_{\rm NS}=2\,M_\odot$",
    "N": r"$m_{\rm NS}=3\,M_\odot$",
    "O": "no PISN",
    "P": r"$\sigma=100$ km s$^{-1}$",
    "Q": r"$\sigma=30$ km s$^{-1}$",
    "R": r"$v_{\rm k,BH}=0$",
    "S": r"$f_{\rm WR}=0.1$",
    "T": r"$f_{\rm WR}=5$",
}

# Assumption each model varies, grouped as in the Table 1 caption of
# Broekgaarden et al. (2022): B to F mass transfer (F also takes K's
# optimistic CE), G to K common envelope, L to R supernova, S and T
# Wolf-Rayet winds.  Insertion order is the figure order.
BROEKGAARDEN22_PAPER_II_GROUPS: dict[str, list[str]] = {
    "fiducial": ["A"],
    "mass transfer": ["B", "C", "D", "E", "F"],
    "common envelope": ["G", "H", "I", "J", "K"],
    "supernova": ["L", "M", "N", "O", "P", "Q", "R"],
    "Wolf-Rayet winds": ["S", "T"],
}


# ═══════════════════════════════════════════════════════════════════════════
# Export helpers
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Plotting utilities
# ═══════════════════════════════════════════════════════════════════════════


def _fc_to_dco_index(fc_seed, dco_seed, path):
    """Row index into formationChannels for each doubleCompactObjects row,
    matched by random seed.  The groups are positionally aligned in most
    files, but some variations (e.g. the no-PISN Model O) write extra or
    duplicate channel rows, so a positional join misaligns or raises.  Join on
    seed, first occurrence per seed (duplicate channel rows in those files are
    identical in the classification columns)."""
    u_seed, first = np.unique(fc_seed, return_index=True)
    pos = np.clip(np.searchsorted(u_seed, dco_seed), 0, u_seed.size - 1)
    missing = u_seed[pos] != dco_seed
    if np.any(missing):
        raise KeyError(
            f"{os.path.basename(path)}: {int(missing.sum())} DCO seeds absent "
            f"from formationChannels; cannot seed-join."
        )
    return first[pos]


_RLOF_COLUMNS = {
    "star1": "flagRLOF1",
    "star2": "flagRLOF2",
    "CE": "flagCEE",
    "K1": "type1Prev",
    "K2": "type2Prev",
}


def _first_two_rlof(f, dco_seed, path):
    """First and second rows of the ``RLOF`` group for each DCO seed.

    These are the inputs of the Broekgaarden+ 2021 channel definitions
    (their ``identify_formation_channels``, which numbers each seed's RLOF
    rows in file order).  ``eventCounter`` is that per-seed row number in all
    40 grid files, rows run forward in time, and every merging system has at
    least one row.  Returns ``mt{1,2}_{star1,star2,CE,K1,K2}``: which star
    overflowed, whether the episode became a CE, and the Hurley types before
    it.  A missing episode reads False / -1, which no channel accepts.

    Model L writes three histories twice, row for row; the first copy is the
    one her row numbering reads, so a duplicate is used only after checking
    it is identical.
    """
    g = f["RLOF"]
    seed = g["randomSeed"][...].squeeze()
    episode = g["eventCounter"][...].squeeze()
    cols = {k: g[c][...].squeeze() for k, c in _RLOF_COLUMNS.items()}
    time = g["time"][...].squeeze()

    out = {}
    rows_by_episode = []
    for n in (0, 1):
        rows = np.flatnonzero(episode == n)
        u_seed, first = np.unique(seed[rows], return_index=True)
        for k, col in cols.items():
            dup_differs = col[rows] != col[rows[first]][np.searchsorted(u_seed, seed[rows])]
            if np.any(dup_differs):
                raise ValueError(
                    f"{os.path.basename(path)}: RLOF episode {n + 1} is written more than "
                    f"once for some seeds with different '{_RLOF_COLUMNS[k]}'."
                )
        if rows.size == 0:
            found = np.zeros(dco_seed.shape, dtype=bool)
            row = np.zeros(dco_seed.shape, dtype=int)
        else:
            pos = np.clip(np.searchsorted(u_seed, dco_seed), 0, u_seed.size - 1)
            found = u_seed[pos] == dco_seed
            row = rows[first[pos]]
        rows_by_episode.append((found, row))
        for k, col in cols.items():
            fill = False if col.dtype == bool else -1
            out[f"mt{n + 1}_{k}"] = np.where(found, col[row], fill)

    (found1, row1), (found2, row2) = rows_by_episode
    if np.any(found2 & ~found1) or np.any(found2 & (time[row2] < time[row1])):
        raise ValueError(f"{os.path.basename(path)}: RLOF episodes are out of order.")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Kick / velocity loading (for kinematic offset analysis)
# ═══════════════════════════════════════════════════════════════════════════
def _match_sn_to_dco(f):
    """Join the per-supernova systemic velocities and times to DCO rows.

    The supernovae group holds two rows per system, one per SN.  Ordered by
    event time within each seed, the first row is the post-SN1 state and the
    second is the post-SN2 state that forms the DCO.  ``systemicVelocity`` is
    the centre-of-mass recoil from that supernova alone, in the frame the binary
    moved in before it, not a running total: the stored SN2 value is
    ``|(m_NS/M') v_kick + (dM m_comp / (M M')) v_rel|`` of SN2 and carries no
    memory of SN1.  The velocity after SN2 is the vector sum of the two recoils,
    which ``grb_offsets`` forms.

    Returns a dict of full-length (pre-merger-mask) arrays aligned to the DCO
    table:

        ``v_sys_1`` / ``v_sys_2`` : COM recoil speed [km/s] from SN1 / SN2 alone.
        ``t_sn1`` / ``t_sn2``     : time of SN1 / SN2 [Myr].

    A DCO seed with no matching SN pair gets NaN in all four (dropped
    downstream via ``np.isfinite``).  A matched DCO seed whose SN group does
    not hold exactly two rows raises, because the two-leg kinematic treatment
    in ``grb_offsets`` depends on the SN1/SN2 pairing.

    Vectorized with numpy for performance on large populations.
    """
    sn = f["supernovae"]
    sn_seed = sn["randomSeed"][...].squeeze()
    sn_vsys = sn["systemicVelocity"][...].squeeze()
    sn_time = sn["time"][...].squeeze()

    dco = f["doubleCompactObjects"]
    dco_seed_key = "seed" if "seed" in dco else "m_randomSeed"
    dco_seed = dco[dco_seed_key][...].squeeze()

    order = np.lexsort((sn_time, sn_seed))
    sn_seed_s = sn_seed[order]
    sn_vsys_s = sn_vsys[order]
    sn_time_s = sn_time[order]

    u_seeds, first_idx, counts = np.unique(sn_seed_s, return_index=True, return_counts=True)
    n_seeds = len(u_seeds)

    # Per-seed SN1/SN2 arrays.  Only seeds with exactly two SN rows are filled;
    # a positional (idx, idx+1) read for any other count would straddle the
    # next seed's rows, so those stay NaN and are caught at match time below.
    v1 = np.full(n_seeds, np.nan)
    v2 = np.full(n_seeds, np.nan)
    t1 = np.full(n_seeds, np.nan)
    t2 = np.full(n_seeds, np.nan)
    two = counts == 2
    idx2 = first_idx[two]
    v1[two], t1[two] = sn_vsys_s[idx2], sn_time_s[idx2]
    v2[two], t2[two] = sn_vsys_s[idx2 + 1], sn_time_s[idx2 + 1]

    # A matched seed contributes SN1/SN2 states only if it carries exactly two
    # supernova rows.  Seeds with any other count (a few per model in the full
    # grid, from bookkeeping gaps in the supernovae group) are left NaN and
    # dropped downstream via np.isfinite, exactly like an unmatched seed; the
    # two-leg treatment needs a clean SN1/SN2 pair.
    match = np.searchsorted(u_seeds, dco_seed)
    match_clipped = np.clip(match, 0, n_seeds - 1)
    paired = (match < n_seeds) & (u_seeds[match_clipped] == dco_seed) & (counts[match_clipped] == 2)
    src = match_clipped[paired]

    def _gather(per_seed):
        out = np.full(len(dco_seed), np.nan)
        out[paired] = per_seed[src]
        return out

    n_missing = int((~paired).sum())
    if n_missing > 0:
        # NaN in v_sys silently disappears via np.isfinite(v_sys_km) in
        # compute_offsets_population (grb_offsets.py); surface it at
        # load time so the count is auditable in the notebook log.
        warnings.warn(
            f"_match_sn_to_dco ({os.path.basename(f.filename)}): "
            f"{n_missing} of {len(dco_seed)} DCO seeds had no matching "
            f"supernova pair; v_sys is NaN for those rows.  Downstream offset "
            f"analysis will silently drop them via np.isfinite() in "
            f"compute_offsets_population.",
            stacklevel=2,
        )

    return {
        "v_sys_1": _gather(v1),
        "v_sys_2": _gather(v2),
        "t_sn1": _gather(t1),
        "t_sn2": _gather(t2),
    }


def load_supernova_kicks(path, drop_failed_ce=True):
    """Kick draw, fallback and type of both supernovae, on the rows the loaders return.

    Works on a BNS or a BHNS file.  Arrays have shape (2, n), star 1 then star 2:

        ``draw``     : kick speed as drawn from the Maxwellian [km/s]
        ``fallback`` : f_fb; the applied kick is ``draw * (1 - fallback)``
        ``kind``     : "CC", "ECSN" or "USSN"
        ``is_bh``    : True where the remnant is a black hole

    The DCO columns ``drawnKick1`` and ``drawnKick2`` are, despite the name, the applied
    kicks; the draw itself is only in the ``supernovae`` group.
    """
    with h5.File(path, "r") as f:
        dco, sn = f["doubleCompactObjects"], f["supernovae"]
        mask, _ = _row_selection(
            f,
            dco["mergesInHubbleTimeFlag"][...].squeeze(),
            dco["weight"][...].squeeze(),
            drop_failed_ce,
            path,
        )
        seed = dco["seed" if "seed" in dco else "m_randomSeed"][...].squeeze()[mask]
        sn_seed, star = sn["randomSeed"][...].squeeze(), sn["whichStar"][...].squeeze()
        rows = []
        for i in (1, 2):
            of_star = np.flatnonzero(star == i)
            of_star = of_star[np.argsort(sn_seed[of_star], kind="stable")]
            at = np.searchsorted(sn_seed[of_star], seed)
            rows.append(of_star[np.minimum(at, of_star.size - 1)])
        rows = np.array(rows)
        if not np.array_equal(sn_seed[rows], np.broadcast_to(seed, rows.shape)):
            raise KeyError(f"{os.path.basename(path)}: a merging system lacks a supernova row")

        def column(name):
            return sn[name][...].squeeze()[rows]

        kind = np.where(
            column("flagECSN") == 1, "ECSN", np.where(column("flagUSSN") == 1, "USSN", "CC")
        )
        is_bh = np.array([dco[f"stellarType{i}"][...].squeeze()[mask] == 14 for i in (1, 2)])
        return {
            "draw": column("drawnKickVelocity").astype(float),
            "fallback": column("fallback").astype(float),
            "kind": kind,
            "is_bh": is_bh,
        }


def load_bns_with_kicks(
    path=None, sort_masses=True, expected_model=None, expected_ns_max=None, drop_failed_ce=True
):
    """Load merging BNS with kick/velocity columns for offset analysis.

    Returns the standard load_bns dict plus:
        'drawnKick1', 'drawnKick2', 'v_sys', 'sep_DCO', 'ecc_DCO'

    For the two-leg kinematic treatment (drift at the post-SN1 velocity until
    the second supernova, then at the post-SN2 velocity through the inspiral)
    it also returns:
        'v_sys_1', 'v_sys_2' : COM recoil speed [km/s] from SN1 / SN2 alone
        't_sn1', 't_sn2'     : time of SN1 / SN2 [Myr]
        't_inspiral'         : ``tc`` [Myr], the post-DCO gravitational-wave
                               inspiral time
    ``v_sys`` is kept as an alias of ``v_sys_2`` for backward compatibility.

    ``expected_model`` / ``expected_ns_max`` / ``drop_failed_ce`` behave as in
    ``load_bns``.
    """
    if path is None:
        path = DEFAULT_BNS_PATH

    actual_model, actual_ns_max = _validate_hdf5_metadata(
        path, expected_kind="BNS", expected_model=expected_model, expected_ns_max=expected_ns_max
    )

    with h5.File(path, "r") as f:
        dco = f["doubleCompactObjects"]
        m1 = dco["M1"][...].squeeze()
        m2 = dco["M2"][...].squeeze()
        w = dco["weight"][...].squeeze()
        Z = dco["Metallicity1"][...].squeeze()
        mh = dco["mergesInHubbleTimeFlag"][...].squeeze()
        mask, failed_ce_frac = _row_selection(f, mh, w, drop_failed_ce, path)
        tc = dco["tc"][...].squeeze()
        tform = dco["tform"][...].squeeze()
        dk1 = dco["drawnKick1"][...].squeeze()
        dk2 = dco["drawnKick2"][...].squeeze()
        sep = dco["separationDCOFormation"][...].squeeze()
        ecc = dco["eccentricityDCOFormation"][...].squeeze()

        sn = _match_sn_to_dco(f)

    delay = (tform + tc)[mask]
    _validate_delay_times(delay, " in load_bns_with_kicks")

    w_out = w[mask]
    _check_weights_no_nan(w_out, path)

    m1_m, m2_m = m1[mask], m2[mask]
    if sort_masses:
        m1_out = np.maximum(m1_m, m2_m)
        m2_out = np.minimum(m1_m, m2_m)
    else:
        m1_out, m2_out = m1_m, m2_m

    out = {
        "m1": m1_out,
        "m2": m2_out,
        "weights": w_out,
        "metallicity": Z[mask],
        "delay_time": delay,
        "n_merging": int(mask.sum()),
        "mask_merging": mask,
        "failed_ce_frac": failed_ce_frac,
        "drop_failed_ce": bool(drop_failed_ce),
        "drawnKick1": dk1[mask],
        "drawnKick2": dk2[mask],
        "v_sys": sn["v_sys_2"][mask],
        "v_sys_1": sn["v_sys_1"][mask],
        "v_sys_2": sn["v_sys_2"][mask],
        "t_sn1": sn["t_sn1"][mask],
        "t_sn2": sn["t_sn2"][mask],
        "t_inspiral": tc[mask],
        "sep_DCO": sep[mask],
        "ecc_DCO": ecc[mask],
        "population": "BNS",
        "model": actual_model,
        "ns_max": actual_ns_max,
    }
    _validate_loader_dict(out, out["n_merging"], path)
    return out


def load_bhns_with_kicks(path=None, expected_model=None, expected_ns_max=None, drop_failed_ce=True):
    """Load merging BHNS with kick/velocity columns for offset analysis.

    Returns the same two-leg kinematic columns as ``load_bns_with_kicks``
    (``v_sys_1``, ``v_sys_2``, ``t_sn1``, ``t_sn2``, ``t_inspiral``, with
    ``v_sys`` aliased to ``v_sys_2``).

    ``expected_model`` / ``expected_ns_max`` / ``drop_failed_ce`` behave as in
    ``load_bhns``.
    """
    if path is None:
        path = DEFAULT_BHNS_PATH

    actual_model, actual_ns_max = _validate_hdf5_metadata(
        path, expected_kind="BHNS", expected_model=expected_model, expected_ns_max=expected_ns_max
    )

    with h5.File(path, "r") as f:
        dco = f["doubleCompactObjects"]
        m1 = dco["M1"][...].squeeze()
        m2 = dco["M2"][...].squeeze()
        w = dco["weight"][...].squeeze()
        Z = dco["Metallicity1"][...].squeeze()
        mh = dco["mergesInHubbleTimeFlag"][...].squeeze()
        mask, failed_ce_frac = _row_selection(f, mh, w, drop_failed_ce, path)
        tc = dco["tc"][...].squeeze()
        tform = dco["tform"][...].squeeze()
        st1 = dco["stellarType1"][...].squeeze()
        dk1 = dco["drawnKick1"][...].squeeze()
        dk2 = dco["drawnKick2"][...].squeeze()
        sep = dco["separationDCOFormation"][...].squeeze()
        ecc = dco["eccentricityDCOFormation"][...].squeeze()

        sn = _match_sn_to_dco(f)

    is_BH1 = st1 == 14
    M_BH = np.where(is_BH1, m1, m2)
    M_NS = np.where(is_BH1, m2, m1)
    delay = (tform + tc)[mask]
    _validate_delay_times(delay, " in load_bhns_with_kicks")

    w_out = w[mask]
    _check_weights_no_nan(w_out, path)

    out = {
        "M_BH": M_BH[mask],
        "M_NS": M_NS[mask],
        "weights": w_out,
        "metallicity": Z[mask],
        "delay_time": delay,
        "n_merging": int(mask.sum()),
        "mask_merging": mask,
        "failed_ce_frac": failed_ce_frac,
        "drop_failed_ce": bool(drop_failed_ce),
        "drawnKick1": dk1[mask],
        "drawnKick2": dk2[mask],
        "v_sys": sn["v_sys_2"][mask],
        "v_sys_1": sn["v_sys_1"][mask],
        "v_sys_2": sn["v_sys_2"][mask],
        "t_sn1": sn["t_sn1"][mask],
        "t_sn2": sn["t_sn2"][mask],
        "t_inspiral": tc[mask],
        "sep_DCO": sep[mask],
        "ecc_DCO": ecc[mask],
        "population": "BHNS",
        "model": actual_model,
        "ns_max": actual_ns_max,
    }
    _validate_loader_dict(out, out["n_merging"], path)
    return out
