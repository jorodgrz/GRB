"""End-to-end smoke test for `grb_main.ipynb`.

The literature-anchor tests in `test_literature_anchors.py` lock the
module-level constants and pure-function physics; this file locks the
*production-pipeline* output by re-running the master notebook through
`nbclient` and checking class-fraction summary lines, the rate
calibration anchor, and `plots/` artifact freshness.

Mechanism:

- `nbclient.NotebookClient` executes `grb_main.ipynb` with a 600 s
  per-cell timeout against the project's working directory.
- Cell stdout is parsed for the class-fraction summary (printed via
  the `_summary` helper at the top of the notebook) and for the
  Section 4 cosmic-integration anchor lines (`BNS R_loc expected = ...`
  and `BHNS R_loc expected = ...`).
- Generated PDF / PNG files in `plots/` are checked for non-zero
  size and an mtime newer than a marker file written before the
  notebook executes.

Marked `slow` + `requires_data` + `requires_compas`; skips cleanly on
machines without the COMPAS HDF5 catalogues or the upstream
`compas_python_utils` package.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

_BNS_SUMMARY_RE = re.compile(
    r"^BNS\s*\([^)]+\):\s+([\d,]+)\s+merging systems",
    re.MULTILINE,
)
_BHNS_SUMMARY_RE = re.compile(
    r"^BHNS\s*\([^)]+\):\s+([\d,]+)\s+merging systems",
    re.MULTILINE,
)
# Per-class lines look like
#   "  lbGRB + red KN  (prompt, q >= 1.2)    :  14,944  (12.1% weighted)"
_CLASS_LINE_RE = re.compile(
    r"^\s{2}([^:\n]+?)\s*:\s*([\d,]+)\s+\(\s*(\d+(?:\.\d+)?)% weighted\s*\)$",
    re.MULTILINE,
)

# Section 4's normalisation audit table.  The w_000 anchor is the first
# numeric column of each population's row:
#
#         w_000 anchor   FCI pointwise   ClassMSSFR bins  binned/config
#   BNS         33.4         2.804e+09         4.161e+09          0.992
#   BHNS        43.0         4.053e+09         4.088e+09          0.975
#
# The earlier patterns matched a "BNS R_loc expected = ... Gpc^-3 yr^-1"
# line that Section 4 stopped printing when the audit table replaced it.
# They went unnoticed because the repo_root fixture resolved one level
# short, so this whole module skipped rather than ran.  Requiring the
# exponential second column keeps the BNS pattern off the BHNS row and
# off the "cut downstream: BNS ...%" line above the table.
_R_LOC_BNS_RE = re.compile(
    r"^ +BNS +([\d,]+\.\d+) +[\d.]+e[+-]\d+",
    re.MULTILINE,
)
_R_LOC_BHNS_RE = re.compile(
    r"^ +BHNS +([\d,]+\.\d+) +[\d.]+e[+-]\d+",
    re.MULTILINE,
)

# Same table, last column: ClassMSSFR-binned star-forming mass divided by
# the run-configuration M_SF.  This is the no-free-parameter closure of
# the rate path, so it is the column with physics in it.
_NORM_RATIO_RE = re.compile(
    r"^ +(BNS|BHNS) +[\d,]+\.\d+ +[\d.]+e[+-]\d+ +[\d.]+e[+-]\d+ +([\d.]+) *$",
    re.MULTILINE,
)


# Every figure grb_main.ipynb writes, both formats, as paths under plots/
# (`<topic folder>/<name>`, the layout tools/sort_plots.py indexes). Extracted
# from the savefig targets in the code cells, which include f-string forms
# (`plots/<folder>/name.{ext}`), so a literal-only scan undercounts.
_REQUIRED_PLOT_FILES = (
    "01_classification/classification_01_decision_tree.pdf",
    "01_classification/classification_01_decision_tree.png",
    "01_classification/classification_02_mass_plane_rate_density.pdf",
    "01_classification/classification_02_mass_plane_rate_density.png",
    "02_population/population_01_formation_efficiency_vs_metallicity.pdf",
    "02_population/population_01_formation_efficiency_vs_metallicity.png",
    "04_rates/rates_03_sbgrb_beamed_vs_swift_lvk.pdf",
    "04_rates/rates_03_sbgrb_beamed_vs_swift_lvk.png",
    "04_rates/rates_08_class_channel_shares_local_rate_20models.pdf",
    "04_rates/rates_08_class_channel_shares_local_rate_20models.png",
    "04_rates/rates_09_bns_bhns_vs_z_two_panel.pdf",
    "04_rates/rates_09_bns_bhns_vs_z_two_panel.png",
    "05_delay_times/delay_times_01_per_class.pdf",
    "05_delay_times/delay_times_01_per_class.png",
    "05_delay_times/delay_times_04_sbgrb_20models_vs_literature.pdf",
    "05_delay_times/delay_times_04_sbgrb_20models_vs_literature.png",
    "05_delay_times/delay_times_07_sbgrb_channels_alpha_ce.pdf",
    "05_delay_times/delay_times_07_sbgrb_channels_alpha_ce.png",
    "06_offsets/offsets_02_projected_offsets_kpc.pdf",
    "06_offsets/offsets_02_projected_offsets_kpc.png",
    "06_offsets/offsets_03_projected_offsets_host_normalised.pdf",
    "06_offsets/offsets_03_projected_offsets_host_normalised.png",
)


def _collect_stdout(nb) -> str:
    """Concatenate every stream-stdout output from every cell.

    nbclient stores cell outputs under ``cell.outputs`` with each entry
    a dict-like with ``output_type``.  ``stream`` outputs (stdout /
    stderr) carry the ``text`` field.  We keep stderr too (the COMPAS
    Foucart calibration warnings land there) to make the parsed log
    self-contained.
    """
    chunks = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                chunks.append(out.get("text", ""))
            elif out.get("output_type") in {"display_data", "execute_result"}:
                # Some print(df) calls land in execute_result with
                # text/plain mime; concatenate so the regex picks them up.
                data = out.get("data", {})
                if "text/plain" in data:
                    chunks.append(data["text/plain"])
    return "".join(chunks)


def _parse_class_table(stdout: str, header_re: re.Pattern) -> dict[str, float]:
    """Find the population summary block and return {label: weighted_pct}.

    The notebook prints two summary blocks (BNS, then BHNS) using the
    same ``_summary`` helper; the regex selects the block whose header
    line matches ``header_re`` and walks the immediately-following
    indented per-class lines.
    """
    m = header_re.search(stdout)
    if m is None:
        raise AssertionError(
            f"Population summary header not found in notebook stdout "
            f"(regex {header_re.pattern!r}); the notebook may have "
            f"failed before the _summary helper printed."
        )

    tail = stdout[m.end() :]
    out: dict[str, float] = {}
    for cm in _CLASS_LINE_RE.finditer(tail):
        label = cm.group(1).strip()
        pct = float(cm.group(3))
        out[label] = pct
        # Stop at the first blank line: the next summary block starts
        # after a newline gap.
        end = cm.end()
        if "\n\n" in tail[end : end + 4]:
            break
    return out


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Project root.

    This file sits in ``tests/integration/``, so the root is two levels
    up.  It used to be one, which resolved to ``tests/`` and made every
    data path miss; ``executed_notebook`` then skipped on "required
    COMPAS file missing" in every environment, including one with a
    fully populated ``data/``.
    """
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def required_compas_files(repo_root: Path) -> tuple[Path, ...]:
    """The four COMPAS HDF5 files required by `grb_main.ipynb` (Section 1)."""
    return (
        repo_root / "data" / "COMPASCompactOutput_BNS_A.h5",
        repo_root / "data" / "COMPASCompactOutput_BHNS_A.h5",
    )


@pytest.fixture(scope="session")
def executed_notebook(repo_root, required_compas_files):
    """Execute `grb_main.ipynb` once per test session, return the notebook object.

    Skips cleanly if any required Tier-1 COMPAS HDF5 file or
    `compas_python_utils` is missing.  Caches the executed notebook
    so multiple tests in this file reuse a single ~3 to 5 minute run.
    """
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip(
        "compas_python_utils.cosmic_integration.FastCosmicIntegration",
        reason="compas_python_utils not installed in this environment",
    )

    for fpath in required_compas_files:
        if not fpath.exists():
            pytest.skip(f"Required COMPAS file missing: {fpath}")

    notebook_path = repo_root / "grb_main.ipynb"
    assert notebook_path.exists(), notebook_path

    nb = nbformat.read(notebook_path, as_version=4)

    plots_dir = repo_root / "plots"
    plots_dir.mkdir(exist_ok=True)
    marker = plots_dir / ".smoke_marker"
    marker.write_text(str(time.time()))
    marker_mtime = marker.stat().st_mtime

    client = nbclient.NotebookClient(
        nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(repo_root)}},
        allow_errors=False,
    )
    client.execute()

    nb._smoke_marker_mtime = marker_mtime  # type: ignore[attr-defined]
    return nb


# ─────────────────────────────────────────────────────────────────────
# Class-fraction summary parser checks
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.slow
@pytest.mark.requires_data
@pytest.mark.requires_compas
def test_grb_main_bns_class_fractions_partition_model_a(executed_notebook):
    """The setup cell's BNS class table under the Chen and Gottlieb (2026) scheme.

    ``classify_bns_chen_gottlieb`` returns five disjoint masks that cover
    every system, so the weighted shares sum to 100 percent up to the
    one-decimal rounding of the printout.  The bands are regression
    guards on Model A, not literature values: the long-lived remnant
    (sbGRB) class holds most of the weight because the Model A M_tot
    peak lies between M_VL and M_LS, and a share far from that means a
    threshold, the cold-stability cut or the class order has moved.
    """
    bns = _parse_class_table(_collect_stdout(executed_notebook), _BNS_SUMMARY_RE)
    assert len(bns) == 5, bns
    assert sum(bns.values()) == pytest.approx(100.0, abs=0.5), bns

    sb = bns["sbGRB + blue KN (long-lived remnant)"]
    hmns = bns["lbGRB + red KN  (short-lived HMNS)"]
    disk = bns["lbGRB + red KN  (prompt, q >= 1.2)"]
    faint = bns["No/faint GRB   (prompt, q < 1.2)"]
    assert 50.0 <= sb <= 95.0, bns
    for label, value in (("HMNS", hmns), ("disk", disk), ("faint", faint)):
        assert 1.0 <= value <= 30.0, (label, bns)


@pytest.mark.slow
@pytest.mark.requires_data
@pytest.mark.requires_compas
def test_grb_main_bhns_class_fractions_in_foucart_band(executed_notebook):
    """BHNS Model A at a_BH = 0.5: most of the weight swallows the NS.

    ``classify_bhns`` splits on the Foucart et al. (2018) remnant mass,
    so its three masks partition the sample and the shares sum to 100
    percent up to rounding.  At a_BH = 0.5 and the Model A mass ratios
    (about a quarter of the weight at Q > 7, outside the fit's
    calibration) the NS is swallowed in most systems; the bands are
    regression guards, not literature values.
    """
    bhns = _parse_class_table(_collect_stdout(executed_notebook), _BHNS_SUMMARY_RE)
    assert len(bhns) == 3, bhns
    assert sum(bhns.values()) == pytest.approx(100.0, abs=0.5), bhns

    no_grb = bhns["No GRB / KN    (NS swallowed)"]
    faint = bhns["Faint lbGRB    (small disk)"]
    long_grb = bhns["lbGRB + red KN (massive disk)"]
    assert no_grb >= 50.0, bhns
    assert faint + long_grb <= 40.0, bhns


# ─────────────────────────────────────────────────────────────────────
# Cosmic-integration calibration anchor
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.slow
@pytest.mark.requires_data
@pytest.mark.requires_compas
def test_grb_main_local_rate_anchor_matches_broekgaarden_table3(executed_notebook, repo_root: Path):
    """Section 4's audit table must carry the file's own `w_000` anchor.

    The first numeric column of each population's row is the
    Broekgaarden+ (2021) anchor recovered from `weights_intrinsic/w_000`.
    Checking it against `grb_io.read_expected_local_rate` guards the
    propagation: the notebook must print the anchor read from the HDF5
    rather than some other rate.  It is not a physics check, because
    Section 4 prints that helper's own return value.

    The physics lives in the table's last column,
    ``ClassMSSFR bins / M_SF(run config)``, which is the ratio the
    no-free-parameter rate path has to land on.  CLAUDE.md records that
    the binned convention plus the run-configuration star-forming mass
    reproduce the stored anchors to well under a percent, so the ratio
    is asserted against 1.0 with 5 percent of slack.  Dropping the
    metallicity binning (`dPdlogZ_binned_to_grid`) or reverting to a
    per-population `calibrate_mean_mass_evolved` both move it far
    outside that band, which is the regression worth catching here.
    """
    import sys

    sys.path.insert(0, str(repo_root))
    from grb_io import read_expected_local_rate

    nb = executed_notebook
    stdout = _collect_stdout(nb)

    m_bns = _R_LOC_BNS_RE.search(stdout)
    m_bhns = _R_LOC_BHNS_RE.search(stdout)
    assert m_bns is not None, (
        f"BNS R_loc expected line not in notebook stdout. First 2000 chars:\n{stdout[:2000]}"
    )
    assert m_bhns is not None, (
        f"BHNS R_loc expected line not in notebook stdout. First 2000 chars:\n{stdout[:2000]}"
    )

    R_bns_printed = float(m_bns.group(1).replace(",", ""))
    R_bhns_printed = float(m_bhns.group(1).replace(",", ""))

    R_bns_expected = read_expected_local_rate(repo_root / "data" / "COMPASCompactOutput_BNS_A.h5")
    R_bhns_expected = read_expected_local_rate(repo_root / "data" / "COMPASCompactOutput_BHNS_A.h5")

    rel_bns = abs(R_bns_printed - R_bns_expected) / R_bns_expected
    rel_bhns = abs(R_bhns_printed - R_bhns_expected) / R_bhns_expected

    assert rel_bns < 0.05, (
        f"Notebook BNS R_loc = {R_bns_printed:.2f} drifted from "
        f"Broekgaarden Table 3 anchor {R_bns_expected:.2f} by "
        f"{rel_bns * 100:.1f}% (>5% relative)."
    )
    assert rel_bhns < 0.05, (
        f"Notebook BHNS R_loc = {R_bhns_printed:.2f} drifted from "
        f"Broekgaarden Table 3 anchor {R_bhns_expected:.2f} by "
        f"{rel_bhns * 100:.1f}% (>5% relative)."
    )

    ratios = {pop: float(v) for pop, v in _NORM_RATIO_RE.findall(stdout)}
    assert set(ratios) == {"BNS", "BHNS"}, (
        f"Section 4 audit table did not yield both normalisation ratios; parsed {ratios}"
    )
    for pop, ratio in ratios.items():
        assert abs(ratio - 1.0) < 0.05, (
            f"Section 4 {pop} ClassMSSFR-binned mass / run-configuration "
            f"M_SF = {ratio:.3f}, more than 5% off unity.  The rate path "
            f"is meant to close on the run configuration with no free "
            f"parameter; check dPdlogZ_binned_to_grid and that the "
            f"normalisation is simulation_star_forming_mass(), not a "
            f"per-population calibrate_mean_mass_evolved."
        )

    # Local-rate physical bands per Broekgaarden+ 2021 Sec. 4.
    # BNS: Models A/J/K range 10 to 300 Gpc^-3 yr^-1 across MSSFR /
    # metallicity-prior variations.  BHNS: 1 to 200 Gpc^-3 yr^-1.
    assert 5.0 < R_bns_expected < 500.0, R_bns_expected
    assert 0.5 < R_bhns_expected < 500.0, R_bhns_expected


# ─────────────────────────────────────────────────────────────────────
# plots/ artifact freshness
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.slow
@pytest.mark.requires_data
@pytest.mark.requires_compas
def test_grb_main_plots_regenerated_with_recent_mtime(executed_notebook, repo_root: Path):
    """All `_REQUIRED_PLOT_FILES` must exist, have non-zero size, and be fresh.

    Catches three failure modes:
    1. The notebook silently bypassed a savefig call (file missing).
    2. The notebook ran but produced an empty PDF (zero size; e.g. a
       `bbox_inches='tight'` failure on an empty axis).
    3. The notebook reused a stale file from a previous run (mtime
       older than the marker file written before execution).
    """
    nb = executed_notebook
    plots_dir = repo_root / "plots"
    marker_mtime = nb._smoke_marker_mtime  # type: ignore[attr-defined]

    missing = []
    empty = []
    stale = []
    for name in _REQUIRED_PLOT_FILES:
        p = plots_dir / name
        if not p.exists():
            missing.append(name)
            continue
        if p.stat().st_size == 0:
            empty.append(name)
            continue
        if p.stat().st_mtime < marker_mtime:
            stale.append(name)

    assert not missing, f"Missing plots/ files after notebook run: {missing}"
    assert not empty, f"Empty plots/ files after notebook run: {empty}"
    assert not stale, (
        f"Stale plots/ files (mtime older than pre-run marker): {stale}; "
        f"the notebook may not have regenerated them."
    )
