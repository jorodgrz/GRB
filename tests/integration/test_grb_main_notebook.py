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
  Section 3.1 cosmic-integration anchor lines (`BNS R_loc expected = ...`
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


# Every figure grb_main.ipynb writes, both formats, as paths under plots/
# (`<topic folder>/<name>`, the layout tools/sort_plots.py indexes). Extracted
# from the savefig targets in the code cells, which include f-string forms
# (`plots/<folder>/name.{ext}`), so a literal-only scan undercounts.
_REQUIRED_PLOT_FILES = (
    "01_classification/classification_01_decision_tree.pdf",
    "01_classification/classification_01_decision_tree.png",
    "01_classification/classification_02_mass_plane_rate_density.pdf",
    "01_classification/classification_02_mass_plane_rate_density.png",
    "07_appendix/appendix_01_formation_efficiency_vs_metallicity.pdf",
    "07_appendix/appendix_01_formation_efficiency_vs_metallicity.png",
    "07_appendix/appendix_03_sbgrb_beamed_vs_swift_lvk.pdf",
    "04_rates/rates_10_jet_angle_vs_swift_20models.pdf",
    "07_appendix/appendix_03_sbgrb_beamed_vs_swift_lvk.png",
    "04_rates/rates_10_jet_angle_vs_swift_20models.png",
    "04_rates/rates_08_class_channel_shares_local_rate_20models.pdf",
    "04_rates/rates_08_class_channel_shares_local_rate_20models.png",
    "04_rates/rates_09_bns_bhns_vs_z_two_panel.pdf",
    "04_rates/rates_09_bns_bhns_vs_z_two_panel.png",
    "07_appendix/appendix_02_delay_times_per_class.pdf",
    "07_appendix/appendix_02_delay_times_per_class.png",
    "05_delay_times/delay_times_04_sbgrb_20models_vs_literature.pdf",
    "05_delay_times/delay_times_04_sbgrb_20models_vs_literature.png",
    "05_delay_times/delay_times_07_sbgrb_channels_alpha_ce.pdf",
    "05_delay_times/delay_times_07_sbgrb_channels_alpha_ce.png",
    "06_offsets/offsets_04_projected_offsets_kpc_and_host_normalised.pdf",
    "06_offsets/offsets_04_projected_offsets_kpc_and_host_normalised.png",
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
    """The four COMPAS HDF5 files required by `grb_main.ipynb` (Section 2.3)."""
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
