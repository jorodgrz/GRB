"""Check the notebook figures in plots/<topic>/ and write plots/INDEX.md.

    conda run -n grb-env python tools/sort_plots.py

grb_main.ipynb saves every figure straight into a topic folder
(plots/01_classification/ ...). This script fails if the notebook writes a
figure that FIGURES does not list, lists one the notebook no longer writes, or
if a listed PDF or PNG is missing. It then writes plots/INDEX.md with each
figure's notebook section, its former flat name and its slot in
paper/md/figures.md, and warns when a figure is older than the newest edit to
src/ (notebook edits are not counted: saving a caption is not a reason to
rerun).
"""

from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
PLOTS = os.path.join(_ROOT, "plots")

# (topic folder, name, former flat name, section, what it shows, place in figures.md)
FIGURES = [
    (
        "01_classification",
        "classification_01_decision_tree",
        "fig15_classification_scheme",
        "2.2",
        "BNS and BHNS engine classification scheme",
        "main",
    ),
    (
        "01_classification",
        "classification_02_mass_plane_rate_density",
        "mass_plane",
        "2.3",
        "Model A mass plane, z = 0 rate density per Msun^2, class edges",
        "main",
    ),
    (
        "07_appendix",
        "appendix_01_formation_efficiency_vs_metallicity",
        "metallicity_dependence",
        "3.2",
        "eta(Z) per class at the 53 grid metallicities",
        "appendix A1",
    ),
    (
        "07_appendix",
        "appendix_03_sbgrb_beamed_vs_swift_lvk",
        "rate_sbgrb_vs_swift",
        "3.5",
        "Model A beamed sbGRB rate against Swift BRIGHT, Du+ 2025, PS26, LVK",
        "appendix A3",
    ),
    (
        "04_rates",
        "rates_10_jet_angle_vs_swift_20models",
        "(new)",
        "3.5",
        "Smallest jet angle with which each of the 20 models matches Swift",
        "main",
    ),
    (
        "04_rates",
        "rates_08_class_channel_shares_local_rate_20models",
        "composition_20models",
        "3.4",
        "R(z=0) in total, per class and per channel vs LVK and PS26, 20 models",
        "main",
    ),
    (
        "04_rates",
        "rates_09_bns_bhns_vs_z_two_panel",
        "(new)",
        "3.3",
        "Model A BNS and BHNS R(z) per class, two panels, shared axis",
        "main",
    ),
    (
        "07_appendix",
        "appendix_02_delay_times_per_class",
        "delay_time_distributions",
        "4.1",
        "Model A DTD per class, dp/dlog10 t",
        "appendix A2",
    ),
    (
        "05_delay_times",
        "delay_times_04_sbgrb_20models_vs_literature",
        "delay_time_sbgrb_20models",
        "4.2",
        "sbGRB DTD across 20 models against published short-GRB DTDs",
        "main",
    ),
    (
        "05_delay_times",
        "delay_times_07_sbgrb_channels_alpha_ce",
        "delay_time_sbgrb_channels_alpha_ce",
        "4.3",
        "sbGRB channels I and IV along alpha_CE, shares and MLE indices",
        "main",
    ),
    (
        "06_offsets",
        "offsets_04_projected_offsets_kpc_and_host_normalised",
        "projected_offsets",
        "5.2",
        "Projected host offsets in kpc and in R_e against BRIGHT and kilonova samples",
        "main",
    ),
]


def _notebook_figures() -> set[tuple[str, str]]:
    with open(os.path.join(_ROOT, "grb_main.ipynb"), encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    src = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    return set(re.findall(r"plots/([0-9]{2}_[a-z_]+)/([a-z0-9_]+)\.(?:pdf|png|\{ext\})", src))


def main() -> int:
    listed = {(f[0], f[1]) for f in FIGURES}
    written = _notebook_figures()
    if written - listed or listed - written:
        print(f"written by the notebook but not listed: {sorted(written - listed)}")
        print(f"listed but not written by the notebook: {sorted(listed - written)}")
        return 1
    missing = [
        f"{folder}/{name}.{ext}"
        for folder, name in sorted(listed)
        for ext in ("pdf", "png")
        if not os.path.exists(os.path.join(PLOTS, folder, f"{name}.{ext}"))
    ]
    if missing:
        print(f"missing in plots/: {missing}")
        return 1

    newest_src = max(os.path.getmtime(p) for p in glob.glob(os.path.join(_ROOT, "src", "*.py")))
    rows, stale = [], []
    for folder, name, old, section, what, place in FIGURES:
        t = os.path.getmtime(os.path.join(PLOTS, folder, f"{name}.png"))
        if t < newest_src:
            stale.append(f"{folder}/{name}")
        stamp = dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")
        rows.append(f"| `{folder}/{name}` | `{old}` | {section} | {what} | {place} | {stamp} |")

    newest = dt.datetime.fromtimestamp(newest_src).strftime("%Y-%m-%d %H:%M")
    with open(os.path.join(PLOTS, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write(
            "# Figures by topic\n\n"
            "Written by `tools/sort_plots.py`. `grb_main.ipynb` saves each figure as "
            "`plots/<folder>/<name>.{pdf,png}`; rerun the script after a notebook run. "
            '"Former name" is the flat `plots/` name used before the topic folders. '
            '"Place" is the figure\'s current slot in `paper/md/figures.md`.\n\n'
            f"Newest edit to `src/`: {newest}.\n\n"
            "| Figure (.pdf, .png) | Former name | Section | Shows | Place | Made |\n"
            "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n"
        )
    print(
        f"{len(FIGURES)} figures in {len({f[0] for f in FIGURES})} folders; index at plots/INDEX.md"
    )
    if stale:
        print(f"older than the newest src edit ({newest}): {stale}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
