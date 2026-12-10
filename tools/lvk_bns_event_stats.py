#!/usr/bin/env python3
"""Rebuild the GW170817 and GW190425 statistics quoted with Figure 1.

The LVK sample files are too large to keep in the repository, so this writes
the numbers Section 1 quotes to ``plots/tables/lvk_bns_event_stats.json``: medians and
credible intervals of the source-frame masses, class shares at the fiducial
cuts (Chen and Gottlieb 2026 display classes), and the share of samples below Model A's lightest NS.

Inputs, public LVK releases, in one directory:

    https://dcc.ligo.org/public/0157/P1800370/005/GW170817_GWTC-1.hdf5
    https://dcc.ligo.org/public/0165/P2000026/002/posterior_samples.h5

Usage
-----
    python -I tools/lvk_bns_event_stats.py SAMPLES_DIR plots/tables/lvk_bns_event_stats.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grb_classify import bns_display_classes  # noqa: E402

# Abbott et al. 2019, PRX 9, 011001: geocentric redshift of NGC 4993.  The GWTC-1
# release holds detector-frame masses only.  Fixing z omits its +/- 0.0009
# uncertainty, which only matters for the absolute mass scale at the 0.1 percent
# level.
Z_GW170817 = 0.0099
M_NS_MIN_MODEL_A = 1.26  # Broekgaarden et al. 2021 Sec. 2, the ECSN remnant mass.
CREDIBLE_LEVEL = 0.90

_SOURCE = {
    "GW170817": (
        "GW170817_GWTC-1.hdf5",
        {
            "low_spin": "IMRPhenomPv2NRT_lowSpin_posterior",
            "high_spin": "IMRPhenomPv2NRT_highSpin_posterior",
        },
    ),
    "GW190425": (
        "posterior_samples.h5",
        {"low_spin": "PhenomPNRT-LS", "high_spin": "PhenomPNRT-HS"},
    ),
}


def highest_density_interval(x, level=CREDIBLE_LEVEL):
    """Narrowest interval holding ``level`` of the samples."""
    x = np.sort(np.asarray(x))
    n_in = int(np.ceil(level * x.size))
    i = int(np.argmin(x[n_in - 1 :] - x[: x.size - n_in + 1]))
    return float(x[i]), float(x[i + n_in - 1])


def chirp_mass(m1, m2):
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def read_masses(path, event, dataset):
    """Source-frame (m1, m2) of one event and prior, m1 >= m2."""
    with h5py.File(path, "r") as fh:
        if event == "GW170817":
            s = fh[dataset]
            m1 = np.asarray(s["m1_detector_frame_Msun"]) / (1.0 + Z_GW170817)
            m2 = np.asarray(s["m2_detector_frame_Msun"]) / (1.0 + Z_GW170817)
        else:
            s = fh[dataset]["posterior_samples"]
            m1 = np.asarray(s["mass_1_source"])
            m2 = np.asarray(s["mass_2_source"])
    return np.maximum(m1, m2), np.minimum(m1, m2)


def summarise(m1, m2):
    """Every number Section 1 quotes for one event and prior."""
    pct = lambda x, q: float(np.percentile(x, q))  # noqa: E731
    classes = bns_display_classes(m1, m2)
    return {
        "n_samples": int(m1.size),
        "m1_median": float(np.median(m1)),
        "m2_median": float(np.median(m2)),
        "m1_hdi90": highest_density_interval(m1),
        "m2_hdi90": highest_density_interval(m2),
        "m1_p05_p95": [pct(m1, 5), pct(m1, 95)],
        "m2_p05_p95": [pct(m2, 5), pct(m2, 95)],
        "m1_p90": pct(m1, 90),
        "m2_p10": pct(m2, 10),
        "m_tot_median": float(np.median(m1 + m2)),
        "m_tot_p05_p95": [pct(m1 + m2, 5), pct(m1 + m2, 95)],
        "chirp_mass_median": float(np.median(chirp_mass(m1, m2))),
        "class_share_percent": {k: float(100 * v.mean()) for k, v in classes.items()},
        "share_m2_below_model_floor_percent": float(100 * np.mean(m2 < M_NS_MIN_MODEL_A)),
    }


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("samples_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    out = {
        "description": "Source-frame statistics from tools/lvk_bns_event_stats.py. Msun.",
        "z_gw170817": Z_GW170817,
        "events": {},
    }
    for event, (filename, datasets) in _SOURCE.items():
        path = args.samples_dir / filename
        out["events"][event] = {"source_file": filename, "source_sha256": _sha256(path)}
        for prior, dataset in datasets.items():
            m1, m2 = read_masses(path, event, dataset)
            out["events"][event][prior] = {"dataset": dataset, **summarise(m1, m2)}
    args.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
