# Test layout

Tests are organised so the folder a file sits in determines which marker
auto-applies (see ``pytest_collection_modifyitems`` in
[tests/conftest.py](conftest.py)). Run a slice with ``-m <marker>``.

```
tests/
├── conftest.py             # shared fixtures + auto-marker hook
├── unit/                   # @pytest.mark.unit
├── sections/               # @pytest.mark.section_<N>
├── anchors/                # @pytest.mark.anchors
└── integration/            # @pytest.mark.integration
```

## Folders

### `unit/` (fast, every PR)

Pure module-level invariants over `grb_*.py`. No `data/`, no
`compas_python_utils`, no notebook coupling. Runs in `make smoke` and
`make ci`.

| File | Covers |
|---|---|
| `test_grb_{classify,io,offsets,physics,rates}_rigor.py` | Behaviour and edge cases of each module; `classify` and `physics` cover `grb_classification` and the channel code in `grb_population` |
| `test_physics.py` | Foucart 2018, Kruger and Foucart 2020 |
| `test_bns_scheme_chen_gottlieb.py` | Edge cases of the Chen and Gottlieb (2026) BNS scheme and its display classes |
| `test_isco.py` | `r_isco` against Bardeen et al. (1972) |
| `test_class_channel_split.py` | Per-class per-channel split invariants |
| `test_grb_io.py` | Loaders against synthetic HDF5 |
| `test_tng_sfrd.py` | TNG S(Z,z) tables as cosmic-integration input |
| `test_rates.py` | `dPdlogZ`, `compute_merger_rate`, `calibrate_mean_mass_evolved`, smoothing, bootstrap |
| `test_phase4_helpers.py` | `channel_class_crosstab`, LVK GWTC-5.0 rate table, offset integrator limits |
| `test_beaming.py` | `beamed_rate`, `CLASS_THETA_J` |
| `test_palette_and_rcparams.py` | Palette and ApJ rcParams |
| `test_birth_radius_truncation.py` | Truncated birth radii renormalise rather than clip |
| `test_offsets_kick_velocity.py` | Kick velocity sets the offset scale |
| `test_verlet_integration_duration.py` | Verlet integrator runs for each system's own delay time |

### `sections/` (one file per notebook section)

Thin smoke tests aligned with the figures in
[grb_main.ipynb](../grb_main.ipynb). Run a single section with
`pytest -m section_<N>`.

| Section | File | Notebook figure |
|---|---|---|
| 1.1 | `test_section_1_1_population.py` | Load, failed-CE drop, cold-stability cut |
| 2.1 | `test_section_2_1_classes.py` | Class assignment and weighted shares |
| 2.2 | `test_section_2_2_decision_tree.py` | Classification decision tree |
| 2.3 | `test_section_2_3_mass_plane.py` | Mass plane, BNS and BHNS |
| 3 | `test_section_3_rate_quote_smoothing.py` | Quoted R(z=0) come from unsmoothed arrays |
| 3.1 | `test_section_3_1_mssfr.py` | Cosmic-integration setup |
| 3.2 | `test_section_3_2_metallicity_efficiency.py` | eta(Z) per class |
| 3.3 | `test_section_3_3_bns_bhns_rate_vs_z.py`, `test_section_3_3_bns_lvk_rate_comparison.py`, `test_section_3_3_bhns_lvk_rate_comparison.py` | R(z) per class (two panels, spin band); BNS and BHNS R(z=0) against LVK |
| 3.4 | `test_section_3_4_model_grid_scan.py` | 20-model grid scan |
| 3.5 | `test_section_3_5_sbgrb_vs_swift.py` | sbGRB rate against Swift, Du, P&S, LVK |
| 4.1 | `test_section_4_1_delay_times.py` | Delay-time distributions by class |
| 4.2 | `test_section_4_2_sbgrb_delay_grid.py` | sbGRB delay times across the 20 models |
| 4.3 | `test_section_4_3_sbgrb_channels_alpha_ce.py` | sbGRB channels along the alpha_CE sequence |
| 5 | `test_section_5_offsets.py` | Integrated host offsets (5.1 kpc, 5.2 host-normalised) |
| 6 | `test_section_6_interactive.py` | Slider grid against the 3.4 scan, and every control of the slider figures |

`_model_cache.py` is a shared helper (per-model rate cache), not a test file.

### `anchors/` (literature values)

`test_literature_anchors.py` pins every cited number the pipeline consumes
(e.g. M_TOV, the Chen and Gottlieb 2026 thresholds, the EOS table, Kroupa
slopes, Planck 2015, Foucart 2018 and Kruger and Foucart 2020 coefficients,
the Levina 2026 fits, LVK GWTC-5.0 rates, beaming angles, host models and
offset catalogues) as an assertion that names its paper, version and
section, table or equation. If a literal in `grb_*.py` drifts away from its
citation, this file fails.

### `integration/` (manual dispatch in CI)

Tests that need `data/`, `compas_python_utils`, or notebook execution.
Runs locally via `make test`; in CI only on manual `workflow_dispatch`.

| File | What it checks |
|---|---|
| `test_broekgaarden21_channels_reproduced.py` | Channels match Broekgaarden+ 2021 system by system |
| `test_channel_rates_vs_broekgaarden21_w000.py` | Per-channel rates against the `w_000` anchors, 20 models |
| `test_compas_pin.py` | Imports the pinned `compas_python_utils` |
| `test_cosmic_integration_vs_compas.py` | Bin-for-bin check against COMPAS; `w_000` reproduction |
| `test_failed_ce_ejections.py` | Loaders drop failed CE ejections |
| `test_grb_io_realdata.py` | Audits the real HDF5 archives |
| `test_grb_main_notebook.py` | Executes `grb_main.ipynb` via `nbclient`; every figure regenerated |
| `test_model_grid_realdata.py` | `BROEKGAARDEN21_MODELS` against the files on disk |
| `test_notebook_output_vs_literature.py` | Notebook outputs against published bands |
| `test_offset_tail_provenance.py` | Origin of the wide offset tail |
| `test_rate_class_shape.py` | R(z) shape on real Model A data |
| `test_section_2_3_mass_plane_realdata.py` | Section 2.3 panels on real data |
| `test_sspc_cross_check.py` | R(z) against an independent SSPC convolution |

## Markers

Defined in [pyproject.toml](../pyproject.toml) under
`[tool.pytest.ini_options].markers`. Composable: `pytest -m "unit and not slow"`.

| Marker | Auto-applied by | Meaning |
|---|---|---|
| `unit` | folder | Module-level invariant |
| `anchors` | folder | Literature anchor |
| `integration` | folder | Heavy / data-bound / notebook |
| `section_<N>` | filename | Notebook-section coupling (one marker per file in `sections/`, registered in `pyproject.toml`) |
| `slow` | manual | Wall-clock above ~5 s |
| `requires_data` | manual | Needs `data/COMPASCompactOutput_*.h5` |
| `requires_compas` | manual | Needs `compas_python_utils` importable |

## Running subsets

```bash
make smoke                                 # fast PR set
make coverage                              # unit + anchors with 70 percent floor
pytest -m section_5                        # Section 5 (offsets) tests only
pytest -m "unit and not slow"              # all fast unit tests
pytest tests/integration/ -m requires_data # data-bound integration only
```
