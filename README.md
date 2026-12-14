# Which compact binary mergers make which GRBs

[![tests](https://github.com/jorodgrz/GRB/actions/workflows/pytest.yml/badge.svg)](https://github.com/jorodgrz/GRB/actions/workflows/pytest.yml)

Code and figures for a population study of merger-driven gamma-ray bursts. Every binary neutron star (BNS) and black hole neutron star (BHNS) merger in the 20-model COMPAS grid of Broekgaarden et al. (2021, 2022) gets a GRB engine class, and the classes are followed through cosmic rates, delay times and host offsets.

![Classification decision tree](plots/01_classification/classification_01_decision_tree.png)

## What it does

- **Population.** Loads the public COMPAS catalogues, drops failed common-envelope ejections, and keeps a system only if its NS and BH typing agrees with $M_\mathrm{TOV} = 2.2\,M_\odot$.
- **Classification.** BNS by total mass and mass ratio (Chen and Gottlieb 2026): edges at 1.12, 1.36 and 1.43 $M_\mathrm{TOV}$, and $q = 1.2$ above the last one. BHNS by disk mass: Foucart et al. (2018) remnant minus Kruger and Foucart (2020) dynamical ejecta, cut at 0.01 and 0.1 $M_\odot$ (Gottlieb et al. 2023), with $a_\mathrm{BH} = 0.5$ as the fiducial spin.
- **Rates.** Intrinsic merger rate $R(z)$ per class from COMPAS `FastCosmicIntegration` on the IllustrisTNG TNG100-1 $\mathcal{S}(Z,z)$ table (Levina et al. 2026), star formation from $z = 14$, Planck 2015 cosmology. Compared with LVK GWTC-5 directly and with Swift short GRBs after beaming.
- **Delay times.** Delay-time distribution per class, its power-law index across the 20 models, and the formation channels behind it along the $\alpha_\mathrm{CE}$ sequence.
- **Offsets.** Kicked binaries integrated in Hernquist plus NFW hosts (galpy), compared with the BRIGHT short-GRB offsets of Fong et al. (2022) in kpc and in host effective radii.

## Model A in numbers

Fiducial model, intrinsic rates at $z = 0$ in Gpc$^{-3}$ yr$^{-1}$. Every GRB rate assumes all engines launch a jet, so each one is an upper bound.

- **Sample:** 137,482 BNS and 1,197,779 BHNS after the cuts.
- **BNS:** $R(0) = 25.5$, of which sbGRB 22.9 (89.8%), or 3.0 to 22.9 (11.7 to 89.8%) over the 68% interval of the lower mass edge, $1.12^{+0.12}_{-0.08}\,M_\mathrm{TOV}$. LVK GWTC-5 allows 5.1 to 154.7.
- **BHNS:** $R(0) = 71.0$, above the LVK 6.7 to 32.8 band: 2.4 times its upper end, and 14 of the 20 models above it, with the LVK split of NSs and BHs at 2.5 $M_\odot$. The TNG50-1 and TNG300-1 tables give 107 and 41.2. 4.4% of it reaches the 0.1 $M_\odot$ disk class at $a_\mathrm{BH} = 0.5$, and 61.8% at 0.9.
- **20 models** (paper-II letters): sbGRB is the majority of the BNS rate in 19 of 20 (not L), and no GRB is the majority of the BHNS rate in 18 of 20 (not G, R). BNS $R(0)$ runs from 0.58 (E) to 132.7 (Q), inside the LVK band for all but E. The sbGRB rate is inside the 10 to 2630 (90%) short-GRB rate of Pracchia and Salafia (2026, Table 2, ELF with a power-law DTD) for all but E and L, but inside their structured-jet fit (56 to 603) only for J and Q. Moving the lower mass edge of the class over its 68% interval takes Model A from 3.0 to 22.9.
- **Swift:** to match Swift at z = 0.3, Model A needs a jet half-opening angle of at least 9.8 degrees and the grid median is the same. The measured jets have a median of 6.1 degrees (Rouco Escorial et al. 2023) and, weighted by beaming, a mean of 3.8 to 4.7. At 6.1 degrees 17 of 20 models fall short (not I, J, Q); at 16 degrees (Fong et al. 2015) only E and L do.
- **Delay times:** sbGRB index $\alpha = -1.16$ for Model A over 0.1 to 14.1 Gyr, with the metallicities weighted by TNG100-1 star formation (better described by $t^{-0.99}$ then $t^{-1.36}$, with a break at 1.1 Gyr); median $-1.16$ over 19 models (F has too few mergers in that window).
- **Offsets:** sbGRB median 6.61 kpc, or 1.39 $R_e$ against 1.41 $R_e$ observed. Offsets do not tell the engines apart.

## Interactive figures

Section 6, at the bottom of `grb_main.ipynb`, draws two of the figures with controls: the rates per class and channel for the 20 models (6.1), and the mass plane of any one model (6.2). Run the setup cell and the two cells of Section 6; no COMPAS file is needed.

- **Sliders:** redshift (0 to 6) and BH spin (0 to 0.9).
- **S(Z, z):** TNG50, TNG100 or TNG300.
- **EOS:** the fiducial ($M_\mathrm{TOV} = 2.2\,M_\odot$, $R_{1.4} = 12$ km), SLy, SFHo, BLh or DD2 (Kashyap et al. 2022, Table I), or APR and two tables of Du, Steiner and Holt (2022, DSH; Kochankovski et al. 2025, Table III). $M_\mathrm{TOV}$ moves the cold-stability cut and the BNS edges, $R_{1.4}$ the BHNS disk mass. No EOS is agreed on: SLy, SFHo and BLh fit the radii of Mauviard et al. (2025) and Koehn et al. (2025) but fall below the $M_\mathrm{TOV}$ limit of Romani et al. (2026); DSH, APR and DSH large Mmax sit near the fiducial; DD2 is a stiff extreme. The sbGRB share of Model A drops above $M_\mathrm{TOV} \approx 2.27\,M_\odot$.
- **BNS edges:** the Chen and Gottlieb (2026) multiples of $M_\mathrm{TOV}$ for every EOS, or each EOS's own: the maximum rotating mass (Gao et al. 2020) and the prompt-collapse threshold (Kashyap et al. 2022; Kochankovski et al. 2025). The long-lived / short-lived split is 1.3 for all of them (Perna et al. 2025), since no paper used here gives it per EOS.
- The numbers come from `plots/cache/interactive_rates.npz` and `interactive_mass_plane.npz`. Rebuild both from the data with `python tools/build_interactive_grid.py`.

## Quick start

```bash
conda env create -f environment.yml
conda activate grb-env
python tools/download_compas_data.py --confirm
jupyter lab grb_main.ipynb
```

- `environment.yml` (conda-forge, Python 3.10) is the only dependency list. It pip-installs `compas_python_utils` from COMPAS at commit `81722d4`, since that package is on neither PyPI nor conda-forge.
- Run All in `grb_main.ipynb` rewrites every figure in `plots/`. The 20-model scan in Section 3.4 caches to `plots/cache/` and is skipped on later runs.

## Data

- **COMPAS catalogues.** [Zenodo 5189849](https://zenodo.org/records/5189849) (BNS) and [Zenodo 5178777](https://zenodo.org/records/5178777) (BHNS): 36 zips, 45 GB to download, about 100 GB extracted (16 GB BNS, 85 GB BHNS), 40 files named `data/COMPASCompactOutput_<BNS|BHNS>_<suffix>.h5`.
- **Downloader flags.** `--dry-run` prints the plan and sizes, `--kind BNS` takes one population, `--models A F` picks models, `--verify` checks the zips against the Zenodo MD5.
- **Metadata.** The downloader writes the model identity into each file as HDF5 attributes, and the loaders refuse a file whose attributes do not match what was asked for.
- **Star formation.** Put the three `SFRMetallicityFromGasWithMetalsTNG{50,100,300}-1.hdf5` tables from the `Fit_SFRD_TNG` repository of Levina et al. (2026) in `data/`. TNG100-1 drives every rate.
- **Model letters.** File names and code use the paper-I suffixes (Broekgaarden et al. 2021). Zenodo and the figure labels use the paper-II letters (Broekgaarden et al. 2022). A to E agree, the rest do not:

| File suffix | A | B | C | D | E | EH | alpha0p1 | F | G | alpha10 | H | I | J | K | L | M | N | O | fWR0p1 | fWR5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper-II letter | A | B | C | D | E | F | G | H | I | J | K | L | M | N | O | P | Q | R | S | T |

## Layout

| Path | What it is |
|---|---|
| `grb_main.ipynb` | The notebook. Six sections, one per module below. |
| `src/grb_population.py` | Cold-stability cut, formation channels, effective sample size, formation efficiency |
| `src/grb_classification.py` | Thresholds, remnant and disk physics, the BNS and BHNS classifiers |
| `src/grb_rates.py` | Cosmic integration, TNG tables, beaming, the Swift and LVK comparisons |
| `src/grb_delay_times.py` | Power-law index fits and the published short-GRB delay-time distributions |
| `src/grb_offsets.py` | Host potentials, orbit integration, the observed offset catalogues |
| `src/grb_interactive.py` | The slider figures of Section 6 |
| `src/grb_constants.py`, `grb_io.py`, `grb_plot_style.py` | Shared cosmology and $M_\mathrm{TOV}$, loaders and the model registry, figure style |
| `tools/` | Data downloader, metadata writer, figure index, slider grid, LVK event statistics |
| `tests/` | `unit/`, `anchors/` (literature values), `sections/` (one file per notebook section), `integration/` |
| `plots/` | The figures as PDF and PNG, listed in `plots/INDEX.md` |

## Notebook to figure

| Section | Figure in `plots/` |
|---|---|
| 1.1 Population | none (loads Model A and applies the cuts) |
| 2.1 Classification | none (class masks and the class summary) |
| 2.2 | `01_classification/classification_01_decision_tree` |
| 2.3 | `01_classification/classification_02_mass_plane_rate_density` |
| 3.2 | `07_appendix/appendix_01_formation_efficiency_vs_metallicity` |
| 3.3 | `04_rates/rates_09_bns_bhns_vs_z_two_panel` |
| 3.4 | `04_rates/rates_08_class_channel_shares_local_rate_20models` |
| 3.5 | `07_appendix/appendix_03_sbgrb_beamed_vs_swift_lvk`, `04_rates/rates_10_jet_angle_vs_swift_20models` |
| 4.1 | `07_appendix/appendix_02_delay_times_per_class` |
| 4.2 | `05_delay_times/delay_times_04_sbgrb_20models_vs_literature` |
| 4.3 | `05_delay_times/delay_times_07_sbgrb_channels_alpha_ce` |
| 5.2 | `06_offsets/offsets_04_projected_offsets_kpc_and_host_normalised` |
| 6 Interactive figures | none (sliders, drawn in the notebook) |

## Assumptions worth knowing

- **Upper bounds.** A class share times $R(z)$ is the rate of mergers with that engine, not of observed GRBs. Jet launching is taken as 100%.
- **sbGRB engine.** A long-lived NS remnant powering the short burst is the Gottlieb et al. (2025) hypothesis. Kalinani et al. (2026) contest it.
- **Weights.** COMPAS samples are STROOPWAFEL importance-sampled (Broekgaarden et al. 2019), so every count, histogram and fit is weighted.
- **One normalisation.** $M_\mathrm{SF} = 53 \times 10^6 \times 79.11\,M_\odot = 4.19\times10^9\,M_\odot$ for both populations and all 20 models.
- **Metallicity.** 53 grid points up to $Z = 0.03$. The top point absorbs the star formation above it: 22.1% of the $z = 0$ star formation, 14.9% of the BNS $R(0)$ and 0.2% of the BHNS $R(0)$.
- **Failed CE.** The public files keep systems whose common envelope failed to eject. Dropping them removes 33.8% of the BNS and 1.2% of the BHNS merging weight.
- **NS/BH boundary.** The cold-stability cut uses $M_\mathrm{TOV} = 2.2\,M_\odot$; the LVK rates split NSs from BHs at 2.5 $M_\odot$ (GWTC-5.0, Sec. 4.2). With their split Model A's BHNS $R(0)$ is 79.9, not 71.0, and 5 of 20 models fall inside the NSBH interval, not 7.
- **Foucart fit range.** The simulations cover $Q = M_\mathrm{BH}/M_\mathrm{NS} \le 7$ and NS compactness 0.13 to 0.182, with 15% accuracy quoted up to spin 0.9. In Model A, 31.3% of the BHNS $R(0)$ sits at $Q > 7$ and 52.0% above the compactness limit. At $a_\mathrm{BH} = 0.5$, 0.03% of the lbGRB disk class and 10.8% of the faint class are outside the range; at 0.9, half of the disk class is.
- **BH spin.** One value for every BH. It moves the BHNS classes only, never the rates.
- **LVK versus Swift.** LVK rates are compared with the intrinsic rate as is. Swift rates are compared after beaming.

## Tests

```bash
make smoke      # fast tests, no data needed, about a minute
make ci         # ruff, mypy and the fast tests
make coverage   # unit and anchor tests, 70% floor
make test       # everything; tests that need data/ skip without it
```

- `tests/anchors/` pins every constant taken from a paper to the value in that paper.
- `tests/sections/` pins the numbers each notebook section prints.
- `tests/integration/test_grb_main_notebook.py` runs the whole notebook and overwrites the figures in `plots/`.
- CI runs the lint and the unit and anchor tests on every push and pull request to `main`.

## References

Data and population synthesis
- Broekgaarden et al. (2021), MNRAS 508, 5028, [arXiv:2103.02608](https://arxiv.org/abs/2103.02608) (paper I)
- Broekgaarden et al. (2022), MNRAS 516, 5737, [arXiv:2112.05763](https://arxiv.org/abs/2112.05763) (paper II)
- Broekgaarden et al. (2019), MNRAS 490, 5228 (STROOPWAFEL sampling)
- Team COMPAS: Riley et al. (2022), ApJS 258, 34
- Fryer et al. (2012), ApJ 749, 91; Hobbs et al. (2005), MNRAS 360, 974; Kroupa (2001), MNRAS 322, 231; Xu and Li (2010), ApJ 716, 114

Classification
- Chen and Gottlieb (2026), ApJ 1007, 197, [arXiv:2506.18151](https://arxiv.org/abs/2506.18151)
- Gottlieb et al. (2023), ApJL 958, L33
- Gottlieb et al. (2025), ApJ 984, 77, [arXiv:2411.13657](https://arxiv.org/abs/2411.13657)
- Kalinani et al. (2026), ApJL 1000, L35
- Foucart, Hinderer and Nissanke (2018), PRD 98, 081501
- Kruger and Foucart (2020), PRD 101, 103002
- Bardeen, Press and Teukolsky (1972), ApJ 178, 347
- Gao et al. (2020), Front. Phys. 15, 24603; Raaijmakers et al. (2021), ApJL 918, L29

Rates
- Levina et al. (2026), ApJ 1009, 240, [arXiv:2601.20202](https://arxiv.org/abs/2601.20202)
- Planck Collaboration (2016), A&A 594, A13; Asplund et al. (2009), ARA&A 47, 481
- LVK, GWTC-5 populations (2026), [arXiv:2605.27226](https://arxiv.org/abs/2605.27226)
- Abbott et al. (2019), PRX 9, 031040; Abbott et al. (2020), ApJL 892, L3
- Rouco Escorial et al. (2023), ApJ 959, 13; De Santis et al. (2026), A&A 710, A388
- Kunnumkai et al. (2026), [arXiv:2604.05046](https://arxiv.org/abs/2604.05046)
- Fong et al. (2015), ApJ 815, 102; Du et al. (2025), ApJL 987, L13
- Burns (2026), [arXiv:2612.11665](https://arxiv.org/abs/2612.11665); Cao et al. (2026), [arXiv:2609.35994](https://arxiv.org/abs/2609.35994)
- Pracchia and Salafia (2026), A&A 710, A267; Madau and Fragos (2017), ApJ 840, 39

Delay times
- D'Avanzo et al. (2014), MNRAS 442, 2342; Wanderman and Piran (2015), MNRAS 448, 3026
- Zevin et al. (2022), ApJL 940, L18; Gao et al. (2025), MNRAS 542, 1841
- Khadkikar et al. (2026), [arXiv:2612.08246](https://arxiv.org/abs/2612.08246)
- Maoz and Nakar (2024), [arXiv:2406.08630](https://arxiv.org/abs/2406.08630); Chen et al. (2025), ApJ 985, 154

Offsets
- Fong et al. (2022), ApJ 940, 56; Fong and Berger (2013), ApJ 776, 18; Skobe et al. (2026), ApJ 1009, 50
- Leibler and Berger (2010), ApJ 725, 1202
- Hernquist (1990), ApJ 356, 359; Navarro, Frenk and White (1997), ApJ 490, 493
- Behroozi et al. (2013), ApJ 770, 57; Dutton and Maccio (2014), MNRAS 441, 3359; Bovy (2015), ApJS 216, 29

## Citing

- The paper is in preparation. Until it is out, cite this repository.
- If you use the catalogues, cite Broekgaarden et al. (2021, 2022) and the two Zenodo records.

## License

MIT. See [LICENSE](LICENSE).
