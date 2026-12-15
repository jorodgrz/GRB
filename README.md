# Which compact binary mergers make which GRBs

[![tests](https://github.com/jorodgrz/GRB/actions/workflows/pytest.yml/badge.svg)](https://github.com/jorodgrz/GRB/actions/workflows/pytest.yml)

Each binary neutron star (BNS) and black hole neutron star (BHNS) merger in the 20 COMPAS models of Broekgaarden et al. (2022, Table 1) is assigned a GRB engine class. The classes are then carried through cosmic merger rates, delay times and host offsets. All the analysis is in `grb_main.ipynb`, with one module in `src/` per section.

![Classification decision tree](plots/01_classification/classification_01_decision_tree.png)

## Method

**Population.** Merging systems are kept, weighted by their STROOPWAFEL importance weights (Broekgaarden et al. 2019). Failed common-envelope ejections are dropped (Broekgaarden et al. 2021, Sec. 2.1.2); the public files still contain them. A system is kept only if every NS has $M \le M_\mathrm{TOV}$ and every BH has $M > M_\mathrm{TOV}$, with $M_\mathrm{TOV} = 2.2\,M_\odot$, between the two medians of Raaijmakers et al. (2021, Table 2).

**BNS classes**, by $M_\mathrm{tot}/M_\mathrm{TOV}$ and $q = m_1/m_2$ (Chen and Gottlieb 2026, Sec. 2; edges from the fiducial row of Table 1):

| $M_\mathrm{tot}/M_\mathrm{TOV}$ | $q$ | Class |
|---|---|---|
| < 1.12 | any | no or faint GRB (very long-lived NS) |
| 1.12 to 1.36 | any | sbGRB + blue KN |
| 1.36 to 1.43 | any | lbGRB + red KN (HMNS) |
| ≥ 1.43 | ≥ 1.2 | lbGRB + red KN (disk) |
| ≥ 1.43 | < 1.2 | no or faint GRB (prompt collapse) |

**BHNS classes**, by $M_\mathrm{disk} = M_\mathrm{rem} - M_\mathrm{dyn}$: the remnant mass of Foucart et al. (2018, Eq. 4) minus the dynamical ejecta of Krüger and Foucart (2020, Eq. 9), at $a_\mathrm{BH} = 0.5$ and $R_{1.4} = 12$ km. $M_\mathrm{disk} \ge 0.1\,M_\odot$ is lbGRB + red KN, 0.01 to $0.1\,M_\odot$ is a faint lbGRB, and anything lighter is no GRB. The two masses are the massive and light disks of Gottlieb et al. (2023, Sec. 4.1); the sharp edges and the spin are our choices.

**Rates.** $\mathcal{R}(z) = \sum_k r_k(z)$ with $r_k = w_k\,\mathcal{S}_{Z_k}(t(z) - t_{\mathrm{delay},k})/(M_\mathrm{SF}/53)$ (Broekgaarden et al. 2021, Eqs. 1 and 2). It is computed with COMPAS `FastCosmicIntegration` (Neijssel et al. 2019) on the TNG100-1 $\mathcal{S}(Z,z)$ table, with star formation from $z = 14$ (Levina et al. 2026, v2, Secs. 2.1 and 4.1.1) and the Planck 2015 cosmology (Planck Collaboration 2016, Table 4). The table is binned onto the 53 COMPAS metallicities. One $M_\mathrm{SF} = 4.19 \times 10^9\,M_\odot$ is used for both populations and all 20 models. The BHNS GRB classes carry a misalignment factor of 0.5, our estimate (Kawaguchi et al. 2015).

**Comparisons.** Intrinsic rates are compared with LVK GWTC-5.0 (LVK 2026, Table 2, joint). Swift is compared through beamed rates $\mathcal{R}(1 - \cos\theta_j)$ with $\theta_j = 6.1^{+9.3}_{-3.2}$ deg (Rouco Escorial et al. 2023, Secs. 5.2 and 5.4). The Swift side is the BRIGHT bursts with a redshift (Fong et al. 2022), minus three merger-driven long GRBs (Skobe et al. 2026, Sec. 2), in four redshift bins, with $\Omega_\mathrm{BAT} = 1.40$ sr (Du et al. 2025, Table 2) and $T = 17.1$ yr.

**Delay times.** The delay-time distribution (DTD) is a weighted kernel density in $\log_{10} t$. The index of $\mathrm{d}p/\mathrm{d}t \propto t^{\alpha}$ is fitted by weighted maximum likelihood over a stated window and compared with the published short-GRB DTDs (Section 4.2 of the notebook). Formation channels follow Broekgaarden et al. (2021, Sec. 3.1).

**Offsets.** Each binary is integrated in galpy (Bovy 2015) through three host templates, each a Hernquist (1990) stellar profile plus an NFW halo (Navarro et al. 1997), with the kicks of both supernovae. The projected offsets are compared with the BRIGHT offsets (Fong et al. 2022, Table 4) and the kilonova events of Skobe et al. (2026).

Every GRB rate assumes that all engines launch a jet, so each one is an upper bound. The sbGRB engine (a long-lived NS remnant) is the hypothesis of Gottlieb et al. (2025); Kalinani et al. (2026) contest it.

## Quick start

```bash
conda env create -f environment.yml
conda activate grb-env
python tools/download_compas_data.py --confirm
jupyter lab grb_main.ipynb
```

## Data

- **COMPAS:** [Zenodo 5189849](https://zenodo.org/records/5189849) (BNS) and [Zenodo 5178777](https://zenodo.org/records/5178777) (BHNS). 36 zips (45 GB) unpack to 40 files of about 100 GB, named `data/COMPASCompactOutput_<BNS|BHNS>_<suffix>.h5`. Downloader flags: `--dry-run` prints the plan, `--kind` and `--models` pick a subset, `--verify` checks the MD5 sums.
- **Star formation:** the `SFRMetallicityFromGasWithMetalsTNG{50,100,300}-1.hdf5` tables of Levina et al. (2026), placed in `data/`.

## References

Every paper the notebook, `src/` and `tools/` use. Journal references are those recorded by arXiv or Crossref, or printed on the paper; the rest are cited by arXiv ID.

**Populations and data.**
Broekgaarden et al. 2019, MNRAS 490, 5228;
Broekgaarden et al. 2021, MNRAS 508, 5028;
Broekgaarden et al. 2022, MNRAS 516, 5737;
Broekgaarden et al. 2026, arXiv:2606.05322;
Riley et al. (Team COMPAS) 2022, ApJS 258, 34;
Neijssel et al. 2019, MNRAS 490, 3740;
Fryer et al. 2012, ApJ 749, 91;
Hurley et al. 2000, MNRAS 315, 543;
Kroupa 2001, MNRAS 322, 231;
Xu and Li 2010, ApJ 716, 114;
Levina et al. 2026, ApJ 1009, 240;
Planck Collaboration 2016, A&A 594, A13;
Asplund et al. 2009, ARA&A 47, 481.

**IllustrisTNG** (the $\mathcal{S}(Z,z)$ tables).
Nelson et al. 2019, Comput. Astrophys. Cosmol. 6, 2;
Marinacci et al. 2018, arXiv:1707.03396;
Naiman et al. 2018, MNRAS 477, 1206;
Nelson et al. 2018, MNRAS 475, 624;
Pillepich et al. 2018, MNRAS 475, 648;
Springel et al. 2018, MNRAS 475, 676;
Nelson et al. 2019b, MNRAS 490, 3234;
Pillepich et al. 2019, MNRAS 490, 3196.

**Classification and EOS.**
Chen and Gottlieb 2026, ApJ 1007, 197;
Gottlieb et al. 2023, ApJL 958, L33;
Gottlieb et al. 2025, ApJ 984, 77;
Kalinani et al. 2026, ApJL 1000, L35;
Beniamini and Lu 2021, ApJ 920, 109;
Foucart et al. 2018, PRD 98, 081501;
Foucart et al. 2019, PRD 99, 103025;
Krüger and Foucart 2020, PRD 101, 103002;
Kawaguchi et al. 2015, PRD 92, 024014;
Bardeen et al. 1972, ApJ 178, 347;
Gao et al. 2020, Front. Phys. 15, 24603;
Lattimer and Prakash 2001, ApJ 550, 426;
Raaijmakers et al. 2021, ApJL 918, L29;
Abbott et al. 2018, PRL 121, 161101;
Abbott et al. 2019, PRX 9, 031040;
Abbott et al. 2020, ApJL 892, L3;
Kashyap et al. 2022, PRD 105, 103022;
Kochankovski et al. 2025, PRD 112, 023014;
Du et al. 2022, PRC 105, 035803;
Perna et al. 2025, PRD 111, 063015;
Legred et al. 2021, PRD 104, 063003;
Margalit and Metzger 2017, ApJL 850, L19;
Tews et al. 2017, ApJ 848, 105;
Koehn et al. 2025, PRX 15, 021014;
Mauviard et al. 2025, ApJ 995, 60;
Romani et al. 2026, ApJ 996, 101;
Miller et al. 2026, arXiv:2609.00965.

**Rates.**
Abac et al. 2026 (GWTC-4.0), ApJL 1005, L51;
LVK 2026 (GWTC-5.0), arXiv:2605.27226;
Rouco Escorial et al. 2023, ApJ 959, 13;
Fong et al. 2015, ApJ 815, 102;
Du et al. 2025, ApJL 987, L13;
Soderberg et al. 2006, ApJ 650, 261;
Madau and Dickinson 2014, ARA&A 52, 415;
Yüksel et al. 2008, ApJ 683, L5;
Madau and Fragos 2017, ApJ 840, 39;
Salafia et al. 2023, A&A 680, A45;
Ghirlanda et al. 2016, A&A 594, A84;
Fragos et al. 2010, ApJL 719, L79;
De Santis et al. 2026, A&A 710, A388;
Kunnumkai et al. 2026, arXiv:2604.05046;
Burns 2026, arXiv:2612.11665;
Cao et al. 2026, ApJ 1011, 47.

**Delay times.**
Pracchia and Salafia 2026, A&A 710, A267;
Gao et al. 2025, MNRAS 542, 1841;
Zevin et al. 2022, ApJL 940, L18;
D'Avanzo et al. 2014, MNRAS 442, 2342;
Wanderman and Piran 2015, MNRAS 448, 3026;
Maoz and Nakar 2025, ApJ 982, 179;
Chen et al. 2025, ApJ 985, 154;
Khadkikar et al. 2026, arXiv:2612.08246;
Luo et al. 2022, MNRAS 516, 1654;
Chattaraj et al. 2026, ApJ 1006, 5.

**Offsets and kicks.**
Fong et al. 2022, ApJ 940, 56;
Fong and Berger 2013, ApJ 776, 18;
Nugent et al. 2022, ApJ 940, 57;
Skobe et al. 2026, ApJ 1009, 50;
Blanchard et al. 2016, ApJ 817, 144;
Leibler and Berger 2010, ApJ 725, 1202;
Hernquist 1990, ApJ 356, 359;
Navarro et al. 1997, ApJ 490, 493;
Behroozi et al. 2013, ApJ 770, 57;
Bryan and Norman 1998, ApJ 495, 80;
Dutton and Macciò 2014, MNRAS 441, 3359;
Bennett et al. 2014, ApJ 794, 135;
Hinshaw et al. 2013, ApJS 208, 19;
Bloom et al. 1999, MNRAS 305, 763;
Hobbs et al. 2005, MNRAS 360, 974;
Disberg and Mandel 2025, ApJL 989, L8;
Disberg et al. 2026, arXiv:2608.19690;
Popov et al. 2025, New Astron. Rev. 101, 101734;
Mandel and Müller 2020, MNRAS 499, 3214;
Mandel et al. 2026, ApJL 999, L29;
Grichener et al. 2026, ApJ 1013, 24;
Li et al. 2026, arXiv:2608.06721;
Gaspari et al. 2025, A&A 699, A113;
Xu et al. 2026, ApJ 1011, 228.

**Software.**
Astropy Collaboration 2013, A&A 558, A33; 2018, AJ 156, 123; 2022, ApJ 935, 167;
Harris et al. 2020 (NumPy), Nature 585, 357;
Virtanen et al. 2020 (SciPy), Nature Methods 17, 261;
Bovy 2015 (galpy), ApJS 216, 29;
Tol 2021 (colour schemes), SRON/EPS/TN/09-002.

## Citing

The paper is in preparation; until then cite this repository. If you use the catalogues, cite Broekgaarden et al. (2021, 2022) and the two Zenodo records.

## License

MIT. See [LICENSE](LICENSE).
