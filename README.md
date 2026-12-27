# Reliability of apparent epigenetic age reversal after cellular reprogramming

Research prototype. Not a medical or diagnostic tool.

Author: Poojashri, B.Tech AI and Data Science, Ramco Institute of Technology

## Question
Does a lower predicted epigenetic age after reprogramming reliably indicate rejuvenation, or does it
depend on the clock, the cell type and the noise in the measurement?

## Data (public, from GEO; raw files are not included in this repository)
- GSE40279: 656 whole-blood samples (450K), used to train and validate age models
- GSE142439: 8 donors, 4-day transient OSKMLN, Normal vs Treated (EPIC)
- GSE54848: fibroblast to iPSC time course (450K)
- GSE165179: 96 arrays from maturation-phase transient reprogramming, with controls (EPIC).
  The IDAT files were processed here with minfi (NOOB normalisation).

## Approach
1. Elastic Net and a 5-network MLP ensemble trained on blood, validated by leaving one cohort out.
2. Five published clocks (Horvath 2013, Hannum, Skin and Blood, DNAmPhenoAge, AltumAge) run through pyaging.
3. Blood-based distance, uncertainty and probe-range checks on the reprogramming data.
4. Control-cell variation (failed-to-reprogram versus negative-control fibroblasts) used as a noise floor.
5. A rule-based reliability report and a Streamlit dashboard.

## Main findings
- Elastic Net (MAE 4.27 years, R2 0.855, leave-one-cohort-out) outperformed the MLP ensemble
  (MAE 5.66 years, R2 0.744) on blood.
- Distance, ensemble-spread and probe-range checks trained on blood flagged all cultured cells as unfamiliar,
  including untreated ones, and did not separate treatment or early reprogramming stages.
- On untreated fibroblasts of known donor age (n=21), the five clocks had mean absolute errors of 8 to 28 years.
- Using the min-max range of 21 control changes per clock as a noise floor, 2 of 13 transient-reprogramming
  conditions showed a consistent multi-clock reduction (both from a single experiment), 6 showed replicate
  disagreement under a first-pass rule, and none of the 8 GSE142439 donors exceeded control variation.

## Figures

Blood models, leave-one-cohort-out validation:

![Actual vs predicted age](results/figures/fig_actual_vs_predicted.png)
![Cohort-wise MAE](results/figures/fig_cohort_mae.png)

Published clocks against control-cell variation:

![GSE142439 donors vs control range](results/figures/fig_gse142439_vs_control.png)
![GSE54848 fibroblast to iPSC time course](results/figures/fig_gse54848_timecourse.png)
![Clock error on untreated fibroblasts](results/figures/fig_clock_error_fibroblasts.png)
![Replicate experiments of the same donor and length](results/figures/fig_replicate_experiments.png)

## Limitations
- The noise floor comes from 3 donors and is borrowed across protocols, cell types and normalisation methods.
- The report categories use thresholds I chose (3 of 5 clocks, 2 clocks for replicate disagreement); they are not validated.
- "No change beyond control variation" means undetectable against this noise, not absence of an effect.
- Independent expression evidence (RNA-seq) has not been assessed.
- Validation on blood is cohort-held-out within one study, not an independent study.

## Repository layout
- `src/` Python scripts (data preparation, models, clocks, reliability report, sensitivity checks)
- `r/` R script that processes the raw GSE165179 IDAT files
- `app/` Streamlit dashboard
- `processed/` small result tables
- `results/` logs and figures

## Reproduce
Download the datasets from GEO into `data/`, then run the scripts from the repository root, in this order:
`src/prepare_data.py`, `src/baseline.py`, `src/model_v2.py`, `src/run_clocks.py`, `r/process_gse165179.R`,
`src/clocks_gse165179.py`, `src/reliability_v0.py`, `src/sensitivity.py`.
Dashboard: `streamlit run app/app.py`
