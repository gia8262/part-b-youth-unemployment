# Part B: Predicting regional youth unemployment in the EU

BM04BIM Big Data Management and Analytics (RSM), group project Part B. Team: Dana, Johannes, Gia.

**Dataset access link:** https://ec.europa.eu/eurostat/data/database (Eurostat open database).
All data are pulled through Eurostat's public API by `src/01_download_eurostat.py`. The 23 tables,
their filters and one direct link per table are listed in
[outputs/tables/tab_01_download_summary.md](outputs/tables/tab_01_download_summary.md). The exact files
used in the analysis are part of this folder: the tables as downloaded in `data/raw/` (with the pull date
in `data/raw/pull_log.csv`) and the modelling panels built from them in `data/processed/`.
Region boundaries for the maps come from GISCO (NUTS 2024, level 2):
© EuroGeographics for the administrative boundaries.

## What the project does

**Question.** Can a region's youth unemployment rate (age 15-29) in year t be predicted from its digital
adoption, economic and education indicators observed in year t-1, and does adding enterprise AI adoption
and digital labour demand improve that prediction?

**Unit of observation.** NUTS 2 region x year, EU27 (244 regions, NUTS 2024).

**Design.**

| | Stage 1: structural panel | Stage 2: AI extension |
|---|---|---|
| Target years | 2016-2025 | 2024-2025 |
| Features (observed in t-1) | 21 digital, economic, demographic and education indicators, country, year, COVID flag | the same (without year and COVID flag) plus enterprise AI adoption and the ICT-specialist share of online job ads |
| Split | train 2016-2022, tune on 2023, test 2024-2025 | train 2024, test 2025 |
| Also | GroupKFold by region (unseen regions) | GroupKFold by region; prediction for 2026 |

Five models (linear regression, LASSO, decision tree, random forest, gradient boosting) are compared with
two baselines (last year's value; country mean) in two specifications: *structural* (no lagged target) and
*autoregressive* (structural plus last year's youth unemployment rate). RMSE is the primary metric.

Start with **[outputs/report_outline.md](outputs/report_outline.md)** when writing the report or the deck:
it says what to write in each section, which figure and table goes where, and what the results mean.
Every number, table and figure with its caption is collected in
**[outputs/report_inputs.md](outputs/report_inputs.md)**. The dataset is described in
[data/README.md](data/README.md).

## How to run

Python 3.12 or newer (developed on Python 3.12.7; one of the pinned packages needs 3.12).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/01_download_eurostat.py   # download and cache 23 Eurostat tables          (about 2 min; seconds once cached)
python src/02_build_panel.py         # build the modelling panels                     (about 10 s)
python src/03_descriptives.py        # descriptive tables and figures                 (about 5 s)
python src/04_models_stage1.py       # Stage 1 models, error analysis, robustness     (about 7 min)
python src/05_models_stage2.py       # Stage 2 models and the 2026 prediction         (about 6 min)
python src/06_figures_maps.py        # maps (and the optional Adzuna figure)          (about 10 s)
python src/07_report_inputs.py       # assemble outputs/report_inputs.md              (a few seconds)
python src/08_report_outline.py      # write the short guide outputs/report_outline.md (a few seconds)
```

Run the scripts in this order from the repository root. Each one reads only files written by the
earlier ones, prints what it does (row counts, missing values, results) and writes its outputs; none
depends on a notebook. Random seed 42 is used everywhere, so a re-run on the same data gives the same
numbers (only the last decimal places of a few floating-point values can differ between machines).
Times are for a laptop with ten cores. If a script is started before the one it depends on, it stops and
names the script to run first.

**Data vintage.** `01_download_eurostat.py` does not download a table that is already in `data/raw/`,
so the analysis stays on the data pulled on the date in `pull_log.csv` and a re-run needs no network
connection. To pull the current Eurostat version instead, run
`python src/01_download_eurostat.py --refresh` (this overwrites the cached files; numbers can then change
because Eurostat revises its tables). If a download fails, the script stops and names the table; it
never fills in values.

**Optional Adzuna figure.** `06_figures_maps.py` can add one descriptive figure (junior job ads per 1,000
young residents against youth unemployment) from the official Adzuna API. It needs your own free key:
copy `.env.example` to `.env`, fill in `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` (from
https://developer.adzuna.com) and re-run the script. Without a key the step is skipped and nothing else
is affected. `.env` is listed in `.gitignore`; never commit it. Job ad counts must be credited as
"Jobs by Adzuna". This step has not been run against the live API yet.

## Repository layout

```
README.md                 this file
requirements.txt          pinned package versions
.env.example              template for the optional Adzuna credentials
data/README.md            what every file in data/ is (generated by 02_build_panel.py)
data/raw/                 cached Eurostat pulls (one CSV per table code), GISCO boundaries, pull_log.csv
data/processed/           panel_stage1.csv, panel_stage2.csv, panel_stage2_forecast_2026.csv,
                          region_year_indicators.csv, data_dictionary.csv, nuts_lookup.csv, imputation_log.csv
src/
  01_download_eurostat.py   inspect dimensions, pull filtered data with flags, log every pull
  02_build_panel.py         long format, NUTS harmonisation, granularity fill, missing values, lags
  03_descriptives.py        sample composition, descriptive statistics, outliers, correlations, figures
  04_models_stage1.py       baselines, five models, two specifications, importance, errors, robustness
  05_models_stage2.py       with vs without AI and job-ad features, 2026 forward prediction
  06_figures_maps.py        maps of test errors and of the 2026 prediction, optional Adzuna figure
  07_report_inputs.py       collects all numbers, tables and captions into outputs/report_inputs.md
  08_report_outline.py      short guide for the report and the deck: outputs/report_outline.md
  modelling.py              shared model code (pipelines, tuning, cross-validation, metrics)
  utils.py                  shared helpers (Eurostat format, NUTS codes, flags, labels, figure style)
outputs/figures/          fig_<nn>_<slug>.png at 300 dpi and captions.md (one paragraph per figure)
outputs/tables/           tab_<nn>_<slug>.csv and .md, plus four JSON summaries with the checks and headline
                          numbers of each step (panel, descriptives, stage1, stage2)
outputs/report_inputs.md  everything the report and the deck need, generated from the files above
outputs/report_outline.md what to write where, in plain words, generated from the same files
notebooks/                optional exploration only; nothing the report depends on lives here
```

## Data dictionary (summary)

The full, auto-generated dictionary is `data/processed/data_dictionary.csv` (one row per panel column, with
its type, role, source, unit, years, territorial level, missing and imputed shares). The modelling tables hold one row per region and
target year t. Every predictor is observed in t-1 and its name ends in `_lag1`.

| Variable | What it is | Unit | Eurostat table |
|---|---|---|---|
| `youth_unemp_rate_15_29` | **Target**: unemployed aged 15-29 as a share of the labour force aged 15-29, year t | % | lfst_r_lfu3rt |
| `youth_unemp_rate_15_29_lag1` | Target in t-1; used only in the autoregressive specification, never imputed | % | lfst_r_lfu3rt |
| `robustness_target_youth_unemp_rate_15_24` | Rate for ages 15-24, year t; robustness check only, never a predictor | % | lfst_r_lfu3rt |
| `unemp_rate_15_74_lag1` | Total unemployment rate, age 15-74 | % | lfst_r_lfu3rt |
| `hh_internet_access_lag1` | Households with internet access at home | % of households | isoc_r_iacc_h |
| `internet_daily_use_lag1` | Individuals using the internet daily | % of individuals 16-74 | isoc_r_iuse_i |
| `internet_use_last_3m_lag1` | Individuals who used the internet in the last 3 months | % of individuals 16-74 | isoc_r_iuse_i |
| `internet_banking_lag1` | Individuals using internet banking | % of individuals 16-74 | isoc_r_iuse_i |
| `social_network_use_lag1` | Individuals participating in social networks | % of individuals 16-74 | isoc_r_iuse_i |
| `online_purchase_12m_lag1` | Individuals who ordered goods or services online in the last 12 months | % of individuals 16-74 | isoc_r_blt12_i |
| `log_gdp_pps_per_inhabitant_lag1` | GDP per inhabitant in purchasing power standards | natural log of PPS | nama_10r_2gdp |
| `employment_rate_20_64_lag1` | Employment rate, age 20-64 | % | lfst_r_lfe2emprt |
| `emp_share_info_comm_lag1` | Employment in information and communication (NACE J) | % of employment | lfst_r_lfe2en2 |
| `emp_share_industry_lag1` | Employment in industry except construction (NACE B-E) | % of employment | lfst_r_lfe2en2 |
| `emp_share_high_tech_lag1` | Employment in high-technology sectors | % of employment | htec_emp_reg2 |
| `emp_share_knowledge_services_lag1` | Employment in knowledge-intensive services | % of employment | htec_emp_reg2 |
| `rd_expenditure_pct_gdp_lag1` | R&D expenditure, all sectors | % of GDP | rd_e_gerdreg |
| `youth_population_share_lag1` | Population aged 15-29 as a share of total population | % | demo_r_pjangrp3 |
| `log_population_total_lag1` | Total population on 1 January | natural log of persons | demo_r_pjangrp3 |
| `log_population_density_lag1` | Population density; computed as population / area where not published | natural log of persons per km2 | demo_r_d3dens (demo_r_pjangrp3, reg_area3) |
| `tertiary_attainment_25_64_lag1` | Population aged 25-64 with tertiary education | % | edat_lfse_04 |
| `tertiary_attainment_25_34_lag1` | Population aged 25-34 with tertiary education | % | edat_lfse_04 |
| `early_leavers_18_24_lag1` | Early leavers from education and training, age 18-24 | % | edat_lfse_16 |
| `adult_learning_25_64_lag1` | Participation in education and training in the last 4 weeks, age 25-64 | % | trng_lfse_04 |
| `ai_ent_share_lag1` | Stage 2: enterprises with 10+ employees using at least one AI technology | % of enterprises | isoc_r_eb_ain2, isoc_eb_ai |
| `oja_ict_specialist_share_lag1` | Stage 2: online job ads for ICT specialists as a share of all online job ads, mean of four quarters | % | isoc_sk_oja1 |
| `ai_granularity_lag1` | Stage 2: territorial level of the AI figure (NUTS2, NUTS1 or national) | category | derived |
| `country`, `year`, `covid_flag` | Country code, target year, 1 for target years 2020-2021 | | derived |

Other columns: identifiers (`geo`, `region_name`, `country_name`), Eurostat flags of the target
(`target_flag`, `target_low_reliability`, `target_series_break`), one `<feature>_lag1_granularity` column
for every feature that is not a published NUTS 2 value everywhere (NUTS2, NUTS1, national, predecessor,
derived, imputed), and `n_features_imputed` / `imputed_features`. `imputation_log.csv` lists every imputed
cell; its columns `geo`, `target_year` and `panel_column` join it to a panel row and column.

Every file in `data/processed/` has one row per region and year (`geo`, `year`); `02_build_panel.py` checks
that no key occurs twice and that every region code is in `nuts_lookup.csv`.

`region_year_indicators.csv` holds every indicator in its own year, before lagging and imputation,
including the NEET rate. It is used for descriptive figures only and is **not** a modelling table.

## Rules the pipeline follows

- **No leakage.** All predictors are observed in t-1. The NEET rate, same-year unemployment and the youth
  unemployment ratio are never predictors. `02_build_panel.py` checks the panel columns for this and
  compares every predictor cell with the region's own value of the year before. Imputed values use only
  figures of the same or an earlier year, never a later one.
- **No tuning on the test years.** In Stage 1 the tree models are tuned on 2023 and the LASSO penalty by
  cross-validation on 2016-2022; in Stage 2 everything is tuned by 5-fold cross-validation on the 2024
  training year.
- **Same rows for every comparison.** Region-years without a published previous-year value are left out
  of all model comparisons, so baselines and models are evaluated on identical rows.
- **Region codes.** Old codes of unchanged regions are relabelled to NUTS 2024. Regions that were split
  inherit the old region's feature values for earlier years (flagged `predecessor`); the target is never
  inherited.
- **Granularity.** Where a country publishes an indicator only at NUTS 1 or national level, each NUTS 2
  region takes the parent value and the level is recorded in the granularity column.
- **Missing values.** Region-years without a target are dropped. Features missing for more than 30% of
  region-years are reported first and dropped only by a recorded decision (broadband and two e-government
  definitions, see `FEATURE_DECISIONS` in `02_build_panel.py`), as was the optional household income feature.
  Every remaining gap is filled in the same order: the region's own last published value if it is at most
  two years old (gaps are not interpolated, which would use a later year); otherwise the median of the
  regions of its country in that year, if at least three are published; otherwise the NUTS 1 or national
  value. Every imputed cell is flagged and logged. One exception: the total unemployment rate is only
  carried forward from the region's own series, never taken from other regions; a region-year without it
  is dropped and a region without it gets no 2026 prediction.
- **Stable forests.** Every reported random forest has 2,000 trees, to limit how much its test error varies
  with the random seed; `05_models_stage2.py` measures that variation for the preferred Stage 2 forest.
- **Preferred model.** Lowest test RMSE; models within 0.05 points count as tied and the more interpretable
  one wins, then the one with the lower GroupKFold RMSE. In Stage 2 a model keeps the AI and job-ad
  features only if they lower its test RMSE significantly (95% bootstrap interval below zero).
- **Nothing invented.** No value is simulated or typed in by hand. Every number in the report comes from
  a script in `src/`.

## Limitations to keep in mind

The target is a survey estimate with reliability flags, and Eurostat withholds it where youth unemployment
is too low to measure reliably, so the sample over-represents regions with higher unemployment. Several
large countries publish digital and AI figures only at NUTS 1 or national level, AI adoption exists only since 2023 and only for enterprises with
10 or more employees, and the models describe associations, not causes. The preferred model is chosen on
the test set, so its test error is slightly optimistic. The numbers behind each of these points are in
sections 2, 3 and 7 of
[outputs/report_inputs.md](outputs/report_inputs.md).
