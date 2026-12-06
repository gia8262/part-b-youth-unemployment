# Predicting regional youth unemployment in the EU

Group project, Part B, for BM04BIM Big Data Management and Analytics (Rotterdam School of Management,
2026). Team: Alexia, Dana, Florian, Johannes and Robin.

We predict the youth unemployment rate (ages 15-29) of every EU region one year ahead from official
Eurostat figures of the year before on digital adoption, the economy and labour market, demography and
education, and we test whether the share of enterprises that use AI makes the prediction better. The data
cover the EU's 244 regions (NUTS 2) in 27 countries from 2016 to 2025. The analysis is written in Python:
every table, figure and number in `outputs/` is produced by the code in `src/`.

## Start here

You do not need to run anything: all data and results are already in this folder.

| If you want to ... | Open |
|---|---|
| understand the whole analysis in plain words, with every figure explained | [`outputs/report_outline.md`](outputs/report_outline.md) |
| look up an exact number, a complete table or a figure caption | [`outputs/report_inputs.md`](outputs/report_inputs.md) |
| see the dataset we analysed (one row per region and year) | [`data/processed/panel_stage1.csv`](data/processed/panel_stage1.csv) |
| know what a column means | [`data/processed/data_dictionary.csv`](data/processed/data_dictionary.csv) |
| know what each data file is and where it comes from | [`data/README.md`](data/README.md) |
| see the original downloads from Eurostat | [`data/raw/`](data/raw/) |
| find a particular result | [The main tables and figures](#the-main-tables-and-figures) below |
| run the analysis again | [How to run the code](#how-to-run-the-code) below |

`.csv` files open in Excel. `.md` files are text with light formatting (Markdown); they read best on GitHub
or in a Markdown viewer (in VS Code: right-click the file and choose Open Preview), where the figures show.

## What is in this folder

```
part-b-youth-unemployment/
├── README.md               this file
├── requirements.txt        the Python packages the code needs, with their versions
├── data/
│   ├── README.md           every data file explained
│   ├── raw/                the 23 Eurostat tables exactly as downloaded (one .csv per table), the
│   │                       download log (pull_log.csv) and the region boundaries for the maps
│   └── processed/          what the code built from them: the dataset (panel_stage1.csv), the smaller
│                           dataset with AI adoption (panel_stage2.csv), the input rows for the 2026
│                           prediction, every indicator per region and year, the data dictionary, the
│                           list of filled-in values and the list of regions
├── src/                    the code: 8 scripts that run in order and 2 files of shared functions
└── outputs/
    ├── report_outline.md   the guide to the whole analysis (start here)
    ├── report_inputs.md    every number, table and figure caption in one file
    ├── tables/             the 35 result tables (.csv, for Excel)
    ├── figures/            the 16 figures (PNG, 300 dpi) and captions.md with a paragraph on each
    └── summaries/          4 .json files with key numbers that the scripts pass on to each other
```

Every table and figure has a fixed number (`tab_17_...`, `fig_06_...`), and the guide and the report refer
to them by it. Table 35 was added last: script 4 writes it, although its number comes after the tables of
script 5.

## The data in short

- **Source.** Eurostat, the statistical office of the EU: 23 tables (269,617 values) downloaded through its
  public API on 22 November 2026; Table 1 lists each table with its filter. Region boundaries for the maps:
  GISCO, NUTS 2024.
- **One row is one region in one year.** 244 NUTS 2 regions in the 27 EU countries. Each row holds the youth
  unemployment rate of one year (2016-2025) and the indicators of the year before.
- **The dataset** (`panel_stage1.csv`): 2,147 rows (240 regions) and 55 columns; the models use the 2,102
  rows that also have last year's rate. **The smaller dataset** (`panel_stage2.csv`, rates of 2024 and 2025): the same
  columns plus enterprise AI adoption and the share of online job ads for ICT specialists, 417 rows.
- **The indicators**, all of the year before:

| Group | Indicators |
|---|---|
| Digital adoption (6) | households with internet; daily internet use; internet use in the last 3 months; internet banking; social networks; online shopping |
| Economy and labour market (8) | GDP per inhabitant; employment rate; total unemployment rate; employment shares of information and communication, industry, high-tech sectors and knowledge-intensive services; R&D expenditure |
| Demography (3) | share of people aged 15-29; population; population density |
| Education (4) | tertiary education at ages 25-64 and 25-34; early leavers from education and training; adult learning |
| Smaller dataset only (2) | enterprises using AI; share of online job ads for ICT specialists |

Definitions, units and the Eurostat table of every column: `data/processed/data_dictionary.csv`.

## The results in short

- **Best model:** a random forest that also uses last year's youth unemployment rate. On 2024-2025, years it
  had not seen, its typical error is 2.58 percentage points (RMSE), 13% less than predicting "same as last
  year" (2.96); the difference is statistically significant. From the indicators alone it is off by 2.60,
  which is not significantly better than "same as last year".
- **What predicts youth unemployment:** for a region the model has not seen, the economic indicators alone
  explain 78% of the differences between regions, digital adoption 30%, AI adoption with ICT job ads 8% (on
  the smaller dataset), and demography and education nothing. Together, the prediction rests on last year's unemployment and
  employment rates.
- **AI adoption and ICT job ads** do not improve the prediction: added to the other indicators they change
  the error by -0.001 points (the median over ten model versions).
- **2026:** a predicted youth unemployment rate for 241 regions, each with a margin of about -18% to +23% of
  the prediction (Table 34, Figure 15).

The guide explains each result, where its numbers come from and what it means.

## The main tables and figures

| What | Table | Figure |
|---|---|---|
| The 23 Eurostat tables, their filters and links | `tab_01_download_summary` | |
| Rows left after each preparation step | `tab_09_panel_row_counts` | |
| Descriptive statistics of every variable | `tab_13_descriptive_statistics` | `fig_01`, `fig_02` |
| Correlations with youth unemployment | `tab_15_correlation_with_target` | `fig_03` |
| All models compared (main result) | `tab_17_stage1_model_comparison` | `fig_06` |
| Each group of indicators on its own (answer to the research question) | `tab_35_stage1_indicator_groups` | |
| Which indicators the best model relies on | `tab_22_stage1_permutation_importance` | `fig_09` |
| Where the best model is wrong | `tab_23` to `tab_26` | `fig_11`, `fig_14` |
| Checks under other choices | `tab_27_stage1_robustness` | |
| With and without AI adoption | `tab_29_stage2_model_comparison` | `fig_12` |
| The 2026 prediction for every region | `tab_34_forecast_2026_by_region` | `fig_15`, `fig_16` |

Tables are in `outputs/tables/`, figures in `outputs/figures/`. Section 4.4 of the guide lists every table,
section 6 every figure.

## How the code is organised

| Step | Script | What it does |
|---|---|---|
| 1 | `src/01_download_eurostat.py` | downloads the 23 Eurostat tables with fixed filters and saves them unchanged in `data/raw/` |
| 2 | `src/02_build_panel.py` | builds one row per region and year: region codes, figures of larger areas, missing values, the indicators of the year before |
| 3 | `src/03_descriptives.py` | descriptive tables and figures: distributions, map, correlations, outliers |
| 4 | `src/04_models_stage1.py` | two baselines and five models in two versions, each group of indicators on its own, the errors, the checks |
| 5 | `src/05_models_stage2.py` | the test with and without AI adoption, and the 2026 prediction |
| 6 | `src/06_figures_maps.py` | the maps of the errors and of the 2026 prediction |
| 7 | `src/07_report_inputs.py` | collects every number, table and caption in `outputs/report_inputs.md` |
| 8 | `src/08_report_outline.py` | writes the guide, `outputs/report_outline.md` |
| | `src/utils.py` | shared settings and functions: file paths, the indicator lists, region codes, labels, figure style |
| | `src/modelling.py` | shared model code: model pipelines, tuning, cross-validation, error measures |

Each script starts with a description of what it reads and writes, and prints what it does (row counts,
missing values, results) while it runs. Each one reads only files written by the scripts before it; started
too early, it stops and names the script to run first.

## How to run the code

Python 3.12 or newer (developed on Python 3.12.7; one of the pinned packages needs 3.12).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/01_download_eurostat.py   # the 23 Eurostat tables (seconds: they are already in data/raw/)
python src/02_build_panel.py         # the datasets in data/processed/          (about 10 s)
python src/03_descriptives.py        # descriptive tables and figures           (about 5 s)
python src/04_models_stage1.py       # main models, errors, checks              (about 10 min)
python src/05_models_stage2.py       # the AI adoption test, 2026 prediction    (about 7 min)
python src/06_figures_maps.py        # the maps                                 (about 10 s)
python src/07_report_inputs.py       # outputs/report_inputs.md                 (a few seconds)
python src/08_report_outline.py      # outputs/report_outline.md                (a few seconds)
```

Run the scripts in this order from this folder. Random seed 42 is used everywhere, so a re-run gives the
same numbers and the same files; on another computer the last decimal places can differ. A full run takes
about 20 minutes on a laptop with ten cores.

**Data version.** Script 1 does not download a table that is already in `data/raw/`, so a re-run uses
the data of 22 November 2026 and needs no internet connection. `python src/01_download_eurostat.py
--refresh` downloads the current Eurostat versions instead and overwrites `data/raw/`; the numbers can then
change, because Eurostat revises its tables. If a download fails, the script stops and names the table; it
never fills in values.

## Rules the analysis follows

- **Only figures of the year before.** Every predictor is observed one year before the rate it predicts,
  so the model uses nothing that would not exist at the moment of predicting. The NEET rate and figures of
  the same year are never predictors. `02_build_panel.py` checks every predictor value against the region's
  figure of the year before.
- **The test years stay unseen.** In the main analysis, model settings are chosen on 2016-2023 and 2024-2025
  is used once, for the final test; in the AI adoption test, settings are chosen within 2024 and 2025 is the
  test year. The split is by year, not at random, because the task is to predict the next year.
- **Same rows for every comparison.** All models and both baselines are scored on exactly the same rows.
- **The rate we predict is never filled in.** Region-years without a published rate are left out. Missing
  indicator values (2.9% of them) are filled in by one fixed rule that never looks at a later year, and
  every filled-in value is marked and listed in `data/processed/imputation_log.csv`.
- **Nothing typed in by hand.** No value is invented or edited; every number in the report comes from a
  script in `src/`.

## Limitations

The youth unemployment rate is a survey estimate: Eurostat marks some values as low reliability and does
not publish them where youth unemployment is too low to measure, so regions with low youth unemployment are
under-represented. Several countries publish the digital and AI figures only for larger areas or the whole
country. AI adoption by region exists only since 2023 and covers only enterprises with 10 or more
employees. The models show which figures help to predict, not what causes youth unemployment. Section 8
of the guide gives the numbers behind each point.

## Sources

- Data: Eurostat (https://ec.europa.eu/eurostat/data/database). Table 1 (`tab_01_download_summary`) lists the
  23 tables with a direct link to each.
- Region boundaries: GISCO, NUTS 2024, © EuroGeographics for the administrative boundaries.
- Existing analyses we consulted are listed in section 7 of the guide.
