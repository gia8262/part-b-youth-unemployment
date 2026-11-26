"""Step 8: write outputs/report_outline.md, the guide to the data, the results and the figures.

Reads
    data/processed/panel_stage1.csv, panel_stage2.csv, region_year_indicators.csv,
    data_dictionary.csv, nuts_lookup.csv
    outputs/tables/tab_*.csv
    outputs/tables/panel_summary.json, descriptives_summary.json, stage1_summary.json, stage2_summary.json

Writes
    outputs/report_outline.md   a small README for the team members who write the report and the
                                deck and do not code: how the analysis was made, the data in
                                numbers, how it was filtered, to which level it was brought and how
                                good it is, what we found, every figure with what it shows and how
                                to use it, and how this maps onto the six parts the brief asks for

outputs/report_inputs.md (step 7) is the full reference with every number, table and caption.
Every number in this guide is read from the outputs of scripts 01-06, so it always matches
them. The sentences around the numbers are written here for the results of November 2026:
read them again if the results change.

Run from the repository root:  python src/08_report_outline.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from modelling import (
    BOOTSTRAP_REPETITIONS,
    LARGE_ERROR_THRESHOLD,
    MODEL_KEYS,
    MODEL_LABELS,
    PERMUTATION_REPEATS,
    SIGNIFICANCE_LEVEL,
    VIF_THRESHOLD,
    lowest_rate_in_high_need_group,
)
from utils import (
    AI_GRANULARITY_COLUMN,
    COVID_TARGET_YEARS,
    DEMOGRAPHIC_FEATURES,
    DIGITAL_FEATURES,
    ECONOMIC_FEATURES,
    EDUCATION_FEATURES,
    EU27_COUNTRY_NAMES,
    EXISTING_ANALYSES,
    FIGURES_DIR,
    LAGGED_TARGET_COLUMN,
    MAX_CARRY_FORWARD_YEARS,
    MIN_REGIONS_FOR_MEDIAN,
    MISSING_SHARE_LIMIT_PCT,
    PREDICTIVE_QUESTION,
    PROCESSED_DATA_DIR,
    REPO_ROOT,
    RESEARCH_QUESTION,
    STAGE1_TEST_YEARS,
    STAGE1_TRAIN_YEARS,
    STAGE1_VALIDATION_YEAR,
    STAGE2_EXTRA_FEATURES,
    STAGE2_TEST_YEAR,
    STAGE2_TRAIN_YEAR,
    STRUCTURAL_FEATURES,
    TABLES_DIR,
    TARGET_COLUMN,
    as_markdown,
    feature_label,
    in_sentence,
    join_names,
    model_table_codes,
    model_tables_used,
    read_summary,
    read_table,
    require_output,
)

OUTLINE_PATH = REPO_ROOT / "outputs" / "report_outline.md"
TRAIN_SPAN = f"{STAGE1_TRAIN_YEARS[0]}-{STAGE1_TRAIN_YEARS[-1]}"
TEST_SPAN = f"{STAGE1_TEST_YEARS[0]}-{STAGE1_TEST_YEARS[-1]}"
SUGGESTED_TITLE = "Predicting regional youth unemployment in the EU with Eurostat data"
EXAMPLE_REGION = "NL36"   # Zuid-Holland, the region of Rotterdam: the example row in section 3

# Plain names of the two baselines for readers who have not seen the code.
BASELINE_NAMES = {"Baseline B1: persistence": "Baseline: same as last year",
                  "Baseline B2: country mean": "Baseline: country average"}

# The eight scripts: (file, what it does, numbers of the tables it writes, numbers of the figures).
SCRIPTS = [
    ("01_download_eurostat.py", "Downloads the Eurostat tables and saves them unchanged", [(1, 2)], None),
    ("02_build_panel.py", "Cleans the tables and joins them into one table per region and year", [(3, 10)], None),
    ("03_descriptives.py", "Describes the data: distributions, map, correlations, outliers", [(11, 16)], (1, 5)),
    ("04_models_stage1.py", "Fits and compares the five models; error analysis; each group of indicators on "
                            "its own", [(17, 28), (35, 35)], (6, 11)),
    ("05_models_stage2.py", "Tests whether enterprise AI adoption and ICT job ads improve the prediction; "
                            "predicts 2026", [(29, 34)], (12, 13)),
    ("06_figures_maps.py", "Draws the maps of the errors and of the 2026 prediction", None, (14, 16)),
    ("07_report_inputs.py", "Collects every number, table and caption in outputs/report_inputs.md", None, None),
    ("08_report_outline.py", "Writes this guide", None, None),
]
GROUP_ORDER = ["economy and labour market", "demography", "digital adoption", "education"]
# Below this size no correlation of a group is taken as a direction.
WEAK_CORRELATION = 0.3
# A group whose share explained falls by more than this (in R squared) when whole regions are held
# out owes most of it to the forest recognising regions it has seen before.
RECOGNITION_GAP = 0.2
# A rise in the error of the full model below this many points is not called a rise: it is
# within what a different random seed or a few changed rows do to a forest.
NOTICEABLE_RISE = 0.1
AI_DEFINITION = ("the share of enterprises with 10 or more employees that use at least one AI technology, an "
                 "official Eurostat statistic")

# What was asked from each Eurostat table, in plain words, and what the table is used for.
# Each entry: the filter as the download step records it (Table 1), the same filter in words,
# the use. The guide stops if a recorded filter differs from the one given here, so that the
# words cannot go out of date unnoticed. A use that starts with 'Left out' or 'Description
# only' marks a table that is not behind any column of the modelling dataset.
TABLE_FILTERS_IN_WORDS = {
    "lfst_r_lfu3rt": ("sex=T; isced11=TOTAL; age=Y15-29+Y15-24+Y15-74",
                      "Unemployment rate of men and women together, all education levels together, for the ages "
                      "15-29, 15-24 and 15-74",
                      "The rate we predict (15-29), one check (15-24) and a predictor (15-74)"),
    "isoc_r_iacc_h": ("none", "Households with internet access at home, % of households (the table has no "
                              "other breakdown)", "Predictor"),
    "isoc_r_broad_h": ("unit=PC_HH", "Households with broadband, % of households",
                       "Left out: Eurostat stopped the table after 2021"),
    "isoc_r_iuse_i": ("indic_is=I_IDAY+I_IU3+I_IUBK+I_IUSNET; unit=PC_IND",
                      "Four of the table's indicators (daily internet use, use in the last 3 months, internet "
                      "banking, social networks), % of individuals aged 16-74", "4 predictors"),
    "isoc_r_blt12_i": ("indic_is=I_BLT12; unit=PC_IND",
                       "Bought goods or services online in the last 12 months, % of individuals aged 16-74",
                       "Predictor"),
    "isoc_r_gov_i": ("indic_is=I_IUGOV12+I_IUGOV1+I_IGOV12RT; unit=PC_IND",
                     "Contact with public authorities online, old and new definition, and sending filled-in forms "
                     "to them, % of individuals aged 16-74",
                     "Left out: the definition changed in 2022 and neither version covers enough years"),
    "isoc_r_cux_i": ("none", "Individuals who have never used a computer (looked at for an indicator on online "
                             "job search; it has none)", "Left out: Eurostat stopped the table after 2017"),
    "isoc_r_eb_ain2": ("nace_r2=C10-S951_X_K; size_emp=GE10; indic_is=E_AI_TANY; unit=PC_ENT",
                       "Enterprises with 10 or more employees, all sectors of the survey without the financial "
                       "sector, that use at least one AI technology, % of enterprises, by region",
                       "AI adoption (second dataset)"),
    "isoc_eb_ai": ("size_emp=GE10; nace_r2=C10-S951_X_K; indic_is=E_AI_TANY; unit=PC_ENT",
                   "The same figure by country", "AI adoption where there is no regional figure"),
    "isoc_sk_oja1": ("none", "Share of online job ads that are for ICT specialists, per quarter (the table has no "
                             "other breakdown)", "ICT job ads (second dataset)"),
    "nama_10r_2gdp": ("unit=PPS_EU27_2020_HAB", "GDP per inhabitant in purchasing power standards (PPS)",
                      "Predictor"),
    "nama_10r_2hhinc": ("unit=PPS_EU27_2020_HAB; direct=BAL; na_item=B6N",
                        "Net disposable income of households per inhabitant, in PPS",
                        "Left out by decision: closely related to GDP (correlation 0.87) and published later"),
    "lfst_r_lfe2emprt": ("sex=T; age=Y20-64", "Employment rate of men and women together, ages 20-64", "Predictor"),
    "lfst_r_lfe2en2": ("nace_r2=TOTAL+J+B-E; age=Y15-64; sex=T",
                       "Employed persons aged 15-64: all sectors, information and communication, and industry",
                       "2 predictors (each sector as a share of all employment)"),
    "htec_emp_reg2": ("nace_r2=HTC+KIS; unit=PC_EMP; sex=T",
                      "Employment in high-technology sectors and in knowledge-intensive services, % of employment",
                      "2 predictors"),
    "rd_e_gerdreg": ("sectperf=TOTAL; unit=PC_GDP", "R&D expenditure of all sectors together, % of GDP", "Predictor"),
    "demo_r_pjangrp3": ("sex=T; age=TOTAL+Y15-19+Y20-24+Y25-29",
                        "Population on 1 January: everyone, and the ages 15-19, 20-24 and 25-29",
                        "2 predictors (population; share aged 15-29)"),
    "demo_r_d3dens": ("none", "Population density, persons per km2 (the table has no other breakdown)", "Predictor"),
    "reg_area3": ("landuse=L0008; unit=KM2", "Land area in km2",
                  "Helper: population density where it is not published"),
    "edat_lfse_04": ("sex=T; isced11=ED5-8; age=Y25-64+Y25-34",
                     "Share with tertiary education, men and women together, ages 25-64 and 25-34", "2 predictors"),
    "edat_lfse_16": ("sex=T", "Early leavers from education and training, ages 18-24, men and women together",
                     "Predictor"),
    "trng_lfse_04": ("sex=T; age=Y25-64", "Adults aged 25-64 in education or training in the last 4 weeks",
                     "Predictor"),
    "edat_lfse_22": ("sex=T; age=Y15-29", "Young people aged 15-29 not in employment, education or training (NEET)",
                     "Description only: never a predictor, because it overlaps with the rate we predict"),
}
# Every numbered table in plain words, for the list in section 4.4. The guide stops if a table
# file exists that has no description here.
TABLES_IN_PLAIN_WORDS = {
    1: "The Eurostat tables we downloaded: what each holds, the filter, how many values came back, the link",
    2: "Per country: whether the internet and AI adoption figures are regional, for a larger area or national",
    3: "The regions whose code or borders changed, and how each was handled",
    4: "Per Eurostat table: for how many of the regions it has figures",
    5: "Per candidate indicator: the share of missing values, and whether it was kept or left out",
    6: "The share of missing values per country and indicator, before anything was filled in",
    7: "Per indicator: the share of values that are the region's own, of a larger area, or filled in",
    8: "How many values of each indicator were filled in, and by which step of the rule",
    9: "How many rows are left after each preparation step",
    10: "Eurostat's quality marks on the youth unemployment rate",
    11: "Rows and regions per country",
    12: "Rows per year, with the mean, median and spread of the rate",
    13: "Mean, standard deviation, minimum, median and maximum of the rate and of every indicator",
    14: "Outlier check: values outside the boxplot limits (1.5 x IQR), per variable",
    15: "Correlation of every indicator with the rate",
    16: "Pairs of indicators that correlate at 0.80 or more",
    17: "The two baselines and the five models in both versions, compared on the test years",
    18: "The settings chosen for each model, and how they were chosen",
    19: "The linear regression: coefficients, p-values, VIF and the tests of its assumptions",
    20: "VIF of every indicator (check for multicollinearity)",
    21: "LASSO: which indicators keep a coefficient, under two ways of choosing the penalty",
    22: "How much the test error rises when one indicator is shuffled (importance of each indicator)",
    23: "Too low or too high: direction of the errors, and how well the high-need regions are found",
    24: "Error of the preferred model per country",
    25: "Error of the preferred model for poor, middle and rich regions (thirds by GDP per inhabitant)",
    26: "The ten largest errors, with region, year and a likely reason",
    27: "The checks: the result under other choices (15-24 rate, without low-reliability rates, and so on)",
    28: "The actual rate and the prediction of every model for each test row",
    29: "Each model on the second dataset, without and with AI adoption and ICT job ads",
    30: "The settings chosen for each model on the second dataset",
    31: "Importance of each indicator on the second dataset",
    32: "The AI adoption test repeated without the country as a predictor",
    33: "Direction of the errors on the second dataset",
    34: "The 2026 prediction for every region, with its margin",
    35: "Each group of indicators on its own (regions the model knows and regions it has not seen), its "
        "direction, and the full model without it",
}
# The first rows of the dataset as shown in section 4.1: (column in the file, heading in plain words).
HEAD_COLUMNS = [
    ("region_name", "Region"), ("geo", "Code"), ("year", "Year"),
    (TARGET_COLUMN, "Youth unemployment rate (%)"), (LAGGED_TARGET_COLUMN, "The same, year before (%)"),
    ("unemp_rate_15_74_lag1", "Total unemployment rate, year before (%)"),
    ("employment_rate_20_64_lag1", "Employment rate, year before (%)"),
    ("hh_internet_access_lag1", "Households with internet, year before (%)"),
]
# The level recorded next to each indicator value, in plain words.
LEVEL_IN_WORDS = {"NUTS2": "the region itself", "NUTS1": "a larger area", "national": "the country",
                  "predecessor": "the former region", "derived": "computed", "imputed": "filled in"}
# What the project brief asks for in each part of Part B (quoted from the brief).
BRIEF = {
    "selection": "Select, scrape, collect, or access a dataset that supports a meaningful data analytics problem. "
                 "[...] you must give us access to the exact data used in your analysis. The dataset must be "
                 "sufficiently rich to require meaningful data preparation, modeling, and evaluation. It must also "
                 "have a clear unit of observation, a defined target variable, and a legitimate business or societal "
                 "context. [...] You need to disclose any existing analyses that you consulted.",
    "description": "Describe the dataset, what it represents, and its main variables. Explain the relevant "
                   "stakeholder and the decision your analysis could inform. Discuss important limitations and "
                   "potential biases. Include a concise data dictionary for the variables used.",
    "objective": "Define a specific business or societal objective and formulate one focused predictive analytics "
                 "question. State what you aim to predict and how the stakeholder would use the prediction. Explain "
                 "why the prediction is useful and the consequences of prediction errors.",
    "preparation": "Prepare the data for analysis and explain the main steps, including how you addressed relevant "
                   "data-quality issues such as missing values. Present only the descriptive statistics and "
                   "visualizations that are important for understanding the data and the predictive problem. "
                   "Explain what each result shows.",
    "modelling": "Build and compare at least three suitable predictive models. Use an appropriate training and "
                 "evaluation strategy to assess their predictive performance. Briefly justify your model choices "
                 "and performance measures. Compare the results, discuss important prediction errors, and select a "
                 "preferred model. Explain why it is the most appropriate model.",
    "insights": "Summarize the main results and insights. State whether the predictive analytics goal was achieved. "
                "Provide evidence-based recommendations for the stakeholder and discuss the main limitations of the "
                "analysis.",
}
# The columns of Table 7 (share of the values of an indicator by where the value comes from).
LEVEL_COLUMNS = ["NUTS2_pct", "NUTS1_pct", "national_pct", "predecessor_region_pct", "derived_pct", "imputed_pct"]


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def percent_change(value: float, reference: float) -> str:
    """'13% lower' or '4% higher' for a value against a reference."""
    change = 100 * (value / reference - 1)
    return f"{abs(change):.0f}% {'lower' if change < 0 else 'higher'}"


def average_error_text(mean_error: float) -> str:
    """'0.78 points too low' for an average of actual minus predicted (positive = predicted too low)."""
    return f"{abs(mean_error):.2f} points too {'low' if mean_error > 0 else 'high'}"


def significance_word(interval_high: float) -> str:
    """'statistically significant' if the 95% interval of an RMSE difference lies below zero."""
    return "statistically significant" if interval_high < 0 else "not statistically significant"


def p_value_text(p_value: float) -> str:
    """'< 0.001' for very small p-values, otherwise '= 0.012'."""
    return "< 0.001" if p_value < 0.001 else f"= {p_value:.3f}"


def source_tables(dictionary: pd.DataFrame, columns: list[str]) -> str:
    """Eurostat table codes behind a group of panel columns, from the data dictionary."""
    sources = dictionary.set_index("variable").loc[columns, "source_code"]
    codes = []
    for source in sources:
        for code in str(source).replace("(", " ").replace(")", " ").replace(",", " ").replace("/", " ").split():
            if "_" in code and code not in codes:
                codes.append(code)
    return ", ".join(codes)


def concise_dictionary(dictionary: pd.DataFrame) -> pd.DataFrame:
    """The variables in seven rows: target, four groups of predictors, the Stage 2 additions, context."""
    groups = [
        ("Digital adoption", DIGITAL_FEATURES, "% of households or of individuals aged 16-74"),
        ("Economy and labour market", ECONOMIC_FEATURES, "%; GDP per inhabitant in PPS (log)"),
        ("Demography", DEMOGRAPHIC_FEATURES, "%; persons and persons per km2 (log)"),
        ("Education", EDUCATION_FEATURES, "% of the age group"),
        ("AI adoption and ICT job ads, second dataset only", STAGE2_EXTRA_FEATURES,
         "% of enterprises; % of online job ads"),
    ]
    rows = [{"Group": "Target", "Variables": "Youth unemployment rate, age 15-29, in year t",
             "Unit": "% of the labour force aged 15-29", "Eurostat tables": source_tables(dictionary, [TARGET_COLUMN])}]
    for group, columns, unit in groups:
        labels = [in_sentence(feature_label(column)).replace(" (log PPS)", "").replace(" (log)", "") for column in columns]
        rows.append({"Group": f"{group} ({len(columns)})", "Variables": "; ".join(labels), "Unit": unit,
                     "Eurostat tables": source_tables(dictionary, columns)})
    rows.append({"Group": "Context", "Variables": f"country; year; flag for the COVID years "
                                                  f"{COVID_TARGET_YEARS[0]}-{COVID_TARGET_YEARS[-1]}",
                 "Unit": "category; year; 0/1", "Eurostat tables": "derived"})
    return pd.DataFrame(rows)


def results_table(comparison: pd.DataFrame) -> pd.DataFrame:
    """The Stage 1 comparison in one short table: one row per model, both versions side by side."""
    def part(specification: str) -> pd.DataFrame:
        return comparison[comparison["specification"] == specification].set_index("model")

    baselines, structural, autoregressive = part("baseline"), part("structural"), part("autoregressive")
    rows = [{"Model": BASELINE_NAMES.get(model, model), "Test RMSE, indicators of t-1": row["test_rmse"],
             "Test RMSE, plus last year's youth rate": row["test_rmse"], "MAE": row["test_mae"],
             "R squared": row["test_r2"], "RMSE on regions not seen in training": row["group_kfold_rmse"]}
            for model, row in baselines.iterrows()]
    for model, row in autoregressive.iterrows():
        rows.append({"Model": model, "Test RMSE, indicators of t-1": structural.loc[model, "test_rmse"],
                     "Test RMSE, plus last year's youth rate": row["test_rmse"], "MAE": row["test_mae"],
                     "R squared": row["test_r2"], "RMSE on regions not seen in training": row["group_kfold_rmse"]})
    return pd.DataFrame(rows)


def importance_shares_by_group(structural_importance: pd.DataFrame) -> dict:
    """Share of the summed permutation importance of the structural model per group of indicators, in %.

    A negative importance (shuffling the feature happened to lower the error) counts as zero.
    """
    names = {"economic": "economy and labour market", "context": "country and year", "demographic": "demography",
             "education": "education", "digital": "digital adoption"}
    positive = structural_importance["rmse_increase"].clip(lower=0)
    shares = 100 * positive.groupby(structural_importance["group"]).sum() / positive.sum()
    return {names.get(group, group): float(share) for group, share in shares.sort_values(ascending=False).items()}


GROUP_NAME_IN_TABLE_15 = {"digital adoption": "digital", "economy and labour market": "economic",
                          "demography": "demographic", "education": "education"}


def group_correlations(data: dict, group: str) -> pd.Series:
    """Correlation of each indicator of a group with the rate, over all rows of the dataset (Table 15)."""
    table = data["correlations"][data["correlations"]["group"] == GROUP_NAME_IN_TABLE_15[group]]
    return table.set_index("label")["pearson_r"]


def group_direction(data: dict, group: str) -> str:
    """direction_text for one group of indicators, from the correlations of Table 15."""
    correlations = group_correlations(data, group)
    return direction_text(int((correlations < 0).sum()), len(correlations), correlations.min(), correlations.max())


def plain_table(table: pd.DataFrame) -> list[str]:
    """A table as Markdown lines without padding, so that a long description does not widen every row."""
    lines = ["| " + " | ".join(str(column) for column in table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in table.itertuples(index=False)]
    return lines


def direction_text(negative: int, indicators: int, lowest: float, highest: float) -> str:
    """In words: do higher values of a group's indicators go with lower or higher youth unemployment?"""
    span = f"correlations {lowest:+.2f} to {highest:+.2f}"
    if negative == indicators:
        return f"higher values go with lower youth unemployment for all {indicators} indicators ({span})"
    if negative == 0:
        return f"higher values go with higher youth unemployment for all {indicators} indicators ({span})"
    return (f"higher values go with lower youth unemployment for {negative} of the {indicators} indicators and with "
            f"higher for the other {indicators - negative} ({span})")


def strength_word(r_squared: float) -> str:
    """How well a group predicts on its own, from the share of the differences between regions it explains."""
    if r_squared >= 0.6:
        return "strongly"
    if r_squared >= 0.3:
        return "moderately"
    return "weakly" if r_squared > 0 else "not at all"


def shares_text(shares: dict) -> str:
    """'economy and labour market 88%; country and year 5%; ...'"""
    return "; ".join(f"{name} {share:.0f}%" for name, share in shares.items())


def count_outputs(folder, prefix: str, number_ranges: list | None, suffix: str) -> int:
    """How many numbered output files (tab_17 ... tab_28, for example) exist."""
    numbers = [number for first, last in (number_ranges or []) for number in range(first, last + 1)]
    return sum(any(folder.glob(f"{prefix}_{number:02d}_*{suffix}")) for number in numbers)


def ranges_text(prefix: str, number_ranges: list) -> str:
    """'tab_17 to tab_28, tab_35' for a list of number ranges."""
    return ", ".join(f"{prefix}_{first:02d}" + (f" to {prefix}_{last:02d}" if last != first else "")
                     for first, last in number_ranges)


def load_inputs() -> dict:
    """The data files, summaries and tables the guide quotes."""
    return {
        "panel": pd.read_csv(require_output(PROCESSED_DATA_DIR / "panel_stage1.csv")),
        "panel2": pd.read_csv(require_output(PROCESSED_DATA_DIR / "panel_stage2.csv")),
        "region_year": pd.read_csv(require_output(PROCESSED_DATA_DIR / "region_year_indicators.csv")),
        "lookup": pd.read_csv(require_output(PROCESSED_DATA_DIR / "nuts_lookup.csv")),
        "dictionary": pd.read_csv(require_output(PROCESSED_DATA_DIR / "data_dictionary.csv")),
        "panel_summary": read_summary("panel_summary"), "descriptives": read_summary("descriptives_summary"),
        "stage1": read_summary("stage1_summary"), "stage2": read_summary("stage2_summary"),
        "imputation_log": pd.read_csv(require_output(PROCESSED_DATA_DIR / "imputation_log.csv")),
        "downloads": read_table("tab_01_download_summary"), "missing_rule": read_table("tab_05_missing_rule_30pct"),
        "level_by_country": read_table("tab_02_ict_ai_granularity_by_country").set_index("country"),
        "geo_check": read_table("tab_04_geo_code_check_by_dataset").set_index("dataset"),
        "row_counts": read_table("tab_09_panel_row_counts"),
        "statistics": read_table("tab_13_descriptive_statistics"),
        "lasso": read_table("tab_21_stage1_lasso_coefficients"),
        "without_country": read_table("tab_32_stage2_sensitivity_without_country"),
        "granularity": read_table("tab_07_granularity_shares").set_index(["panel", "feature"]),
        "flags": read_table("tab_10_target_flags"), "outliers": read_table("tab_14_iqr_outliers"),
        "code_changes": read_table("tab_03_nuts_code_changes"),
        "correlations": read_table("tab_15_correlation_with_target"),
        "high_pairs": read_table("tab_16_high_feature_correlations"),
        "comparison": read_table("tab_17_stage1_model_comparison"),
        "hyperparameters": read_table("tab_18_stage1_hyperparameters"),
        "ols": read_table("tab_19_stage1_ols_coefficients"),
        "importance": read_table("tab_22_stage1_permutation_importance"),
        "residuals_country": read_table("tab_24_stage1_residuals_by_country"),
        "residuals_gdp": read_table("tab_25_stage1_residuals_by_gdp_tercile"),
        "largest_errors": read_table("tab_26_stage1_ten_largest_errors"),
        "robustness": read_table("tab_27_stage1_robustness"),
        "predictions": read_table("tab_28_stage1_test_predictions"),
        "importance2": read_table("tab_31_stage2_permutation_importance"),
        "indicator_groups": read_table("tab_35_stage1_indicator_groups").set_index("indicator_group"),
        "forecast": read_table("tab_34_forecast_2026_by_region"),
    }


def headline_facts(data: dict) -> dict:
    """The numbers that several sections of the guide quote."""
    stage1, stage2 = data["stage1"], data["stage2"]
    preferred = stage1["preferred_overall"]
    split = preferred["reliability_split"]
    importance = data["importance"]
    structural_importance = importance[importance["specification"] == "structural"].sort_values("rank")
    model_errors = next(entry for entry in stage1["error_direction"].values() if entry["is_preferred_overall"] == "yes")
    robustness = data["robustness"].set_index(["specification", "check"])
    without_unemployment = robustness.loc[("structural", "without lagged total unemployment rate 15-74")]
    return {
        "persistence_rmse": stage1["persistence_test_rmse"], "model_rmse": preferred["test"]["rmse"],
        "model_r2": preferred["test"]["r2"],
        "model_name": f"{in_sentence(preferred['model_label'])} that also uses last year's youth rate"
                      if preferred["specification"] == "autoregressive" else in_sentence(preferred["model_label"]),
        "gain_all": split["all_test_rows"], "gain_unflagged": split["without_low_reliability_flag"],
        "gain_flagged": split["with_low_reliability_flag"],
        "structural_rmse": stage1["preferred_by_specification"]["structural"]["test"]["rmse"],
        "structural_model": stage1["preferred_by_specification"]["structural"]["model_label"],
        "structural_r2": stage1["preferred_by_specification"]["structural"]["test"]["r2"],
        "structural_interval": data["comparison"][(data["comparison"]["specification"] == "structural")
                                                  & (data["comparison"]["model"] == stage1["preferred_by_specification"]
                                                     ["structural"]["model_label"])].iloc[0],
        "ai_alone": stage2["ai_indicators_alone"],
        "high_need_line": lowest_rate_in_high_need_group(model_errors["high_need_threshold_pct"]),
        "fit_years": f"{STAGE1_TRAIN_YEARS[0]}-{STAGE1_VALIDATION_YEAR}",
        "importance_by_group": importance_shares_by_group(structural_importance),
        "structural_importance": structural_importance,
        "rmse_without_unemployment": float(without_unemployment["test_rmse"]),
        "model_errors": model_errors,
        "persistence_errors": stage1["error_direction"]["Baseline B1: persistence"],
        "effect": stage2["ai_oja_effect"], "forecast": stage2["forecast_2026"],
    }


# --------------------------------------------------------------------------- #
# Sections 1 to 4: in short, how it was made, the data in numbers, the variables and files
# --------------------------------------------------------------------------- #
def write_in_short(add, data: dict, facts: dict) -> None:
    """Title, what this guide is, and the research question with its answer in three steps."""
    effect, info, groups, ai_alone = facts["effect"], facts["forecast"], data["indicator_groups"], facts["ai_alone"]
    top_regions = data["forecast"].dropna(subset=["predicted_2026"]).head(3)
    digital, economic = groups.loc["digital adoption"], groups.loc["economy and labour market"]
    add("# Part B guide: what we did with the data, what we found and how to write it up")
    add("")
    add("For Dana and Johannes. This guide explains, without any code, how the analysis was done, what the dataset "
        "looks like, what every result and every figure means and where its numbers come from, and what to write "
        "in each part of the report. The numbers in it are filled in by the code (`src/08_report_outline.py`) from "
        "the results; the sentences around them were written for these results.\n")
    add("**How to read this guide**\n")
    add("- This guide also exists as a Word file and as a PDF, in which all tables and figures are shown. As a "
        "plain file (`outputs/report_outline.md`) it reads best in a viewer that shows Markdown, such as GitHub.")
    add("- Every result is given in the same way: the number, where it comes from, and what it means.")
    add("- 'Table 17' is a file in `outputs/tables/` (`tab_17_...csv`); 'Figure 6' is a picture in "
        "`outputs/figures/`. Section 4.4 lists all tables, section 6 all figures. To put a table into Word, open "
        "its `.csv` in Excel and copy from there. Every table is also printed in "
        "[report_inputs.md](report_inputs.md), tables of more than 30 rows only in part. The numbers of tables and figures in this guide are file numbers: "
        "in the report, number them in the order in which they appear.")
    add("- 'Points' always means percentage points of the youth unemployment rate. An error of 2 points means: "
        "predicted 12%, actual 14% (or 10%).")
    add("- Sections 2 to 6 explain what we did and found. Section 7 says what to write in each part of the report, "
        "in the order of the project brief. Sections 8 to 10 hold the limitations, the technical words and a "
        "checklist.")
    add("\n## 1. In short\n")
    add(f"- **Our research question:** *{RESEARCH_QUESTION}* (AI adoption = {AI_DEFINITION}.)")
    add("- **Answer, in three steps** (section 5.1 has the table):")
    add("  1. **What each group predicts on its own.** A model that sees only one group explains this share of "
        "the differences between regions it has not seen before (in brackets: for regions it already knows, "
        "where it can also recognise the region): "
        + "; ".join(f"{group} {max(0, 100 * groups.loc[group, 'alone_regions_held_out_r2']):.0f}% "
                    f"({100 * groups.loc[group, 'alone_test_r2']:.0f}%)" for group in GROUP_ORDER)
        + f"; AI adoption and ICT job ads together {max(0, 100 * ai_alone['alone_regions_held_out_r2']):.0f}% "
        f"({100 * ai_alone['alone_test_r2']:.0f}%, on the smaller dataset"
        + (", where the two do worse than a guess from the country average"
           if ai_alone["alone_test_rmse"] > data["stage2"]["country_mean_test_rmse"] else "") + ").")
    add(f"  2. **The direction.** For digital adoption, {group_direction(data, 'digital adoption')}, as expected. "
        f"For AI adoption the link is weak (correlation {ai_alone['correlation_ai_adoption']:+.2f} on the rows of "
        "the smaller dataset), too weak to call a direction.")
    together = groups.loc["all four groups together"]
    interval = facts["structural_interval"]
    add(f"  3. **Together, with country and year added, they are off by {facts['structural_rmse']:.2f} percentage "
        f"points** ({100 * facts['structural_r2']:.0f}% explained; the four groups without country and year: "
        f"{together['alone_test_rmse']:.2f}; 'same as last year': {facts['persistence_rmse']:.2f}, a gap that is "
        f"{significance_word(interval['rmse_minus_persistence_ci95_high'])}). The economic indicators carry almost "
        f"all of it: without them the error rises to {economic['without_group_test_rmse']:.2f}, without digital "
        f"adoption it is {digital['without_group_test_rmse']:.2f}. In a separate test on "
        f"{STAGE2_TRAIN_YEAR}-{STAGE2_TEST_YEAR}, adding AI adoption and ICT job ads changes the error by "
        f"{effect['median_change_test_rmse']:+.3f} points (the median of {effect['combinations']} model versions). "
        "Digital adoption does predict youth unemployment on its own, but it tells the model what last year's "
        "unemployment and employment rates already tell it.")
    add(f"- **Best model:** a {facts['model_name']}: error {facts['model_rmse']:.2f} points "
        f"({percent_change(facts['model_rmse'], facts['persistence_rmse'])} than 'same as last year'; "
        f"{significance_word(facts['gain_all']['ci95_high'])}), R squared {facts['model_r2']:.2f}.")
    add(f"- **Output for the policymaker:** a predicted rate for 2026 for {info['regions']} regions. Highest: "
        + join_names([f"{row.region_name} ({row.predicted_2026:.0f}%)" for row in top_regions.itertuples()]) + ".")
    tables = len(list(TABLES_DIR.glob("tab_*.csv")))
    figures = len(list(FIGURES_DIR.glob("fig_*.png")))
    add(f"- **What we produced:** a dataset of {len(data['panel']):,} rows (one region in one year), {tables} tables "
        f"and {figures} figures with the results, and the 2026 prediction per region (Table 34). All of it is in "
        "the folders `data/` and `outputs/`.")


def write_how_it_was_done(add, data: dict, facts: dict) -> None:
    """Section 2: the analysis told step by step in plain words, then the eight scripts in one table."""
    downloads, lookup, panel = data["downloads"], data["lookup"], data["panel"]
    panel_summary, stage1, stage2, info = data["panel_summary"], data["stage1"], data["stage2"], facts["forecast"]
    missing, gaps = panel_summary["target_missing"]["stage 1"], panel_summary["feature_gaps"]["stage 1"]
    lag_check = panel_summary["lag_check"]["panel_stage1"]
    left_out = int((data["missing_rule"]["fails_30pct_rule"] == "yes").sum())
    target_outliers = data["outliers"].set_index("variable").loc[TARGET_COLUMN]
    rows_with_15_24 = int(data["statistics"].set_index("variable").loc["robustness_target_youth_unemp_rate_15_24", "n"])
    sample = stage1["sample_rows"]
    tables, figures = len(list(TABLES_DIR.glob("tab_*.csv"))), len(list(FIGURES_DIR.glob("fig_*.png")))

    def share(rows: int) -> str:
        return f"{100 * rows / sample:.0f}%"

    add("\n## 2. How the analysis was done\n")
    add("**2.1 The analysis step by step**\n")
    add("We followed the order the course teaches for a data project (CRISP-DM, session 1): understand the question, "
        "understand and prepare the data, build models, evaluate them. In brackets: where the course covers a step. "
        "Methods the course does not cover are explained in one sentence each in section 9.\n")
    add(f"1. **We fixed the question and what one row is.** One row is one region in one year. What we predict (the "
        "target) is the youth unemployment rate of that region in that year: the unemployed aged 15 to 29 as a "
        "percentage of all people of that age who work or look for work. We took the ages 15-29 and not 15-24 "
        f"because Eurostat publishes the 15-24 rate for fewer regions ({rows_with_15_24:,} of our {len(panel):,} "
        "rows have it), and because 15-29 fits our interest in people at the start of their career.")
    add(f"2. **We gathered the data.** All data come from Eurostat, the statistical office of the EU. The code asked "
        f"Eurostat's public database for {len(downloads)} tables on "
        f"{join_names(sorted(set(downloads['pull_date'].astype(str))))}, each with a fixed filter (for example: men "
        f"and women together, ages 15-29), and saved the answers unchanged: {int(downloads['observations'].sum()):,} "
        "values (section 3.2, Table 1).")
    add(f"3. **We built one table out of them.** We kept the {len(lookup)} regions of the "
        f"{lookup['country'].nunique()} EU countries, moved old region codes to today's codes, turned quarterly "
        "figures into yearly ones and counts into shares, and where a country publishes a figure only for a larger "
        "area gave that figure to every region in it, with a note in the data (section 3.3).")
    add(f"4. **We dealt with missing values** (course, session 3: why values are missing, removing rows, filling in "
        f"with the median). The rate we predict is never filled in: the {missing['missing']} of "
        f"{missing['grid_region_years']:,} region-years without a published rate were removed. An indicator was "
        f"left out when more than {MISSING_SHARE_LIMIT_PCT:.0f}% of its values were missing ({left_out} indicators); "
        f"the remaining gaps ({gaps['imputed_cells_pct']:.1f}% of the indicator values) were filled in by a fixed "
        "rule and marked (section 3.4).")
    add(f"5. **We checked for duplicates and outliers** (course, session 3). No region-year occurs twice. With "
        f"boxplots and the 1.5 x IQR rule, {int(target_outliers['n_above'])} rates lie above the upper limit; they "
        "are real, so we kept them. GDP, population and population density are taken in logs (Figure 5, Table 14).")
    add("6. **We gave every row the indicators of the year before.** The rate of 2025 stands next to the indicators "
        "of 2024. This is what makes it a prediction: when the policymaker has to decide, only last year's figures "
        "exist. A figure of the same year as the rate would give the answer away (data leakage; course, session "
        f"1), so none is used. The code checked this for all {lag_check['feature_cells_compared']:,} indicator "
        "values.")
    add("7. **We described the data** (descriptive analytics; part 4 of the brief): how the rate is distributed, a "
        "map, the correlations between the indicators and the rate, AI adoption against the rate, and the outlier "
        "check (Figures 1 to 5, Tables 11 to 16).")
    add(f"8. **We split the data by time, not at random** (course, session 5: training and test data, validation "
        f"set). The years {TRAIN_SPAN} are for fitting the models ({stage1['train_rows']:,} rows, "
        f"{share(stage1['train_rows'])}), {STAGE1_VALIDATION_YEAR} for choosing their settings "
        f"({stage1['validation_rows']} rows, {share(stage1['validation_rows'])}) and {TEST_SPAN} for the final test "
        f"({stage1['test_rows']} rows, {share(stage1['test_rows'])}). The course's typical split is 80% for training "
        "and 20% for testing, depending on the context. Ours has that ratio, "
        f"{share(stage1['train_rows'] + stage1['validation_rows'])} ({facts['fit_years']}) and "
        f"{share(stage1['test_rows'])} ({TEST_SPAN}), but it is cut by year and not by drawing rows at random: the "
        "policymaker predicts the next year, and a random draw would let a model learn from 2025 to predict 2023. "
        "The settings of the models were never chosen on the test years; which of the finished models we prefer "
        "was decided on them (section 5.2).")
    add("9. **We set two yardsticks before any model** (baselines). 'Same as last year': predict that the rate stays "
        "what it was. 'Country average': predict the average of the region's country. A model is only worth using "
        "if it beats 'same as last year'.")
    add(f"10. **We fitted five models, each in two versions** (the brief asks for at least three). Linear regression "
        "and LASSO (course, sessions 4 and 5), a decision tree (session 4 shows it for classification; ours "
        "predicts a number: each end box gives the average rate of its rows), and a random forest and gradient "
        "boosting, which combine many trees (not in the course). Version one sees only the indicators of the year "
        "before; version two also sees last year's youth unemployment rate. The settings of the decision tree, the "
        f"forest and gradient boosting, such as the depth of a tree, were chosen on {STAGE1_VALIDATION_YEAR}; the "
        f"penalty of LASSO by 5-fold cross-validation on {TRAIN_SPAN}; linear regression has no setting. Then every "
        f"model was fitted again on {facts['fit_years']} and tested once on {TEST_SPAN} (Tables 17 and 18).")
    add("11. **We measured the errors** (course, session 5: MAE and RMSE). RMSE is our main measure, because a "
        "large miss is what costs the policymaker most; MAE and R squared stand next to it (all three are "
        "explained at the start of section 5). Two additions: 5-fold cross-validation (session 5) "
        "with whole regions held out, to see how a model does on regions it has never seen; and a check whether a "
        f"gain over the yardstick is real or luck, by redrawing the test regions {BOOTSTRAP_REPETITIONS:,} times.")
    add("12. **We checked the assumptions of the linear regression** (course, session 4): residual plot, "
        "Breusch-Pagan, Durbin-Watson, Q-Q plot and Shapiro-Wilk, VIF. They are not met, so the regression stays in "
        "the comparison for its predictions, but its single coefficients are not interpreted (Figure 7, Tables 19 "
        "to 21).")
    add("13. **We looked inside the preferred model.** Which indicators it relies on (shuffle one indicator and see "
        "how much worse the prediction gets), what each group of indicators predicts on its own and what is lost "
        "without it (section 5.1), and where the model is wrong: too low or too high, by country, by income, the "
        "ten largest errors, and how well it finds the regions with the highest rates (recall and precision; "
        "course, session 5) (Figures 9 to 11 and 14, Tables 22 to 26 and 35).")
    add(f"14. **We tested AI adoption on a second, smaller dataset.** AI adoption by region exists only since "
        f"{STAGE2_TRAIN_YEAR - 1}, so this test uses the rates of {STAGE2_TRAIN_YEAR} and {STAGE2_TEST_YEAR}: models "
        f"fitted on {STAGE2_TRAIN_YEAR} ({stage2['train_rows']} rows) and tested on {STAGE2_TEST_YEAR} "
        f"({stage2['test_rows']} rows). Every model was fitted twice on exactly the same rows, without and with AI "
        "adoption and the share of ICT job ads (Figures 12 and 13, Tables 29 to 33).")
    on_test_year = stage2["stage1_model_on_test_year"]
    add(f"15. **We predicted 2026.** The prediction comes from a second forest of the same kind as the preferred "
        f"model, fitted only on the {stage2['sample_rows']} rows of {STAGE2_TRAIN_YEAR} and {STAGE2_TEST_YEAR} and "
        f"then given the indicators of {STAGE2_TEST_YEAR}. We refitted it on the latest years because the model "
        f"fitted on {facts['fit_years']} was {average_error_text(on_test_year['stage1_mean_error'])} on average in "
        f"{STAGE2_TEST_YEAR}. It does not use AI adoption. The result is a predicted rate for {info['regions']} "
        "regions, each with a margin (Table 34, Figures 15 and 16).")
    add("16. **We repeated the analysis under other choices**, to see whether the result depends on them: the rate "
        "for ages 15-24, without the low-reliability rates, without the COVID years, without filling in missing "
        "values, and without the total unemployment rate (section 5.6, Table 27).")
    add(f"17. **We saved everything as files.** {tables} tables and {figures} figures, the full reference "
        "(report_inputs.md) and this guide. Running the scripts again gives the same files.")
    add("\n**2.2 Which script did what**\n")
    add(f"Everything is coded in Python. There are {len(SCRIPTS)} scripts; they run one after another and each one "
        "saves its results as files. Nobody has to run them to write the report: all results are already in the "
        "folder `outputs/` and the data in the folder `data/`. Nothing was typed or changed by hand.\n")
    add("| Step | Script | What it does | What it produces |")
    add("|---|---|---|---|")
    for step, (script, purpose, table_ranges, figure_range) in enumerate(SCRIPTS, start=1):
        tables_written = count_outputs(TABLES_DIR, "tab", table_ranges, ".csv")
        figures_written = count_outputs(FIGURES_DIR, "fig", [figure_range] if figure_range else None, ".png")
        products = [f"{tables_written} tables ({ranges_text('tab', table_ranges)})"] if tables_written else []
        products += [f"{figures_written} figures ({ranges_text('fig', [figure_range])})"] if figures_written else []
        if script.startswith("01"):
            products.insert(0, f"{len(downloads)} raw tables in `data/raw/`")
        elif script.startswith("02"):
            products.insert(0, "the dataset in `data/processed/`")
        elif script.startswith("07"):
            products = ["`outputs/report_inputs.md`"]
        elif script.startswith("08"):
            products = ["`outputs/report_outline.md`"]
        add(f"| {step} | `{script}` | {purpose} | {', '.join(products)} |")
    add("\nRunning everything takes about 15 minutes; the commands are in `README.md`.")


def example_row_sentence(data: dict) -> str:
    """One row of the dataset written out in words, so that 'a row' is concrete."""
    panel, panel2 = data["panel"], data["panel2"]
    latest_year = int(panel["year"].max())
    rows = panel[(panel["geo"] == EXAMPLE_REGION) & (panel["year"] == latest_year)]
    row = rows.iloc[0] if len(rows) else panel[panel["year"] == latest_year].iloc[0]
    ai_rows = panel2[(panel2["geo"] == row["geo"]) & (panel2["year"] == latest_year)]
    ai_text = ""
    if len(ai_rows):
        level = {"NUTS2": "regional figure", "NUTS1": "figure of the larger area"}.get(
            ai_rows.iloc[0][AI_GRANULARITY_COLUMN], "national figure")
        ai_text = f", {ai_rows.iloc[0]['ai_ent_share_lag1']:.0f}% of enterprises using AI ({level})"
    return (f"**One row, as an example:** {row['region_name']} in {latest_year} has a youth unemployment rate of "
            f"{row[TARGET_COLUMN]:.1f}%. The same row holds the indicators of {latest_year - 1}: youth unemployment "
            f"rate {row[LAGGED_TARGET_COLUMN]:.1f}%, total unemployment rate {row['unemp_rate_15_74_lag1']:.1f}%, "
            f"employment rate {row['employment_rate_20_64_lag1']:.1f}%, GDP per inhabitant "
            f"{np.exp(row['log_gdp_pps_per_inhabitant_lag1']):,.0f} PPS, "
            f"{row['tertiary_attainment_25_64_lag1']:.0f}% of adults with tertiary education, "
            f"{row['hh_internet_access_lag1']:.0f}% of households with internet{ai_text}.")


def tables_of_main_dataset(dictionary: pd.DataFrame) -> int:
    """Number of Eurostat tables behind the columns of the main dataset (not counting the second one)."""
    return len(model_table_codes(dictionary[dictionary["panels"] != "stage 2"]))


def last_published_year(data: dict, break_entry: dict) -> int:
    """The latest earlier year with a published figure for the indicator and country of a series break."""
    column = break_entry["feature"].removesuffix("_lag1")
    table = data["region_year"]
    earlier = table[(table["country"] == break_entry["country"]) & (table["year"] < break_entry["year"])
                    & table[column].notna()]
    return int(earlier["year"].max())


def filter_table_rows(data: dict) -> list[str]:
    """One Markdown row per Eurostat table: what was asked for, how many values came back, the use."""
    used_codes = model_table_codes(data["dictionary"])
    rows = []
    for download in data["downloads"].itertuples():
        if download.code not in TABLE_FILTERS_IN_WORDS:
            raise ValueError(f"No plain description of the filter of table {download.code}: add it to "
                             "TABLE_FILTERS_IN_WORDS.")
        recorded_filter, words, use = TABLE_FILTERS_IN_WORDS[download.code]
        if str(download.filters) != recorded_filter:
            raise ValueError(f"The filter of table {download.code} is now '{download.filters}'; its description in "
                             "TABLE_FILTERS_IN_WORDS was written for another filter. Update the description.")
        if (download.code in used_codes) == use.startswith(("Left out", "Description only")):
            raise ValueError(f"The use given for table {download.code} does not match the data dictionary.")
        rows.append(f"| `{download.code}` | {words} | {int(download.observations):,} | {use} |")
    return rows


def write_how_it_was_filtered(add, data: dict) -> None:
    """Part 3.2: the filter of every table, and which areas, years, indicators and rows were kept."""
    downloads, missing_rule, lookup = data["downloads"].set_index("code"), data["missing_rule"], data["lookup"]
    panel, panel2, row_counts = data["panel"], data["panel2"], data["row_counts"]
    used_codes = model_table_codes(data["dictionary"])
    target_table = downloads.loc["lfst_r_lfu3rt"]
    target_regions = int(data["geo_check"].loc["lfst_r_lfu3rt", "nuts2024_codes_present"])
    first_downloaded_year = min(int(str(years)[:4]) for years in downloads["years_covered"])
    fails_rule = missing_rule[missing_rule["fails_30pct_rule"] == "yes"]
    left_out_by_decision = missing_rule[(missing_rule["decision"] == "drop") & (missing_rule["fails_30pct_rule"] != "yes")]
    kept = int((missing_rule["decision"] == "keep").sum())
    add("\n**3.2 How the data was filtered** (Table 1 lists every table with its exact filter)\n")
    add("A Eurostat table holds many versions of the same figure: by sex, by age group, by sector, in several "
        "units, for every country and region. We asked each table only for the version we need and saved the "
        "answer unchanged. Nothing was filtered by hand: the filters are written in the code "
        "(`src/01_download_eurostat.py`) and repeated in Table 1.\n")
    add("| Eurostat table | What we asked for | Values | Use |")
    add("|---|---|---:|---|")
    for row in filter_table_rows(data):
        add(row)
    add("")
    add(f"- **Tables kept:** {len(used_codes)} of the {len(downloads)} tables are behind a column of the data "
        f"({tables_of_main_dataset(data['dictionary'])} of the main dataset, "
        f"{len(used_codes) - tables_of_main_dataset(data['dictionary'])} more of the second one); "
        f"the other {len(downloads) - len(used_codes)} were downloaded and checked but are not used for the "
        "prediction, for the reason in the last column.")
    add(f"- **Areas kept:** only the {len(lookup)} regions of the {lookup['country'].nunique()} EU countries at "
        "NUTS 2 level (the 2024 list of regions). The tables arrive with much more: the unemployment table, for "
        f"example, has figures for {int(target_table['geo_codes'])} areas (EU totals, countries inside and "
        f"outside the EU, and regions at two levels). {int(target_table['eu27_nuts2_codes_all_versions'])} of them "
        f"are codes of EU regions at NUTS 2 level, old and current ones; they lead to {target_regions} of the "
        f"{len(lookup)} regions of today's list. Left out: countries outside the EU, EU totals, smaller regions "
        "(NUTS 3) and codes "
        "that are not a place ('extra-regio', 'not regionalised'). Figures of a country or of a larger area "
        "(NUTS 1) are kept aside and used only where a country publishes no regional figure (3.3).")
    add(f"- **Years kept:** rates of {panel['year'].min()}-{panel['year'].max()} and, for each rate, the indicators "
        f"of the year before ({panel['year'].min() - 1}-{panel['year'].max() - 1}). The download starts in "
        f"{first_downloaded_year}, one year earlier, only so that a gap in {panel['year'].min() - 1} can take the "
        f"region's own last published value. The second dataset holds the rates of {panel2['year'].min()} and "
        f"{panel2['year'].max()}, because AI adoption by region is published since {panel2['year'].min() - 1}.")
    # The names in brackets are written for the indicators left out in November 2026.
    names_of_failing = (" (households with broadband, and both definitions of contact with public authorities online)"
                        if set(fails_rule["feature"]) == {"hh_broadband", "egov_interaction_old_definition",
                                                          "egov_interaction_new_definition"} else "")
    name_of_decision = (" (household income)"
                        if list(left_out_by_decision["feature"]) == ["hh_disposable_income_pps"] else "")
    add(f"- **Indicators kept:** {len(missing_rule)} candidate indicators came out of the tables; {kept} are in "
        f"the data ({len(STRUCTURAL_FEATURES)} in the main dataset and {len(STAGE2_EXTRA_FEATURES)} more in the "
        f"second one). {len(fails_rule)} were left out because more than {MISSING_SHARE_LIMIT_PCT:.0f}% of their "
        f"values were missing{names_of_failing} and {len(left_out_by_decision)} by decision{name_of_decision}. "
        "Table 5 has the missing share of every candidate.")
    add("- **Never a predictor:** any figure of the same year as the rate, and the NEET rate (young people not in "
        "employment, education or training), because they partly measure the same thing as the rate we predict.")
    add("- **Rows kept** (Table 9):\n")
    labels = {"1": "Possible rows: every region in every year", "2": "of which with a published youth "
              "unemployment rate", "3": "of which complete after filling in (the rows of the dataset; 1 row is "
              "dropped because its total unemployment rate of the year before is not published)",
              "4": "of which with last year's rate also published (the rows the models use)"}
    add(f"| Step | Main dataset ({panel['year'].min()}-{panel['year'].max()}) | Dataset with AI adoption "
        f"({panel2['year'].min()}-{panel2['year'].max()}) |")
    add("|---|---:|---:|")
    # Table 9 numbers its steps '1. ...' to '4. ...' for each of the two datasets.
    rows_by_step = (row_counts.assign(step_number=row_counts["step"].str[:1])
                    .pivot(index="step_number", columns="panel", values="rows"))
    for step, label in labels.items():
        add(f"| {label} | {int(rows_by_step.loc[step, 'stage 1']):,} | {int(rows_by_step.loc[step, 'stage 2']):,} |")


def level_shares_by_group(data: dict) -> pd.DataFrame:
    """Per group of indicators: the share of its values by where the value comes from.

    Counted in the level column that stands next to each indicator in the two datasets. An
    indicator without such a column is the region's own published figure in every row; the
    data dictionary must say so ('NUTS2 100%'), otherwise the guide stops.
    """
    dictionary = data["dictionary"].set_index("variable")
    level_of_column = {"NUTS2_pct": "NUTS2", "NUTS1_pct": "NUTS1", "national_pct": "national",
                       "predecessor_region_pct": "predecessor", "derived_pct": "derived", "imputed_pct": "imputed"}
    groups = [("Digital adoption", data["panel"], DIGITAL_FEATURES),
              ("Economy and labour market", data["panel"], ECONOMIC_FEATURES),
              ("Demography", data["panel"], DEMOGRAPHIC_FEATURES), ("Education", data["panel"], EDUCATION_FEATURES),
              ("Enterprise AI adoption*", data["panel2"], ["ai_ent_share_lag1"]),
              ("ICT job ads*", data["panel2"], ["oja_ict_specialist_share_lag1"])]
    rows = []
    for group, table, features in groups:
        counts = pd.Series(0.0, index=list(level_of_column.values()))
        for feature in features:
            level_column = AI_GRANULARITY_COLUMN if feature == "ai_ent_share_lag1" else f"{feature}_granularity"
            if level_column in table.columns:
                counts = counts.add(table[level_column].value_counts(), fill_value=0)
            elif dictionary.loc[feature, "granularity"] == "NUTS2 100%":
                counts["NUTS2"] += len(table)
            else:
                raise ValueError(f"No territorial level recorded for {feature} in the dataset or the data dictionary.")
        shares = 100 * counts / (len(table) * len(features))
        rows.append({"group": group, "indicators": len(features),
                     **{column: shares.get(level, 0.0) for column, level in level_of_column.items()}})
    return pd.DataFrame(rows)


def level_words(level_text: str) -> str:
    """'NUTS1 2015, NUTS2 2016-2025' -> 'larger area 2015, regional 2016-2025'."""
    return str(level_text).replace("NUTS1", "larger area").replace("NUTS2", "regional")


def countries_text(country_codes) -> str:
    """'Austria, Spain and Croatia' for a list of country codes."""
    return join_names([EU27_COUNTRY_NAMES[code] for code in country_codes])


def write_level_of_the_data(add, data: dict) -> None:
    """Part 3.3: the three stages of the data, the common level, and where a figure is not regional."""
    panel, panel2, lookup, by_country = data["panel"], data["panel2"], data["lookup"], data["level_by_country"]
    downloads = data["downloads"]
    internet_tables = ["isoc_r_iacc_h", "isoc_r_iuse_i", "isoc_r_blt12_i"]
    internet = by_country["isoc_r_iuse_i"]
    internet_not_regional = internet[internet != "NUTS2"]
    same_for_all_internet_tables = bool((by_country[internet_tables].nunique(axis=1) == 1).all())
    ai = by_country["isoc_r_eb_ain2"]
    always_regional = list(ai[ai == "NUTS2"].index)
    sometimes_regional = list(ai[ai.str.contains("NUTS2") & (ai != "NUTS2")].index)
    # Regional only in the latest year, whose figure is used for the 2026 prediction alone.
    only_in_latest_year = [code for code in sometimes_regional if ai[code].endswith(f"NUTS2 {STAGE2_TEST_YEAR}")]
    larger_area = list(ai[~ai.str.contains("NUTS2") & ai.str.contains("NUTS1")].index)
    national_only = list(ai[ai == "national"].index)
    regions_per_country = lookup.groupby("country").size()
    one_region = [code for code in national_only if regions_per_country.get(code, 0) == 1]
    add("\n**3.3 To which level the data was brought** (Tables 2 and 7)\n")
    add("The data exists at three stages, all in the folder `data/`:\n")
    add(f"1. **As downloaded** (`data/raw/`): the {len(downloads)} Eurostat tables, "
        f"{int(downloads['observations'].sum()):,} values, each with Eurostat's quality mark where it has one. "
        "Not changed.")
    add(f"2. **Cleaned** (`data/processed/region_year_indicators.csv`): one table with every indicator of every "
        f"region in its own year, before any gap is filled in ({len(data['region_year']):,} rows: "
        f"{data['region_year']['geo'].nunique()} regions x {data['region_year']['year'].nunique()} years). Figures of "
        "larger areas are already given to their regions. Used for the maps (Figures 2 and 16).")
    add(f"3. **Ready for the models** (`data/processed/panel_stage1.csv`, {len(panel):,} rows, and "
        f"`panel_stage2.csv`, {len(panel2)} rows): each row holds the rate of one year and the indicators of the "
        "year before, gaps filled in and marked.")
    add("")
    add("Everything was brought to one common level: **one row per NUTS 2 region and year**. NUTS 2 is the level "
        "the EU uses for its regional policy (a Dutch province, a Spanish autonomous community), and the youth "
        "unemployment rate at this level has been used to decide which regions get EU youth employment funding. "
        "To get there:\n")
    add("- **Quarters to years.** The share of ICT job ads is published per quarter; the yearly value is the "
        "average of the four quarters, and a year with fewer than four quarters is not used.")
    add("- **Counts to shares.** Employment by sector becomes a share of all employment, and the population aged "
        "15-29 a share of the whole population, so that large and small regions can be compared.")
    add("- **Logs.** GDP per inhabitant, population and population density are taken in logs, because a few "
        "regions have very high values.")
    recoded = data["code_changes"][data["code_changes"]["treatment"].str.startswith("recode")]
    renamed = len(recoded)
    border_shift = (" (two of them, Utrecht and Zuid-Holland, with one municipality moved between them)"
                    if {"NL35", "NL36"} <= set(recoded["nuts2024_code"]) else "")
    add(f"- **Old region codes to new ones.** {len(data['code_changes'])} regions changed over the years (Table 3). "
        f"{renamed} only got a new code{border_shift}: all their figures are moved to today's code. "
        f"{len(data['code_changes']) - renamed} were split or reshaped: for the years before their own figures "
        "start, they take the indicators of the old region, but never its youth unemployment rate.")
    add("- **Figures of a larger area.** Where a country publishes an indicator only for a larger area or for the "
        "whole country, every region in it takes that figure. It then looks regional but is not, so a column "
        "next to each indicator (its name ends in `_granularity`) records where each value comes from:\n")
    add("| Group of indicators | The region's own figure | Figure of a larger area (NUTS 1) | National figure | "
        "Figure of the region before its borders changed | Computed | Filled in |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for row in level_shares_by_group(data).itertuples():
        cells = [f"{getattr(row, column):.1f}%" if getattr(row, column) >= 0.05 else "-" for column in LEVEL_COLUMNS]
        add(f"| {row.group} ({row.indicators}) | " + " | ".join(cells) + " |")
    add("")
    add(f"Shares of the values of each group in the rows of the dataset. *On the second dataset "
        f"({panel2['year'].min()}-{panel2['year'].max()}). 'Computed' is population density worked out from "
        "population and area where Eurostat does not publish it; 'filled in' is explained in 3.4.\n")
    add(f"- **{'The internet figures' if same_for_all_internet_tables else 'The figures on internet use'}** are "
        "published by region except in "
        + join_names([f"{EU27_COUNTRY_NAMES[code]} ({level_words(level)})" for code, level in internet_not_regional.items()])
        + ". Where a region has a figure of its own from one of the two years before, the dataset uses that "
        "figure and not the one of the larger area, and marks it as filled in (3.4). This is why the first example "
        "row in 4.1 says 'filled in'.")
    add(f"- **Enterprise AI adoption** is regional in every year in {len(always_regional)} countries "
        f"({countries_text(always_regional)}), regional in some of the years in {len(sometimes_regional)} "
        f"({countries_text(sometimes_regional)}"
        + (f"; {countries_text(only_in_latest_year)} only in {STAGE2_TEST_YEAR}, a figure that enters the 2026 "
           "prediction but no row of the second dataset" if only_in_latest_year else "")
        + f"), published for larger areas in {countries_text(larger_area)}, and "
        f"national only in the other {len(national_only)} ({countries_text(national_only)})."
        + (f" {len(one_region)} of those ({countries_text(one_region)}) consist of a single region, so their "
           "national figure is also their regional figure." if one_region else ""))
    add("- **The rate we predict** is always the region's own published figure; it is never taken from a larger "
        "area and never filled in.")


def write_quality_of_the_data(add, data: dict) -> None:
    """Part 3.4: source, kind of figures, Eurostat's quality marks, missing values and the checks."""
    downloads, panel_summary, lookup = data["downloads"], data["panel_summary"], data["lookup"].set_index("code")
    missing, gaps = panel_summary["target_missing"]["stage 1"], panel_summary["feature_gaps"]["stage 1"]
    flags = data["flags"][data["flags"]["panel"].str.startswith("stage 1")].iloc[0]
    lag_check, duplicates = panel_summary["lag_check"]["panel_stage1"], panel_summary["duplicate_region_year_keys"]
    preferred_specification = data["stage1"]["preferred_overall"]["specification"]
    robustness = data["robustness"][data["robustness"]["specification"] == preferred_specification].set_index("check")
    without_flagged = robustness.loc["drop low-reliability (u) rows from training and test"]
    filled, not_filled = (robustness.loc["gradient boosting, imputed features"],
                          robustness.loc["gradient boosting, native missing values (no imputation)"])
    stage1_levels = data["granularity"].loc["stage 1"]
    most_filled = stage1_levels[stage1_levels["imputed_pct"] >= 5].sort_values("imputed_pct", ascending=False)
    other_filled_max = stage1_levels.drop(index=most_filled.index)["imputed_pct"].max()
    never_published = [f"{lookup.loc[code, 'name']} ({code})" for code in missing["regions_never_published"]]
    # The missing rates that Eurostat did not mark as withheld: which regions and years.
    region_year = data["region_year"]
    in_grid = region_year[region_year["year"].between(int(data["panel"]["year"].min()), int(data["panel"]["year"].max()))]
    unmarked = in_grid[in_grid[TARGET_COLUMN].isna()
                       & ~in_grid[f"{TARGET_COLUMN}_flag"].fillna("").astype(str).str.contains("u")]
    unmarked_years = unmarked.groupby("geo")["year"].agg(["min", "max"])
    unmarked_text = join_names([f"{lookup.loc[code, 'name']} {int(years['min'])}-{int(years['max'])}"
                                for code, years in unmarked_years.iterrows()])
    reshaped = int((lookup.loc[unmarked_years.index, "code_change"] != "none").sum())
    dropped_rows = panel_summary["rows_dropped_predictor_not_published"]["stage 1"]
    countries = list(missing["missing_by_country"].items())[:3]
    target_outliers = data["outliers"].set_index("variable").loc[TARGET_COLUMN]
    last_year = {code: str(downloads.set_index("code").loc[code, "years_covered"]).split(" to ")[-1]
                 for code in ("nama_10r_2gdp", "rd_e_gerdreg")}
    breaks = [entry for entry in panel_summary["series_breaks_in_latest_feature_year"] if entry["notable"]]
    # What the check without the low-reliability rates shows, in words.
    if without_flagged["test_rmse"] >= without_flagged["persistence_rmse_same_rows"]:
        check_without_flagged = "not ahead any more, so the result depends on these rates (5.3)."
    elif without_flagged["significantly_better_than_persistence"] == "yes":
        check_without_flagged = "still ahead, and the gain is statistically significant."
    else:
        check_without_flagged = ("still ahead, but the gain is smaller and no longer statistically significant. "
                                 "Part of what the model adds is smoothing these noisy rates (5.3).")
    add("\n**3.4 How good the data is** (Tables 5, 8 and 10)\n")
    add(f"- **Official figures, nothing by hand.** All {len(downloads)} tables are official Eurostat statistics, "
        f"downloaded by the code on {join_names(sorted(set(downloads['pull_date'].astype(str))))} and saved "
        "unchanged. Table 1 records for each table the day Eurostat last updated it (between "
        f"{downloads['eurostat_last_update'].min()} and {downloads['eurostat_last_update'].max()}).")
    add("- **Most figures are survey estimates.** The unemployment, employment and education figures come from the "
        "EU Labour Force Survey, the internet figures from the EU survey on ICT use in households, and AI adoption "
        "from the EU survey of enterprises. An estimate from a sample has a margin of error, and the margin is "
        "wider in small regions. GDP and population come from national accounts and population counts. The "
        "job-ad figures are collected from job websites and Eurostat calls them experimental.")
    add(f"- **Eurostat's own quality marks on the rate we predict** (Table 10). Of the {int(flags['region_years']):,} "
        f"rates in the dataset, {int(flags['low_reliability_u']):,} ({flags['low_reliability_u_pct']:.1f}%) are "
        f"marked 'low reliability' (few survey answers behind them), {int(flags['break_in_series_b']):,} "
        f"({flags['break_in_series_b_pct']:.1f}%) 'break in series' (the way the figure is measured changed in "
        f"that year) and {int(flags['definition_differs_d']):,} 'definition differs'; {int(flags['no_flag']):,} "
        "carry no mark (a rate can carry more than one). We kept them all and kept the mark in the column "
        "`target_flag`. Check: with the low-reliability rates taken out of fitting and testing, the model is off "
        f"by {without_flagged['test_rmse']:.2f} points against {without_flagged['persistence_rmse_same_rows']:.2f} "
        "for 'same as last year' on the same rows (Table 27): " + check_without_flagged)
    add(f"- **Missing rates are not random.** {missing['missing']} of the {missing['grid_region_years']:,} possible "
        f"rows ({100 * missing['missing'] / missing['grid_region_years']:.1f}%) have no published rate, "
        f"{missing['missing_withheld_low_reliability']} of them because Eurostat withheld an estimate that was "
        "too uncertain to publish. These are regions with little unemployment: where the total unemployment rate "
        f"is known, its median is {missing['total_unemployment_median_missing_rows']:.1f}% in the rows without a "
        f"youth rate against {missing['total_unemployment_median_published_rows']:.1f}% in the rows with one. Most "
        "are in " + join_names([f"{country} ({count})" for country, count in countries])
        + f"; {len(never_published)} regions have no published rate in any of the ten years "
        f"({join_names(never_published)}). The other {len(unmarked)} missing rates are not marked as withheld: {unmarked_text}"
        + (f" ({reshaped} of these {len(unmarked_years)} regions were redrawn in the 2024 list of regions and have "
           "no rate for their first years)" if reshaped else "")
        + ". We never fill in a rate, so these rows are not in the dataset.")
    add(f"- **Missing indicator values are few and marked.** {gaps['imputed_cells']:,} of the "
        f"{gaps['feature_cells']:,} indicator values ({gaps['imputed_cells_pct']:.1f}%) were missing and are filled "
        f"in by a fixed rule: the region's last figure if it is at most {MAX_CARRY_FORWARD_YEARS} years old (in a "
        "few cases a figure it already carried from its former region or from its country); otherwise the median of its country in that year, if at least "
        f"{MIN_REGIONS_FOR_MEDIAN} regions of the country have a figure; otherwise the figure of the larger area "
        "or of the country. The rule never looks at a later year. One indicator is the exception: last year's "
        "total unemployment rate, the most important predictor, is only ever filled in with the region's own "
        f"recent figure and never from other regions; a row without it is dropped ({len(dropped_rows)} row). "
        f"{gaps['rows_with_an_imputed_feature_pct']:.0f}% of the rows have at least one filled-in value. Most "
        "affected: "
        + join_names([f"{in_sentence(feature_label(feature))} ({row['imputed_pct']:.1f}%)"
                      for feature, row in most_filled.iterrows()])
        + f"; every other indicator {other_filled_max:.1f}% or less. Each filled-in value is named in the column "
        "`imputed_features` of its row and listed in `data/processed/imputation_log.csv`. Check: gradient "
        f"boosting, a model that can work with empty cells, is off by {not_filled['test_rmse']:.2f} points with the "
        f"gaps left empty and {filled['test_rmse']:.2f} with the gaps filled in (Table 27), so the filling does "
        "not drive the result.")
    add(f"- **Checks the code runs every time.** No table has a duplicate row "
        f"({int(downloads['duplicate_series'].sum())} found) and no region-year occurs twice in the dataset "
        f"({duplicates['panel_stage1']} found). Every one of the {lag_check['feature_cells_compared']:,} indicator "
        "values in the dataset was looked up a second time, by another route, in the figures of the year before: "
        f"{lag_check['feature_cells_differing']} differ, so every row holds the indicators of the year before "
        "its rate.")
    high_rates = data["panel"][data["panel"][TARGET_COLUMN] > target_outliers["upper_fence"]]
    high_by_country = high_rates["country_name"].value_counts()
    add(f"- **Extreme values are real.** {int(target_outliers['n_above'])} rates lie above the boxplot limit of "
        f"{target_outliers['upper_fence']:.1f}%, "
        + ("all of them in " if len(high_by_country) <= 4 else "most of them in ")
        + join_names([f"{country} ({count})" for country, count in high_by_country.head(4).items()])
        + ". They are real high youth unemployment, not errors, and none was removed (Figure 5, Table 14).")
    latest_year = int(data["panel"]["year"].max())
    add(f"- **How recent.** Rates and most indicators run to {latest_year}. "
        + (f"GDP per inhabitant and R&D expenditure are published up to {last_year['nama_10r_2gdp']}"
           if last_year["nama_10r_2gdp"] == last_year["rd_e_gerdreg"] else
           f"GDP per inhabitant is published up to {last_year['nama_10r_2gdp']} and R&D expenditure up to "
           f"{last_year['rd_e_gerdreg']}")
        + f"; for the 2026 prediction, which needs the indicators of {latest_year}, their latest published "
        "figure is used."
        + "".join(f" One figure of {entry['year']} is not comparable with earlier years: {in_sentence(entry['label'])} "
                  f"in {entry['country_name']} ({entry['regions']} regions) carries Eurostat's break-in-series mark "
                  f"and lies {abs(entry['mean_change_points']):.0f} points "
                  f"{'above' if entry['mean_change_points'] > 0 else 'below'} the last figure published before it "
                  f"({last_published_year(data, entry)}). It enters only the 2026 prediction."
                  for entry in breaks))
    add("- **What the data cannot show** is in section 8 (limitations and potential biases).")


def write_data_in_numbers(add, data: dict) -> None:
    """Section 3: the data in numbers, its filters, level and quality, and the preparation steps."""
    panel, panel_summary, stage1, stage2 = data["panel"], data["panel_summary"], data["stage1"], data["stage2"]
    missing, gaps = panel_summary["target_missing"]["stage 1"], panel_summary["feature_gaps"]["stage 1"]
    stage1_flags = data["flags"][data["flags"]["panel"].str.startswith("stage 1")].iloc[0]
    dropped = data["missing_rule"][data["missing_rule"]["fails_30pct_rule"] == "yes"]
    left_out_by_decision = int((data["missing_rule"]["decision"] == "drop").sum()) - len(dropped)
    pull_dates = sorted(set(data["downloads"]["pull_date"].astype(str)))
    top_country, top_count = next(iter(missing["missing_by_country"].items()))
    add("\n## 3. The data: numbers, filters, level and quality\n")
    add("**3.1 The data in numbers**\n")
    add(f"- **Source:** Eurostat, the statistical office of the EU ({len(data['downloads'])} tables, downloaded on "
        f"{join_names(pull_dates)}): **{int(data['downloads']['observations'].sum()):,} values** in total. "
        f"{model_tables_used(data['dictionary'])} of the {len(data['downloads'])} tables end up in the data "
        f"({tables_of_main_dataset(data['dictionary'])} in the main dataset and "
        f"{model_tables_used(data['dictionary']) - tables_of_main_dataset(data['dictionary'])} more in the second "
        "one); the others were checked and left out.")
    add(f"- **Unit:** one row is one region in one year. The EU has {len(data['lookup'])} regions (NUTS 2 level) in "
        f"{data['lookup']['country'].nunique()} countries; with {panel['year'].nunique()} target years "
        f"({panel['year'].min()}-{panel['year'].max()}) that gives **{missing['grid_region_years']:,} possible rows**.")
    add(f"- **Rows with a published youth unemployment rate: {missing['published']:,}** "
        f"({100 * missing['published'] / missing['grid_region_years']:.1f}%). The other {missing['missing']} have no "
        f"rate: Eurostat withheld {missing['missing_withheld_low_reliability']} of them because too few young "
        f"unemployed people were in the survey sample ({top_count} of the {missing['missing']} are in "
        f"{top_country}). We never fill in a missing rate.")
    add(f"- **Rows in the dataset: {len(panel):,}** ({panel['geo'].nunique()} regions), after one row is dropped that "
        "has no total unemployment rate for the year before.")
    add(f"- **Size of the dataset file:** {len(panel):,} rows x {panel.shape[1]} columns = "
        f"{panel.shape[0] * panel.shape[1]:,} cells (`data/processed/panel_stage1.csv`; section 4.1 shows the "
        "first rows and says what the columns are).")
    add(f"- **Rows the models use: {stage1['sample_rows']:,}** (those that also have last year's rate): "
        f"{stage1['train_rows']:,} to fit the models ({TRAIN_SPAN}), {stage1['validation_rows']} to choose their "
        f"settings ({STAGE1_VALIDATION_YEAR}) and {stage1['test_rows']} to test them ({TEST_SPAN}).")
    add(f"- **Columns:** {len(STRUCTURAL_FEATURES)} indicators of the year before, plus country and year. That is "
        f"{gaps['feature_cells']:,} indicator values; {gaps['imputed_cells']:,} of them "
        f"({gaps['imputed_cells_pct']:.1f}%) were missing and are filled in by a fixed rule (the region's own last "
        f"published value, otherwise the median of its country in that year) and marked. {len(dropped)} indicators "
        f"were left out because more than {MISSING_SHARE_LIMIT_PCT:.0f}% of their values were missing"
        + (f", and {left_out_by_decision} more by decision (household income, which is closely related to GDP and "
           "is published later)." if left_out_by_decision else "."))
    add(f"- **Second, smaller dataset for AI adoption:** {len(data['panel2'])} rows for {STAGE2_TRAIN_YEAR} and "
        f"{STAGE2_TEST_YEAR} ({stage2['sample_rows']} used by the models), with two more columns: enterprise AI "
        "adoption and the share of online job ads for ICT specialists. AI adoption by region exists only since "
        f"{STAGE2_TRAIN_YEAR - 1}.")
    add(f"- **Quality of the rate itself:** {stage1_flags['low_reliability_u_pct']:.1f}% of the published rates "
        "carry Eurostat's low-reliability mark (few survey answers behind them).")
    add("")
    add(example_row_sentence(data))
    write_how_it_was_filtered(add, data)
    write_level_of_the_data(add, data)
    write_quality_of_the_data(add, data)
    add("\n**3.5 What was done to the data, step by step** (for the data preparation part of the report)\n")
    add("The eight steps in one line each; the details are in the sections named.\n")
    add("1. **Download and check.** Fixed filters for every table, saved unchanged; "
        f"{int(data['downloads']['duplicate_series'].sum())} duplicate rows (3.2, Table 1).")
    add(f"2. **One list of regions.** Old region codes moved to today's list; {len(data['code_changes'])} regions "
        "changed over the years (3.3, Table 3).")
    add("3. **Figures of larger areas.** Given to every region inside, with a column that records it (3.3, Table 7).")
    add("4. **Missing rates.** Region-years without a published rate are left out, never filled in (3.4, Table 9).")
    add(f"5. **Missing indicator values.** Left out above {MISSING_SHARE_LIMIT_PCT:.0f}% missing, otherwise filled in "
        f"by the fixed rule and marked. {gaps['withheld_pct_of_imputed']:.0f}% of the filled values are estimates "
        "Eurostat withheld for a small sample (not missing at random); the rest are figures a country did not "
        "publish for a year, publishes only every second year or only for larger areas (3.4, Tables 5 and 8).")
    add("6. **Outliers.** Boxplots and the 1.5 x IQR rule; none removed. GDP per inhabitant, population and "
        "population density in logs (3.4, Figure 5, Table 14).")
    add("7. **The year before.** Every indicator is moved one year, so that a row holds the rate of year t and the "
        "indicators of year t-1 (2.1, step 6).")
    add("8. **Country and year.** The country as a category, the year as a number, a mark for the COVID years.")


def column_kinds(panel: pd.DataFrame) -> list[tuple[str, list[str], str]]:
    """The columns of the dataset sorted into kinds: (kind, columns, what they are).

    Every column must fall into exactly one kind, otherwise the guide stops: a new column
    needs a line here.
    """
    kinds = [
        ("Which region and which year", ["geo", "region_name", "country", "country_name", "year", "covid_flag"],
         "Region code, region name, country code, country name, the year of the rate, and a mark for the COVID "
         "years 2020 and 2021"),
        ("The rate we predict", [TARGET_COLUMN], "Youth unemployment rate, ages 15-29, in that year"),
        ("Eurostat's marks on that rate", ["target_flag", "target_low_reliability", "target_series_break"],
         "Eurostat's letters (u = low reliability, b = break in series), and the same as 0/1 columns"),
        ("The youth rate of the year before", [LAGGED_TARGET_COLUMN, "youth_unemp_rate_15_24_lag1"],
         "Last year's rate for ages 15-29 (used by the second version of each model) and last year's rate for ages "
         "15-24 (used only in the check with the 15-24 rate)"),
        ("The 15-24 rate of the same year", ["robustness_target_youth_unemp_rate_15_24", "robustness_target_flag"],
         "The rate for ages 15-24 and Eurostat's mark on it; predicted once as a check, never a predictor"),
        ("The indicators of the year before", list(STRUCTURAL_FEATURES),
         "Digital adoption, economy and labour market, demography, education (section 4.2); names end in `_lag1`"),
        ("Where each indicator value comes from", [column for column in panel.columns if column.endswith("_granularity")],
         "The region itself, a larger area, the country, or filled in (section 3.3). GDP, population and the share "
         "of young people have no such column: they are always the region's own published figure"),
        ("Which values were filled in", ["n_features_imputed", "imputed_features"],
         "How many indicators of the row were filled in, and their names"),
    ]
    listed = [column for _, columns, _ in kinds for column in columns]
    if sorted(listed) != sorted(panel.columns):
        raise ValueError("The columns of panel_stage1.csv no longer match the kinds listed in column_kinds(): "
                         f"{sorted(set(panel.columns) ^ set(listed))}")
    return kinds


def variable_dictionary(dictionary: pd.DataFrame) -> pd.DataFrame:
    """The data dictionary in the form the course uses: variable, type, description."""
    used = dictionary[dictionary["role"].str.startswith(("target", "predictor"))]
    used = used[~used["role"].str.contains("robustness")]
    # The dictionary file is written for people who read the code; the guide says the same in its own words.
    wording = [("Target observed in year t-1; never imputed", "The rate we predict, of the year before; never filled in"),
               ("Target year t (features are observed in t-1)", "The year of the rate (the indicators are those of the "
                                                               "year before)"),
               (" (enters lagged only)", ""), (" (EU-LFS)", ""), (", observed in year t-1", ", of the year before"),
               (", year t", ", in that year"), ("1 if the target year is", "1 if the year of the rate is"),
               ("NACE section J (information and communication)", "information and communication"),
               (" (NACE B-E)", ""), (" (ISCED 5-8)", ""),
               ("Territorial level of the published value behind ai_ent_share_lag1: NUTS2, NUTS1 or national parent, "
                "predecessor (old, larger NUTS 2 region), derived (computed from two published NUTS 2 figures) or "
                "imputed", "Where the AI adoption figure comes from: the region itself, a larger area or the country "
                           "(used as a predictor by the tree models of the second dataset)"),
               ("10+ employees", "10 or more employees"), ("(experimental statistics)", "(Eurostat calls it experimental)")]
    descriptions = used["definition"]
    for old, new in wording:
        descriptions = descriptions.str.replace(old, new, regex=False)
    return pd.DataFrame({"Variable": "`" + used["variable"] + "`", "Type": used["type"].to_numpy(),
                         "Description": descriptions.to_numpy(), "Unit": used["unit"].to_numpy()})


def write_variables_and_files(add, data: dict) -> None:
    """Section 4: the first rows of the dataset, the variables, the files and the list of all tables."""
    panel, dictionary = data["panel"], data["dictionary"]
    head = panel.head(5)
    first = head.iloc[0]
    # How the internet figure of the first row was obtained, from the list of filled-in values.
    log = data["imputation_log"]
    filled_how = log[(log["geo"] == first["geo"]) & (log["target_year"] == first["year"])
                     & (log["panel_column"] == "hh_internet_access_lag1")]["method"]
    method_words = {"carried_forward": f"the region's own figure of {int(first['year']) - 2}, because none was "
                                       f"published for {int(first['year']) - 1}",
                    "country_year_median": "the median of the regions of its country",
                    "parent_value": "the figure of the larger area",
                    "carried_forward_estimate": "the last filled-in value"}
    level_of_first_row = LEVEL_IN_WORDS.get(first["hh_internet_access_lag1_granularity"], "the region")
    internet_source = (method_words.get(filled_how.iloc[0], "filled in") if len(filled_how)
                       else f"the figure of {level_of_first_row}")
    add("\n## 4. What is in the data and where to find it\n")
    add("**4.1 The first rows of the dataset**\n")
    add(f"This is what the dataset looks like when `data/processed/panel_stage1.csv` is opened in Excel: the first "
        f"{len(head)} of its {len(panel):,} rows and {len(HEAD_COLUMNS)} of its {panel.shape[1]} columns, with the "
        "column names written out.\n")
    add("| " + " | ".join(heading for _, heading in HEAD_COLUMNS) + " |")
    add("|" + "|".join("---" if column in ("geo", "region_name") else "---:" for column, _ in HEAD_COLUMNS) + "|")
    for _, row in head.iterrows():
        cells = []
        for column, _ in HEAD_COLUMNS:
            value = row[column]
            if column == "year":
                cells.append(str(int(value)))
            elif isinstance(value, float):
                cells.append(f"{value:.1f}")
            else:
                cells.append(str(value))
        add("| " + " | ".join(cells) + " |")
    add("")
    rows_without_filling = 100 * (panel["n_features_imputed"] == 0).mean()
    if first["hh_internet_access_lag1_granularity"] == "imputed":
        internet_text = f"(this one is filled in: {internet_source})"
    else:
        internet_text = f"({internet_source})"
    add(f"**How to read the first row:** in {int(first['year'])}, {first['region_name']} ({first['geo']}) had a youth "
        f"unemployment rate of {first[TARGET_COLUMN]:.1f}%. Everything else in the row is from "
        f"{int(first['year']) - 1}: a youth rate of {first[LAGGED_TARGET_COLUMN]:.1f}%, a total unemployment rate of "
        f"{first['unemp_rate_15_74_lag1']:.1f}%, an employment rate of {first['employment_rate_20_64_lag1']:.1f}%, and "
        f"{first['hh_internet_access_lag1']:.0f}% of households with internet {internet_text}. In all, "
        f"{int(first['n_features_imputed'])} of the row's {len(STRUCTURAL_FEATURES)} indicators were filled in, which "
        f"the row records in its last two columns; {rows_without_filling:.0f}% of the rows have none. The models "
        "learn from rows like this one how the figures of one year relate to the rate of the next.\n")
    add(f"The {panel.shape[1]} columns are of {len(column_kinds(panel))} kinds:\n")
    add("| Kind of column | Columns | What they are |")
    add("|---|---:|---|")
    for kind, columns, meaning in column_kinds(panel):
        add(f"| {kind} | {len(columns)} | {meaning} |")
    add("")
    add("**4.2 The variables** (the concise data dictionary the brief asks for)\n")
    add("Every predictor is the value of the year before the rate it predicts. By group, for the main text of the "
        "report:\n")
    for line in plain_table(concise_dictionary(dictionary)):
        add(line)
    add("")
    add(f"AI adoption means {AI_DEFINITION}. Like every other figure in the data it is published by Eurostat; this "
        "one comes from Eurostat's survey of enterprises.\n")
    add("Variable by variable, in the form the course uses for a data dictionary (session 2: variable, type, "
        "description), for the appendix. Names that end in `_lag1` are figures of the year before the rate. The "
        "full version with every column is `data/processed/data_dictionary.csv`:\n")
    for line in plain_table(variable_dictionary(dictionary)):
        add(line)
    add("")
    add("**4.3 The files**\n")
    add("| File | What it is | How to open it |")
    add("|---|---|---|")
    add("| `data/processed/panel_stage1.csv` | The dataset: one row per region and year | Excel |")
    add("| `data/processed/panel_stage2.csv` | The second, smaller dataset with AI adoption and ICT job ads | Excel |")
    add("| `data/processed/data_dictionary.csv` | What every column means | Excel |")
    add("| `data/README.md` | Every data file explained, with the Eurostat links | Any text editor |")
    add("| `outputs/tables/tab_34_forecast_2026_by_region.csv` | The 2026 prediction per region | Excel |")
    add("| `outputs/tables/` | Every table, as CSV (for Excel) and as Markdown (to paste) | Excel or a text editor |")
    add("| `outputs/figures/` | Every figure as a PNG file (300 dpi), and `captions.md` | Any image viewer |")
    add("| `outputs/report_inputs.md` | Every number, every table (long ones in part) and every caption | Any text "
        "editor |")
    add("\nTo look up a region, filter the column `region_name` (or the region code in `geo`) in one of the CSV "
        "files above.\n")
    add("**4.4 Every table the analysis produced**\n")
    add("When this guide says 'Table 17', this is the file. Each exists as `.csv` and as `.md`. All are printed in "
        "report_inputs.md, those of more than 30 rows only in part: the `.csv` file is the full table.\n")
    add("| Table | File in `outputs/tables/` | What it holds |")
    add("|---:|---|---|")
    table_files = sorted(TABLES_DIR.glob("tab_*.csv"))
    for table_file in table_files:
        number = int(table_file.stem.split("_")[1])
        if number not in TABLES_IN_PLAIN_WORDS:
            raise ValueError(f"No plain description of {table_file.name}: add it to TABLES_IN_PLAIN_WORDS.")
        add(f"| {number} | `{table_file.stem}` | {TABLES_IN_PLAIN_WORDS[number]} |")


# --------------------------------------------------------------------------- #
# Section 5: what we found
# --------------------------------------------------------------------------- #
def explained_text(r_squared: float) -> str:
    """'41% of the differences between regions explained', or that none is explained."""
    if r_squared <= 0:
        return "none of the differences between regions explained (R squared below zero)"
    return f"{100 * r_squared:.0f}% of the differences between regions explained"


def short_direction(correlations: pd.Series) -> str:
    """One cell of the answer table: which way the indicators of a group go, with the exceptions named."""
    higher_with = [in_sentence(label) for label in correlations[correlations > 0].index]
    if correlations.abs().max() < WEAK_CORRELATION:
        return f"no clear direction (correlations {correlations.min():+.2f} to {correlations.max():+.2f})"
    if not higher_with:
        return "higher values, lower youth unemployment"
    if len(higher_with) == len(correlations):
        return "higher values, higher youth unemployment"
    return (f"higher values, lower youth unemployment; except {join_names(higher_with)}: higher values, higher "
            "youth unemployment")


def write_answer(add, data: dict, facts: dict) -> None:
    """Section 5.1: the research question answered group by group (table 35)."""
    groups, ai_alone, effect = data["indicator_groups"], facts["ai_alone"], facts["effect"]
    first = groups.iloc[0]
    full_rmse, country_rmse = first["full_structural_test_rmse"], first["country_mean_test_rmse"]

    def versus_country_average(rmse: float) -> str:
        return "better" if rmse < country_rmse else "no better"

    def without_text(row) -> str:
        if row["rmse_rise_without_group"] >= NOTICEABLE_RISE:
            return f"the error rises from {full_rmse:.2f} to {row['without_group_test_rmse']:.2f}"
        return f"the error hardly moves ({row['without_group_test_rmse']:.2f} against {full_rmse:.2f})"

    stage1, stage2, predictions = data["stage1"], data["stage2"], data["predictions"]
    fit_rows = stage1["train_rows"] + stage1["validation_rows"]
    add("\n## 5. What we found\n")
    add("**How to read the results**\n")
    add(f"- **The test years.** Unless it says otherwise, every error is measured on the {stage1['test_rows']} "
        f"region-years of {TEST_SPAN} ({predictions['geo'].nunique()} regions). The models were fitted on "
        f"{facts['fit_years']} ({fit_rows:,} rows) and did not see these two years.")
    add(f"- **RMSE, the main measure,** is the typical size of a miss in percentage points, with large misses "
        "counted more heavily (course, session 5). For scale: the rates in the test years average "
        f"{predictions[TARGET_COLUMN].mean():.1f}% and differ from region to region by "
        f"{predictions[TARGET_COLUMN].std():.1f} points (standard deviation). **MAE** is the plain average miss. "
        "**R squared** is the share of the differences between regions that a model reproduces: 0 means no better "
        "than giving every region the average, 1 means exact, and below 0 means worse than giving every region "
        "the average.")
    add(f"- **The yardstick.** 'Same as last year' (the rate stays what it was) is off by "
        f"{facts['persistence_rmse']:.2f} points. A model has to beat that to be worth using.")
    add(f"- **Statistically significant** means: the model beats the yardstick in at least 97.5% of "
        f"{BOOTSTRAP_REPETITIONS:,} random redraws of the test regions, so the gain is unlikely to be luck. A '95% "
        "interval of the difference' is the range in which the difference to the yardstick falls in 95% of these "
        "redraws; if the whole range lies below zero, the gain is significant.")
    add(f"- **How many predictors.** The dataset has {len(STRUCTURAL_FEATURES)} indicators. The models also get the "
        f"year, the mark for the COVID years and the country: {len(STRUCTURAL_FEATURES) + 2} numbers plus the "
        f"country, {len(STRUCTURAL_FEATURES) + 3} predictors in all, and one more in the version with last year's "
        "youth rate. Counts such as 'of 23' or 'of 24' below refer to these.\n")
    add("**5.1 Answer to our research question: how do the indicators predict youth unemployment?**\n")
    add("We asked it in four ways for each group of indicators (Table 35):\n")
    add(f"- *Alone, regions the model knows.* A forest that sees only that group (no other indicator, no country), "
        f"fitted on {facts['fit_years']} and tested on {TEST_SPAN}. It predicts the next year of regions it has "
        "seen in earlier years.")
    add("- *Alone, regions not seen.* The same test rows, but every region is predicted by a forest that was "
        "fitted without that region (the regions are left out in five groups, one group at a time). A forest can "
        "recognise a region it has seen by figures that hardly change from year to year, such as its population, "
        "and repeat that region's earlier rate. With the region left out it cannot. This number says what the "
        "levels of the indicators tell about a region, which is what our research question asks.")
    add("- *Direction.* Do higher values go with lower or higher youth unemployment: the correlation of each "
        f"indicator with the rate over all {len(data['panel']):,} rows (Table 15, Figure 3). Below "
        f"{WEAK_CORRELATION:.1f} we call no direction.")
    add("- *Without.* The full model with that group left out.\n")
    add(f"Errors are RMSE in percentage points on the test years. For comparison: a guess from the country average "
        f"is off by {country_rmse:.2f}, 'same as last year' by {facts['persistence_rmse']:.2f}.\n")
    add("| Group of indicators | Indicators | Error alone | Explained alone (R squared) | Explained alone, regions "
        "not seen (R squared) | Direction | Error of the full model without it |")
    add("|---|---:|---:|---:|---:|---|---:|")
    for group in GROUP_ORDER:
        row = groups.loc[group]
        add(f"| {group.capitalize()} | {int(row['indicators'])} | {row['alone_test_rmse']:.2f} | "
            f"{row['alone_test_r2']:.2f} | {row['alone_regions_held_out_r2']:.2f} | "
            f"{short_direction(group_correlations(data, group))} | {row['without_group_test_rmse']:.2f} |")
    ai_correlations = pd.Series({"enterprises using AI": ai_alone["correlation_ai_adoption"],
                                 "ICT job-ad share": ai_alone["correlation_ict_job_ads"]})
    add(f"| AI adoption and ICT job ads* | {len(STAGE2_EXTRA_FEATURES)} | {ai_alone['alone_test_rmse']:.2f} | "
        f"{ai_alone['alone_test_r2']:.2f} | {ai_alone['alone_regions_held_out_r2']:.2f} | "
        f"{short_direction(ai_correlations)} | unchanged ({effect['median_change_test_rmse']:+.3f}) |")
    together = groups.loc["all four groups together"]
    add(f"| All four groups together | {int(together['indicators'])} | {together['alone_test_rmse']:.2f} | "
        f"{together['alone_test_r2']:.2f} | {together['alone_regions_held_out_r2']:.2f} | - | - |")
    add(f"| Full model (the four groups, country and year) | | {full_rmse:.2f} | {facts['structural_r2']:.2f} | "
        f"{first['full_structural_regions_held_out_r2']:.2f} | - | - |")
    add("")
    add(f"*AI adoption and ICT job ads are measured on the smaller dataset: fitted on {STAGE2_TRAIN_YEAR} and "
        f"tested on {STAGE2_TEST_YEAR}, with and without the region in the fitting data. Their last column is the "
        "change in error when they are added to the other indicators (5.4).\n")
    add(f"**Where the numbers come from:** Table 35. Each 'alone' model is a random forest with the settings of "
        f"the full model, fitted on the {fit_rows:,} rows of {facts['fit_years']} and tested on the "
        f"{stage1['test_rows']} rows of {TEST_SPAN}; 'regions not seen' predicts the same {stage1['test_rows']} "
        f"rows with forests fitted without the region. The direction is taken from Table 15 (all "
        f"{len(data['panel']):,} rows); Table 35 repeats it on the {stage1['sample_rows']:,} rows the models use, so "
        "its last digit can differ. The row on AI "
        "adoption is saved in `outputs/tables/stage2_summary.json`.\n")
    add("**What it means:**\n")
    economic, digital, education, demography = (groups.loc["economy and labour market"], groups.loc["digital adoption"],
                                                groups.loc["education"], groups.loc["demography"])
    stage2_country_rmse = stage2["country_mean_test_rmse"]

    def both_views(row) -> str:
        """The two 'alone' numbers of a group in one clause."""
        known, unseen = row["alone_test_r2"], row["alone_regions_held_out_r2"]
        unseen_words = f"{100 * unseen:.0f}%" if unseen > 0 else "nothing"
        return (f"{100 * known:.0f}% of the differences between regions when the model knows the regions, and "
                f"{unseen_words} when it has not seen them")

    def headline(subject: str, plural: bool, row) -> str:
        """'Digital adoption predicts moderately' or 'Education alone does not predict regions it has not seen'."""
        word = strength_word(row["alone_regions_held_out_r2"])
        if word == "not at all":
            return f"{subject} alone {'do' if plural else 'does'} not predict regions the model has not seen"
        return f"{subject} predict{'' if plural else 's'} {word}"

    def recognises_regions(row) -> bool:
        """True if most of what a group explains is lost when the regions are new to the model."""
        return row["alone_test_r2"] - row["alone_regions_held_out_r2"] > RECOGNITION_GAP

    add(f"- **{headline('The economic indicators', True, economic)}.** Alone they are "
        f"off by {economic['alone_test_rmse']:.2f} points and explain {both_views(economic)}. They are the one group "
        f"the model cannot do without: {without_text(economic)}. Above all it is last year's total unemployment "
        "rate and the employment rate.")
    add(f"- **{headline('Digital adoption', False, digital)}.** "
        f"{group_direction(data, 'digital adoption').capitalize()}. A model with only these indicators is off by "
        f"{digital['alone_test_rmse']:.2f} points ({versus_country_average(digital['alone_test_rmse'])} than a guess "
        f"from the country average) and explains {both_views(digital)}. Left out of the full model, "
        f"{without_text(digital)}: what digital adoption tells the model, last year's unemployment and employment "
        "rates already tell it.")
    add(f"- **{headline('Education', False, education)}.** Alone: "
        f"{education['alone_test_rmse']:.2f} points; it explains {both_views(education)}. Left out of the full "
        f"model, {without_text(education)}.")
    add(f"- **{headline('Demography', False, demography)}.** Population, population "
        f"density and the share of young people alone are off by {demography['alone_test_rmse']:.2f} points and "
        f"explain {both_views(demography)}."
        + (" The first number is not what it seems: population and density hardly change from year to year, so "
           "the forest recognises each region by them and repeats its earlier rate. The levels themselves say "
           "little about youth unemployment." if recognises_regions(demography) else "")
        + f" Left out of the full model, {without_text(demography)}.")
    ai_worse_than_country = ai_alone["alone_test_rmse"] > stage2_country_rmse
    add(f"- **{headline('AI adoption and ICT job ads together', True, ai_alone)}.** A "
        f"model with only these two indicators is off by {ai_alone['alone_test_rmse']:.2f} points on "
        f"{STAGE2_TEST_YEAR}, which is {'less accurate' if ai_worse_than_country else 'better'} than a guess from "
        f"the country average on those rows ({stage2_country_rmse:.2f}); it explains "
        f"{100 * ai_alone['alone_test_r2']:.0f}% there and "
        + (f"{100 * ai_alone['alone_regions_held_out_r2']:.0f}%" if ai_alone["alone_regions_held_out_r2"] > 0 else "nothing")
        + f" for regions it has not seen. The link with the rate is weak (correlations "
        f"{ai_alone['correlation_ai_adoption']:+.2f} for AI adoption and {ai_alone['correlation_ict_job_ads']:+.2f} "
        f"for the job-ad share, on the {stage2['sample_rows']} rows of the second dataset). AI adoption was not "
        "tested without the job-ad share. Added to the other indicators, the two change the error by "
        f"{effect['median_change_test_rmse']:+.3f} points in the median, which is nothing measurable.")
    recognised = [group for group in GROUP_ORDER if recognises_regions(groups.loc[group])]
    if recognised:
        add("- **Why two 'alone' numbers.** For " + join_names(recognised) + " the share explained falls by more "
            f"than {100 * RECOGNITION_GAP:.0f} percentage points when the regions are new to the model. For the "
            "report, quote the number for regions not seen when the question is how the levels of a group predict "
            "youth unemployment, and the test-year number when the question is how well next year can be "
            "predicted for regions we know.")
    # Groups sorted by how strongly their levels predict a region the model has not seen.
    names_in_sentence = {"economy and labour market": "the economic indicators"}
    by_strength = {word: [] for word in ("strongly", "moderately", "weakly", "not at all")}
    for group in GROUP_ORDER:
        by_strength[strength_word(groups.loc[group, "alone_regions_held_out_r2"])].append(
            names_in_sentence.get(group, group))
    by_strength[strength_word(ai_alone["alone_regions_held_out_r2"])].append("AI adoption with ICT job ads")
    add("- **In one sentence for the report:** how the levels of each group predict youth unemployment in a region "
        "the model has not seen: "
        + ", ".join(f"{join_names(names)} {word}" for word, names in by_strength.items() if names)
        + "; regions with more digital adoption have lower youth unemployment; taken together, the prediction "
        "rests on last year's unemployment and employment rates, and digital and AI adoption add nothing beyond "
        "them.")
    interval = facts["structural_interval"]
    add(f"- **Was the predictive goal achieved?** Predicting one year ahead: yes, with a caveat. From the indicators "
        f"of the year before alone the model reaches {facts['structural_rmse']:.2f} points against "
        f"{facts['persistence_rmse']:.2f} for 'same as last year' (95% interval of the difference "
        f"{interval['rmse_minus_persistence_ci95_low']:+.2f} to {interval['rmse_minus_persistence_ci95_high']:+.2f}, "
        f"so {significance_word(interval['rmse_minus_persistence_ci95_high'])}); with last year's youth rate added, "
        f"{facts['model_rmse']:.2f} ({significance_word(facts['gain_all']['ci95_high'])}). On rates without "
        "Eurostat's low-reliability mark the gain is "
        f"{abs(facts['gain_unflagged']['rmse_minus_persistence']):.2f} points "
        f"({significance_word(facts['gain_unflagged']['ci95_high'])}; 5.3). Improving the prediction with AI "
        "adoption: no, not with the figures available today.")
    add("- This is about prediction. It does not say what causes youth unemployment, and a group that adds "
        "nothing to the prediction can still matter for young people's jobs.")


def write_models(add, data: dict, facts: dict) -> None:
    """Section 5.2: why these models, the results table and the preferred model."""
    stage1, comparison = data["stage1"], data["comparison"]
    preferred, by_spec = stage1["preferred_overall"], stage1["preferred_by_specification"]
    part = comparison[comparison["specification"] == preferred["specification"]].set_index("model")
    part_structural = comparison[comparison["specification"] == "structural"].set_index("model")
    preferred_unseen = part.loc[preferred["model_label"], "group_kfold_rmse"]
    better_unseen = part[part["group_kfold_rmse"] < preferred_unseen - 0.005]["group_kfold_rmse"].sort_values()
    fit_rows = stage1["train_rows"] + stage1["validation_rows"]
    add("\n**5.2 The models** (lower RMSE is better; Table 17, Figure 6)\n")
    add(f"**Where the numbers come from:** Table 17. Every model was fitted on the {fit_rows:,} rows of "
        f"{facts['fit_years']} and then predicted the {stage1['test_rows']} rows of {TEST_SPAN}. Before that, the "
        f"settings of the decision tree, the forest and gradient boosting were chosen on {STAGE1_VALIDATION_YEAR} "
        f"and the penalty of LASSO by 5-fold cross-validation on {TRAIN_SPAN}; linear regression has no setting "
        "(Table 18). The last column is a different test: 5-fold "
        f"cross-validation on {TRAIN_SPAN} in which all years of a region are held out together, so the model "
        "predicts regions it has never seen.\n")
    add("Why these models (the brief asks for at least three and for a reason for each):\n")
    add("- Two baselines, 'same as last year' and the country average: a model is only useful if it beats the first.")
    add("- Linear regression: the reference model of the course and the benchmark for the others.")
    add("- LASSO: linear regression with a penalty that shrinks the coefficients; the course's answer to "
        "indicators that overlap strongly, as ours do.")
    add("- Decision tree: the easiest model to explain to a policymaker. The course shows it for classification; "
        "ours predicts a number.")
    add("- Random forest and gradient boosting: many trees combined, more stable than one tree, and able to pick "
        "up patterns that are not straight lines.")
    add("- Measures: RMSE is the main one, because large misses count more in it and those are the costly ones; "
        "MAE and R squared stand next to it (explained at the start of this section).\n")
    add(as_markdown(results_table(comparison)))
    add("")
    add("MAE, R squared and the error on unseen regions are those of the version with last year's youth rate.\n")
    add(f"- **Preferred model:** the {facts['model_name']}. It is off by {facts['model_rmse']:.2f} points where "
        f"'same as last year' is off by {facts['persistence_rmse']:.2f} "
        f"({percent_change(facts['model_rmse'], facts['persistence_rmse'])}; "
        f"{significance_word(facts['gain_all']['ci95_high'])}).")
    same_family = by_spec["structural"]["model"] == by_spec["autoregressive"]["model"]
    if preferred["specification"] == "autoregressive" and same_family:
        validation = comparison[comparison["specification"] != "baseline"].set_index(["specification", "model"])[
            "validation_rmse_2023"]
        preferred_validation = validation.loc[(preferred["specification"], preferred["model_label"])]
        next_best_validation = validation.drop(index=(preferred["specification"], preferred["model_label"])).min()
        add("- **Why this one:** it has the lowest error on the test years, the criterion we fixed beforehand"
            + (f", and the {STAGE1_VALIDATION_YEAR} validation year picks the same model ({preferred_validation:.2f} "
               f"points there, against {next_best_validation:.2f} for the next best; Table 17)"
               if preferred["same_choice_on_validation"] else "")
            + f". With and without last year's youth rate the forest is practically tied ({facts['model_rmse']:.2f} "
            f"against {facts['structural_rmse']:.2f}); we keep the version with it because its gain over 'same as "
            "last year' is statistically significant and it predicts regions it has never seen better "
            f"({preferred_unseen:.2f} against {by_spec['structural']['group_kfold']['rmse']:.2f}).")
    else:
        add(f"- **Why this one:** {stage1['preferred_overall_selection_sentence']}")
    if len(better_unseen):
        add("- **To mention in the report:** on regions never seen in training, "
            + join_names([f"{in_sentence(model)} ({rmse:.2f})" for model, rmse in better_unseen.items()])
            + f" have a lower error than the forest ({preferred_unseen:.2f}). The forest is best at the "
            "policymaker's task, predicting the next year for regions we know.")
    add(f"- Without last year's youth rate the forest reaches {facts['structural_rmse']:.2f}; without any "
        f"unemployment figure of the year before, {facts['rmse_without_unemployment']:.2f} (Table 27).")
    models_only = comparison[comparison["specification"] != "baseline"]
    behind = part_structural[part_structural["test_rmse"] > facts["persistence_rmse"]].index.intersection(
        models_only["model"])
    ahead_in_both = [model for model in part.index.intersection(models_only["model"])
                     if part.loc[model, "test_rmse"] < facts["persistence_rmse"]
                     and part_structural.loc[model, "test_rmse"] < facts["persistence_rmse"]]
    significant_versions = models_only[models_only["significantly_better_than_persistence"] == "yes"]
    add("- **How to read the table:** compare every number with 'same as last year' in the first row. Seeing only "
        "the indicators, " + join_names([in_sentence(model) for model in behind])
        + f" {'are' if len(behind) > 1 else 'is'} behind it; "
        + join_names([in_sentence(model) for model in ahead_in_both])
        + f" {'are' if len(ahead_in_both) > 1 else 'is'} ahead of it in both versions. "
        + (f"A gain that is statistically significant is reached by {len(significant_versions)} of the "
           f"{len(models_only)} model versions: "
           + join_names([f"the {in_sentence(row.model)} "
                         f"{'with' if row.specification == 'autoregressive' else 'without'} last year's youth rate"
                         for row in significant_versions.itertuples()]) + "."
           if len(significant_versions) else "No gain is statistically significant."))
    ols_terms = data["ols"][(data["ols"]["specification"] == "structural") & (data["ols"]["term"] != "const")]
    significant = ols_terms[ols_terms["p_value"] < SIGNIFICANCE_LEVEL]
    strongest = significant.reindex(significant["effect_of_1sd"].abs().sort_values(ascending=False).index).head(2)
    highest_vif = ols_terms.sort_values("vif", ascending=False).head(3)
    add("\n**What the linear regression itself shows** (Table 19, Figure 7)\n")
    add(f"- In the years it was fitted on it reproduces {100 * ols_terms['r2'].iloc[0]:.1f}% of the differences "
        f"between region-years (R squared, {int(ols_terms['n'].iloc[0]):,} rows), but on the test years it is "
        f"behind 'same as last year' ({part_structural.loc['Linear regression (OLS)', 'test_rmse']:.2f} against "
        f"{facts['persistence_rmse']:.2f}): a good fit to the past is not yet a good prediction, which is why "
        "models are judged on years they have not seen (course, session 5).")
    add(f"- The regression has {len(ols_terms)} numeric predictors (the {len(STRUCTURAL_FEATURES)} indicators, the "
        f"year and the COVID mark) and the country. {len(significant)} of the {len(ols_terms)} coefficients are "
        "statistically significant, with standard errors that are corrected for the unequal spread of the "
        "residuals and for the fact that the years of one region are not independent (clustered by region). The "
        "two largest belong to " + join_names([in_sentence(row.label) for row in strongest.itertuples()])
        + ", the same two indicators the forest relies on (Figure 9)."
        + (" We do not quote their sizes: both have a VIF above "
           f"{VIF_THRESHOLD:.0f} ({' and '.join(f'{row.vif:.1f}' for row in strongest.itertuples())})."
           if (strongest["vif"] > VIF_THRESHOLD).all() else ""))
    add(f"- {int((ols_terms['vif'] > VIF_THRESHOLD).sum())} of the {len(ols_terms)} predictors have a VIF above "
        f"{VIF_THRESHOLD:.0f} (course, session 4: multicollinearity); the highest are "
        + join_names([f"{in_sentence(row.label)} ({row.vif:.0f})" for row in highest_vif.itertuples()])
        + ". The indicators overlap so much that the coefficient of a single one cannot be read on its own. This "
        "does not harm the predictions, and it is why we answer the research question with groups of indicators "
        "(5.1) and not with single coefficients.")
    lasso = data["lasso"][(data["lasso"]["specification"] == "structural")
                          & ~data["lasso"]["term"].str.startswith("country_")]
    by_cross_validation = lasso[~lasso["tuned_by"].str.contains("validation year")]
    by_validation_year = lasso[lasso["tuned_by"].str.contains("validation year")]
    kept_strict = by_validation_year[by_validation_year["survives"] == "yes"]
    add("\n**What LASSO shows** (Table 21)\n")
    add("- LASSO is a regression that shrinks the coefficients and sets those it does not need to zero (course, "
        "session 5). How many it keeps depends on how strict the penalty is. With the penalty chosen by "
        "cross-validation, which is the LASSO in the results table, it keeps "
        f"{int((by_cross_validation['survives'] == 'yes').sum())} of the {len(by_cross_validation)} numeric "
        f"predictors; with a stricter penalty, the one that does best on the {STAGE1_VALIDATION_YEAR} validation "
        f"year, it keeps {len(kept_strict)} ("
        + join_names([in_sentence(label) for label in kept_strict["label"]])
        + f"). The test error is almost the same ({by_cross_validation['test_rmse'].iloc[0]:.2f} and "
        f"{by_validation_year['test_rmse'].iloc[0]:.2f}).")
    add("- **What it means:** nearly everything a straight-line model can use sits in "
        f"{'these ' + str(len(kept_strict)) + ' indicators' if len(kept_strict) > 1 else 'this one indicator'}; the "
        "others, the digital ones included, add little on top.")


def runner_up_in_words(description: str) -> str:
    """'LASSO, autoregressive, without AI and job-ad features' -> 'LASSO with last year's youth rate'."""
    model = description.split(",")[0].strip()
    version = "with" if "autoregressive" in description else "without"
    return f"{model if model.isupper() else in_sentence(model)} {version} last year's youth rate"


def stage2_model_in_words(preferred: dict) -> str:
    """The preferred model of the second dataset in plain words."""
    version = "with" if preferred["specification"] == "autoregressive" else "without"
    extras = "without" if preferred["feature_set"] == "without_ai_oja" else "with"
    return (f"a {in_sentence(MODEL_LABELS[preferred['model']])} {version} last year's youth rate and {extras} the two "
            "indicators")


def write_checks(add, data: dict, facts: dict) -> None:
    """Section 5.6: the result under other choices (table 27), for the version of the preferred model."""
    preferred = data["stage1"]["preferred_overall"]
    robustness = data["robustness"]
    checks = robustness[robustness["specification"] == preferred["specification"]].set_index("check")
    structural = robustness[robustness["specification"] == "structural"].set_index("check")
    main = checks.loc["main run"]
    young = checks.loc["target 15-24 instead of 15-29"]
    reliable = checks.loc["drop low-reliability (u) rows from training and test"]
    without_covid = checks.loc["drop COVID target years 2020-2021 from training"]
    filled = checks.loc["gradient boosting, imputed features"]
    not_filled = checks.loc["gradient boosting, native missing values (no imputation)"]
    without_unemployment = structural.loc["without lagged total unemployment rate 15-74"]

    def against_yardstick(row) -> str:
        significant = row["significantly_better_than_persistence"] == "yes"
        return (f"{row['test_rmse']:.2f} points against {row['persistence_rmse_same_rows']:.2f} for 'same as last "
                f"year' on the same {int(row['n_test'])} test rows "
                f"({'statistically significant' if significant else 'not statistically significant'})")

    add("\n**5.6 Checks: does the result depend on our choices?** (Table 27)\n")
    add(f"**Where the numbers come from:** Table 27. The preferred model was fitted and tested again with one choice "
        f"changed each time. Its main run is {against_yardstick(main)}.\n")
    add(f"- **The rate for ages 15-24 instead of 15-29:** {against_yardstick(young)}. The same picture with larger "
        "errors: the 15-24 rate rests on fewer survey answers and is noisier.")
    add(f"- **Without the low-reliability rates** (taken out of fitting and testing): {against_yardstick(reliable)}. "
        "The model stays ahead, but by less: part of its gain is smoothing noisy rates (5.3).")
    add(f"- **Without the COVID years {COVID_TARGET_YEARS[0]}-{COVID_TARGET_YEARS[-1]} in the fitting data:** "
        f"{without_covid['test_rmse']:.2f} points (main run {main['test_rmse']:.2f}). The two unusual years do not "
        "drive the result; leaving them out does not help.")
    add(f"- **Without filling in missing values:** gradient boosting, which can work with empty cells, is off by "
        f"{not_filled['test_rmse']:.2f} points with the gaps left empty and {filled['test_rmse']:.2f} with the gaps "
        "filled in. The filling does not drive the result.")
    add(f"- **Without the total unemployment rate of the year before** (the model without last year's youth rate): "
        f"{without_unemployment['test_rmse']:.2f} points instead of {facts['structural_rmse']:.2f}. It is the most "
        "useful single indicator; without any unemployment figure the model is no longer clearly ahead of 'same "
        f"as last year' ({facts['persistence_rmse']:.2f}).")
    all_checks = [young, reliable, without_covid, not_filled, without_unemployment]
    still_ahead = sum(row["test_rmse"] < row["persistence_rmse_same_rows"] for row in all_checks)
    still_significant = sum(row["significantly_better_than_persistence"] == "yes" for row in all_checks)
    add(f"- **What it means:** in {still_ahead} of these {len(all_checks)} checks the model that was fitted stays "
        f"ahead of 'same as last year', and in {still_significant} of them is the gain statistically significant. "
        "Only the main run of the preferred model is significant. The direction of the result does not depend on "
        "our choices; how sure we can be of it does, and the gain is largest where the published rates are noisy.")


def write_errors_and_forecast(add, data: dict, facts: dict) -> None:
    """Sections 5.3 to 5.6: prediction errors, AI adoption, the 2026 prediction, recommendations."""
    stage1, stage2 = data["stage1"], data["stage2"]
    errors, persistence_errors, effect, info = (facts["model_errors"], facts["persistence_errors"], facts["effect"],
                                                facts["forecast"])
    residuals_country = data["residuals_country"].sort_values("rmse", ascending=False)
    residuals_gdp, reasons = data["residuals_gdp"], data["largest_errors"]["possible_reasons"]
    shift, on_test_year, by_flag = (stage2["ai_adoption_shift"], stage2["stage1_model_on_test_year"],
                                    info["band_coverage_by_flag"])
    regional_ai_share, ai_alone = stage2["ai_granularity_share_pct"].get("NUTS2", 0), facts["ai_alone"]
    margin = f"{100 * (info['band_low_factor'] - 1):+.0f}% to {100 * (info['band_high_factor'] - 1):+.0f}%"
    add("\n**5.3 Where the model is wrong** (Figure 11, Figure 14, Tables 23 to 26)\n")
    add(f"**Where the numbers come from:** the {stage1['test_rows']} predictions of the preferred model in Table 28 "
        "(actual rate minus predicted rate for every test row), summed up in Table 23 (too low or too high), "
        "Table 24 (per country), Table 25 (poor, middle and rich regions) and Table 26 (the ten largest errors).\n")
    add(f"- **Direction:** the model predicts {average_error_text(errors['mean_error_bias'])} on average. In the "
        f"years the model learned from, a region's rate was on average "
        f"{abs(stage1['mean_yearly_change_fit_years']):.2f} points lower than the year before; in the test years "
        f"the average change was {stage1['mean_yearly_change_test_years']:+.2f} (both in "
        "`outputs/tables/stage1_summary.json`; the means per year are in Table 12). The model carries the fall of "
        "the earlier years into years in which it had stopped. Too low is the costly direction: a region in "
        "trouble is missed.")
    add(f"- **Fixed threshold against ranking:** 'high need' means the quarter of region-years with the highest "
        f"actual rate ({facts['high_need_line']:.1f}% or more, {errors['high_need_region_years']} region-years). "
        f"With a fixed line at the cut-off of that quarter ({errors['high_need_threshold_pct']:.3f}%) the model finds "
        f"{errors['high_need_correctly_flagged']} "
        f"of them (recall {errors['recall_pct']:.0f}%, precision {errors['precision_pct']:.0f}%); 'same as last "
        f"year' finds {persistence_errors['high_need_correctly_flagged']} (recall "
        f"{persistence_errors['recall_pct']:.0f}%, precision {persistence_errors['precision_pct']:.0f}%). Ranked by "
        f"predicted rate, the model has {errors['high_need_among_top_predictions']} of them among its "
        f"{errors['high_need_region_years']} highest predictions, 'same as last year' "
        f"{persistence_errors['high_need_among_top_predictions']}.")
    add(f"- **Large misses:** the model is more than {LARGE_ERROR_THRESHOLD:.0f} points too low for "
        f"{errors['under_by_more_than_3_points']} region-years and more than {LARGE_ERROR_THRESHOLD:.0f} points too "
        f"high for {errors['over_by_more_than_3_points']}; 'same as last year' for "
        f"{persistence_errors['under_by_more_than_3_points']} and {persistence_errors['over_by_more_than_3_points']}. "
        "The model's large misses are mostly on the low side.")
    add(f"- **Where errors are large:** {residuals_country.iloc[0]['country_name']} (RMSE "
        f"{residuals_country.iloc[0]['rmse']:.1f}) and {residuals_country.iloc[1]['country_name']} "
        f"({residuals_country.iloc[1]['rmse']:.1f}); RMSE {residuals_gdp.iloc[0]['rmse']:.1f} in the poorest third "
        f"of regions against {residuals_gdp.iloc[-1]['rmse']:.1f} in the richest third.")
    add(f"- **The ten largest errors:** {int(reasons.str.contains('rate moved').sum())} are region-years in which the "
        f"published rate itself jumped by {LARGE_ERROR_THRESHOLD:.0f} points or more in one year, and "
        f"{int(reasons.str.contains('small population').sum())} are in regions with a small population: noisy "
        "survey figures that no model can follow.")
    add(f"- **Noise:** on rates without the low-reliability mark the gain over 'same as last year' is "
        f"{abs(facts['gain_unflagged']['rmse_minus_persistence']):.2f} points "
        f"({significance_word(facts['gain_unflagged']['ci95_high'])}); on marked rates "
        f"{abs(facts['gain_flagged']['rmse_minus_persistence']):.2f} "
        f"({significance_word(facts['gain_flagged']['ci95_high'])}). Much of what the model adds is smoothing noisy "
        "figures.")
    preferred2 = stage2["preferred"]
    without_country = data["without_country"].set_index("specification").loc[preferred2["specification"]]
    add("\n**5.4 AI adoption and ICT job ads added to the other indicators** (Figure 12, Table 29)\n")
    add(f"**Where the numbers come from:** Table 29, from the second dataset ({stage2['sample_rows']} rows). Each of "
        f"the five models, in both versions, was fitted on the {stage2['train_rows']} rows of {STAGE2_TRAIN_YEAR} "
        f"and tested on the {stage2['test_rows']} rows of {STAGE2_TEST_YEAR}, twice: without and with the two "
        "indicators, on exactly the same rows. The difference between the two errors is what the indicators "
        f"add. With one year to learn from there is no validation year: the settings were chosen by 5-fold "
        f"cross-validation inside the rows of {STAGE2_TRAIN_YEAR} (Table 30).\n")
    add(f"- No measurable improvement: with the two indicators added, the error is lower in "
        f"{effect['test_rmse_lower']}, unchanged in {effect['test_rmse_unchanged']} and higher in "
        f"{effect['test_rmse_higher']} of {effect['combinations']} model versions (median change "
        f"{effect['median_change_test_rmse']:+.3f} points; a statistically significant improvement in "
        f"{effect['significant_improvements']})."
        + (" The one visible rise, for the decision tree, comes from a change in the tree's settings, not from "
           "the two indicators." if stage2.get("largest_increase_note") else ""))
    add(f"- On their own the two indicators predict only weakly (5.1): {ai_alone['alone_test_rmse']:.2f} points. "
        "Added to the others they change nothing, because the other indicators already hold that information.")
    add(f"- The test is weak, and the report should say so: AI adoption is published by region for only "
        f"{regional_ai_share:.0f}% of the rows the models use, and only two years of it enter the test "
        f"({STAGE2_TRAIN_YEAR - 1} and {STAGE2_TEST_YEAR - 1}). Between them its average over the regions in our "
        f"data rose from {shift['mean_train']:.0f}% to {shift['mean_test']:.0f}%, so "
        f"{shift['test_rows_above_train_max_pct']:.0f}% of the test regions have a level above anything the model "
        "was fitted on.")
    add(f"- The same test without the country as a predictor gives the same answer: the error changes by "
        f"{without_country['rmse_change_from_adding_ai_oja']:+.3f} points (Table 32). So the country is not what "
        "hides an effect of AI adoption.")
    add(f"- The best model on this dataset is {stage2_model_in_words(preferred2)}: {preferred2['test']['rmse']:.2f} "
        f"points against {stage2['persistence_test_rmse']:.2f} for 'same as last year'. The best model of another "
        f"kind, {runner_up_in_words(preferred2['runner_up'])}, is off by {preferred2['runner_up_test_rmse']:.2f} "
        "points; the gap between the two is not statistically significant."
        if preferred2["runner_up_difference_ci95"][0] < 0 < preferred2["runner_up_difference_ci95"][1] else
        f"- The best model on this dataset is {stage2_model_in_words(preferred2)}: {preferred2['test']['rmse']:.2f} "
        f"points against {stage2['persistence_test_rmse']:.2f} for 'same as last year'.")
    add("- **What it means:** knowing how many enterprises in a region use AI does not help to predict next year's "
        "youth unemployment once the other indicators are known. That is a statement about prediction with the "
        "figures that exist today, not about what AI does to young people's jobs.")
    top_five = data["forecast"].dropna(subset=["predicted_2026"]).sort_values("predicted_2026", ascending=False).head(5)
    add("\n**5.5 The 2026 prediction** (Figure 15, Table 34)\n")
    example = info["mean"]
    # The margin of the regions predicted without last year's youth rate comes from that version's test errors.
    forecast_rows = data["forecast"].dropna(subset=["predicted_2026"])
    fallback_rows = forecast_rows[forecast_rows["model_used"].str.contains("fallback")]
    fallback_margin = ""
    if len(fallback_rows):
        low = 100 * (fallback_rows["interval_low"] / fallback_rows["predicted_2026"] - 1).mean()
        high = 100 * (fallback_rows["interval_high"] / fallback_rows["predicted_2026"] - 1).mean()
        if f"{low:+.0f}% to {high:+.0f}%" != margin:
            fallback_margin = (f" ({low:+.0f}% to {high:+.0f}% for the {len(fallback_rows)} regions predicted without "
                               "last year's youth rate)")
    add(f"**Where the numbers come from:** Table 34, one row per region. The prediction does not come from the "
        f"model of section 5.2 but from a second forest of the same kind (5.4), fitted on the "
        f"{stage2['sample_rows']} rows of {STAGE2_TRAIN_YEAR} and {STAGE2_TEST_YEAR} and then given the indicators "
        f"of {STAGE2_TEST_YEAR} (`data/processed/panel_stage2_forecast_2026.csv`). In Table 34 the columns "
        "`interval_low` and `interval_high` are the margin and `predicted_2026_runner_up` is the prediction of the "
        f"best model of another kind (5.4). The test errors for {STAGE2_TEST_YEAR} are in Table 29, and how often the margin "
        "held in `outputs/tables/stage2_summary.json`.\n")
    add(f"- {info['regions']} regions have a prediction: mean {info['mean']:.1f}%, from {info['min']:.1f}% to "
        f"{info['max']:.1f}%. Each comes with a margin of about {margin} of the predicted rate{fallback_margin}: for "
        "a prediction of "
        f"{example:.1f}% that is {example * info['band_low_factor']:.1f}% to {example * info['band_high_factor']:.1f}%. "
        f"The margin was set so that it contains {100 * info['interval_coverage']:.0f}% of the {STAGE2_TEST_YEAR} "
        "test values, so about one actual rate in five falls outside it; it could not be checked on another year.")
    add(f"- Why a second forest: fitted on {STAGE2_TRAIN_YEAR} alone and tested on {STAGE2_TEST_YEAR}, it was off by "
        f"{on_test_year['stage2_rmse']:.2f} points and {average_error_text(on_test_year['stage2_mean_error'])} on "
        f"average; the model fitted on {facts['fit_years']} was off by {on_test_year['stage1_rmse']:.2f} points and "
        f"{average_error_text(on_test_year['stage1_mean_error'])}.")
    add("- The five highest predictions: "
        + join_names([f"{row.region_name} {row.predicted_2026:.1f}% ({row.interval_low:.1f} to {row.interval_high:.1f})"
                      for row in top_five.itertuples()]) + ".")
    add(f"- How much the prediction depends on the model: made with the best model of another kind "
        f"({runner_up_in_words(stage2['preferred']['runner_up'])}) instead, the regional "
        f"predictions differ by {info['runner_up_cross_check_mean_abs_difference']:.2f} points on average (largest "
        f"difference {info['runner_up_cross_check_max_abs_difference']:.1f}) and the two sets of predictions move "
        f"closely together (correlation {info['runner_up_cross_check_correlation']:.2f}).")
    if info["structural_fallback_regions"]:
        add(f"- {info['structural_fallback_regions']} of the {info['regions']} predictions are for regions without a "
            f"published {STAGE2_TEST_YEAR} rate. They come from the version of the model without last year's youth "
            "rate, and neither the prediction nor its margin can be checked against a recent value.")
    if info["regions_without_prediction"]:
        add(f"- No prediction for {join_names(info['regions_without_prediction'])}: Eurostat has published no recent "
            "total unemployment rate for them, and we do not make one up from other regions.")
    add("- **What it means:** the regions predicted highest for 2026 are the ones that are highest today. The "
        "prediction is a ranking a year ahead, with a margin around every number, not an exact forecast.")
    write_checks(add, data, facts)
    add("\n**5.7 Recommendations for the policymaker, each with its evidence**\n")
    add(f"**Where the numbers come from:** the recommendations use the numbers of 5.3 to 5.5. How often the margin "
        f"held for rates with and without the low-reliability mark ({by_flag['flagged_test_values']} and "
        f"{by_flag['unflagged_test_values']} test values of {STAGE2_TEST_YEAR}) is in "
        "`outputs/tables/stage2_summary.json` and in section 6 of report_inputs.md.\n")
    add(f"1. **If the forecast is used to pick regions, rank them; do not apply a fixed threshold.** The model's "
        f"level was {average_error_text(errors['mean_error_bias'])}, so a fixed line misses regions (recall "
        f"{errors['recall_pct']:.0f}%), while its ranking finds {errors['high_need_among_top_predictions']} of the "
        f"{errors['high_need_region_years']} high-need region-years. Ranking by last year's published rate finds "
        f"{persistence_errors['high_need_among_top_predictions']}, so for picking the top quarter the model adds "
        "little; its gain is in the size of the error.")
    add(f"2. **Use the model above all where the published rate is unreliable.** For rates with Eurostat's "
        f"low-reliability mark it improves on last year's figure by "
        f"{abs(facts['gain_flagged']['rmse_minus_persistence']):.2f} points; for the other rates the gain is "
        f"{abs(facts['gain_unflagged']['rmse_minus_persistence']):.2f} and not significant.")
    add(f"3. **Read every prediction with its margin, and with extra caution where the rate is unreliable.** For "
        f"rates with the low-reliability mark the margin held {by_flag['flagged_inside_pct']:.0f}% of the time "
        f"instead of {100 * info['interval_coverage']:.0f}% (for the other rates {by_flag['unflagged_inside_pct']:.0f}%). "
        "Errors are also larger in poorer regions "
        f"({residuals_gdp.iloc[0]['rmse']:.1f} points in the poorest third against "
        f"{residuals_gdp.iloc[-1]['rmse']:.1f} in the richest), where rates are higher.")
    add(f"4. **Refit the model every year on recent years.** In {STAGE2_TEST_YEAR} the model fitted on "
        f"{facts['fit_years']} was {average_error_text(on_test_year['stage1_mean_error'])} on average, because it "
        "had learned from years of falling unemployment; the one fitted on the latest year was "
        f"{average_error_text(on_test_year['stage2_mean_error'])}. The size of the two errors "
        f"({on_test_year['stage1_rmse']:.2f} and {on_test_year['stage2_rmse']:.2f}) does not differ significantly.")
    add(f"5. **Do not use the regional figures on enterprise AI adoption as a funding criterion yet.** They are "
        f"published by region for only {regional_ai_share:.0f}% of the rows the models use and add nothing "
        "measurable to the prediction; regional figures over more years would be needed to test them properly.")


def write_findings(add, data: dict, facts: dict) -> None:
    """Section 5: the results, answer first and the evidence in brackets."""
    write_answer(add, data, facts)
    write_models(add, data, facts)
    write_errors_and_forecast(add, data, facts)


# --------------------------------------------------------------------------- #
# Section 6: every figure
# --------------------------------------------------------------------------- #
def figure_notes(data: dict, facts: dict) -> list[dict]:
    """For every figure: what it shows, how it was made, where its numbers are, what we see, what it means, its use."""
    panel, descriptives, stage1, stage2 = data["panel"], data["descriptives"], data["stage1"], data["stage2"]
    effect, info, errors = facts["effect"], facts["forecast"], facts["model_errors"]
    by_year, target = panel.groupby("year")[TARGET_COLUMN].median(), panel[TARGET_COLUMN]
    regions_per_year = panel.groupby("year").size()
    thinnest_year = int(regions_per_year.idxmin())
    fit_rows = stage1["train_rows"] + stage1["validation_rows"]
    test_regions = data["predictions"]["geo"].nunique()

    map_year = int(data["region_year"]["year"].max())
    latest = data["region_year"][data["region_year"]["year"] == map_year].dropna(subset=[TARGET_COLUMN])
    highest, lowest = latest.nlargest(3, TARGET_COLUMN), latest.nsmallest(1, TARGET_COLUMN).iloc[0]
    high_regions = latest[latest[TARGET_COLUMN] >= 20]
    high_by_country = high_regions["country"].map(EU27_COUNTRY_NAMES).value_counts()
    gap_by_country = latest.groupby("country")[TARGET_COLUMN].agg(lambda rates: rates.max() - rates.min())
    widest_gap = gap_by_country.sort_values(ascending=False).head(2)

    correlations = data["correlations"].set_index("feature")["pearson_r"]
    digital = data["correlations"][data["correlations"]["group"] == "digital"]["pearson_r"]

    stage2_latest = data["panel2"][data["panel2"]["year"] == STAGE2_TEST_YEAR]
    ai_correlation = stage2_latest[["ai_ent_share_lag1", TARGET_COLUMN]].corr().iloc[0, 1]
    job_ad_correlation = stage2_latest[["oja_ict_specialist_share_lag1", TARGET_COLUMN]].corr().iloc[0, 1]
    regional_ai = int((stage2_latest[AI_GRANULARITY_COLUMN] == "NUTS2").sum())

    target_outliers = data["outliers"].set_index("variable").loc[TARGET_COLUMN]
    models = data["comparison"][data["comparison"]["specification"] != "baseline"]
    better = int((models["test_rmse"] < facts["persistence_rmse"]).sum())
    significant = int((models["significantly_better_than_persistence"] == "yes").sum())
    structural_ols = data["ols"][data["ols"]["specification"] == "structural"]
    ols, vif_high = structural_ols.iloc[0], int((structural_ols["vif"] > VIF_THRESHOLD).sum())
    hyperparameters = data["hyperparameters"]
    tree_settings = json.loads(hyperparameters[(hyperparameters["specification"] == "structural")
                                               & (hyperparameters["model"] == "Decision tree")]["tuned_parameters"].iloc[0])
    tree_rmse = models[(models["specification"] == "structural") & (models["model"] == "Decision tree")]["test_rmse"].iloc[0]
    importance_rank = facts["structural_importance"].set_index("feature")["rank"]
    top_importance = facts["structural_importance"].head(3)
    importance = data["importance"]
    top_with_lag = importance[importance["specification"] == "autoregressive"].sort_values("rank").head(3)
    shuffled_unemployment = (facts["structural_importance"].set_index("feature")
                             .loc["unemp_rate_15_74_lag1", "rmse_increase"])
    left_out_unemployment = facts["rmse_without_unemployment"] - facts["structural_rmse"]
    digital_importance = facts["importance_by_group"].get("digital adoption", 0)
    largest = data["largest_errors"]
    largest = largest.reindex(largest["residual"].abs().sort_values(ascending=False).index).head(3)
    importance2 = data["importance2"]
    importance2_rank = importance2[importance2["specification"] == "structural"].set_index("feature")["rank"]
    mean_residual = data["predictions"].groupby("geo")["preferred_residual"].mean()
    forecast = data["forecast"].dropna(subset=["predicted_2026"])
    change = forecast["predicted_change_from_2025"].dropna()
    margin = (f"{100 * (info['band_low_factor'] - 1):+.0f}% to {100 * (info['band_high_factor'] - 1):+.0f}%")
    return [
        {"stem": "fig_01_target_distribution", "title": "The youth unemployment rate: distribution and by year",
         "shows": "Left: how many region-years have which rate. Right: the rates per year as boxplots.",
         "made": f"From the dataset (`panel_stage1.csv`): all {len(panel):,} youth unemployment rates of "
                 f"{by_year.index[0]}-{by_year.index[-1]}. Left a histogram of all of them, right one boxplot per "
                 "year. Nothing is modelled here; it is the data as published.",
         "numbers": "Table 12 (per year) and Table 13 (mean, median, minimum and maximum).",
         "see": f"The rate is skewed to the right: mean {target.mean():.1f}%, median {target.median():.1f}%, and "
                f"{descriptives['share_above_very_high_rate_pct']:.0f}% of region-years above "
                f"{descriptives['very_high_rate_pct']:.0f}%. The median fell from {by_year.iloc[0]:.1f}% in "
                f"{by_year.index[0]} to {by_year.iloc[-1]:.1f}% in {by_year.index[-1]}, with a rise in the COVID years. "
                f"Fewer regions have a published rate in {thinnest_year} ({regions_per_year[thinnest_year]} against "
                f"{regions_per_year[thinnest_year - 1]} the year before), so part of that rise is a change in which "
                "regions are counted.",
         "means": "Most regions have a moderate rate and a minority a very high one. A model can be right on average "
                  "and still miss these high cases, which are the ones the policymaker cares about. That is the "
                  "reason for a measure that counts large misses more (RMSE).",
         "use": "Report part 4 (descriptive analysis), main text. Deck slide 4. Say that the high values are real "
                "and are the cases where an error costs most."},
        {"stem": "fig_02_map_youth_unemployment_2025", "title": f"Map of the youth unemployment rate in {map_year}",
         "shows": f"The rate of every region in {map_year}; hatched regions have no published rate.",
         "made": f"From the cleaned table (`region_year_indicators.csv`): the published rate of {map_year} for each "
                 "region, coloured on Eurostat's official map of the regions. The small boxes under the map are the "
                 "overseas regions and the cities of Ceuta and Melilla.",
         "numbers": f"The column `{TARGET_COLUMN}` for {map_year} in `region_year_indicators.csv`. The {map_year} "
                    "medians per country are in the caption of this figure in `captions.md`; Table 11 has the mean "
                    "per country over all years.",
         "see": f"{len(latest)} of {len(data['lookup'])} regions have a published rate. Highest: "
                + join_names([f"{row.region_name} ({getattr(row, TARGET_COLUMN):.0f}%)" for row in highest.itertuples()])
                + f"; lowest: {lowest['region_name']} ({lowest[TARGET_COLUMN]:.1f}%). {len(high_regions)} regions are at "
                  "20% or more: "
                + ", ".join(f"{count} in {country}" for country, count in high_by_country.head(4).items())
                + ("; the rest elsewhere." if len(high_by_country) > 4 else "."),
         "means": "Youth unemployment differs strongly between regions, also inside one country: the gap between the "
                  "highest and the lowest region is "
                  + join_names([f"{gap:.0f} points in {EU27_COUNTRY_NAMES[country]}" for country, gap in widest_gap.items()])
                  + ". That is why a prediction per region, and not per country, helps to direct money.",
         "use": "Deck slide 2, to show the problem. Report: appendix, or part 2 if there is room."},
        {"stem": "fig_03_correlation_heatmap", "title": "Correlations between the indicators and the target",
         "shows": "How strongly each indicator moves with the youth unemployment rate and with the other indicators.",
         "made": f"From the dataset: the correlation (between -1 and +1) of every pair of columns: the rate, last "
                 f"year's rate and the {len(STRUCTURAL_FEATURES)} indicators of the year before, over the "
                 f"{len(panel):,} rows. Only the lower half is drawn. Dark red means two columns rise together, dark "
                 "blue that one rises when the other falls. Numbers are printed in the first column (each "
                 "indicator with the rate) and for pairs at 0.80 or more.",
         "numbers": "Table 15 (each indicator with the rate) and Table 16 (the pairs at 0.80 or more).",
         "see": f"Strongest with the target: total unemployment rate ({correlations['unemp_rate_15_74_lag1']:+.2f}) "
                f"and employment rate ({correlations['employment_rate_20_64_lag1']:+.2f}); the digital indicators lie "
                f"between {digital.min():+.2f} and {digital.max():+.2f}. {len(data['high_pairs'])} pairs of indicators "
                "correlate at 0.80 or more (not counting last year's youth rate), so the indicators overlap strongly.",
         "means": "Last year's labour market says most about this year's youth unemployment. Regions with more "
                  "digital adoption have lower youth unemployment, but the digital indicators also move with each "
                  "other and with income, so they largely tell the same story and their separate contributions "
                  "cannot be told apart.",
         "use": "Report appendix; quote the three numbers in part 4. It explains why we do not read single "
                "regression coefficients as separate effects."},
        {"stem": "fig_04_ai_oja_vs_youth_unemployment", "title": "AI adoption and ICT job ads against youth unemployment",
         "shows": f"Each point is a region in {STAGE2_TEST_YEAR}: enterprise AI adoption (left) and the share of online "
                  "job ads for ICT specialists (right) of the year before, against the youth unemployment rate.",
         "made": f"From the second dataset (`panel_stage2.csv`): its {len(stage2_latest)} rows of {STAGE2_TEST_YEAR}. "
                 f"The two indicators of {STAGE2_TEST_YEAR - 1} are on the horizontal axis, the rate of "
                 f"{STAGE2_TEST_YEAR} on the vertical one. A filled marker is a region with its own AI adoption "
                 "figure, a hollow one repeats the figure of its country or of a larger area.",
         "numbers": "The columns `ai_ent_share_lag1`, `oja_ict_specialist_share_lag1` and "
                    f"`{TARGET_COLUMN}` of `panel_stage2.csv`; the correlations are also in `captions.md`.",
         "see": f"Both relations are weak (correlation {ai_correlation:+.2f} and {job_ad_correlation:+.2f} on these "
                f"{len(stage2_latest)} rows of {STAGE2_TEST_YEAR}). Only "
                f"{regional_ai} of {len(stage2_latest)} regions have their own AI adoption figure; the others repeat "
                "the figure of their country, which is why they form vertical lines.",
         "means": "Regions with more enterprises using AI tend to have somewhat lower youth unemployment, but the "
                  "link is weak, and for most countries the figure can only tell countries apart, not regions.",
         "use": "Report appendix; optional on deck slide 8. It shows why the AI adoption test is weak."},
        {"stem": "fig_05_feature_boxplots", "title": "Outlier check of every variable",
         "shows": "A boxplot of the target and of every indicator, on one scale; points outside the whiskers "
                  "(1.5 x IQR) are in orange.",
         "made": "From the dataset: one boxplot per column. Every column is first put on the same scale "
                 "(standardised), so that all boxes fit on one axis. The whiskers end at 1.5 times the interquartile "
                 "range, the rule of the course (session 3).",
         "numbers": "Table 14 (the limits and the number of values outside them, per variable).",
         "see": f"The target has {int(target_outliers['n_above'])} values above the upper limit of "
                f"{target_outliers['upper_fence']:.1f}%. They are real high rates, not errors, so nothing was removed.",
         "means": "The extreme values are regions with very high youth unemployment, which is what the project is "
                  "about. Removing them would remove the cases that matter most.",
         "use": "Report appendix; one sentence in part 4 on how outliers were handled."},
        {"stem": "fig_06_stage1_model_comparison", "title": "Test error of the five models",
         "shows": "The test error (RMSE) of each model in both versions; the vertical line is 'same as last year'.",
         "made": f"Each model was fitted on the {fit_rows:,} rows of {facts['fit_years']} and then predicted the "
                 f"{stage1['test_rows']} rows of {TEST_SPAN}. A bar is the RMSE of those predictions. Two bars per "
                 "model: without and with last year's youth rate.",
         "numbers": "Table 17, column `test_rmse`.",
         "see": f"'Same as last year' is off by {facts['persistence_rmse']:.2f} points. {better} of the "
                f"{len(MODEL_KEYS) * 2} model versions do better, {significant} of them significantly; the best is "
                f"the random forest with {facts['model_rmse']:.2f}.",
         "means": "'Same as last year' is hard to beat, because the rate of a region changes little from one year "
                  "to the next. A model earns its place only by the part it predicts better than that.",
         "use": "Report part 5, main text (or use the results table of 5.2 instead). Deck slide 6."},
        {"stem": "fig_07_stage1_ols_diagnostics", "title": "Checks of the linear regression",
         "shows": "Left: residuals against fitted values. Right: Q-Q plot of the residuals.",
         "made": f"From the linear regression without last year's youth rate, fitted on the {fit_rows:,} rows of "
                 f"{facts['fit_years']}. A residual is the actual rate minus the rate the regression gives for the "
                 "same row. These are the two plots the course uses to check the assumptions (session 4).",
         "numbers": "Table 19 (the test results are in its last columns) and Table 20 (VIF).",
         "see": "The assumptions are not met: the spread of the residuals is not constant (Breusch-Pagan p "
                f"{p_value_text(ols['breusch_pagan_p'])}), the residuals are not normal (Shapiro-Wilk p "
                f"{p_value_text(ols['shapiro_wilk_p'])}) and consecutive years are correlated (Durbin-Watson "
                f"{ols['durbin_watson']:.2f}). {vif_high} coefficients have a VIF above {VIF_THRESHOLD:.0f}.",
         "means": "The regression can still be used to predict. Its usual p-values cannot be trusted, which is why "
                  "Table 19 uses corrected standard errors; and because the indicators overlap (VIF), a single "
                  "coefficient still cannot be read on its own. That is why we answer the research question with "
                  "the groups of indicators (5.1) and not with regression coefficients.",
         "use": "Report appendix. One sentence in part 5: the regression is kept for comparison, its standard "
                "errors are corrected for the unequal spread and for repeated regions, and single coefficients are "
                "not interpreted."},
        {"stem": "fig_08_stage1_decision_tree", "title": "The decision tree",
         "shows": "The tree of the version without last year's youth rate: each box is a split or a predicted rate.",
         "made": f"The decision tree fitted on the {fit_rows:,} rows of {facts['fit_years']}. Its size was chosen on "
                 f"the {STAGE1_VALIDATION_YEAR} validation year. Read it from the top: each box asks a yes/no "
                 "question about one indicator, and the box at the end of a path gives the predicted rate.",
         "numbers": "Table 18 (the chosen settings) and Table 17 (its error).",
         "see": f"The tree is small (at most {tree_settings['max_depth']} questions deep, at least "
                f"{tree_settings['min_samples_leaf']} rows in every end box) and easy to read, but less accurate: test "
                f"RMSE {tree_rmse:.2f} against {facts['persistence_rmse']:.2f} for 'same as last year'.",
         "means": "A few questions about last year's unemployment and employment already sort regions into low and "
                  "high, but one small tree gives only a handful of different predictions, which is too coarse. "
                  "A forest averages many such trees.",
         "use": "Report appendix; optional on deck slide 5 to explain what a tree does."},
        {"stem": "fig_09_stage1_permutation_importance", "title": "Which indicators the model relies on",
         "shows": "Two panels: the model without (left) and with (right) last year's youth rate. Each bar is how "
                  "much the test error rises when one indicator is shuffled: the longer the bar, the more the model "
                  "needs it. The twelve most important indicators are shown.",
         "made": f"For the random forest in both versions, on the {stage1['test_rows']} test rows: the values of one "
                 "indicator are shuffled between the rows, so that it no longer says anything about its region, and "
                 f"the error is measured again. This is repeated {PERMUTATION_REPEATS} times per indicator; the bar is "
                 "the average rise.",
         "numbers": "Table 22.",
         "see": "Left panel (without last year's youth rate), the top three: "
                + join_names([f"{in_sentence(row.label)} (+{row.rmse_increase:.2f})"
                              for row in top_importance.itertuples()])
                + ". Right panel (the preferred model, with last year's youth rate): "
                + join_names([f"{in_sentence(row.label)} (+{row.rmse_increase:.2f})"
                              for row in top_with_lag.itertuples()])
                + ". The rises of the left panel added up by group, as shares of their sum (from Table 22, not "
                  "drawn in the figure): " + shares_text(facts["importance_by_group"])
                + f". The ranking has {len(importance_rank)} entries: the {len(STRUCTURAL_FEATURES)} indicators, the "
                  "year, the COVID mark and the country.",
         "means": "The prediction rests on last year's labour market. Digital adoption carries about "
                  f"{digital_importance:.0f}% of the importance: not because it is unrelated to youth unemployment "
                  "(on its own it does predict, see 5.1), but because it adds almost nothing once unemployment and "
                  "employment are known. Shuffling is not the same as leaving out: shuffled, the total unemployment "
                  f"rate costs {shuffled_unemployment:.2f} points, because the model is misled by wrong values; left "
                  f"out altogether it costs {left_out_unemployment:.2f} (5.6), because the model then leans on the "
                  "indicators that overlap with it.",
         "use": "It supports the answer of 5.1. Deck slide 7; report appendix, or main text if there is room."},
        {"stem": "fig_10_stage1_partial_dependence", "title": "How the prediction reacts to GDP and education",
         "shows": "The average prediction when only GDP per inhabitant (left) or tertiary education (right) changes.",
         "made": f"For both versions of the forest (two lines), on the {fit_rows:,} rows of {facts['fit_years']}: the "
                 "value of one indicator is changed step by step, from low to high, for all rows at once, while "
                 "every other indicator keeps its own value, and the average prediction is drawn at each step. "
                 "Right panel: the share with tertiary education among those aged 25-64.",
         "numbers": "How far each line moves from its lowest to its highest point is given in the caption of this "
                    "figure in `outputs/figures/captions.md`; the importance ranks are in Table 22.",
         "see": "Both lines are almost flat. The vertical axis is drawn as wide as the model's typical error "
                f"({facts['model_rmse']:.1f} points above and below the average prediction), and the lines move over a "
                "small part of it. In the importance ranking of the forest without last year's youth rate, GDP per "
                f"inhabitant is number {int(importance_rank['log_gdp_pps_per_inhabitant_lag1'])} of "
                f"{len(importance_rank)} and tertiary education 25-64 number "
                f"{int(importance_rank['tertiary_attainment_25_64_lag1'])}.",
         "means": "Once the labour-market indicators are known, a richer or better educated region is not predicted "
                  "to have a noticeably different rate. It shows how the model uses the indicator, not what would "
                  "happen if a region became richer.",
         "use": "Report appendix. It supports the sentence that income and education add little once the "
                "labour-market indicators are known."},
        {"stem": "fig_11_stage1_predicted_vs_actual", "title": "Predicted against actual rates on the test years",
         "shows": f"Each point is a region-year of {TEST_SPAN}; on the line the prediction is exact, above the line "
                  "the model predicted too low.",
         "made": f"The {stage1['test_rows']} test rows: the prediction of the preferred model on the horizontal axis, "
                 "the rate that was actually published on the vertical one.",
         "numbers": "Table 28 (every prediction), Table 23 (too low or too high) and Table 26 (the largest errors).",
         "see": f"Typical error {facts['model_rmse']:.2f} points; on average "
                f"{average_error_text(errors['mean_error_bias'])}. Largest errors: "
                + join_names([f"{row.region} ({row.geo}) {row.year}, predicted {abs(row.residual):.1f} points too "
                              f"{'low' if row.residual > 0 else 'high'}" for row in largest.itertuples()])
                + ". The figure labels the points with these region codes.",
         "means": "For most regions the prediction is close to what happened. "
                  f"{int(data['largest_errors']['possible_reasons'].str.contains('rate moved').sum())} of the ten "
                  "largest misses are region-years in which the published rate itself rose or fell by "
                  f"{LARGE_ERROR_THRESHOLD:.0f} points or more in one year, and "
                  f"{int(data['largest_errors']['possible_reasons'].str.contains('small population').sum())} are in "
                  "regions with a small population.",
         "use": "Report part 5, main text, for the discussion of prediction errors. Deck slide 7."},
        {"stem": "fig_12_stage2_with_vs_without_ai", "title": "Does adding AI adoption and ICT job ads help?",
         "shows": f"The test error of each model in {STAGE2_TEST_YEAR} without (hollow) and with (filled) the two "
                  "indicators.",
         "made": f"On the second dataset: each model was fitted on the {stage2['train_rows']} rows of "
                 f"{STAGE2_TRAIN_YEAR} and tested on the {stage2['test_rows']} rows of {STAGE2_TEST_YEAR}, once "
                 "without and once with the two indicators, on exactly the same rows.",
         "numbers": "Table 29.",
         "see": f"The markers almost coincide: lower in {effect['test_rmse_lower']}, unchanged in "
                f"{effect['test_rmse_unchanged']}, higher in {effect['test_rmse_higher']} of {effect['combinations']} "
                f"model versions; median change {effect['median_change_test_rmse']:+.3f} points; a significant "
                f"improvement in {effect['significant_improvements']}."
                + (" The one visible rise is the decision tree, whose settings changed; it does not use the two "
                   "indicators." if stage2.get("largest_increase_note") else ""),
         "means": "The two indicators add nothing to the prediction (5.4 explains what that does and does not "
                  "say).",
         "use": "Deck slide 8; report appendix, with one paragraph in part 5."},
        {"stem": "fig_13_stage2_partial_dependence_ai_oja",
         "title": "How the prediction reacts to AI adoption and ICT job ads",
         "shows": "The average prediction when only AI adoption (left) or the ICT job-ad share (right) changes.",
         "made": f"The same method as Figure 10, on the {stage2['sample_rows']} rows of the second dataset, for the "
                 "forest that includes the two indicators, in both versions (two lines).",
         "numbers": "How far each line moves is given in the caption of this figure in "
                    "`outputs/figures/captions.md`; the importance ranks are in Table 31.",
         "see": "Both lines are almost flat. In the importance ranking of the forest without last year's youth rate, "
                f"AI adoption is number {int(importance2_rank['ai_ent_share_lag1'])} of {len(importance2_rank)} and "
                f"the ICT job-ad share number {int(importance2_rank['oja_ict_specialist_share_lag1'])}. (The "
                f"{len(importance2_rank)} are the {len(STRUCTURAL_FEATURES)} indicators, the country, the two added "
                "indicators and the level of the AI adoption figure; year and COVID mark do not vary within one "
                "training year.)",
         "means": "The model's prediction hardly moves when AI adoption changes: it does not use the indicator.",
         "use": "Report appendix."},
        {"stem": "fig_14_map_stage1_test_residuals", "title": "Map of the model's errors",
         "shows": "Per region, actual minus predicted rate on the test years: red = predicted too low, blue = too high.",
         "made": f"For each of the {test_regions} regions in the test rows: the actual rate minus the prediction of the "
                 f"preferred model, averaged over {TEST_SPAN}, coloured on the map of the regions.",
         "numbers": "Table 28 (column `preferred_residual`); per country in Table 24.",
         "see": f"{int((mean_residual > 1).sum())} regions were predicted more than 1 point too low and "
                f"{int((mean_residual < -1).sum())} more than 1 point too high; "
                f"{int((mean_residual.abs() <= 1).sum())} are within 1 point.",
         "means": "The errors are not spread evenly: more regions were predicted too low than too high. Too low is "
                  "the direction that matters for the policymaker, because a region in trouble is then missed.",
         "use": "Report appendix; optional on deck slide 7 instead of Figure 11."},
        {"stem": "fig_15_map_prediction_2026", "title": "The 2026 prediction",
         "shows": "The predicted youth unemployment rate of 2026 per region; hatched regions have no prediction.",
         "made": f"A second forest of the same kind as the preferred model (5.5), fitted on the "
                 f"{stage2['sample_rows']} rows of {STAGE2_TRAIN_YEAR} and {STAGE2_TEST_YEAR} and then given the "
                 f"indicators of {STAGE2_TEST_YEAR} (`panel_stage2_forecast_2026.csv`). The colours are the predicted "
                 "rates.",
         "numbers": "Table 34, columns `predicted_2026`, `interval_low` and `interval_high`.",
         "see": f"{info['regions']} regions, mean {info['mean']:.1f}%. Highest: "
                + join_names([f"{row.region_name} ({row.predicted_2026:.0f}%)" for row in forecast.head(3).itertuples()])
                + f". Every prediction has a margin of about {margin} of the predicted rate, built to contain four actual "
                  f"rates out of five. {info['structural_fallback_regions']} predictions are for regions without a "
                  "published 2025 rate and come from the model without last year's youth rate.",
         "means": "This is what the policymaker gets a year ahead: which regions are expected to have the highest "
                  "youth unemployment. Neighbouring colours often differ by less than the margin, so the map is for "
                  "ranking regions, not for exact numbers.",
         "use": "This is the output for the policymaker. Report part 6, main text. Deck slide 9."},
        {"stem": "fig_16_maps_observed_2025_predicted_2026", "title": "Observed 2025, predicted 2026 and the change",
         "shows": "Three maps side by side: the first two share a colour scale, the third shows the predicted change.",
         "made": f"Left the published rates of {STAGE2_TEST_YEAR}, in the middle the prediction for 2026 in the same "
                 f"colours, right the difference between the two for the {info['regions_with_observed_rate']} regions "
                 f"that have a {STAGE2_TEST_YEAR} rate.",
         "numbers": "Table 34, columns `observed_2025`, `predicted_2026` and `predicted_change_from_2025`.",
         "see": f"The geography barely changes: mean predicted change {change.mean():+.2f} points; "
                f"{int((change > 0.5).sum())} regions are predicted to rise by more than 0.5 points and "
                f"{int((change < -0.5).sum())} to fall by more than 0.5.",
         "means": "The model expects little change overall and pulls unusually high and unusually low rates back "
                  "towards normal values. A predicted fall in a small region with a very high rate reflects that "
                  "smoothing, not specific news about the region.",
         "use": "Alternative for deck slide 9; report appendix. It is too wide for the main text."},
    ]


def write_figures(add, data: dict, facts: dict) -> None:
    """Section 6: every figure with its picture and six short notes."""
    add("\n## 6. The figures: how each was made and how to use it\n")
    add("All figures are PNG files in `outputs/figures/`; each has a longer description in "
        "`outputs/figures/captions.md`. Figures 1 to 5 describe the data (script 3), 6 to 11 the main models "
        "(script 4), 12 and 13 the test of AI adoption (script 5), 14 to 16 are the maps (script 6). For every "
        "figure: what it shows, how it was made and from which data, where its numbers can be looked up, what we "
        "see, what that means, and where to use it. In the report, give every figure a number, a caption and one "
        "sentence on what it shows.\n")
    number = 0
    for note in figure_notes(data, facts):
        if not (FIGURES_DIR / f"{note['stem']}.png").exists():
            continue
        number += 1
        add(f"### Figure {number}. {note['title']}\n")
        add(f"![Figure {number}](figures/{note['stem']}.png)\n")
        add(f"- **What it shows.** {note['shows']}")
        add(f"- **How it was made.** {note['made']}")
        add(f"- **Where the numbers are.** {note['numbers']}")
        add(f"- **What we see.** {note['see']}")
        add(f"- **What it means.** {note['means']}")
        add(f"- **How to use it.** {note['use']}")
        add("")


# --------------------------------------------------------------------------- #
# Sections 7 to 10: from this guide to the report and the deck
# --------------------------------------------------------------------------- #
def brief_quote(add, part: str) -> None:
    """The words of the project brief for one part, as a quotation."""
    add(f"> The brief asks: \"{BRIEF[part]}\"\n")


def write_report_plan(add, data: dict, facts: dict) -> None:
    """Section 7: what to write in each part of the report, in the order of the project brief, and the deck."""
    panel, downloads, lookup = data["panel"], data["downloads"], data["lookup"]
    panel_summary, stage1, stage2 = data["panel_summary"], data["stage1"], data["stage2"]
    missing, gaps = panel_summary["target_missing"]["stage 1"], panel_summary["feature_gaps"]["stage 1"]
    info, effect, errors = facts["forecast"], facts["effect"], facts["model_errors"]
    left_out = int((data["missing_rule"]["fails_30pct_rule"] == "yes").sum())
    target_outliers = data["outliers"].set_index("variable").loc[TARGET_COLUMN]
    by_year = panel.groupby("year")[TARGET_COLUMN].median()
    correlations = data["correlations"].set_index("feature")["pearson_r"]
    digital = data["correlations"][data["correlations"]["group"] == "digital"]["pearson_r"]
    ict_regional = data["granularity"].loc[("stage 1", "hh_internet_access_lag1"), "NUTS2_pct"]
    ai_regional = stage2["ai_granularity_share_pct"].get("NUTS2", 0)
    add("\n## 7. What to write in the report, part by part\n")
    add("The brief asks for a report of at most 5 pages (appendices and references do not count) with the access "
        "link to the dataset at the beginning, the code with comments, and a deck of at most 10 slides. Part B is "
        "worth 25 points. Below, for each part of the brief: its words, what to write (with the numbers), what to "
        "show, and what the course calls it. The lengths roughly follow the points and leave a little room for "
        "the first lines and the headings.\n")
    add("| Part of the brief | Points | Length | Where it is in this guide | Show in the main text |")
    add("|---|---:|---|---|---|")
    add("| First lines: title and dataset access link | - | 3 lines | Below | - |")
    add("| 1 and 2. Data selection and data description | 3 | 0.7 page | Sections 3, 4 and 8 | Concise data dictionary |")
    add("| 3. Objective and predictive question | 3 | 0.5 page | Below | - |")
    add("| 4. Data preparation and descriptive analysis | 5 | 1.1 pages | Sections 3.2 to 3.5, Figures 1 to 5 | Figure 1 |")
    add("| 5. Predictive modelling and performance | 8 | 1.8 pages | Sections 2.1 and 5.2 to 5.6, Figures 6 to 14 "
        "| Results table of 5.2, Figure 11 |")
    add("| 6. Insights, conclusions, recommendations | 3 | 0.8 page | Sections 1, 5.1, 5.5, 5.7 and 8 | The table of "
        "5.1; Figure 15 if there is room |")
    add("| Presentation deck | 3 | 10 slides | Below | - |")
    add("| References and appendix | - | not counted | Below | Everything else |")
    add("")
    add("**The first lines of the report**\n")
    add("> The brief asks: \"Please include access link to the dataset at the beginning of the project report.\"\n")
    add(f"- Title, for example: *{SUGGESTED_TITLE}* (the brief asks for a short title that describes the dataset; it "
        "also has to be entered in the course's project list).")
    add("- **Dataset access link:** ______________________________ (left blank; to be filled in by the team).")
    add("- The link has to open the exact files we analysed (the brief: \"you must give us access to the exact data "
        "used in your analysis\"): the folder `data/` with the raw tables and the two datasets, in a place the "
        "graders can reach.")
    add("- The data come from the Eurostat open database, https://ec.europa.eu/eurostat/data/database. That address "
        "is the source of the data, not the dataset link.")

    add("\n**Parts 1 and 2 of the brief: the dataset** (3 points, about 0.7 page)\n")
    brief_quote(add, "selection")
    brief_quote(add, "description")
    add("What to write:\n")
    add(f"1. **Where the data come from.** Official statistics of Eurostat, {len(downloads)} tables downloaded on "
        f"{join_names(sorted(set(downloads['pull_date'].astype(str))))}, of which "
        f"{model_tables_used(data['dictionary'])} are used; the exact files are handed in with the code (sections "
        "3.1 and 3.2).")
    add(f"2. **What one row is** (the brief's 'unit of observation'). One EU region (NUTS 2 level) in one year: "
        f"{len(panel):,} rows, {panel['geo'].nunique()} regions in {lookup['country'].nunique()} countries, "
        f"{panel['year'].min()}-{panel['year'].max()} (sections 3.1 and 4.1).")
    add("3. **The target variable.** The youth unemployment rate: the unemployed aged 15-29 as a percentage of the "
        "labour force of that age, in that region and year.")
    add(f"4. **The main variables.** {len(STRUCTURAL_FEATURES)} indicators of the year before in four groups (digital "
        f"adoption {len(DIGITAL_FEATURES)}, economy and labour market {len(ECONOMIC_FEATURES)}, demography "
        f"{len(DEMOGRAPHIC_FEATURES)}, education {len(EDUCATION_FEATURES)}), plus country and year; in the second "
        "dataset also enterprise AI adoption and the share of ICT job ads. Paste the concise data dictionary of "
        "section 4.2.")
    add(f"5. **Why this dataset is rich enough.** It had to be built from {len(downloads)} Eurostat tables "
        f"({int(downloads['observations'].sum()):,} values) published at three territorial levels, with "
        f"{len(data['code_changes'])} regions whose codes or borders changed and with gaps: of "
        f"{missing['grid_region_years']:,} possible rows, {stage1['sample_rows']:,} could be used. Ten years of "
        "data allow a test on later years.")
    add("6. **Stakeholder and decision.** One sentence here, the rest in part 3: policymakers who decide where "
        "youth employment funding goes.")
    add("7. **Limitations and potential biases.** Four or five from section 8, each with its number. Name the two "
        f"biases: regions with low youth unemployment are under-represented ({missing['missing']} of "
        f"{missing['grid_region_years']:,} region-years have no published rate), and AI adoption covers only "
        "enterprises with 10 or more employees.")
    add("8. **Existing analyses consulted.** The brief requires them; list them in the references (below).")
    add("\nWhat to show: the concise data dictionary by group (section 4.2); the full one in the appendix. Limits "
        "of the data go here (part 2), limits of the analysis in part 6, so that none is written twice.")
    add("\nWords of the course: data dictionary (session 2); data quality and bias (sessions 1 and 3).")

    add("\n**Part 3 of the brief: objective and predictive question** (3 points, about 0.5 page)\n")
    brief_quote(add, "objective")
    add("What to write:\n")
    add("1. **Objective.** Youth employment funding (European Social Fund Plus, Youth Guarantee) should reach the "
        "regions where young people have the hardest time finding work.")
    add("2. **Stakeholder.** Regional and national policymakers who allocate that funding and plan training "
        "programmes.")
    add(f"3. **Research question (our wording).** {RESEARCH_QUESTION}")
    add(f"4. **The one focused predictive question** (the brief asks for exactly one). {PREDICTIVE_QUESTION} It is "
        "the research question made testable: what is predicted (the rate of year t), from what (the indicators of "
        "year t-1) and how the contribution of AI adoption is measured (the same models with and without it). "
        "'Digital labour demand' is the share of online job ads for ICT specialists. In the report, give the "
        "research question as the topic and this as the one predictive question; the comparison with and without "
        "AI adoption is its built-in test. Say also that demography, country and year are used as background "
        "predictors, although the question does not name them.")
    add("5. **What we predict.** The youth unemployment rate of each region one year ahead.")
    add("6. **How the prediction is used and why it is useful.** Official regional figures arrive after the year "
        "has ended; a prediction one year ahead shows where to direct money and training before the official "
        "figure exists.")
    add("7. **Consequences of errors.** Predicting too low means a region in trouble is missed; predicting too "
        "high moves money away from other regions. This is why we use RMSE, which counts large misses more, and "
        "why we report in which direction the model errs (section 5.3).")
    add("\nWords of the course: predictive analytics; business understanding, the first step of CRISP-DM (session 1).")

    add("\n**Part 4 of the brief: data preparation and descriptive analysis** (5 points, about 1.1 pages)\n")
    brief_quote(add, "preparation")
    add("What to write:\n")
    add("1. **The main steps, in order** (section 3.5): download with fixed filters; keep the EU regions; one list "
        "of region codes; figures of larger areas; missing values; outliers; the year-before rule; country and "
        "year. Three or four sentences are enough, with a reference to the appendix.")
    add(f"2. **Missing values, the issue the brief names.** Say why they are missing and what we did. The rate: "
        f"{missing['missing']} of {missing['grid_region_years']:,} region-years have none, "
        f"{missing['missing_withheld_low_reliability']} because Eurostat withheld a small, uncertain estimate; that "
        "is not missing at random (MNAR in the course's words). The rate is what we predict, so it cannot be "
        "filled in and these rows were removed. The course notes that removing rows works well only when values "
        "are missing completely at random, so say what it costs here: regions with low youth unemployment are "
        f"under-represented (section 8). The indicators: {left_out} left out for more than "
        f"{MISSING_SHARE_LIMIT_PCT:.0f}% missing; {gaps['imputed_cells_pct']:.1f}% of the remaining values filled in "
        f"by a fixed rule and marked. {gaps['withheld_pct_of_imputed']:.0f}% of those gaps are small estimates "
        "Eurostat withheld (MNAR again); the rest are figures a country did not publish for a year, publishes "
        "only every second year or only for larger areas (MAR: it depends on country and year, which we "
        "observe). The result is the same without "
        "the filling (section 3.4).")
    add(f"3. **Duplicates and outliers.** No duplicate rows. {int(target_outliers['n_above'])} rates lie above the "
        "boxplot limit (1.5 x IQR); they are real and were kept; three variables are taken in logs.")
    add("4. **No figure of the same year as the rate.** Every indicator is from the year before, so the model has "
        "no information that would not exist at the moment of predicting.")
    add(f"5. **The descriptive results that matter, each with what it shows.** (a) The rate is skewed: mean "
        f"{panel[TARGET_COLUMN].mean():.1f}%, median {panel[TARGET_COLUMN].median():.1f}%, falling from a median of "
        f"{by_year.iloc[0]:.1f}% in {by_year.index[0]} to {by_year.iloc[-1]:.1f}% in {by_year.index[-1]} (Figure 1): "
        "the high rates are real and are the costly cases. (b) The indicators most closely tied to the rate are "
        f"last year's total unemployment rate ({correlations['unemp_rate_15_74_lag1']:+.2f}) and employment rate "
        f"({correlations['employment_rate_20_64_lag1']:+.2f}); the digital indicators lie between {digital.min():+.2f} "
        f"and {digital.max():+.2f} (Figure 3). (c) {len(data['high_pairs'])} pairs of indicators correlate at 0.80 or "
        "more: the indicators overlap, which is why single regression coefficients are not interpreted. (d) Not "
        f"every figure is regional: the internet figures are regional for {ict_regional:.0f}% of the rows, "
        f"enterprise AI adoption for {ai_regional:.0f}% (section 3.3).")
    add("\nWhat to show: Figure 1 in the main text. If there is room, the table of rows kept (section 3.2). "
        "Figures 2 to 5 and Tables 5, 9, 10 and 13 in the appendix. The appendix does not need every table: one "
        "that the text never refers to can stay out.")
    add("\nWords of the course: MCAR, MAR and MNAR, removing rows and filling in (imputation), duplicates, boxplot "
        "and IQR (session 3); data leakage (session 1).")

    add("\n**Part 5 of the brief: predictive modelling and performance** (8 points, about 1.8 pages)\n")
    brief_quote(add, "modelling")
    add("What to write:\n")
    add("1. **The models and why each** (section 5.2): two baselines and five models, each in two versions (without "
        "and with last year's youth rate). One reason per model.")
    add(f"2. **Training and evaluation strategy.** Split by time. Settings were chosen with {TRAIN_SPAN} "
        f"({stage1['train_rows']:,} rows) for fitting and {STAGE1_VALIDATION_YEAR} ({stage1['validation_rows']} rows) "
        f"for comparing (the LASSO penalty by cross-validation on {TRAIN_SPAN}). Every model was then fitted "
        f"again on {facts['fit_years']} ({stage1['train_rows'] + stage1['validation_rows']:,} rows) and tested once "
        f"on {TEST_SPAN} ({stage1['test_rows']} rows). By time and not at random, because the task is to predict "
        "the next year. In addition, 5-fold cross-validation with whole regions held out (section 2.1, steps 8 "
        "to 11).")
    add("3. **Performance measures and why.** RMSE as the main measure (same unit as the rate, large misses count "
        "more), MAE and R squared next to it.")
    add(f"4. **The comparison.** The results table of section 5.2. 'Same as last year' is off by "
        f"{facts['persistence_rmse']:.2f} points; the best model, the {facts['model_name']}, by "
        f"{facts['model_rmse']:.2f} ({percent_change(facts['model_rmse'], facts['persistence_rmse'])}; "
        f"{significance_word(facts['gain_all']['ci95_high'])}).")
    add(f"5. **Important prediction errors** (section 5.3). The model predicts "
        f"{average_error_text(errors['mean_error_bias'])} on average; at a fixed line it finds "
        f"{errors['recall_pct']:.0f}% of the high-need region-years; the errors are largest in poorer regions and "
        "where the published rate itself jumps.")
    add("6. **The preferred model and why it is the most appropriate** (section 5.2, 'Why this one').")
    add(f"7. **The test of AI adoption** (section 5.4). Adding AI adoption and ICT job ads lowers the error in "
        f"{effect['test_rmse_lower']} of {effect['combinations']} model versions and never significantly; say why "
        "the test is weak.")
    add("8. **One sentence each** on the regression assumptions (not met, so coefficients are not interpreted; "
        "Figure 7) and on the checks (section 5.6).")
    add("\nWhat to show: the results table of section 5.2 and Figure 11 (or Figure 6) in the main text. Figures 7 "
        "to 10 and 12 to 14 and Tables 17 to 33 in the appendix.")
    add("\nWords of the course: overfitting, training, validation and test data, k-fold cross-validation, LASSO, "
        "MAE and RMSE, recall and precision (session 5); regression assumptions, VIF and the decision tree "
        "(session 4, which shows the tree for classification; ours predicts a number). Not in the course, so "
        "give each one a sentence from section 9 where the report uses it: random forest, gradient boosting, "
        "cross-validation with whole regions held out, the check by redrawing regions (bootstrap), standard errors "
        "clustered by region, importance by shuffling, partial dependence, and the margin of the 2026 prediction.")

    add("\n**Part 6 of the brief: insights, conclusions and recommendations** (3 points, about 0.8 page)\n")
    brief_quote(add, "insights")
    add("What to write:\n")
    add("1. **The main results.** The answer to the research question in three steps (section 1, table in 5.1). "
        "For how the levels of a group predict, quote the number for regions not seen (5.1 explains why).")
    interval = facts["structural_interval"]
    add(f"2. **Whether the goal was achieved.** Predicting one year ahead: yes, with a caveat. From the indicators "
        f"of the year before alone the model is off by {facts['structural_rmse']:.2f} points against "
        f"{facts['persistence_rmse']:.2f} for 'same as last year' "
        f"({significance_word(interval['rmse_minus_persistence_ci95_high'])}); with last year's youth rate added, "
        f"{facts['model_rmse']:.2f} ({significance_word(facts['gain_all']['ci95_high'])}). Improving the prediction "
        "with AI adoption: no (section 5.1, last points).")
    add("3. **The 2026 prediction** (section 5.5). Two sentences: it comes from a forest refitted on "
        f"{STAGE2_TRAIN_YEAR} and {STAGE2_TEST_YEAR}; every number has a margin; it is a ranking a year ahead, not "
        "an exact forecast.")
    add("4. **Recommendations with their evidence.** Three to five of section 5.7; each already has its number.")
    add("5. **The main limitations of the analysis.** Three or four of section 8: prediction is not cause; some "
        "figures are not regional; the published rates are noisy and partly missing; the model was chosen on the "
        "test years.")
    add(f"\nWhat to show: the table of section 5.1, which answers the research question. Figure 15, the 2026 "
        f"prediction for {info['regions']} regions, in the main text if there is room, otherwise in the appendix "
        "and on deck slide 9.")

    add("\n**The code** (a deliverable of its own)\n")
    add("> The brief asks: \"Code file that includes the code to your analysis with appropriate comments.\"\n")
    add(f"- Hand in the folder `src/` ({len(SCRIPTS)} scripts and two helper files) together with `README.md` and the "
        "folder `data/`. The scripts are commented and run from start to end without any manual step.")

    add("\n**The deck** (3 points, at most 10 slides)\n")
    add("| Slide | Content | Figure |")
    add("|---|---|---|")
    add("| 1 | Title, team, the research question | - |")
    add("| 2 | Why it matters: who decides what with the prediction, and what an error costs | Figure 2 |")
    add("| 3 | The data: Eurostat, region x year, the target, the groups of indicators | Concise data dictionary |")
    add("| 4 | Preparation: from possible rows to used rows, missing values | Table of rows kept (3.2), Figure 1 |")
    add("| 5 | Models and evaluation: two baselines, five models, split by time, RMSE | Optional: Figure 8 |")
    add(f"| 6 | Results: 'same as last year' {facts['persistence_rmse']:.2f}, best model {facts['model_rmse']:.2f} "
        "| Figure 6 |")
    add("| 7 | What drives the prediction, and where it fails | Figure 9 and Figure 11 (or 14) |")
    add("| 8 | AI adoption and ICT job ads: no measurable improvement, and why the test is weak | Figure 12 |")
    add(f"| 9 | The 2026 prediction for {info['regions']} regions | Figure 15 (or 16) |")
    add("| 10 | Answer to the research question, recommendations, limitations | - |")

    add("\n**References and appendix** (not counted in the 5 pages)\n")
    add("- Appendix: the figures and tables that the text refers to but that are not in the main text, and the "
        "data dictionary variable by variable (section 4.2).")
    add(f"- References: Eurostat as the source of the data, and the {len(EXISTING_ANALYSES)} existing analyses we "
        "consulted, which the brief requires us to disclose. None of them answers our question for these regions "
        "with AI adoption. Open each one once before the report is handed in and check the entry against it:")
    for reference in EXISTING_ANALYSES:
        add(f"  - {reference}")


def write_limits_and_methods(add, data: dict, facts: dict) -> None:
    """Sections 8 to 10: limitations and potential biases, the words used in the figures, the checklist."""
    missing = data["panel_summary"]["target_missing"]["stage 1"]
    ict = data["granularity"].loc[("stage 1", "hh_internet_access_lag1")]
    stage2, info = data["stage2"], facts["forecast"]
    shift, regional_ai_share = stage2["ai_adoption_shift"], stage2["ai_granularity_share_pct"].get("NUTS2", 0)
    margin = f"{100 * (info['band_low_factor'] - 1):+.0f}% to {100 * (info['band_high_factor'] - 1):+.0f}%"
    add("\n## 8. Limitations and potential biases\n")
    add("Use four or five of these in part 2 of the report (limits of the data) and three or four in part 6 "
        "(limits of the analysis), each with its number. The first two are biases: they tilt the data in one "
        "direction.\n")
    add("- **Bias: regions with low youth unemployment are under-represented.** The rate is a survey estimate, and "
        f"Eurostat withholds it when it is too small to measure: {missing['missing']} of "
        f"{missing['grid_region_years']:,} region-years are missing, mostly regions with low unemployment. The "
        "results describe regions with a published rate.")
    add("- **Bias: only larger enterprises.** AI adoption is measured for enterprises with 10 or more employees, so "
        "the smallest firms are not in the figure.")
    add(f"- **Some figures are not regional.** The internet-use indicators are regional for {ict['NUTS2_pct']:.0f}% "
        f"of the rows and enterprise AI adoption for only {regional_ai_share:.0f}% of the rows the models use; the "
        "rest carry the figure of a larger area or of the whole country.")
    add(f"- **The AI adoption statistic is new.** By region it exists only since {STAGE2_TRAIN_YEAR - 1}, and it "
        f"rose fast: its average over the regions in our data went from {shift['mean_train']:.0f}% "
        f"({STAGE2_TRAIN_YEAR - 1}) to {shift['mean_test']:.0f}% ({STAGE2_TEST_YEAR - 1}) and "
        f"{shift['mean_forecast']:.0f}% ({STAGE2_TEST_YEAR}). We can only say that it did not improve this "
        "prediction; what it does to young people's jobs would need regional figures over more years.")
    add("- **Prediction, not cause.** The models show which indicators help to predict youth unemployment, not what "
        "raises or lowers it. The indicators overlap, so a group that adds nothing to the prediction is not "
        "thereby unimportant.")
    add(f"- **The 2026 figures are estimates.** Each has a margin of {margin} of the predicted rate, built to "
        "contain four actual rates out of five; neighbouring regions on the map often differ by less."
        + (f" {len(info['regions_without_prediction'])} regions have no prediction because Eurostat publishes no "
           "recent unemployment rate for them." if info["regions_without_prediction"] else ""))
    add("- **The model was chosen on the test years.** The settings of the models were chosen on earlier years, "
        "but which of the ten finished models we prefer was decided on the test years, so its test error is "
        f"slightly optimistic. On the {STAGE1_VALIDATION_YEAR} validation year the same model was best (5.2).")
    add(f"- **Region borders changed.** {len(data['code_changes'])} regions were renamed or split over the years; "
        "for a split region the indicators of earlier years are those of the old, larger region.")
    add("- **Online job ads** cover only jobs advertised online and over-represent some sectors and countries; "
        "Eurostat labels that table as experimental.")
    add("- **Junior positions** (our side interest) could not be studied: Eurostat publishes no figures on junior "
        "or entry-level vacancies by region. The closest official measure is the share of online job ads for ICT "
        "specialists, which we use.")
    add("\n## 9. Words used in the figures and in the methods\n")
    add("The figures and tables use a few technical words. This is what they mean:\n")
    add("- **NUTS 2:** the EU's standard regions, such as a Dutch province. **PPS:** euros corrected for price "
        "differences between countries. **ICT:** information and communication technology. **t and t-1:** the "
        "year of the rate and the year before. **EU-LFS:** the EU Labour Force Survey, the source of the "
        "unemployment, employment and education figures. **NACE:** the EU's list of economic sectors. **ISCED:** "
        "the international scale of education levels; levels 5 to 8 are tertiary education.")
    add("- **RMSE:** the typical size of the error in percentage points; large misses count more. **MAE:** the "
        "average miss. **R squared:** the share of the differences between regions that the model explains.")
    add("- **Standard deviation:** how far values typically lie from their average. **Correlation:** a number "
        "between -1 and +1 that says how closely two columns move together.")
    add("- **Persistence (baseline):** 'same as last year'. A model is only worth using if it beats it.")
    add("- **Training, validation and test data:** the rows a model learns from, the rows on which its settings "
        "are chosen, and the rows it is finally judged on. **Settings (hyperparameters):** choices that are not "
        "learned from the data, such as how deep a tree may grow.")
    add("- **Overfitting:** a model that follows the training rows so closely that it predicts new rows worse.")
    add("- **Data leakage:** a predictor that contains information which would not exist at the moment of "
        "predicting. We avoid it by using only figures of the year before.")
    add("- **Missing completely at random, at random, not at random (MCAR, MAR, MNAR):** the course's three reasons "
        "why a value is missing. Not at random means that whether a value is missing depends on the value itself, "
        "as with the small rates that Eurostat withholds. **Filled in (imputed):** a missing value replaced by an "
        "estimate.")
    add("- **VIF:** how much an indicator overlaps with the other indicators; above 10 its regression coefficient "
        "cannot be read on its own. **LASSO:** a regression that sets the coefficients it does not need to zero.")
    add("- **Structural specification:** the model sees only the indicators of the year before. **Autoregressive "
        "specification:** the same, plus last year's youth unemployment rate.")
    add("- **Split by time:** we predict the future, so the test years come after the training years.")
    add("- **Regression tree:** a decision tree that predicts a number instead of a class: each end box gives "
        "the average rate of the rows that fall into it. **Standard errors clustered by region:** the uncertainty "
        "of the regression coefficients, computed so that the ten years of one region do not count as ten "
        "independent observations.")
    add("- **Random forest:** the average of many decision trees, each grown on a random part of the data, which "
        "makes it more stable than a single tree. **Gradient boosting:** many small trees built one after "
        "another, each correcting the errors of those before it.")
    add("- **GroupKFold (unseen regions):** cross-validation in which all years of a region stay together, so the "
        "model is tested on regions it has never seen.")
    add(f"- **Statistically significant (bootstrap interval):** we redrew the test regions "
        f"{BOOTSTRAP_REPETITIONS:,} times at random and recomputed both errors each time; a gain is significant if "
        "the model wins in at least 97.5% of the redraws.")
    add("- **Permutation importance (Figure 9):** shuffle one indicator and see how much worse the model gets. "
        "**Partial dependence (Figures 10 and 13):** change one indicator for all rows and see how the average "
        "prediction moves.")
    add(f"- **High need:** the quarter of region-years with the highest actual rate ({facts['high_need_line']:.1f}% "
        "or more). **Recall:** the share of those the model finds. **Precision:** the share of the model's picks "
        "that are right.")
    add(f"- **Margin of the 2026 prediction:** the range around a predicted rate ({margin} of it) that contained "
        "four out of five actual rates in the test year.")
    add("\nThe full list of methods is in section 7 of [report_inputs.md](report_inputs.md), with the list of "
        "existing analyses that the brief requires us to disclose.")
    add("\n## 10. Checklist before submitting\n")
    add("- [ ] Submitted before 8 December 2026, 23:45 (the brief: late submissions are penalised).")
    add("- [ ] Dataset access link in the first lines of the report; it opens the exact files we analysed.")
    add("- [ ] Project title entered in the course's project list.")
    add("- [ ] Report at most 5 pages without appendix and references; deck at most 10 slides.")
    add("- [ ] All six parts of the brief have their own heading or paragraph.")
    add("- [ ] Part 2: stakeholder, decision, limitations, potential biases and a concise data dictionary are there.")
    add("- [ ] Part 3: exactly one predictive question; what is predicted, how it is used, what errors cost.")
    add("- [ ] Part 4: the main preparation steps and how missing values were handled; each descriptive result "
        "comes with what it shows.")
    add("- [ ] Part 5: at least three models with a reason for each; the evaluation strategy; the measures and why; "
        "the comparison; prediction errors; the preferred model and why.")
    add("- [ ] Part 6: main results; whether the goal was achieved; recommendations with evidence; limitations.")
    add("- [ ] Every figure and table in the main text has a number, a caption and one sentence on what it shows.")
    add("- [ ] Existing analyses consulted are listed.")
    add("- [ ] Numbers copied from this guide or from report_inputs.md, not retyped from a figure.")
    add("- [ ] The code folder is handed in with its folder `data/`.")


def main() -> None:
    """Write outputs/report_outline.md section by section."""
    data = load_inputs()
    facts = headline_facts(data)
    lines: list[str] = []
    add = lines.append
    write_in_short(add, data, facts)
    write_how_it_was_done(add, data, facts)
    write_data_in_numbers(add, data)
    write_variables_and_files(add, data)
    write_findings(add, data, facts)
    write_figures(add, data, facts)
    write_report_plan(add, data, facts)
    write_limits_and_methods(add, data, facts)
    outline_text = "\n".join(lines) + "\n"
    OUTLINE_PATH.write_text(outline_text, encoding="utf-8")
    print(f"saved {OUTLINE_PATH.relative_to(REPO_ROOT)}: {outline_text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
