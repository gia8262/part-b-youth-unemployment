"""Step 7: assemble outputs/report_inputs.md for the report and deck writers.

Reads
    data/raw/pull_log.csv
    data/processed/panel_stage1.csv, panel_stage2.csv, imputation_log.csv
    outputs/tables/tab_*.csv, stage1_summary.json, stage2_summary.json
    outputs/figures/captions.md

Writes
    outputs/report_inputs.md   the numbers to quote, grouped by report section, then every
                               table and every figure with its caption

Every number in the file is read from an output of scripts 01-06, or from a constant those
scripts use, so re-running the pipeline and then this script updates the whole file. The
sentences around the numbers are written here. Where a sentence states a direction or a
comparison (lower, fewer, reliable, ...) it is chosen from the numbers; the explanatory
remarks are marked as such in the text and should be re-read if the results change.

Run from the repository root:  python src/07_report_inputs.py
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from modelling import LARGE_ERROR_THRESHOLD, SMALL_POPULATION_THRESHOLD, TIE_TOLERANCE
from utils import (
    FIGURES_DIR,
    LAGGED_TARGET_COLUMN,
    MAX_CARRY_FORWARD_YEARS,
    MIN_REGIONS_FOR_MEDIAN,
    MISSING_SHARE_LIMIT_PCT,
    PROCESSED_DATA_DIR,
    PULL_LOG_PATH,
    REPO_ROOT,
    STAGE1_TEST_YEARS,
    STAGE1_TRAIN_YEARS,
    STAGE1_VALIDATION_YEAR,
    STAGE2_TEST_YEAR,
    STAGE2_TRAIN_YEAR,
    TABLES_DIR,
    TARGET_COLUMN,
    join_names,
)

REPORT_INPUTS_PATH = REPO_ROOT / "outputs" / "report_inputs.md"
DATASET_ACCESS_LINK = "https://ec.europa.eu/eurostat/data/database"
MAX_ROWS_SHOWN = 30   # longer tables are shown in part, with a pointer to the file
TRAIN_SPAN = f"{STAGE1_TRAIN_YEARS[0]}-{STAGE1_TRAIN_YEARS[-1]}"
FIT_SPAN = f"{STAGE1_TRAIN_YEARS[0]}-{STAGE1_VALIDATION_YEAR}"
TEST_SPAN = f"{STAGE1_TEST_YEARS[0]}-{STAGE1_TEST_YEARS[-1]}"

# Title and reading note for every table, in file order.
TABLE_NOTES = {
    "tab_01_download_summary": ("Eurostat datasets pulled", "Dataset codes, content, filters, coverage and one access link per table. Source list for the data section."),
    "tab_02_ict_ai_granularity_by_country": ("Territorial level per country, ICT survey and AI tables", "Shows which countries publish only NUTS 1 or national figures."),
    "tab_03_nuts_code_changes": ("Regions affected by NUTS code changes", "How old region codes were mapped to NUTS 2024."),
    "tab_04_geo_code_check_by_dataset": ("NUTS 2 codes per dataset against NUTS 2024", "Which datasets still carry codes of older NUTS versions."),
    "tab_05_missing_rule_30pct": ("Missing share per feature and the 30% rule", "Features that fail the rule and the decisions taken."),
    "tab_06_missing_by_country": ("Missing share (%) by country and feature before imputation", "Shows that gaps are concentrated in a few countries (missing at random given country)."),
    "tab_07_granularity_shares": ("Share of region-years per territorial level", "Numbers for the granularity limitation."),
    "tab_08_imputation_summary": ("Imputed cells per feature and method", "Interpolation, country-year median, parent value, carry forward."),
    "tab_09_panel_row_counts": ("Rows left after each preparation step", "Quote these in the data preparation section."),
    "tab_10_target_flags": ("Eurostat flags on the target", "Low reliability (u) and break in series (b)."),
    "tab_11_sample_composition_by_country": ("Sample composition by country", "Regions, region-years, coverage and low-reliability share."),
    "tab_12_sample_composition_by_year": ("Sample composition by target year", "Region-years, mean and median of the target, flag shares."),
    "tab_13_descriptive_statistics": ("Descriptive statistics of the target and features", "Features as they enter the models (lag 1); logged variables also on the raw scale."),
    "tab_14_iqr_outliers": ("Values outside the 1.5 x IQR fences", "Inspected, none removed."),
    "tab_15_correlation_with_target": ("Correlation of each lagged feature with the target", "Numbers behind the heatmap."),
    "tab_16_high_feature_correlations": ("Feature pairs with |r| of 0.80 or more", "Multicollinearity."),
    "tab_17_stage1_model_comparison": ("Stage 1 model comparison", "The main results table: baselines and five models in two specifications."),
    "tab_18_stage1_hyperparameters": ("Stage 1 tuned hyperparameters", "With the method by which each was chosen; the test years are never used."),
    "tab_19_stage1_ols_coefficients": ("Stage 1 OLS coefficients with standard errors clustered by region", "Country dummies are estimated but not listed."),
    "tab_20_stage1_ols_vif": ("Stage 1 variance inflation factors", "Multicollinearity check of the linear model, among the numeric features and in the full design."),
    "tab_21_stage1_lasso_coefficients": ("Stage 1 LASSO coefficients", "Which coefficients survive the penalty, for the cross-validated alpha and for the alpha of the validation year."),
    "tab_22_stage1_permutation_importance": ("Stage 1 permutation importance on the test set", "Preferred model of each specification."),
    "tab_23_stage1_error_direction": ("Stage 1 error direction", "Under- and over-prediction, and how well high-need regions are flagged."),
    "tab_24_stage1_residuals_by_country": ("Stage 1 test residuals by country", "Preferred model."),
    "tab_25_stage1_residuals_by_gdp_tercile": ("Stage 1 test residuals by GDP tercile", "Preferred model."),
    "tab_26_stage1_ten_largest_errors": ("Stage 1 ten largest test errors", "With possible reasons taken from the data."),
    "tab_27_stage1_robustness": ("Stage 1 robustness checks", "Appendix table; every row with the bootstrap interval of its difference to persistence."),
    "tab_28_stage1_test_predictions": ("Stage 1 test-set predictions of every model", "Input of the residual map; one row per region-year."),
    "tab_29_stage2_model_comparison": ("Stage 2 model comparison with and without AI and OJA features", "Answers the second half of the research question."),
    "tab_30_stage2_hyperparameters": ("Stage 2 tuned hyperparameters", "Chosen by GroupKFold inside the training year."),
    "tab_31_stage2_permutation_importance": ("Stage 2 permutation importance on the test set", "Where the AI and OJA features rank."),
    "tab_32_stage2_sensitivity_without_country": ("Stage 2 sensitivity without the country feature", "Checks whether AI and OJA help when the country is not known to the model."),
    "tab_33_stage2_error_direction": ("Stage 2 error direction", "Preferred Stage 2 model against persistence."),
    "tab_34_forecast_2026_by_region": ("Forward prediction for 2026 by region", "The stakeholder-facing output, sorted from highest to lowest predicted rate."),
    "tab_35_adzuna_junior_ads": ("Adzuna junior ads snapshot", "Only present if the optional Adzuna step was run."),
}

# Existing analyses that were consulted (the course brief asks for them to be disclosed).
EXISTING_ANALYSES = [
    "Regional unemployment prediction with machine learning on 198 NUTS 2 regions, 2000-2019 (University of Molise, Economics and Statistics Discussion Paper 25/101, 2025): tree-based models outperform regression.",
    "Celbis, M. G. (2023), \"Unemployment in Rural Europe: A Machine Learning Perspective\", Applied Spatial Analysis and Policy 16, 1071-1095 (individual-level, tree ensembles, SHAP).",
    "\"The geography of artificial intelligence in European regions: innovation, exposure and use\", Regional Studies 60(1), 2026 (maps AI adoption across NUTS 2, uses `isoc_r_eb_ain2`).",
    "OECD (2025), \"Emerging divides in the transition to artificial intelligence\" (regional AI adoption vs Regional Innovation Scoreboard).",
    "Grigorescu et al. (2025), Systems 13(8):649 (NEET and digital indicators, country level).",
    "Cedefop / ESRI, \"Determinants of Regional Youth Employment\" (Cowork4YOUTH project report).",
    "Eurostat Statistics Explained articles: \"Unemployment statistics at regional level\", \"Digital society statistics at regional level\".",
]


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def read_table(stem: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / f"{stem}.csv")


def as_markdown(table: pd.DataFrame, digits: int = 2) -> str:
    return table.to_markdown(index=False, floatfmt=f".{digits}f")


def format_p_value(p_value: float) -> str:
    """'< 0.001' for very small p-values, otherwise '= 0.012'."""
    return "< 0.001" if p_value < 0.001 else f"= {p_value:.3f}"


def interval_text(low: float, high: float) -> str:
    """'-0.55 to -0.07 (reliable)' or '-0.35 to +0.12 (not reliable)' for an RMSE difference to a reference."""
    return f"{low:+.2f} to {high:+.2f} ({'reliable' if high < 0 else 'not reliable'})"


def interpolated_cells_in(rows: pd.DataFrame, imputation_log: pd.DataFrame) -> tuple[int, int]:
    """Feature cells of these panel rows that were interpolated, and the rows they sit in.

    A value of year t-1 that is interpolated lies between an earlier year and year t or
    later, so it contains information the forecaster would not have had.
    """
    interpolated = imputation_log[imputation_log["method"] == "interpolated"].copy()
    interpolated["year"] = interpolated["indicator_year"] + 1          # the target year the cell belongs to
    is_feature = interpolated["indicator"].map(
        lambda name: f"{name}_lag1" in rows.columns or f"log_{name}_lag1" in rows.columns)
    cells = interpolated[is_feature].merge(rows[["geo", "year"]], on=["geo", "year"])
    return len(cells), len(cells.drop_duplicates(["geo", "year"]))


# --------------------------------------------------------------------------- #
# Sections of the file
# --------------------------------------------------------------------------- #
def write_header(add, downloads: pd.DataFrame, pull_log: pd.DataFrame) -> None:
    eurostat_pulls = pull_log[~pull_log["code"].str.startswith("GISCO")]
    pull_dates = sorted(eurostat_pulls["pull_date"].str[:10].unique())
    add("# Report inputs: Part B, predicting regional youth unemployment in the EU")
    add("")
    add(f"Generated by `src/07_report_inputs.py` on {datetime.now():%Y-%m-%d %H:%M} from the outputs of scripts 01-06. "
        "Every number below is read from a file in `outputs/` or `data/processed/`; do not edit this file by hand, "
        "re-run the script instead.")
    add("")
    add(f"**Dataset access link (goes at the top of the report):** {DATASET_ACCESS_LINK} "
        f"(Eurostat open database; {len(downloads)} tables, each with its own link, code and filters in section 8, table 1). "
        f"Data were pulled through the Eurostat API on {join_names(pull_dates)}; the exact files are cached in `data/raw/`. "
        "Maps use GISCO NUTS 2024 boundaries (© EuroGeographics for the administrative boundaries).")
    add("")
    add("Contents: 1 Question and design, 2 Data and limitations, 3 Data preparation, 4 Descriptive findings, "
        "5 Stage 1 models, 6 Stage 2 and the 2026 prediction, 7 Insights, decisions and disclosures, 8 All tables, 9 All figures with captions.")


def write_question(add, panel1: pd.DataFrame, panel2: pd.DataFrame) -> None:
    add("\n## 1. Question and design (objective and predictive goal)\n")
    add("- **Predictive question:** can a region's youth unemployment rate in year t be predicted from its digital adoption, "
        "economic and education indicators observed in year t-1, and does adding enterprise AI adoption and digital labour demand improve that prediction?")
    add("- **Unit of observation:** NUTS 2 region x year, EU27. **Target:** unemployment rate of people aged 15-29, % of the labour force of that age (Eurostat `lfst_r_lfu3rt`).")
    add("- **Stakeholder:** regional and national policymakers who allocate youth employment funding (ESF+, Youth Guarantee). "
        "Under-prediction means a region in trouble is missed; over-prediction diverts money. Both directions are reported in section 5.")
    add(f"- **Stage 1:** target years {panel1['year'].min()}-{panel1['year'].max()}, features one year earlier. "
        f"**Stage 2:** target years {panel2['year'].min()}-{panel2['year'].max()}, the same features plus AI adoption and the ICT-specialist share of online job ads; then a prediction for {panel2['year'].max() + 1}.")
    add(f"- **Evaluation:** train on target years {TRAIN_SPAN}, tune on {STAGE1_VALIDATION_YEAR}, test on {TEST_SPAN}; GroupKFold by region for generalisation to unseen regions. "
        "RMSE is the primary metric: it is in percentage points of the target and penalises large misses, which occur in high-unemployment regions and are the costly ones for a funder.")


def write_data(add, data: dict) -> None:
    panel1, panel2, rows_at = data["panel1"], data["panel2"], data["rows_at"]
    downloads, flags, by_year, granularity = data["downloads"], data["flags"], data["by_year"], data["granularity"]
    code_changes = data["code_changes"]
    add("\n## 2. Data and limitations\n")
    add(f"- {len(downloads)} Eurostat tables (table 1). Latest Eurostat update among them: {downloads['eurostat_last_update'].max()}.")
    add(f"- Regions: {rows_at('stage 1', 1) // panel1['year'].nunique()} EU27 NUTS 2 regions (NUTS 2024). "
        f"Stage 1 panel: **{len(panel1):,} region-years** in {panel1['geo'].nunique()} regions; "
        f"**{rows_at('stage 1', 4):,}** have a lagged target and form the modelling sample. "
        f"Stage 2 panel: {len(panel2)} region-years, {rows_at('stage 2', 4)} in the modelling sample.")
    stage1_flags, stage2_flags = flags.iloc[0], flags.iloc[1]          # tab_10 lists Stage 1 first
    last_break_year = int(by_year.loc[by_year["series_break_pct"].idxmax(), "year"])
    add(f"- **Survey-based target with reliability flags:** of the {rows_at('stage 1', 1):,} possible region-years, "
        f"{rows_at('stage 1', 1) - rows_at('stage 1', 2)} have no published value. Among the published Stage 1 values, "
        f"{int(stage1_flags['low_reliability_u'])} ({stage1_flags['low_reliability_u_pct']:.1f}%) carry the low-reliability flag (u) "
        f"and {int(stage1_flags['break_in_series_b'])} ({stage1_flags['break_in_series_b_pct']:.1f}%) a break-in-series flag (b); "
        f"in {last_break_year} the break flag applies to {by_year['series_break_pct'].max():.0f}% of values. "
        f"In the Stage 2 years the low-reliability share is {stage2_flags['low_reliability_u_pct']:.1f}%.")

    ict_column = "hh_internet_access_lag1"
    ict, ai = granularity.loc[("stage 1", ict_column)], granularity.loc[("stage 2", "ai_ent_share_lag1")]
    ict_levels = panel1.groupby(f"{ict_column}_granularity")["country_name"].unique()
    ict_parts = [f"{ict['NUTS2_pct']:.1f}% of Stage 1 region-years have a NUTS 2 value"]
    for level, share_column, wording in (("NUTS1", "NUTS1_pct", "a NUTS 1 value"), ("national", "national_pct", "a national value")):
        if ict[share_column] > 0:
            ict_parts.append(f"{ict[share_column]:.1f}% {wording} ({join_names(sorted(ict_levels[level]))})")
    ict_parts.append(f"{ict['predecessor_region_pct']:.1f}% the value of an older, larger region")
    ict_parts.append(f"{ict['imputed_pct']:.1f}% are imputed")
    add("- **Granularity mismatch:** for the household and individual ICT indicators, " + ", ".join(ict_parts) + ". "
        f"For enterprise AI adoption only **{ai['NUTS2_pct']:.1f}%** of the {len(panel2)} Stage 2 region-years have a regional figure; "
        f"{ai['NUTS1_pct']:.1f}% use a NUTS 1 and {ai['national_pct']:.1f}% a national figure (table 2 lists the countries).")
    always_imputed = panel2.groupby(["geo", "region_name"])[f"{ict_column}_granularity"].agg(lambda levels: (levels == "imputed").all())
    never_regional_ict = [f"{region_name} ({geo})" for (geo, region_name), all_imputed in always_imputed.items() if all_imputed]
    if never_regional_ict:
        add(f"- For {join_names(never_regional_ict)} the ICT survey tables hold no value in the Stage 2 feature years; "
            "these regions carry the median of the other regions of their country, which is flagged as imputed.")
    add("- **AI adoption** is measured only for enterprises with 10 or more employees and only since 2023, so Stage 2 is a two-year panel.")
    add(f"- **NUTS boundary changes:** {len(code_changes)} of the regions are affected by code changes "
        f"({int(code_changes['treatment'].str.startswith('recode').sum())} relabelled, {int(code_changes['treatment'].str.startswith('split').sum())} split or reshaped; table 3). "
        "Split regions inherit feature values of the old region for earlier years; the target is never inherited.")
    oja = granularity.loc[("stage 2", "oja_ict_specialist_share_lag1")]
    add("- **Online job ads** cover only the online channel and over-represent some sectors and countries (Eurostat labels the table experimental). "
        f"In the Stage 2 panel {oja['NUTS2_pct']:.1f}% of region-years have their own regional share, {oja['predecessor_region_pct']:.1f}% the share of an older, "
        f"larger region and {oja['imputed_pct']:.1f}% an imputed one.")
    add("- **Prediction, not causation:** features are associational; the digital indicators overlap strongly with each other, GDP and education (section 4).")
    carried = data["stage2"]["forecast_2026"]["features_carried_forward"]
    if carried:
        add(f"- **Publication lag:** {join_names(carried)} for the latest feature year {'is' if len(carried) == 1 else 'are'} not published yet, "
            "so a real-time forecast has to use older values for them; for the 2026 prediction they were carried forward from the latest published year.")


def write_preparation(add, data: dict) -> None:
    panel1, rows_at, missing_rule = data["panel1"], data["rows_at"], data["missing_rule"]
    dropped = missing_rule[missing_rule["decision"] == "drop"]
    kept = missing_rule[missing_rule["decision"] == "keep"].sort_values("missing_after_fill_pct", ascending=False)
    failing = missing_rule[missing_rule["fails_30pct_rule"] == "yes"]
    add("\n## 3. Data preparation\n")
    for label in ("stage 1", "stage 2"):
        add(f"- Rows, {label.capitalize()}: {rows_at(label, 1):,} region-years in the grid -> {rows_at(label, 2):,} with a published target "
            f"-> {rows_at(label, 3):,} with all features after imputation (the panel file) -> {rows_at(label, 4):,} that also have a "
            "published target for the year before (the modelling sample; table 9).")
    add(f"- **{MISSING_SHARE_LIMIT_PCT:.0f}% rule:** {len(failing)} features fail it: "
        + "; ".join(f"`{row.feature}` ({row.missing_after_fill_pct:.1f}% missing)" for row in failing.itertuples())
        + ". Decisions (22 November 2026):")
    for row in dropped.itertuples():
        add(f"  - `{row.feature}` dropped: {row.reason}.")
    add(f"- {len(kept)} features are kept: {int((kept['evaluated_on'] == 'stage 1 rows').sum())} structural features and "
        f"{int((kept['evaluated_on'] == 'stage 2 rows').sum())} Stage 2 additions. Highest missing shares among them before imputation: "
        + ", ".join(f"`{row.feature}` {row.missing_after_fill_pct:.1f}%" for row in kept.head(4).itertuples()) + ".")
    add("- **Imputation order:** linear interpolation within the region between observed years; then the country-year median, "
        f"if at least {MIN_REGIONS_FOR_MEDIAN} regions of the country are observed in that year, otherwise the published NUTS 1 or national value; "
        f"then carrying the last value forward by at most {MAX_CARRY_FORWARD_YEARS} years for years not yet published (decision of 22 November 2026). "
        f"{100 * (panel1['n_features_imputed'] > 0).mean():.1f}% of Stage 1 region-years have at least one imputed feature (table 8). "
        "The lagged total unemployment rate is never interpolated, so that no value of the target year can reach a predictor.")
    sample, test_rows = data["sample1"], data["sample1"][data["sample1"]["year"].isin(STAGE1_TEST_YEARS)]
    sample_cells, sample_rows = interpolated_cells_in(sample, data["imputation_log"])
    test_cells, test_rows_affected = interpolated_cells_in(test_rows, data["imputation_log"])
    add(f"- **Look-ahead in interpolated values:** an interpolated value of year t-1 lies between an earlier year and year t or later. "
        f"This affects {sample_cells} feature cells in {sample_rows} of the {len(sample):,} rows of the Stage 1 modelling sample "
        f"({test_cells} cells in {test_rows_affected} of the {len(test_rows)} test rows). The robustness check with native missing values "
        "(section 5) uses no imputed value at all and is therefore free of it.")
    add("- The mechanism behind the gaps is structural: a country does not report an indicator at NUTS 2 or reports it every second year, "
        "so values are missing at random given country (table 6 shows the concentration by country).")
    add("- **Leakage rules:** all predictors are observed in t-1. NEET, same-year unemployment and the unemployment ratio are not in the panels. "
        "The lagged target is used only in the autoregressive specification and is never imputed.")
    density = data["granularity"].loc[("stage 1", "log_population_density_lag1")]
    add(f"- **Population density** is not published for {density['derived_pct']:.1f}% of Stage 1 region-years and for no region in the latest year; "
        "there it is computed as population / area, with the area implied by the region's latest published density "
        "(Eurostat's land area for the two regions that never have one). These cells are marked `derived`.")
    add("- **Transformations:** natural log of GDP per inhabitant, population density and population; country as one-hot (linear models) or category code (trees); year numeric plus a COVID flag for target years 2020-2021.")
    add("- **Outliers:** inspected with boxplots and the IQR rule (figure 5, table 14); none removed.")


def write_descriptives(add, data: dict) -> None:
    panel1, by_year = data["panel1"], data["by_year"].sort_values("year")
    target, with_lag = panel1[TARGET_COLUMN], data["sample1"]
    yearly_change = with_lag[TARGET_COLUMN] - with_lag[LAGGED_TARGET_COLUMN]
    between_country = panel1.groupby("country")[TARGET_COLUMN].transform("mean").var(ddof=0) / target.var(ddof=0)
    between_region = panel1.groupby("geo")[TARGET_COLUMN].transform("mean").var(ddof=0) / target.var(ddof=0)
    add("\n## 4. Descriptive findings\n")
    add(f"- Target, Stage 1 panel: mean {target.mean():.1f}%, median {target.median():.1f}%, standard deviation {target.std():.1f}, "
        f"range {target.min():.1f}% to {target.max():.1f}%; {100 * (target > 25).mean():.1f}% of region-years above 25%.")
    add(f"- Median by year: {by_year['median_youth_unemp_rate'].iloc[0]:.1f}% in {int(by_year['year'].iloc[0])}, "
        f"{by_year['median_youth_unemp_rate'].iloc[-1]:.1f}% in {int(by_year['year'].iloc[-1])}; published regions fall from "
        f"{int(by_year['region_years'].iloc[0])} to {int(by_year['region_years'].min())} in {int(by_year.loc[by_year['region_years'].idxmin(), 'year'])}.")
    add(f"- **Persistence:** the correlation between the rate in t and in t-1 is {with_lag[[TARGET_COLUMN, LAGGED_TARGET_COLUMN]].corr().iloc[0, 1]:.3f}; "
        f"predicting 'no change' has an RMSE of {np.sqrt((yearly_change ** 2).mean()):.2f} points over all years. "
        f"{100 * between_region:.1f}% of the variance of the target lies between regions and {100 * between_country:.1f}% between countries.")
    correlations = data["correlations"]
    structural_correlations = correlations[correlations["group"] != "autoregressive"]
    strongest = structural_correlations.reindex(structural_correlations["pearson_r"].abs().sort_values(ascending=False).index)
    add("- Strongest correlations of lagged features with the target: "
        + "; ".join(f"{row.label} {row.pearson_r:+.2f}" for row in strongest.head(5).itertuples()) + ".")
    digital = structural_correlations[structural_correlations["group"] == "digital"]
    add(f"- The {len(digital)} digital indicators correlate between {digital['pearson_r'].min():+.2f} and {digital['pearson_r'].max():+.2f} with the target; "
        f"{len(data['high_pairs'])} feature pairs have |r| of 0.80 or more (table 16).")


def write_stage1(add, data: dict) -> None:
    stage1, comparison, ols, vif = data["stage1"], data["comparison1"], data["ols"], data["vif"]
    importance, robustness = data["importance1"], data["robustness"]
    preferred, by_spec = stage1["preferred_overall"], stage1["preferred_by_specification"]
    validation_column = f"validation_rmse_{STAGE1_VALIDATION_YEAR}"
    add("\n## 5. Stage 1 models and evaluation\n")
    add(f"- Sample {stage1['sample_rows']:,} region-years: training {stage1['train_rows']:,} ({TRAIN_SPAN}), validation {stage1['validation_rows']} ({STAGE1_VALIDATION_YEAR}), "
        f"test {stage1['test_rows']} ({TEST_SPAN}). Final models are refitted on {FIT_SPAN} before testing.")
    add(f"- **Tuning:** decision tree, random forest and gradient boosting by grid search scored on the {STAGE1_VALIDATION_YEAR} validation year; "
        f"the LASSO penalty by 5-fold cross-validation grouped by region on {TRAIN_SPAN} (table 18). Every reported random forest has {stage1['forest_trees']:,} trees, "
        f"to limit how much its test RMSE varies with the random seed; section 6 gives the measured range for the preferred Stage 2 forest.")
    add(f"- **Baselines on the test set:** persistence RMSE {stage1['persistence_test_rmse']:.2f} points; country mean {stage1['country_mean_test_rmse']:.2f}.")
    shown = comparison[["specification", "model", validation_column, "test_rmse", "test_mae", "test_r2",
                        "rmse_minus_persistence_ci95_low", "rmse_minus_persistence_ci95_high",
                        "reliably_better_than_persistence", "group_kfold_rmse"]]
    add("\n" + as_markdown(shown) + "\n")
    add("  Columns `rmse_minus_persistence_ci95_*` give the 95% bootstrap interval (regions resampled) of the difference in test RMSE to persistence; "
        "an interval below zero means the model is reliably better.")
    add(f"- **Preferred model:** {stage1['preferred_overall_selection_sentence']} "
        f"Its test RMSE is {preferred['test']['rmse']:.2f} points, MAE {preferred['test']['mae']:.2f}, R squared {preferred['test']['r2']:.3f}.")
    split = preferred["reliability_split"]
    add(f"  - How far the gain over persistence depends on noisy survey values: difference in test RMSE to persistence "
        f"{split['all_test_rows']['rmse_minus_persistence']:+.2f} on all {split['all_test_rows']['n_test']} test rows "
        f"(interval {interval_text(split['all_test_rows']['ci95_low'], split['all_test_rows']['ci95_high'])}); "
        f"{split['without_low_reliability_flag']['rmse_minus_persistence']:+.2f} on the {split['without_low_reliability_flag']['n_test']} rows without the low-reliability flag "
        f"({interval_text(split['without_low_reliability_flag']['ci95_low'], split['without_low_reliability_flag']['ci95_high'])}); "
        f"{split['with_low_reliability_flag']['rmse_minus_persistence']:+.2f} on the {split['with_low_reliability_flag']['n_test']} flagged rows "
        f"({interval_text(split['with_low_reliability_flag']['ci95_low'], split['with_low_reliability_flag']['ci95_high'])}).")
    for specification, entry in by_spec.items():
        add(f"- Best {specification} model: {entry['model_label']}, test RMSE {entry['test']['rmse']:.2f} "
            f"({entry['test_rmse_vs_persistence_pct']:+.1f}% against persistence), MAE {entry['test']['mae']:.2f}; "
            f"GroupKFold RMSE on unseen regions {entry['group_kfold']['rmse']:.2f}; tuned parameters {entry['parameters']}.")
    best_unseen = comparison[comparison["specification"] != "baseline"].sort_values("group_kfold_rmse").iloc[0]
    kfold_persistence = comparison.loc[comparison["model"].str.contains("persistence"), "group_kfold_rmse"].iloc[0]
    add(f"- **Unseen regions (GroupKFold on {TRAIN_SPAN}):** persistence {kfold_persistence:.2f}; the best model is {best_unseen['model']} "
        f"({best_unseen['specification']}) with {best_unseen['group_kfold_rmse']:.2f}. The temporal test and GroupKFold answer different questions: forecasting known regions against predicting regions the model has never seen.")

    structural_ols = ols[(ols["specification"] == "structural") & (ols["term"] != "const")]
    significant = structural_ols[structural_ols["p_value"] < 0.05]
    significant = significant.reindex(significant["effect_of_1sd"].abs().sort_values(ascending=False).index)
    first_row = ols[ols["specification"] == "structural"].iloc[0]
    add(f"- **Linear regression (structural):** R squared {first_row['r2']:.3f} on {int(first_row['n']):,} region-years; Breusch-Pagan p "
        f"{format_p_value(first_row['breusch_pagan_p'])}. Standard errors are clustered by region ({int(first_row['regions_clustered'])} regions), "
        "which makes them robust to heteroscedasticity and to the correlation between the years of one region. "
        f"{len(significant)} of {len(structural_ols)} coefficients are significant at 5%; with the effect of one standard deviation in points: "
        + "; ".join(f"{row.label} {row.effect_of_1sd:+.2f}" for row in significant.head(8).itertuples()) + ".")
    structural_vif = vif[vif["specification"] == "structural"].sort_values("vif_with_country_dummies", ascending=False)
    add(f"- **VIF (structural):** in the fitted model, which includes the country dummies, {int((structural_vif['vif_with_country_dummies'] > 10).sum())} of "
        f"{len(structural_vif)} features exceed 10; highest: "
        + ", ".join(f"{row.label} {row.vif_with_country_dummies:.1f}" for row in structural_vif.head(3).itertuples())
        + f". Among the numeric features alone, {int((structural_vif['vif_numeric_features'] > 10).sum())} exceed 10 "
        f"(highest {structural_vif['vif_numeric_features'].max():.1f}). Coefficients of single features are therefore not interpreted in isolation.")

    for specification, by_tuning in stage1["lasso_tuning"].items():
        main, alternative = by_tuning["main"], by_tuning["alternative"]
        add(f"- **LASSO ({specification}):** with alpha {main['alpha']:.3g} ({main['tuned_by']}) {main['numeric_survivors']} of "
            f"{main['numeric_features']} numeric features survive, {main['digital_survivors']} of the {main['digital_features']} digital ones; "
            f"test RMSE {main['test_rmse']:.2f}. With alpha {alternative['alpha']:.3g} ({alternative['tuned_by']}) "
            f"{alternative['numeric_survivors']} survive, {alternative['digital_survivors']} digital; test RMSE {alternative['test_rmse']:.2f}. "
            "Which coefficients survive depends on how the penalty is chosen, while the test error hardly does (table 21).")
    for specification in by_spec:
        part = importance[importance["specification"] == specification].sort_values("rank")
        digital_share = 100 * part.loc[part["group"] == "digital", "rmse_increase"].clip(lower=0).sum() / part["rmse_increase"].clip(lower=0).sum()
        add(f"- **Permutation importance ({specification}, {part['model'].iloc[0]}):** "
            + "; ".join(f"{row.label} +{row.rmse_increase:.2f}" for row in part.head(4).itertuples())
            + f". Digital features together: {digital_share:.1f}% of the summed importance.")

    add(f"- **Error direction (test set).** The target changed by {stage1['mean_yearly_change_fit_years']:+.2f} points a year in {FIT_SPAN} and by "
        f"{stage1['mean_yearly_change_test_years']:+.2f} in the test years.")
    for label, entry in stage1["error_direction"].items():
        add(f"  - {label}: mean error {entry['mean_error_bias']:+.2f} (positive = predicts too low); under-predicted {entry['under_predicted_pct']:.0f}% of region-years; "
            f"under by more than {LARGE_ERROR_THRESHOLD:.0f} points: {entry['under_by_more_than_3_points']}, over by more than {LARGE_ERROR_THRESHOLD:.0f} points: {entry['over_by_more_than_3_points']}. "
            f"Of the {entry['high_need_region_years']} region-years with the highest quarter of actual rates (at least {entry['high_need_threshold_pct']:.1f}%), "
            f"{entry['high_need_correctly_flagged']} are predicted above that level, {entry['high_need_missed']} are missed, and there are {entry['false_alarms']} false alarms; "
            f"among the {entry['high_need_region_years']} highest predictions, {entry['high_need_among_top_predictions']} are high-need region-years.")
    residuals_country = data["residuals_country"].sort_values("rmse", ascending=False)
    add("- **Residuals by country (preferred model):** largest RMSE in "
        + ", ".join(f"{row.country_name} {row.rmse:.2f}" for row in residuals_country.head(3).itertuples())
        + "; smallest in " + ", ".join(f"{row.country_name} {row.rmse:.2f}" for row in residuals_country.tail(3).itertuples()) + " (table 24).")
    add("- **Residuals by GDP tercile:** " + "; ".join(f"{row.gdp_tercile}: RMSE {row.rmse:.2f}, mean error {row.mean_error_bias:+.2f}" for row in data["residuals_gdp"].itertuples()) + ".")
    largest_errors = data["largest_errors"].reindex(data["largest_errors"]["residual"].abs().sort_values(ascending=False).index)
    add("- **Ten largest errors** (table 26): "
        + "; ".join(f"{row.region} {row.year} ({row.residual:+.1f})" for row in largest_errors.head(5).itertuples()) + ", ...")
    add("- **Robustness (table 27):**")
    for row in robustness.itertuples():
        add(f"  - {row.specification}, {row.check}: {row.model}, test RMSE {row.test_rmse:.2f} "
            f"({row.rmse_vs_persistence_pct:+.1f}% against persistence {row.persistence_rmse_same_rows:.2f} on the same rows, "
            f"interval of the difference {interval_text(row.rmse_minus_persistence_ci95_low, row.rmse_minus_persistence_ci95_high)}; n test {row.n_test}).")


def write_stage2(add, data: dict) -> None:
    stage2, comparison, forecast = data["stage2"], data["comparison2"], data["forecast"]
    effect, preferred, info = stage2["ai_oja_effect"], stage2["preferred"], stage2["forecast_2026"]
    add("\n## 6. Stage 2: AI adoption, digital labour demand and the 2026 prediction\n")
    add(f"- Sample {stage2['sample_rows']} region-years: training {stage2['train_rows']} (target year {STAGE2_TRAIN_YEAR}), test {stage2['test_rows']} ({STAGE2_TEST_YEAR}). "
        "Hyperparameters are chosen by GroupKFold inside the training year; year and the COVID flag are constant in one training year and are left out.")
    add(f"- Baselines on the {STAGE2_TEST_YEAR} test: persistence RMSE {stage2['persistence_test_rmse']:.2f}; country mean {stage2['country_mean_test_rmse']:.2f}.")
    models_only = comparison[comparison["specification"] != "baseline"]
    add("\n" + as_markdown(models_only[["specification", "model", "test_rmse_without", "test_rmse_with", "rmse_change_from_adding_ai_oja",
                                        "test_rmse_direction", "change_ci95_low", "change_ci95_high", "reliable_improvement",
                                        "group_kfold_rmse_without", "group_kfold_rmse_with"]], digits=3) + "\n")
    add(f"- **Does adding AI adoption and the ICT job-ad share help?** Of the {effect['combinations']} model and specification combinations, "
        f"the test RMSE is lower in {effect['test_rmse_lower']}, unchanged in {effect['test_rmse_unchanged']} and higher in {effect['test_rmse_higher']}; "
        f"the 95% bootstrap interval of the change is below zero in {effect['reliable_improvements']}. "
        f"The mean change is {effect['mean_change_test_rmse']:+.3f} points (range {effect['min_change_test_rmse']:+.3f} to {effect['max_change_test_rmse']:+.3f}). "
        f"Under GroupKFold the RMSE is lower in {effect['group_kfold_lower']}, unchanged in {effect['group_kfold_unchanged']} and higher in "
        f"{effect['group_kfold_higher']}, mean change {effect['mean_change_group_kfold_rmse']:+.3f}.")
    for row in data["sensitivity2"].itertuples():
        add(f"- Sensitivity without the country feature ({row.specification}): RMSE {row.test_rmse_without:.3f} without and {row.test_rmse_with:.3f} with AI and OJA "
            f"(change {row.rmse_change_from_adding_ai_oja:+.3f}, interval {row.change_ci95_low:+.3f} to {row.change_ci95_high:+.3f}).")
    importance = data["importance2"]
    added_features = importance[importance["feature"].isin(["ai_ent_share_lag1", "oja_ict_specialist_share_lag1", "ai_granularity_lag1"])]
    features_per_specification = importance.groupby("specification").size()
    add(f"- Permutation importance of the added features on the {STAGE2_TEST_YEAR} test: "
        + "; ".join(f"{row.label} ({row.specification}): rank {row.rank} of {features_per_specification[row.specification]}, RMSE increase {row.rmse_increase:+.3f}"
                    for row in added_features.itertuples()) + ".")
    add(f"- **Preferred Stage 2 model:** {preferred['selection_sentence']} Its test RMSE is "
        f"{preferred['test_rmse_vs_persistence_pct']:+.1f}% against persistence, MAE {preferred['test']['mae']:.2f}, R squared {preferred['test']['r2']:.3f}; "
        f"GroupKFold RMSE {preferred['group_kfold']['rmse']:.2f} (persistence {stage2['persistence_group_kfold_rmse']:.2f}).")
    for label, entry in stage2["error_direction"].items():
        add(f"  - Error direction, {label}: mean error {entry['mean_error_bias']:+.2f}; under-predicted {entry['under_predicted_pct']:.0f}%; "
            f"under by more than {LARGE_ERROR_THRESHOLD:.0f} points {entry['under_by_more_than_3_points']}, over by more than {LARGE_ERROR_THRESHOLD:.0f} points {entry['over_by_more_than_3_points']}; "
            f"high-need regions above the fixed line {entry['high_need_correctly_flagged']} of {entry['high_need_region_years']}, false alarms {entry['false_alarms']}; "
            f"high-need among the {entry['high_need_region_years']} highest predictions: {entry['high_need_among_top_predictions']}.")
    add(f"- **Forward prediction for 2026** (table 34, figures 15 and 16): {info['regions']} regions. Predicted rate: mean {info['mean']:.1f}%, "
        f"median {info['median']:.1f}%, range {info['min']:.1f}% to {info['max']:.1f}%; mean predicted change from 2025 {info['mean_predicted_change']:+.2f} points.")
    if info["structural_fallback_regions"]:
        add(f"  - {info['structural_fallback_regions']} regions have no published 2025 rate and are predicted with the structural version of the model. "
            f"{info['fallback_regions_never_published']} of them never had a published rate in the panel years and {info['fallback_regions_latest_rate_before_2023']} "
            f"last had one before {STAGE2_TRAIN_YEAR - 1}, so their predictions rest on the other indicators alone and are less certain than the others.")
    coverage = info["band_coverage_by_level"]
    add(f"  - The band in the table runs from {100 * (info['band_low_factor'] - 1):+.0f}% to {100 * (info['band_high_factor'] - 1):+.0f}% of the predicted rate: "
        f"that range contained {int(info['interval_coverage'] * 100)}% of the model's {STAGE2_TEST_YEAR} test values. It is proportional because errors grow with the level: by third of the "
        "predicted rate it covers " + ", ".join(f"{values['proportional_band']:.0f}% ({group})" for group, values in coverage.items())
        + " of the test values, where a band of constant width would cover "
        + ", ".join(f"{values['constant_width_band']:.0f}%" for values in coverage.values()) + ".")
    add(f"  - How much the forecast depends on the choice of model: with {preferred['runner_up']} instead, the correlation between the two sets of "
        f"regional predictions is {info['runner_up_cross_check_correlation']:.3f}, the mean absolute difference {info['runner_up_cross_check_mean_abs_difference']:.2f} points "
        f"and the largest {info['runner_up_cross_check_max_abs_difference']:.1f}. With the preferred Stage 1 model fitted on all years: correlation "
        f"{info['stage1_cross_check_correlation']:.3f}, mean absolute difference {info['stage1_cross_check_mean_abs_difference']:.2f} points.")
    add("- Ten highest predicted rates for 2026:")
    top = forecast.sort_values("rank_predicted_2026").head(10)
    add("\n" + as_markdown(top[["rank_predicted_2026", "geo", "region_name", "country", "observed_2025", "predicted_2026", "interval_low", "interval_high"]], digits=1) + "\n")


def write_insights(add, data: dict) -> None:
    stage1, stage2, importance, robustness = data["stage1"], data["stage2"], data["importance1"], data["robustness"]
    effect, by_spec = stage2["ai_oja_effect"], stage1["preferred_by_specification"]
    best_structural, best_autoregressive = by_spec["structural"], by_spec["autoregressive"]
    add("\n## 7. Insights, decisions and disclosures\n")
    add("### Insights supported by the numbers above\n")
    add(f"1. **How far regional youth unemployment can be predicted one year ahead.** 'Same as last year' has a test RMSE of "
        f"{stage1['persistence_test_rmse']:.2f} points. The best structural model reaches {best_structural['test']['rmse']:.2f} "
        f"({best_structural['test_rmse_vs_persistence_pct']:+.0f}%) and the best autoregressive model {best_autoregressive['test']['rmse']:.2f} "
        f"({best_autoregressive['test_rmse_vs_persistence_pct']:+.0f}%). Persistence is the benchmark any model has to beat: "
        "the rate of the year before explains most of the rate of the year.")

    structural_importance = importance[importance["specification"] == "structural"].sort_values("rank")
    digital = structural_importance[structural_importance["group"] == "digital"]
    digital_share = 100 * digital["rmse_increase"].clip(lower=0).sum() / structural_importance["rmse_increase"].clip(lower=0).sum()
    lasso_main = stage1["lasso_tuning"]["structural"]["main"]
    add(f"2. **Which indicators carry the prediction.** In the structural model the two leading features are "
        f"{' and '.join(structural_importance.head(2)['label'].str.lower())}; the {len(digital)} digital indicators account for {digital_share:.1f}% of the "
        f"summed permutation importance. The cross-validated LASSO keeps {lasso_main['digital_survivors']} of the {lasso_main['digital_features']} digital "
        "indicators, but that count depends on the penalty (section 5), so it is not evidence for or against them.")

    ai_share = stage2["ai_granularity_share_pct"].get("NUTS2", 0)
    if effect["reliable_improvements"] <= effect["combinations"] // 2 and abs(effect["mean_change_test_rmse"]) < 0.1:
        add(f"3. **Enterprise AI adoption and digital labour demand do not materially improve the prediction with the data available today.** "
            f"The mean change in test RMSE is {effect['mean_change_test_rmse']:+.3f} points and it is reliable in {effect['reliable_improvements']} of {effect['combinations']} cases. "
            f"A likely reason is measurement: the AI figure is regional for only {ai_share:.0f}% of the {stage2['sample_rows']} region-years of the modelling sample and covers two years.")
    else:
        add(f"3. **Enterprise AI adoption and digital labour demand improve the prediction** reliably in {effect['reliable_improvements']} of {effect['combinations']} cases "
            f"(mean change in test RMSE {effect['mean_change_test_rmse']:+.3f} points).")

    preferred_direction = next(entry for entry in stage1["error_direction"].values() if entry["is_preferred_overall"] == "yes")
    persistence_direction = stage1["error_direction"]["Baseline B1: persistence"]
    level = "too low" if preferred_direction["mean_error_bias"] > 0 else "too high"
    add(f"4. **Level and ranking are different questions for a funder.** In the Stage 1 test years the preferred model predicts {level} on average "
        f"({preferred_direction['mean_error_bias']:+.2f} points; the target changed by {stage1['mean_yearly_change_fit_years']:+.2f} points a year in the fitting years and by "
        f"{stage1['mean_yearly_change_test_years']:+.2f} in the test years). With a fixed line at {preferred_direction['high_need_threshold_pct']:.1f}% it places "
        f"{preferred_direction['high_need_correctly_flagged']} of the {preferred_direction['high_need_region_years']} high-need region-years above the line with "
        f"{preferred_direction['false_alarms']} false alarms; persistence places {persistence_direction['high_need_correctly_flagged']} with {persistence_direction['false_alarms']}. "
        f"Ranked instead, {preferred_direction['high_need_among_top_predictions']} of the model's {preferred_direction['high_need_region_years']} highest predictions are high-need region-years, "
        f"against {persistence_direction['high_need_among_top_predictions']} for persistence. A fixed eligibility line is sensitive to the average level of a forecast; a ranking is not.")

    split = stage1["preferred_overall"]["reliability_split"]
    reliable, flagged = split["without_low_reliability_flag"], split["with_low_reliability_flag"]
    largest_errors = data["largest_errors"]
    add(f"5. **How much of the gain over persistence is noise reduction.** On the {reliable['n_test']} test values without the low-reliability flag the preferred model differs from "
        f"persistence by {reliable['rmse_minus_persistence']:+.2f} points of RMSE (interval {interval_text(reliable['ci95_low'], reliable['ci95_high'])}); on the {flagged['n_test']} flagged "
        f"values by {flagged['rmse_minus_persistence']:+.2f} ({interval_text(flagged['ci95_low'], flagged['ci95_high'])}). "
        f"Of the ten largest test errors, {int(largest_errors['possible_reasons'].str.contains('rate moved').sum())} coincide with a one-year move of {LARGE_ERROR_THRESHOLD:.0f} points or more in the published rate, "
        f"{int(largest_errors['possible_reasons'].str.contains('low reliability').sum())} with a low-reliability flag on this or the previous year's value and "
        f"{int(largest_errors['possible_reasons'].str.contains('small population').sum())} with a population below {SMALL_POPULATION_THRESHOLD:,} (table 26).")
    drop_flagged = robustness[robustness["check"].str.startswith("drop low-reliability")].set_index("specification")
    add(f"   Refitted and tested without the flagged values, the models stand at {drop_flagged.loc['structural', 'rmse_vs_persistence_pct']:+.1f}% (structural) and "
        f"{drop_flagged.loc['autoregressive', 'rmse_vs_persistence_pct']:+.1f}% (autoregressive) against a persistence RMSE of {drop_flagged['persistence_rmse_same_rows'].iloc[0]:.2f}.")

    add("\n### Decisions taken (22 November 2026)\n")
    add("- Dropped household broadband and both e-government indicators (fail the 30% rule) and the optional household income feature.")
    add(f"- End-of-series gaps: carry the last published value forward by at most {MAX_CARRY_FORWARD_YEARS} years, flagged as imputed.")
    add("\n### Implementation choices that go beyond the original plan (to agree in the team)\n")
    add("- `isoc_r_cux_i` holds 'individuals who have never used a computer (2006-2017)'; there is no online job-search indicator at regional level, so none was included.")
    add("- Rows without a lagged target are left out of all model comparisons so that baselines and models use identical rows.")
    add("- The granularity fill uses the parent value only for years before a country's first regional publication (or when it never publishes regionally); gaps between regional years are interpolated. AI adoption follows the planned rule (regional, else NUTS 1, else national, every year).")
    add(f"- A country-year median is used only if at least {MIN_REGIONS_FOR_MEDIAN} regions of the country are published in that year; otherwise the region takes the published NUTS 1 or national value.")
    add("- Interpolation between neighbouring years is kept as planned, although it uses the value of the following year; the numbers affected are in section 3. The alternative is to carry the last value forward for gaps inside a series as well.")
    add("- Population density is computed as population / area where Eurostat publishes no NUTS 2 value (including every region in the latest year). The land-area table `reg_area3` was added to the pull list for the two regions without any published density. Total population enters in logs.")
    add("- The lagged total unemployment rate is part of the structural specification, as planned; the robustness table shows the structural model without it.")
    add(f"- Standard errors of the linear regression are clustered by region instead of plain heteroscedasticity-robust errors, because a region appears in up to {len(STAGE1_TRAIN_YEARS) + 1} years of the fitting sample.")
    add(f"- Tie-breaking beyond 'interpretability' (tolerance {TIE_TOLERANCE} points): between tied models of the same family, the one with a reliable gain over persistence and the lower GroupKFold RMSE is preferred (Stage 1). "
        "In Stage 2 a model keeps the AI and OJA features only if they lower its test RMSE reliably; the same rule is then applied to the candidates.")
    add("- The preferred model is chosen on the test set, as planned, so its reported test error is slightly optimistic as an estimate for future years.")
    add("- The band around the 2026 prediction is proportional to the predicted rate (section 6).")
    add("- The scatter of AI adoption against youth unemployment is coloured by three country groups with country codes as labels, because 27 colours cannot be told apart.")
    add("- Two files were added to the planned layout: `src/modelling.py` (shared model code) and `src/07_report_inputs.py` (this file's generator).")
    add("- The Adzuna junior-ads figure was not produced: no API key in `.env`. The code is in `src/06_figures_maps.py` and has not been run against the live API.")
    add("\n### Existing analyses consulted (must be listed in the report)\n")
    for reference in EXISTING_ANALYSES:
        add(f"- {reference}")


def write_tables_and_figures(add) -> tuple[int, int]:
    add("\n## 8. All tables\n")
    add("Each table exists as CSV and Markdown in `outputs/tables/`. Tables longer than "
        f"{MAX_ROWS_SHOWN} rows are shown in part here.\n")
    tables_written = 0
    for number, (stem, (title, note)) in enumerate(TABLE_NOTES.items(), start=1):
        if not (TABLES_DIR / f"{stem}.csv").exists():
            continue
        table = read_table(stem)
        add(f"### Table {number}: {title}\n")
        add(f"`outputs/tables/{stem}.csv` ({len(table)} rows, {table.shape[1]} columns). {note}\n")
        add(as_markdown(table.head(MAX_ROWS_SHOWN), digits=3))
        if len(table) > MAX_ROWS_SHOWN:
            add(f"\n*First {MAX_ROWS_SHOWN} of {len(table)} rows; the full table is in the file.*")
        add("")
        tables_written += 1

    add("\n## 9. All figures with captions\n")
    add("Figures are PNG files at 300 dpi in `outputs/figures/`. The captions are generated by the scripts from the data.\n")
    captions_text = (FIGURES_DIR / "captions.md").read_text(encoding="utf-8")
    figures_written = 0
    for block in captions_text.split("\n## ")[1:]:
        stem, _, body = block.partition("\n")
        stem = stem.strip()
        if not (FIGURES_DIR / f"{stem}.png").exists():
            continue
        add(f"### {stem}\n")
        add(f"![{stem}](figures/{stem}.png)\n")
        add(body.strip() + "\n")
        figures_written += 1
    return tables_written, figures_written


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    panel1 = pd.read_csv(PROCESSED_DATA_DIR / "panel_stage1.csv")
    row_counts = read_table("tab_09_panel_row_counts").set_index(["panel", "step"])["rows"]

    def rows_at(panel: str, step_number: int) -> int:
        """Row count after one numbered preparation step of tab_09."""
        return int(next(value for (panel_name, step), value in row_counts.items()
                        if panel_name == panel and step.startswith(f"{step_number}.")))

    data = {
        "panel1": panel1,
        "panel2": pd.read_csv(PROCESSED_DATA_DIR / "panel_stage2.csv"),
        "sample1": panel1.dropna(subset=[LAGGED_TARGET_COLUMN]),
        "imputation_log": pd.read_csv(PROCESSED_DATA_DIR / "imputation_log.csv"),
        "stage1": json.loads((TABLES_DIR / "stage1_summary.json").read_text(encoding="utf-8")),
        "stage2": json.loads((TABLES_DIR / "stage2_summary.json").read_text(encoding="utf-8")),
        "rows_at": rows_at,
        "downloads": read_table("tab_01_download_summary"),
        "flags": read_table("tab_10_target_flags"),
        "missing_rule": read_table("tab_05_missing_rule_30pct"),
        "granularity": read_table("tab_07_granularity_shares").set_index(["panel", "feature"]),
        "code_changes": read_table("tab_03_nuts_code_changes"),
        "by_year": read_table("tab_12_sample_composition_by_year"),
        "correlations": read_table("tab_15_correlation_with_target"),
        "high_pairs": read_table("tab_16_high_feature_correlations"),
        "comparison1": read_table("tab_17_stage1_model_comparison"),
        "ols": read_table("tab_19_stage1_ols_coefficients"),
        "vif": read_table("tab_20_stage1_ols_vif"),
        "importance1": read_table("tab_22_stage1_permutation_importance"),
        "residuals_country": read_table("tab_24_stage1_residuals_by_country"),
        "residuals_gdp": read_table("tab_25_stage1_residuals_by_gdp_tercile"),
        "largest_errors": read_table("tab_26_stage1_ten_largest_errors"),
        "robustness": read_table("tab_27_stage1_robustness"),
        "comparison2": read_table("tab_29_stage2_model_comparison"),
        "importance2": read_table("tab_31_stage2_permutation_importance"),
        "sensitivity2": read_table("tab_32_stage2_sensitivity_without_country"),
        "forecast": read_table("tab_34_forecast_2026_by_region"),
    }

    lines: list[str] = []
    add = lines.append
    write_header(add, data["downloads"], pd.read_csv(PULL_LOG_PATH))
    write_question(add, data["panel1"], data["panel2"])
    write_data(add, data)
    write_preparation(add, data)
    write_descriptives(add, data)
    write_stage1(add, data)
    write_stage2(add, data)
    write_insights(add, data)
    tables_written, figures_written = write_tables_and_figures(add)

    REPORT_INPUTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {REPORT_INPUTS_PATH.relative_to(REPO_ROOT)}: {len(lines)} lines, {tables_written} tables, {figures_written} figures")


if __name__ == "__main__":
    main()
