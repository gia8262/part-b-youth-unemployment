"""Step 7: assemble outputs/report_inputs.md for the report and deck writers.

Reads
    data/raw/pull_log.csv
    data/processed/panel_stage1.csv, panel_stage2.csv, data_dictionary.csv
    outputs/tables/tab_*.csv
    outputs/tables/panel_summary.json, descriptives_summary.json, stage1_summary.json, stage2_summary.json
    outputs/figures/captions.md

Writes
    outputs/report_inputs.md   the numbers to quote, grouped by report section, then every
                               table and every figure with its caption

Every number in the file is read from an output of scripts 01-06, or from a constant those
scripts use, so re-running the pipeline and then this script updates the whole file. The
sentences around the numbers are written here. Where a sentence states a direction or a
comparison (lower, fewer, significant, ...) it is chosen from the numbers; the explanatory
remarks are marked as such in the text and should be re-read if the results change.

Two words are kept apart throughout: 'low reliability' is Eurostat's flag on a survey
estimate; 'significant' is the result of a test at the 5% level.

Run from the repository root:  python src/07_report_inputs.py
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from modelling import (
    BOOTSTRAP_REPETITIONS,
    LARGE_ERROR_THRESHOLD,
    LARGE_OVER_COLUMN,
    LARGE_UNDER_COLUMN,
    SIGNIFICANCE_LEVEL,
    SMALL_POPULATION_THRESHOLD,
    TIE_TOLERANCE,
    VIF_THRESHOLD,
    lowest_rate_in_high_need_group,
)
from utils import (
    AI_GRANULARITY_COLUMN,
    COVID_TARGET_YEARS,
    EU27_COUNTRY_NAMES,
    FIGURES_DIR,
    MAX_CARRY_FORWARD_YEARS,
    MIN_REGIONS_FOR_MEDIAN,
    MISSING_SHARE_LIMIT_PCT,
    PREDICTIVE_QUESTION,
    PROCESSED_DATA_DIR,
    PULL_LOG_PATH,
    REPO_ROOT,
    RESEARCH_QUESTION,
    STAGE1_TEST_YEARS,
    STAGE1_TRAIN_YEARS,
    STAGE1_VALIDATION_YEAR,
    STAGE2_EXTRA_FEATURES,
    STAGE2_TEST_YEAR,
    STAGE2_TRAIN_YEAR,
    TABLES_DIR,
    TARGET_COLUMN,
    as_markdown,
    feature_label,
    format_parameters,
    in_sentence,
    join_names,
    model_tables_used,
    read_summary,
    read_table,
    require_output,
)

REPORT_INPUTS_PATH = REPO_ROOT / "outputs" / "report_inputs.md"
EUROSTAT_DATABASE_LINK = "https://ec.europa.eu/eurostat/data/database"
MAX_ROWS_SHOWN = 30   # longer tables are shown in part, with a pointer to the file
TRAIN_SPAN = f"{STAGE1_TRAIN_YEARS[0]}-{STAGE1_TRAIN_YEARS[-1]}"
FIT_SPAN = f"{STAGE1_TRAIN_YEARS[0]}-{STAGE1_VALIDATION_YEAR}"
TEST_SPAN = f"{STAGE1_TEST_YEARS[0]}-{STAGE1_TEST_YEARS[-1]}"
COVID_SPAN = f"{COVID_TARGET_YEARS[0]}-{COVID_TARGET_YEARS[-1]}"
# A change in RMSE below this many points is called immaterial in the insights: it is a
# fraction of the gaps between model families, which are 0.2 to 0.8 points on the test set.
MATERIAL_CHANGE_POINTS = 0.1
# Why the team's side interest, junior positions, is not part of the analysis (limitations).
JUNIOR_POSITIONS_NOTE = (
    "Junior positions, the team's side interest, could not be studied with official data: Eurostat publishes no "
    "figures on junior or entry-level vacancies by region (catalogue checked on 25 November 2026). The closest "
    "official measure of labour demand that covers almost every region is the share of online job ads for ICT "
    "specialists, which is part of the Stage 2 models. A count of job ads that contain the word 'junior' on a "
    "commercial job site was considered and left out: one snapshot of one site in eight countries is too weak "
    "a basis for a statement about regions.")

# Title and reading note for every table, in file order.
TABLE_NOTES = {
    "tab_01_download_summary": (
        "Eurostat datasets pulled",
        "Dataset codes, content, filters, coverage, data checks and one access link per table. Source list for the "
        "data section. The column of NUTS 2 codes counts codes of every NUTS version; table 4 gives the match with NUTS 2024."),
    "tab_02_ict_ai_granularity_by_country": (
        "Territorial level per country, ICT survey and AI tables",
        "Shows which countries publish only NUTS 1 or national figures. Levels are those of the published code: for "
        "the five countries that are one NUTS 2 region (CY, EE, LU, LV, MT) the national figure is the regional figure, "
        "and a NUTS 1 unit that is the whole country (DK, LT) counts as national in the panels."),
    "tab_03_nuts_code_changes": ("Regions affected by NUTS code changes", "How old region codes were mapped to NUTS 2024."),
    "tab_04_geo_code_check_by_dataset": (
        "NUTS 2 codes per dataset against NUTS 2024", "Which datasets still carry codes of older NUTS versions."),
    "tab_05_missing_rule_30pct": (
        "Missing share per feature and the 30% rule",
        "Features that fail the rule and the decisions taken; the last count column shows how many of the missing "
        "cells Eurostat withheld for low reliability. The report quotes the missing shares of this table."),
    "tab_06_missing_by_country": (
        "Missing share (%) by country and feature before imputation",
        "Shows in which countries the gaps are concentrated."),
    "tab_07_granularity_shares": ("Share of region-years per territorial level", "Numbers for the granularity limitation."),
    "tab_08_imputation_summary": (
        "Imputed cells per feature and method",
        "Own last published value, country-year median, parent value. The shares here are of all region-years of the "
        "feature years (every region, published target or not), so they differ from the shares of panel rows in table 5."),
    "tab_09_panel_row_counts": ("Rows left after each preparation step", "Quote these in the data preparation section."),
    "tab_10_target_flags": ("Eurostat flags on the target", "Low reliability (u) and break in series (b)."),
    "tab_11_sample_composition_by_country": (
        "Sample composition by country", "Regions, region-years, coverage and low-reliability share."),
    "tab_12_sample_composition_by_year": (
        "Sample composition by target year", "Region-years, mean and median of the target, flag shares."),
    "tab_13_descriptive_statistics": (
        "Descriptive statistics of the target and features",
        "Features as they enter the models (lag 1); logged variables also on the raw scale."),
    "tab_14_iqr_outliers": (
        "Values outside the 1.5 x IQR fences",
        "Inspected, none removed. The last column gives the skewness of the three logged variables before the log."),
    "tab_15_correlation_with_target": ("Correlation of each lagged feature with the target", "Numbers behind the heatmap."),
    "tab_16_high_feature_correlations": ("Feature pairs with |r| of 0.80 or more", "Multicollinearity."),
    "tab_17_stage1_model_comparison": (
        "Stage 1 model comparison", "The main results table: baselines and five models in two specifications."),
    "tab_18_stage1_hyperparameters": (
        "Stage 1 tuned hyperparameters", "With the method by which each was chosen; the test years are never used."),
    "tab_19_stage1_ols_coefficients": (
        "Stage 1 OLS coefficients with standard errors clustered by region",
        "Country dummies are estimated but not listed. Each coefficient has its VIF beside it; the last columns hold "
        "the tests of the regression assumptions."),
    "tab_20_stage1_ols_vif": (
        "Stage 1 variance inflation factors",
        "Multicollinearity check of the linear model, among the numeric features and in the full design."),
    "tab_21_stage1_lasso_coefficients": (
        "Stage 1 LASSO coefficients",
        "Which coefficients survive the penalty, for the cross-validated alpha and for the alpha of the validation year."),
    "tab_22_stage1_permutation_importance": (
        "Stage 1 permutation importance on the test set", "Preferred model of each specification."),
    "tab_23_stage1_error_direction": (
        "Stage 1 error direction",
        "Under- and over-prediction, and how well high-need regions are flagged (with recall and precision)."),
    "tab_24_stage1_residuals_by_country": ("Stage 1 test residuals by country", "Preferred model."),
    "tab_25_stage1_residuals_by_gdp_tercile": ("Stage 1 test residuals by GDP tercile", "Preferred model."),
    "tab_26_stage1_ten_largest_errors": ("Stage 1 ten largest test errors", "With possible reasons taken from the data."),
    "tab_27_stage1_robustness": (
        "Stage 1 robustness checks",
        "Appendix table; every row with the bootstrap interval of its difference to persistence."),
    "tab_28_stage1_test_predictions": (
        "Stage 1 test-set predictions of every model", "Input of the residual map; one row per region-year."),
    "tab_29_stage2_model_comparison": (
        "Stage 2 model comparison with and without AI and job-ad features",
        "Answers the second half of the research question."),
    "tab_30_stage2_hyperparameters": (
        "Stage 2 tuned hyperparameters", "Chosen by 5-fold cross-validation on the training year."),
    "tab_31_stage2_permutation_importance": (
        "Stage 2 permutation importance on the test set", "Where the AI and job-ad features rank."),
    "tab_32_stage2_sensitivity_without_country": (
        "Stage 2 sensitivity without the country feature",
        "Checks whether the AI and job-ad features help when the country is not known to the model."),
    "tab_33_stage2_error_direction": ("Stage 2 error direction", "Preferred Stage 2 model against persistence."),
    "tab_34_forecast_2026_by_region": (
        "Forward prediction for 2026 by region",
        "The stakeholder-facing output, sorted from highest to lowest predicted rate; regions without a prediction last."),
    "tab_35_stage1_indicator_groups": (
        "The research question group by group",
        "How each group of indicators predicts on its own (a model that sees only that group), the direction of "
        "its correlations with the target, and the error of the full model without it."),
}

# Existing analyses that were consulted (the course brief asks for them to be disclosed).
EXISTING_ANALYSES = [
    "Regional unemployment prediction with machine learning on 198 NUTS 2 regions, 2000-2019 (University of Molise, "
    "Economics and Statistics Discussion Paper 25/101, 2025): tree-based models outperform regression.",
    "Celbis, M. G. (2023), \"Unemployment in Rural Europe: A Machine Learning Perspective\", Applied Spatial Analysis "
    "and Policy 16, 1071-1095 (individual-level, tree ensembles, SHAP).",
    "\"The geography of artificial intelligence in European regions: innovation, exposure and use\", Regional Studies "
    "60(1), 2026 (maps AI adoption across NUTS 2, uses `isoc_r_eb_ain2`).",
    "OECD (2025), \"Emerging divides in the transition to artificial intelligence\" (regional AI adoption vs Regional "
    "Innovation Scoreboard).",
    "Grigorescu et al. (2025), Systems 13(8):649 (NEET and digital indicators, country level).",
    "Cedefop / ESRI, \"Determinants of Regional Youth Employment\" (Cowork4YOUTH project report).",
    "Eurostat Statistics Explained articles: \"Unemployment statistics at regional level\", \"Digital society "
    "statistics at regional level\".",
]


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def format_p_value(p_value: float) -> str:
    """'< 0.001' for very small p-values, otherwise '= 0.012'."""
    return "< 0.001" if p_value < 0.001 else f"= {p_value:.3f}"


def interval_text(low: float, high: float) -> str:
    """'-0.55 to -0.07 (significant)' or '-0.35 to +0.12 (not significant)' for an RMSE difference
    to a reference; significant means that the 95% bootstrap interval lies below zero."""
    return f"{low:+.2f} to {high:+.2f} ({'significant' if high < 0 else 'not significant'})"


# --------------------------------------------------------------------------- #
# Sections 1 to 4: question, data, preparation, descriptives
# --------------------------------------------------------------------------- #
def write_header(add, data: dict) -> None:
    """Title, the dataset access link and the table of contents."""
    downloads = data["downloads"]
    eurostat_pulls = data["pull_log"][~data["pull_log"]["code"].str.startswith("GISCO")]
    pull_dates = sorted(eurostat_pulls["pull_date"].str[:10].unique())
    add("# Report inputs: Part B, predicting regional youth unemployment in the EU")
    add("")
    add(f"Generated by `src/07_report_inputs.py` on {datetime.now():%Y-%m-%d %H:%M} from the outputs of scripts 01-06. "
        "Every number below is read from a file in `outputs/` or `data/processed/`; do not edit this file by hand, "
        "re-run the script instead.")
    add("")
    add("**Dataset access link (goes at the top of the report).** The brief asks for access to the exact data used. "
        "That is the folder `data/` of this repository: `data/raw/` (the Eurostat tables as downloaded) and "
        "`data/processed/` (the panels built from them); `data/README.md` describes every file. The link itself "
        "is left open here for the team to fill in. "
        f"Source of every table: Eurostat open database, {EUROSTAT_DATABASE_LINK} ({len(downloads)} tables pulled, "
        f"{model_tables_used(data['dictionary'])} of them used in the models; each with its own link, code and "
        f"filters in section 8, table 1). Data were pulled through the Eurostat API on {join_names(pull_dates)}. "
        "Maps use GISCO NUTS 2024 boundaries (© EuroGeographics for the administrative boundaries).")
    add("")
    add("Contents: 1 Question and design, 2 Data and limitations, 3 Data preparation, 4 Descriptive findings, "
        "5 Stage 1 models, 6 Stage 2 and the 2026 prediction, 7 Insights, decisions, explanations and disclosures, "
        "8 All tables, 9 All figures with captions.")


def write_question(add, data: dict) -> None:
    """Section 1: the predictive question, the stakeholder and the design."""
    panel1, panel2 = data["panel1"], data["panel2"]
    add("\n## 1. Question and design (objective and predictive goal)\n")
    add(f"- **Research question (the team's wording):** {RESEARCH_QUESTION}")
    add(f"- **Focused predictive question** (the brief asks for one; it is the research question made testable): "
        f"{PREDICTIVE_QUESTION}")
    add("- **Unit of observation:** NUTS 2 region x year, EU27. **Target:** unemployment rate of people aged 15-29, "
        "% of the labour force of that age (Eurostat `lfst_r_lfu3rt`).")
    add("- **Stakeholder and use:** regional and national policymakers who allocate youth employment funding (ESF+, "
        "Youth Guarantee). The regional youth unemployment rate has served as an eligibility criterion for such "
        "funding, so a prediction one year ahead shows where to direct money and training before the official "
        "figure of that year is published.")
    add("- **Consequences of errors:** under-prediction means a region in trouble is missed; over-prediction diverts "
        "money from other regions. Both directions are reported in section 5.")
    add(f"- **Stage 1:** target years {panel1['year'].min()}-{panel1['year'].max()}, features one year earlier. "
        f"**Stage 2:** target years {panel2['year'].min()}-{panel2['year'].max()}, the same features plus AI adoption "
        f"and the ICT-specialist share of online job ads; then a prediction for {panel2['year'].max() + 1}.")
    add(f"- **Evaluation:** train on target years {TRAIN_SPAN}, tune on {STAGE1_VALIDATION_YEAR}, test on {TEST_SPAN}; "
        "GroupKFold by region for generalisation to unseen regions. RMSE is the primary metric: it is in percentage "
        "points of the target and penalises large misses, which occur in high-unemployment regions and are the "
        "costly ones for a funder.")


def write_data(add, data: dict) -> None:
    """Section 2: the dataset and its limitations, each with its number."""
    panel1, panel2, rows_at = data["panel1"], data["panel2"], data["rows_at"]
    downloads, flags, by_year, granularity = data["downloads"], data["flags"], data["by_year"], data["granularity"]
    panel_summary, stage2 = data["panel_summary"], data["stage2"]
    add("\n## 2. Data and limitations\n")
    add(f"- {len(downloads)} Eurostat tables pulled, {model_tables_used(data['dictionary'])} used in the models "
        f"(table 1). Latest Eurostat update among them: {downloads['eurostat_last_update'].max()}. Data check after "
        f"import: {int(downloads['duplicate_series'].sum())} duplicate series in the raw tables and "
        f"{sum(panel_summary['duplicate_region_year_keys'].values())} duplicate region-year keys in the panels "
        "(exact match on the key columns).")
    add(f"- Regions: {rows_at('stage 1', 1) // panel1['year'].nunique()} EU27 NUTS 2 regions (NUTS 2024). "
        f"Stage 1 panel: **{len(panel1):,} region-years** in {panel1['geo'].nunique()} regions; "
        f"**{rows_at('stage 1', 4):,}** have a lagged target and form the modelling sample. "
        f"Stage 2 panel: {len(panel2)} region-years, {rows_at('stage 2', 4)} in the modelling sample.")

    missing = panel_summary["target_missing"]["stage 1"]
    top_countries = list(missing["missing_by_country"].items())[:3]
    not_withheld = missing["missing"] - missing["missing_withheld_low_reliability"]
    add(f"- **The target is not missing at random:** of the {missing['grid_region_years']:,} possible region-years, "
        f"{missing['missing']} have no published rate, most of them in "
        + join_names([f"{country} ({count})" for country, count in top_countries])
        + f". Eurostat withheld {missing['missing_withheld_low_reliability']} of the {missing['missing']} because too "
        f"few unemployed young people were in the survey sample (flag u without a value); the other {not_withheld} "
        "have no figure for other reasons, mainly regions that did not exist under their current borders in the "
        f"first years. The median total unemployment rate of the rows without a rate is "
        f"{missing['total_unemployment_median_missing_rows']:.1f}% "
        f"against {missing['total_unemployment_median_published_rows']:.1f}% in the published rows. The gap depends "
        "on the value itself (small regions with low unemployment), so the sample over-represents regions with "
        f"higher unemployment and the results describe regions with a publishable rate. "
        f"{len(missing['regions_never_published'])} regions never have one "
        f"({', '.join(missing['regions_never_published'])}).")

    stage1_flags = flags[flags["panel"].str.startswith("stage 1")].iloc[0]
    stage2_flags = flags[flags["panel"].str.startswith("stage 2")].iloc[0]
    last_break_year = int(by_year.loc[by_year["series_break_pct"].idxmax(), "year"])
    add(f"- **Survey-based target with reliability flags:** among the published Stage 1 values, "
        f"{int(stage1_flags['low_reliability_u'])} ({stage1_flags['low_reliability_u_pct']:.1f}%) carry the "
        f"low-reliability flag (u) and {int(stage1_flags['break_in_series_b'])} "
        f"({stage1_flags['break_in_series_b_pct']:.1f}%) a break-in-series flag (b); in {last_break_year} the break "
        f"flag applies to {by_year['series_break_pct'].max():.0f}% of values. In the Stage 2 years the "
        f"low-reliability share is {stage2_flags['low_reliability_u_pct']:.1f}%.")

    ict_column = "hh_internet_access_lag1"
    ict, ai = granularity.loc[("stage 1", ict_column)], granularity.loc[("stage 2", "ai_ent_share_lag1")]
    ict_levels = panel1.groupby(f"{ict_column}_granularity")["country_name"].unique()
    ict_parts = [f"{ict['NUTS2_pct']:.1f}% of Stage 1 region-years have a NUTS 2 value"]
    for level, share_column, wording in (("NUTS1", "NUTS1_pct", "a NUTS 1 value"), ("national", "national_pct", "a national value")):
        if ict[share_column] > 0:
            ict_parts.append(f"{ict[share_column]:.1f}% {wording} ({join_names(sorted(ict_levels[level]))})")
    ict_parts.append(f"{ict['predecessor_region_pct']:.1f}% the value of an older, larger region")
    ict_parts.append(f"{ict['imputed_pct']:.1f}% are imputed")
    shift = stage2["ai_adoption_shift"]
    add("- **Granularity mismatch:** for the household and individual ICT indicators, " + ", ".join(ict_parts) + ". "
        f"For enterprise AI adoption only **{ai['NUTS2_pct']:.1f}%** of the {len(panel2)} Stage 2 region-years have "
        f"a regional figure; {ai['NUTS1_pct']:.1f}% use a NUTS 1 and {ai['national_pct']:.1f}% a national figure "
        f"(table 2 lists the countries). In {shift['regions_changing_level']} of the {shift['regions_in_both_years']} "
        "regions that are in the modelling sample in both Stage 2 years the level of the AI adoption figure changes "
        "from one year to the next "
        f"({shift['countries_changing_level']}), which adds noise to the comparison with and without AI.")
    never_regional = panel2.groupby(["geo", "region_name"])[f"{ict_column}_granularity"].agg(
        lambda levels: (levels == "imputed").all())
    never_regional_ict = [f"{region_name} ({geo})" for (geo, region_name), all_imputed in never_regional.items() if all_imputed]
    if never_regional_ict:
        add(f"- For {join_names(never_regional_ict)} the ICT survey tables hold no value in the Stage 2 feature years; "
            "these regions carry the median of the other regions of their country, which is flagged as imputed.")
    add(f"- **AI adoption** is measured only for enterprises with 10 or more employees and only since "
        f"{STAGE2_TRAIN_YEAR - 1}, so Stage 2 is a two-year panel. It also rose fast: the regional mean is "
        f"{shift['mean_train']:.1f}% in the feature year of the training rows, {shift['mean_test']:.1f}% in that of "
        f"the test rows and {shift['mean_forecast']:.1f}% in the forecast rows; "
        f"{shift['test_rows_above_train_max_pct']:.0f}% of the test regions lie above every training value.")
    code_changes = data["code_changes"]
    add(f"- **NUTS boundary changes:** {len(code_changes)} of the regions are affected by code changes "
        f"({int(code_changes['treatment'].str.startswith('recode').sum())} relabelled, "
        f"{int(code_changes['treatment'].str.startswith('split').sum())} split or reshaped; table 3). "
        "Split regions inherit feature values of the old region for earlier years; the target is never inherited.")
    oja = granularity.loc[("stage 2", "oja_ict_specialist_share_lag1")]
    add("- **Online job ads** cover only the online channel and over-represent some sectors and countries (Eurostat "
        f"labels the table experimental). In the Stage 2 panel {oja['NUTS2_pct']:.1f}% of region-years have their own "
        f"regional share, {oja['predecessor_region_pct']:.1f}% the share of an older, larger region and "
        f"{oja['imputed_pct']:.1f}% an imputed one.")
    add("- **Prediction, not causation:** features are associational; the digital indicators overlap strongly with "
        "each other, GDP and education (section 4).")
    write_publication_lag(add, data)
    for series_break in panel_summary["series_breaks_in_latest_feature_year"]:
        if series_break["notable"]:
            add(f"- **Break in a series that feeds the forecast:** the {series_break['year']} figure for "
                f"{in_sentence(series_break['label'])} in {series_break['country_name']} carries Eurostat's "
                f"break-in-series flag and lies {abs(series_break['mean_change_points']):.0f} points "
                f"{'above' if series_break['mean_change_points'] > 0 else 'below'} the previous one "
                f"({series_break['mean_change_in_sd']:+.1f} standard deviations of the indicator). It enters only the "
                f"2026 predictions for {series_break['country_name']} ({series_break['regions']} regions carry the "
                "figure directly; a region without its own value takes their median), which therefore rest on a "
                "figure that is not comparable with earlier years.")


def write_publication_lag(add, data: dict) -> None:
    """The limitation that some features are published late (part of section 2)."""
    carried = [label.replace(" (log PPS)", "") for label in data["stage2"]["forecast_2026"]["features_carried_forward"]]
    if not carried:
        return
    one = len(carried) == 1
    preferred_specification = data["stage1"]["preferred_overall"]["specification"]
    importance = data["importance1"][data["importance1"]["specification"] == preferred_specification]
    ranks = importance[importance["label"].str.replace(" (log PPS)", "", regex=False).isin(carried)]
    rank_text = join_names([f"{in_sentence(row.label.replace(' (log PPS)', ''))} ranks {row.rank} of {len(importance)}"
                            for row in ranks.itertuples()])
    add(f"- **Publication lag:** {join_names(carried)} for the latest feature year {'is' if one else 'are'} not "
        f"published yet, so the 2026 prediction uses the latest published value for {'it' if one else 'them'}. "
        "The same lag exists in the test years: a figure of year t-1 that Eurostat releases more than a year later "
        "would not be available to a forecaster in real time, who would use one a year older. "
        f"{'This feature carries' if one else 'These features carry'} little weight in the preferred model "
        f"(permutation importance, table 22: {rank_text}).")


def write_preparation(add, data: dict) -> None:
    """Section 3: rows, the 30% rule, imputation, leakage and transformations."""
    rows_at, missing_rule, panel_summary = data["rows_at"], data["missing_rule"], data["panel_summary"]
    dropped = missing_rule[missing_rule["decision"] == "drop"]
    kept = missing_rule[missing_rule["decision"] == "keep"].sort_values("missing_after_fill_pct", ascending=False)
    failing = missing_rule[missing_rule["fails_30pct_rule"] == "yes"]
    add("\n## 3. Data preparation\n")
    for label in ("stage 1", "stage 2"):
        dropped_rows = panel_summary["rows_dropped_predictor_not_published"][label]
        add(f"- Rows, {label.capitalize()}: {rows_at(label, 1):,} region-years in the grid -> {rows_at(label, 2):,} "
            f"with a published target -> {rows_at(label, 3):,} with all features after imputation (the panel file) "
            f"-> {rows_at(label, 4):,} that also have a published target for the year before (the modelling sample; "
            f"table 9). Dropped at the third step: {join_names(dropped_rows) if dropped_rows else 'none'}"
            + (" (no published total unemployment rate for the year before)." if dropped_rows else "."))
    add(f"- **{MISSING_SHARE_LIMIT_PCT:.0f}% rule:** {len(failing)} features fail it: "
        + "; ".join(f"`{row.feature}` ({row.missing_after_fill_pct:.1f}% missing)" for row in failing.itertuples())
        + ". Decisions (22 November 2026):")
    for row in dropped.itertuples():
        add(f"  - `{row.feature}` dropped: {row.reason}.")
    add(f"- {len(kept)} features are kept: {int((kept['evaluated_on'] == 'stage 1 rows').sum())} structural features "
        f"and {int((kept['evaluated_on'] == 'stage 2 rows').sum())} Stage 2 additions. Highest missing shares among "
        "them before imputation: "
        + ", ".join(f"`{row.feature}` {row.missing_after_fill_pct:.1f}%" for row in kept.head(4).itertuples()) + ".")

    gaps = panel_summary["feature_gaps"]["stage 1"]
    add(f"- **How much is imputed:** {gaps['imputed_cells']:,} of the {gaps['feature_cells']:,} feature cells of the "
        f"Stage 1 panel ({gaps['imputed_cells_pct']:.1f}%); {gaps['rows_with_an_imputed_feature_pct']:.1f}% of "
        "region-years have at least one imputed feature (tables 5 and 8).")
    add(f"- **Imputation rule (one order for every gap):** a missing value takes the region's own most recent "
        f"published value, if it is at most {MAX_CARRY_FORWARD_YEARS} years old; otherwise the median of the regions "
        f"of its country in that year (median imputation, applied within a country; at least {MIN_REGIONS_FOR_MEDIAN} "
        "regions must be observed); otherwise the published NUTS 1 or national value. Every filled cell is flagged. "
        "No value from a later year is ever used: gaps are not interpolated, because an interpolated value of year "
        "t-1 would contain the value of year t or later.")
    add("- **Exception, total unemployment rate:** it is the strongest predictor, and the median of the other regions "
        "of a country is a poor stand-in for it, so it is only carried forward from the region's own series. A row "
        "without it is dropped (see the row counts above) and a region without it gets no 2026 prediction.")
    withheld_features = sorted(gaps["by_feature"].items(), key=lambda item: item[1]["withheld_cells"], reverse=True)
    listed = [(feature, counts) for feature, counts in withheld_features[:4] if counts["withheld_cells"] > 0]
    listed_withheld = sum(counts["withheld_cells"] for _, counts in listed)
    withheld_text = join_names([f"{in_sentence(feature_label(feature))} ({counts['withheld_cells']} of "
                                f"{counts['imputed_cells']} gaps)" for feature, counts in listed])
    add(f"- **Why feature values are missing:** {gaps['withheld_cells']:,} of the {gaps['imputed_cells']:,} filled "
        f"cells ({gaps['withheld_pct_of_imputed']:.0f}%) are regional estimates that Eurostat withheld because the "
        f"sample was too small: {withheld_text}"
        + (f", and {gaps['withheld_cells'] - listed_withheld} cells in other indicators" if gaps["withheld_cells"] > listed_withheld else "")
        + ". (Gap counts are on the rows of the panel; table 5 is evaluated one step earlier and can show one row "
        "more.) These are not missing at random (the estimate is small). The other "
        "gaps are indicators that a country reports every second year or, in some years, not at regional level; "
        "they are missing at random given country and year (table 6). The robustness check with native missing "
        "values (table 27) shows whether the filling matters for the prediction.")
    lag_check = panel_summary["lag_check"]["panel_stage1"]
    add("- **Leakage rules:** all predictors are observed in t-1. NEET, same-year unemployment and the unemployment "
        "ratio are not in the panels. The lagged target is used only in the autoregressive specification and is "
        f"never imputed. Checked on the values: all {lag_check['feature_cells_compared']:,} feature cells of the "
        f"Stage 1 panel hold the value assigned to the region for year t-1 "
        f"({gaps['feature_cells'] - gaps['imputed_cells']:,} published, {gaps['imputed_cells']:,} filled in); none "
        f"holds a value of year t or later ({lag_check['feature_cells_differing']} differ).")
    density = data["granularity"].loc[("stage 1", "log_population_density_lag1")]
    add(f"- **Population density** is not published for {density['derived_pct']:.1f}% of Stage 1 region-years and "
        "for no region in the latest year; there it is computed as population / area, with the area implied by the "
        "region's latest published density (Eurostat's land area for the two regions that never have one). These "
        "cells are marked `derived`.")
    logged = data["outliers"].dropna(subset=["skewness_before_log"])
    target_skewness = data["outliers"].set_index("variable").loc[TARGET_COLUMN, "skewness"]
    add("- **Transformations:** natural log of the three size variables, which have long right tails (skewness before "
        "and after the log: "
        + "; ".join(f"{in_sentence(row.label)} {row.skewness_before_log:.2f} -> {row.skewness:.2f}" for row in logged.itertuples())
        + f"). The target (skewness {target_skewness:.2f}) stays in percent, so that errors are in percentage points "
        "and large misses in high-unemployment regions count fully. Country as one-hot (linear models) or category "
        f"code (trees); year numeric plus a COVID flag for target years {COVID_SPAN}.")
    add("- **Outliers:** inspected with boxplots and the 1.5 x IQR rule (figure 5, table 14); none removed, because "
        "very high youth unemployment is the phenomenon under study, not an error.")


def write_descriptives(add, data: dict) -> None:
    """Section 4: what the data show about the predictive problem."""
    panel1, by_year, facts = data["panel1"], data["by_year"].sort_values("year"), data["descriptives"]
    target = panel1[TARGET_COLUMN]
    add("\n## 4. Descriptive findings\n")
    add(f"- Target, Stage 1 panel: mean {target.mean():.1f}%, median {target.median():.1f}%, standard deviation "
        f"{target.std():.1f}, range {target.min():.1f}% to {target.max():.1f}%; "
        f"{facts['share_above_very_high_rate_pct']:.1f}% of region-years above {facts['very_high_rate_pct']:.0f}%.")
    thinnest_year = int(by_year.loc[by_year["region_years"].idxmin(), "year"])
    regions_by_year = by_year.set_index("year")["region_years"]
    add(f"- Median by year: {by_year['median_youth_unemp_rate'].iloc[0]:.1f}% in {int(by_year['year'].iloc[0])}, "
        f"{by_year['median_youth_unemp_rate'].iloc[-1]:.1f}% in {int(by_year['year'].iloc[-1])}; published regions "
        f"fall from {int(regions_by_year[thinnest_year - 1])} in {thinnest_year - 1} to "
        f"{int(regions_by_year[thinnest_year])} in {thinnest_year} ({int(regions_by_year.iloc[0])} in "
        f"{int(regions_by_year.index[0])}).")
    add(f"- **Persistence:** the correlation between the rate in t and in t-1 is {facts['persistence_correlation']:.3f}; "
        f"predicting 'no change' has an RMSE of {facts['no_change_rmse']:.2f} points over all years. "
        f"{facts['variance_share_between_regions_pct']:.1f}% of the variance of the target lies between regions and "
        f"{facts['variance_share_between_countries_pct']:.1f}% between countries.")
    correlations = data["correlations"]
    structural_correlations = correlations[correlations["group"] != "autoregressive"]
    strongest = structural_correlations.reindex(structural_correlations["pearson_r"].abs().sort_values(ascending=False).index)
    add("- Strongest correlations of lagged features with the target: "
        + "; ".join(f"{row.label} {row.pearson_r:+.2f}" for row in strongest.head(5).itertuples()) + ".")
    digital = structural_correlations[structural_correlations["group"] == "digital"]
    add(f"- The {len(digital)} digital indicators correlate between {digital['pearson_r'].min():+.2f} and "
        f"{digital['pearson_r'].max():+.2f} with the target; {len(data['high_pairs'])} feature pairs have |r| of 0.80 "
        "or more (table 16).")
    add(f"- NEET is left out of the predictors because it overlaps with the target: the two correlate "
        f"{facts['neet_correlation_with_target']:.2f} in the same year ({facts['neet_region_years']:,} region-years).")


# --------------------------------------------------------------------------- #
# Section 5: Stage 1
# --------------------------------------------------------------------------- #
def write_stage1_comparison(add, data: dict) -> None:
    """Section 5, first part: sample, tuning, the comparison table and the preferred model."""
    stage1, comparison = data["stage1"], data["comparison1"]
    preferred, by_spec = stage1["preferred_overall"], stage1["preferred_by_specification"]
    validation_column = f"validation_rmse_{STAGE1_VALIDATION_YEAR}"
    add("\n## 5. Stage 1 models and evaluation\n")
    add(f"- Sample {stage1['sample_rows']:,} region-years: training {stage1['train_rows']:,} ({TRAIN_SPAN}), "
        f"validation {stage1['validation_rows']} ({STAGE1_VALIDATION_YEAR}), test {stage1['test_rows']} ({TEST_SPAN}). "
        f"Final models are refitted on {FIT_SPAN} before testing.")
    add(f"- **Tuning:** decision tree, random forest and gradient boosting by grid search scored on the "
        f"{STAGE1_VALIDATION_YEAR} validation year; the LASSO penalty by 5-fold cross-validation grouped by region on "
        f"{TRAIN_SPAN} (table 18). Every reported random forest has {stage1['forest_trees']:,} trees, to limit how "
        "much its test RMSE varies with the random seed; section 6 gives the measured range for the preferred "
        "Stage 2 forest.")
    add(f"- **Baselines on the test set:** persistence RMSE {stage1['persistence_test_rmse']:.2f} points; country "
        f"mean {stage1['country_mean_test_rmse']:.2f}.")
    shown = comparison[["specification", "model", validation_column, "test_rmse", "test_mae", "test_r2",
                        "rmse_minus_persistence_ci95_low", "rmse_minus_persistence_ci95_high",
                        "significantly_better_than_persistence", "group_kfold_rmse"]]
    add("\n" + as_markdown(shown, digits=3) + "\n")
    add("  Columns `rmse_minus_persistence_ci95_*` give the 95% bootstrap interval of the difference in test RMSE to "
        f"persistence (the test regions redrawn {BOOTSTRAP_REPETITIONS:,} times); an interval below zero means the "
        f"model is significantly better at the {100 * SIGNIFICANCE_LEVEL:.0f}% level. Ten models are compared and no "
        "correction for multiple comparisons is made, so read 'significant' as a description of this test set.")
    add(f"- **Preferred model:** {stage1['preferred_overall_selection_sentence']} "
        f"Its test RMSE is {preferred['test']['rmse']:.2f} points, MAE {preferred['test']['mae']:.2f}, R squared "
        f"{preferred['test']['r2']:.3f}.")
    split = preferred["reliability_split"]
    all_rows, unflagged, flagged = (split["all_test_rows"], split["without_low_reliability_flag"],
                                    split["with_low_reliability_flag"])
    add("  - How far the gain over persistence depends on noisy survey values: difference in test RMSE to persistence "
        f"{all_rows['rmse_minus_persistence']:+.2f} on all {all_rows['n_test']} test rows (interval "
        f"{interval_text(all_rows['ci95_low'], all_rows['ci95_high'])}); {unflagged['rmse_minus_persistence']:+.2f} on "
        f"the {unflagged['n_test']} rows without the low-reliability flag "
        f"({interval_text(unflagged['ci95_low'], unflagged['ci95_high'])}); {flagged['rmse_minus_persistence']:+.2f} on "
        f"the {flagged['n_test']} flagged rows ({interval_text(flagged['ci95_low'], flagged['ci95_high'])}).")
    for specification, entry in by_spec.items():
        add(f"- Best {specification} model: {entry['model_label']}, test RMSE {entry['test']['rmse']:.2f} "
            f"({entry['test_rmse_vs_persistence_pct']:+.1f}% against persistence), MAE {entry['test']['mae']:.2f}; "
            f"GroupKFold RMSE on unseen regions {entry['group_kfold']['rmse']:.2f}; tuned parameters: "
            f"{format_parameters(entry['parameters'])}.")
    best_unseen = comparison[comparison["specification"] != "baseline"].sort_values("group_kfold_rmse").iloc[0]
    kfold_persistence = comparison.loc[comparison["model"].str.contains("persistence"), "group_kfold_rmse"].iloc[0]
    add(f"- **Unseen regions (GroupKFold on {TRAIN_SPAN}):** persistence {kfold_persistence:.2f}; the best model is "
        f"{best_unseen['model']} ({best_unseen['specification']}) with {best_unseen['group_kfold_rmse']:.2f}. The "
        "temporal test and GroupKFold answer different questions: forecasting known regions against predicting "
        "regions the model has never seen.")


def write_stage1_linear_models(add, data: dict) -> None:
    """Section 5, second part: the linear regression with its diagnostics, LASSO, importance."""
    stage1, ols, vif, importance = data["stage1"], data["ols"], data["vif"], data["importance1"]
    structural_ols = ols[(ols["specification"] == "structural") & (ols["term"] != "const")]
    autoregressive_first = ols[ols["specification"] == "autoregressive"].iloc[0]
    first_row = ols[ols["specification"] == "structural"].iloc[0]
    significant = structural_ols[structural_ols["p_value"] < SIGNIFICANCE_LEVEL]

    def vif_note(row) -> str:
        return f" (VIF {row.vif:.0f})" if row.vif > VIF_THRESHOLD else ""

    per_sd = significant.dropna(subset=["effect_of_1sd"])
    per_sd = per_sd.reindex(per_sd["effect_of_1sd"].abs().sort_values(ascending=False).index)
    per_unit = significant[significant["effect_of_1sd"].isna()]
    add(f"- **Linear regression (structural):** R squared {first_row['r2']:.3f} (adjusted {first_row['adj_r2']:.3f}) "
        f"on {int(first_row['n']):,} region-years. {len(significant)} of {len(structural_ols)} coefficients are "
        f"significant at {100 * SIGNIFICANCE_LEVEL:.0f}%. Effect of one standard deviation more, in points of the "
        "target, holding the other variables constant: "
        + "; ".join(f"{row.label} {row.effect_of_1sd:+.2f}{vif_note(row)}" for row in per_sd.itertuples())
        + ". Read per unit: "
        + "; ".join(f"{row.label} {row.coefficient:+.2f} points" for row in per_unit.itertuples())
        + f". A VIF above {VIF_THRESHOLD:.0f} is shown in brackets: such a coefficient cannot be separated from those "
        f"of its near-duplicates and is not interpreted on its own. Reference country of the country dummies: "
        f"{EU27_COUNTRY_NAMES.get(first_row['reference_country'], first_row['reference_country'])}.")
    add("- **Regression assumptions (structural):** linearity and constant variance are checked with the residual "
        f"plot (figure 7); the Breusch-Pagan test gives p {format_p_value(first_row['breusch_pagan_p'])}, so the "
        "variance is not constant. Normality: Q-Q plot (figure 7) and Shapiro-Wilk p "
        f"{format_p_value(first_row['shapiro_wilk_p'])}. Independence: Durbin-Watson {first_row['durbin_watson']:.2f} "
        f"on residuals ordered by region and year, against {autoregressive_first['durbin_watson']:.2f} in the "
        "autoregressive specification (2 means no correlation between consecutive years; adding a lag variable is "
        f"the remedy for dependent observations). Standard errors are clustered by region "
        f"({int(first_row['regions_clustered'])} regions), which makes them robust to unequal variance and to the "
        "correlation between the years of one region. None of this affects the predictions, only how far single "
        "coefficients can be trusted.")
    structural_vif = vif[vif["specification"] == "structural"].sort_values("vif_with_country_dummies", ascending=False)
    above_threshold = int((structural_vif["vif_with_country_dummies"] > VIF_THRESHOLD).sum())
    above_numeric_only = int((structural_vif["vif_numeric_features"] > VIF_THRESHOLD).sum())
    add(f"- **Multicollinearity (structural):** in the fitted model, which includes the country dummies, "
        f"{above_threshold} of {len(structural_vif)} features have a VIF above {VIF_THRESHOLD:.0f}; highest: "
        + ", ".join(f"{row.label} {row.vif_with_country_dummies:.1f}" for row in structural_vif.head(3).itertuples())
        + f". Among the numeric features alone, {above_numeric_only} exceed {VIF_THRESHOLD:.0f} (highest "
        f"{structural_vif['vif_numeric_features'].max():.1f}). This does not harm prediction; the remedy for "
        "interpretation is the LASSO below.")
    for specification, by_tuning in stage1["lasso_tuning"].items():
        main, alternative = by_tuning["main"], by_tuning["alternative"]
        add(f"- **LASSO ({specification}):** with alpha {main['alpha']:.3g} ({main['tuned_by']}) "
            f"{main['numeric_survivors']} of {main['numeric_features']} numeric features survive, "
            f"{main['digital_survivors']} of the {main['digital_features']} digital ones; test RMSE "
            f"{main['test_rmse']:.2f}. With alpha {alternative['alpha']:.3g} ({alternative['tuned_by']}) "
            f"{alternative['numeric_survivors']} survive, {alternative['digital_survivors']} digital; test RMSE "
            f"{alternative['test_rmse']:.2f}. Which coefficients survive depends on how the penalty is chosen, while "
            "the test error hardly does (table 21): the indicators that drop out add little that a linear model can use.")
    for specification in stage1["preferred_by_specification"]:
        part = importance[importance["specification"] == specification].sort_values("rank")
        positive = part["rmse_increase"].clip(lower=0)
        digital_share = 100 * positive[part["group"] == "digital"].sum() / positive.sum()
        add(f"- **Permutation importance ({specification}, {part['model'].iloc[0]}):** "
            + "; ".join(f"{row.label} +{row.rmse_increase:.2f}" for row in part.head(4).itertuples())
            + f". Digital features together: {digital_share:.1f}% of the summed importance.")


def write_indicator_groups(add, data: dict) -> None:
    """Section 5, fourth part: the research question group by group (table 35)."""
    groups, alone = data["indicator_groups"], data["stage2"]["ai_indicators_alone"]
    first = groups.iloc[0]
    add("- **The research question group by group (table 35).** For each group of indicators: the test error of a "
        f"model that sees only that group ({in_sentence(first['model'])}; linear regression in brackets), the "
        "direction of its correlations with the target, and the error of the full structural model without it. "
        f"For comparison: persistence {first['persistence_test_rmse']:.2f}, country mean "
        f"{first['country_mean_test_rmse']:.2f}, full structural model {first['full_structural_test_rmse']:.2f}.")
    for row in groups.itertuples():
        without = ("" if pd.isna(row.without_group_test_rmse) else
                   f"; full model without this group {row.without_group_test_rmse:.2f} "
                   f"({row.rmse_rise_without_group:+.2f})")
        add(f"  - {row.indicator_group.capitalize()} ({row.indicators} indicators): alone RMSE {row.alone_test_rmse:.2f}, "
            f"R squared {row.alone_test_r2:.2f} (linear regression {row.alone_linear_test_rmse:.2f}, "
            f"{row.alone_linear_test_r2:.2f}); correlations with the target {row.correlation_with_target_min:+.2f} to "
            f"{row.correlation_with_target_max:+.2f}, {row.indicators_with_negative_correlation} negative{without}.")
    add(f"  - Enterprise AI adoption and the ICT job-ad share alone (Stage 2 sample, test year {STAGE2_TEST_YEAR}, "
        f"{in_sentence(alone['model'])}): RMSE {alone['alone_test_rmse']:.2f}, R squared {alone['alone_test_r2']:.2f} "
        f"(linear regression {alone['alone_linear_test_rmse']:.2f}, {alone['alone_linear_test_r2']:.2f}); correlation "
        f"with the target {alone['correlation_ai_adoption']:+.2f} and {alone['correlation_ict_job_ads']:+.2f}.")
    add("  - Reading: a group can predict on its own and still add nothing to the full model, when the other "
        "indicators carry the same information. 'Alone' answers how the levels of a group predict youth "
        "unemployment; 'without' answers what the group adds to the others.")


def error_direction_sentence(label: str, entry: dict) -> str:
    """One bullet on both error directions of a model, with the confusion-matrix terms."""
    return (f"{label}: mean error {entry['mean_error_bias']:+.2f} (positive = predicts too low); under-predicted "
            f"{entry['under_predicted_pct']:.0f}% of region-years; under by more than {LARGE_ERROR_THRESHOLD:.0f} "
            f"points: {entry[LARGE_UNDER_COLUMN]}, over by more than {LARGE_ERROR_THRESHOLD:.0f} points: "
            f"{entry[LARGE_OVER_COLUMN]}. Of the {entry['high_need_region_years']} region-years with the highest "
            f"quarter of actual rates (at least {lowest_rate_in_high_need_group(entry['high_need_threshold_pct']):.1f}%), "
            f"{entry['high_need_correctly_flagged']} are predicted above that level, {entry['high_need_missed']} are "
            f"missed, and there are {entry['false_alarms']} false alarms (recall {entry['recall_pct']:.0f}%, precision "
            f"{entry['precision_pct']:.0f}%); among the {entry['high_need_region_years']} highest predictions, "
            f"{entry['high_need_among_top_predictions']} are high-need region-years.")


def write_stage1_errors(add, data: dict) -> None:
    """Section 5, third part: error direction, residuals, largest errors and robustness."""
    stage1, robustness = data["stage1"], data["robustness"]
    add(f"- **Error direction (test set).** The target changed by {stage1['mean_yearly_change_fit_years']:+.2f} points "
        f"a year in {FIT_SPAN} and by {stage1['mean_yearly_change_test_years']:+.2f} in the test years, so a model "
        "fitted on the earlier years carries a fall into years in which the fall had stopped.")
    for label, entry in stage1["error_direction"].items():
        add("  - " + error_direction_sentence(label, entry))
    residuals_country = data["residuals_country"].sort_values("rmse", ascending=False)
    add("- **Residuals by country (preferred model):** largest RMSE in "
        + ", ".join(f"{row.country_name} {row.rmse:.2f}" for row in residuals_country.head(3).itertuples())
        + "; smallest in "
        + ", ".join(f"{row.country_name} {row.rmse:.2f}" for row in residuals_country.tail(3).itertuples())
        + " (table 24).")
    add("- **Residuals by GDP tercile:** "
        + "; ".join(f"{row.gdp_tercile}: RMSE {row.rmse:.2f}, mean error {row.mean_error_bias:+.2f}"
                    for row in data["residuals_gdp"].itertuples()) + ".")
    largest_errors = data["largest_errors"]
    largest_errors = largest_errors.reindex(largest_errors["residual"].abs().sort_values(ascending=False).index)
    add("- **Ten largest errors** (table 26): "
        + "; ".join(f"{row.region} {row.year} ({row.residual:+.1f})" for row in largest_errors.head(5).itertuples())
        + ", ...")
    add("- **Robustness (table 27):**")
    for row in robustness.itertuples():
        interval = interval_text(row.rmse_minus_persistence_ci95_low, row.rmse_minus_persistence_ci95_high)
        add(f"  - {row.specification}, {row.check}: {row.model}, test RMSE {row.test_rmse:.2f} "
            f"({row.rmse_vs_persistence_pct:+.1f}% against persistence {row.persistence_rmse_same_rows:.2f} on the "
            f"same rows, interval of the difference {interval}; n test {row.n_test}).")


# --------------------------------------------------------------------------- #
# Section 6: Stage 2 and the forecast
# --------------------------------------------------------------------------- #
def write_stage2_comparison(add, data: dict) -> None:
    """Section 6, first part: with versus without the AI and job-ad features, and the preferred model."""
    stage2, comparison = data["stage2"], data["comparison2"]
    effect, preferred, shift = stage2["ai_oja_effect"], stage2["preferred"], stage2["ai_adoption_shift"]
    add("\n## 6. Stage 2: AI adoption, digital labour demand and the 2026 prediction\n")
    add(f"- Sample {stage2['sample_rows']} region-years: training {stage2['train_rows']} (target year "
        f"{STAGE2_TRAIN_YEAR}), test {stage2['test_rows']} ({STAGE2_TEST_YEAR}). Hyperparameters are chosen by 5-fold "
        "cross-validation on the training year; year and the COVID flag are constant in one training year and are "
        "left out.")
    add(f"- Baselines on the {STAGE2_TEST_YEAR} test: persistence RMSE {stage2['persistence_test_rmse']:.2f}; country "
        f"mean {stage2['country_mean_test_rmse']:.2f}.")
    models_only = comparison[comparison["specification"] != "baseline"]
    shown = models_only[["specification", "model", "test_rmse_without", "test_rmse_with", "rmse_change_from_adding_ai_oja",
                         "test_rmse_direction", "change_ci95_low", "change_ci95_high", "significant_improvement",
                         "group_kfold_rmse_without", "group_kfold_rmse_with"]]
    add("\n" + as_markdown(shown, digits=3) + "\n")
    add("  ('ai_oja' in a column name stands for the two added features: enterprise AI adoption and the "
        "ICT-specialist share of online job advertisements, OJA.)")
    add(f"- **Does adding AI adoption and the ICT job-ad share help?** Of the {effect['combinations']} model and "
        f"specification combinations, the test RMSE is lower in {effect['test_rmse_lower']}, unchanged in "
        f"{effect['test_rmse_unchanged']} and higher in {effect['test_rmse_higher']}; the change is statistically "
        f"significant (95% bootstrap interval below zero) in {effect['significant_improvements']}. The median change "
        f"is {effect['median_change_test_rmse']:+.3f} points (range {effect['min_change_test_rmse']:+.3f} to "
        f"{effect['max_change_test_rmse']:+.3f}), and {effect['negligible_changes']} of the {effect['combinations']} "
        f"changes are smaller than {effect['negligible_change_points']} points, about what a different random seed "
        f"does to a forest. {stage2['largest_increase_note']} Under GroupKFold the RMSE is lower in "
        f"{effect['group_kfold_lower']}, unchanged in {effect['group_kfold_unchanged']} and higher in "
        f"{effect['group_kfold_higher']}, median change {effect['median_change_group_kfold_rmse']:+.3f}.")
    add(f"- **What this test can and cannot show:** the model learns from one year how regions differ in AI adoption "
        f"(mean {shift['mean_train']:.1f}%) and is applied a year later, when adoption is at {shift['mean_test']:.1f}% "
        f"and {shift['test_rows_above_train_max_pct']:.0f}% of the regions lie above every training value. It shows "
        "whether one year's regional differences carry over to the next, not whether rising AI adoption changes "
        "youth unemployment.")
    for row in data["sensitivity2"].itertuples():
        add(f"- Sensitivity without the country feature ({row.specification}): RMSE {row.test_rmse_without:.3f} "
            f"without and {row.test_rmse_with:.3f} with the AI and job-ad features (change "
            f"{row.rmse_change_from_adding_ai_oja:+.3f}, interval {row.change_ci95_low:+.3f} to "
            f"{row.change_ci95_high:+.3f}).")
    importance = data["importance2"]
    added_features = importance[importance["feature"].isin(STAGE2_EXTRA_FEATURES + [AI_GRANULARITY_COLUMN])]
    features_per_specification = importance.groupby("specification").size()
    add(f"- Permutation importance of the added features on the {STAGE2_TEST_YEAR} test: "
        + "; ".join(f"{row.label} ({row.specification}): rank {row.rank} of "
                    f"{features_per_specification[row.specification]}, RMSE increase {row.rmse_increase:+.3f}"
                    for row in added_features.itertuples()) + ".")
    add(f"- **Preferred Stage 2 model:** {preferred['selection_sentence']} Its test RMSE is "
        f"{preferred['test_rmse_vs_persistence_pct']:+.1f}% against persistence, MAE {preferred['test']['mae']:.2f}, "
        f"R squared {preferred['test']['r2']:.3f}; GroupKFold RMSE {preferred['group_kfold']['rmse']:.2f} (persistence "
        f"{stage2['persistence_group_kfold_rmse']:.2f}).")
    for label, entry in stage2["error_direction"].items():
        add("  - Error direction, " + error_direction_sentence(label, entry))
    on_test_year = stage2["stage1_model_on_test_year"]
    add(f"- **Why the forecast comes from the model fitted on the two latest years:** on the same "
        f"{on_test_year['regions']} regions of {STAGE2_TEST_YEAR}, the Stage 1 model ({on_test_year['stage1_model']}, "
        f"fitted on {FIT_SPAN}) has an RMSE of {on_test_year['stage1_rmse']:.2f} and a mean error of "
        f"{on_test_year['stage1_mean_error']:+.2f} points; the preferred Stage 2 model (fitted on {STAGE2_TRAIN_YEAR} "
        f"only) has {on_test_year['stage2_rmse']:.2f} and {on_test_year['stage2_mean_error']:+.2f}. The 95% interval "
        "of the difference in RMSE is "
        f"{interval_text(on_test_year['rmse_difference_ci95_low'], on_test_year['rmse_difference_ci95_high'])}, "
        f"but the model fitted on {FIT_SPAN} still carries the falling trend of those years and predicts too low "
        "on average.")


def write_forecast(add, data: dict) -> None:
    """Section 6, second part: the forward prediction."""
    stage2, forecast = data["stage2"], data["forecast"]
    preferred, info = stage2["preferred"], stage2["forecast_2026"]
    add(f"- **Forward prediction for 2026** (table 34, figures 15 and 16): {info['regions']} regions. Predicted rate: "
        f"mean {info['mean']:.1f}%, median {info['median']:.1f}%, range {info['min']:.1f}% to {info['max']:.1f}%; "
        f"mean predicted change from 2025 {info['mean_predicted_change']:+.2f} points.")
    if info["regions_without_prediction"]:
        add(f"  - No prediction for {join_names(info['regions_without_prediction'])}: Eurostat has published no "
            f"total unemployment rate for these regions in {STAGE2_TEST_YEAR - MAX_CARRY_FORWARD_YEARS}-"
            f"{STAGE2_TEST_YEAR}, and that predictor is never filled in from other regions.")
    if info["structural_fallback_regions"]:
        add(f"  - {info['structural_fallback_regions']} regions have no published 2025 rate and are predicted with the "
            f"structural version of the model. {info['fallback_regions_never_published']} of them never had a "
            f"published rate in the panel years and {info['fallback_regions_latest_rate_before_2023']} last had one "
            f"before {STAGE2_TRAIN_YEAR - 1}, so their predictions rest on the other indicators alone and are less "
            "certain than the others.")
    coverage, by_flag = info["band_coverage_by_level"], info["band_coverage_by_flag"]
    add(f"  - The band in the table runs from {100 * (info['band_low_factor'] - 1):+.0f}% to "
        f"{100 * (info['band_high_factor'] - 1):+.0f}% of the predicted rate: it was set as the range that contains "
        f"{int(info['interval_coverage'] * 100)}% of the model's {STAGE2_TEST_YEAR} test values, so it has not been "
        "checked on another year. It is proportional "
        "because errors grow with the level: by third of the predicted rate it covers "
        + ", ".join(f"{values['proportional_band']:.0f}% ({group})" for group, values in coverage.items())
        + " of the test values, where a band of constant width would cover "
        + ", ".join(f"{values['constant_width_band']:.0f}%" for values in coverage.values())
        + f". For the {by_flag['flagged_test_values']} test values with the low-reliability flag it held "
        f"{by_flag['flagged_inside_pct']:.0f}%, for the {by_flag['unflagged_test_values']} others "
        f"{by_flag['unflagged_inside_pct']:.0f}%: the band is too narrow for small regions, and for the regions "
        "without a published 2025 rate it cannot be checked at all.")
    add(f"  - How much the forecast depends on the choice of model: with {preferred['runner_up']} instead, the "
        f"correlation between the two sets of regional predictions is {info['runner_up_cross_check_correlation']:.3f}, "
        f"the mean absolute difference {info['runner_up_cross_check_mean_abs_difference']:.2f} points and the largest "
        f"{info['runner_up_cross_check_max_abs_difference']:.1f}. With the preferred Stage 1 model fitted on all "
        f"years: correlation {info['stage1_cross_check_correlation']:.3f}, mean absolute difference "
        f"{info['stage1_cross_check_mean_abs_difference']:.2f} points.")
    add("- Ten highest predicted rates for 2026:")
    top = forecast.dropna(subset=["predicted_2026"]).sort_values("rank_predicted_2026").head(10)
    columns = ["rank_predicted_2026", "geo", "region_name", "country", "observed_2025", "predicted_2026",
               "interval_low", "interval_high"]
    add("\n" + as_markdown(top[columns], digits=1) + "\n")


# --------------------------------------------------------------------------- #
# Section 7: insights, decisions, explanations, disclosures
# --------------------------------------------------------------------------- #
def write_insights(add, data: dict) -> None:
    """Section 7, first part: what the numbers above support."""
    stage1, stage2, importance, robustness = data["stage1"], data["stage2"], data["importance1"], data["robustness"]
    effect, by_spec = stage2["ai_oja_effect"], stage1["preferred_by_specification"]
    best_structural, best_autoregressive = by_spec["structural"], by_spec["autoregressive"]
    add("\n## 7. Insights, decisions, explanations and disclosures\n")
    add("### Insights supported by the numbers above\n")
    add("1. **How far regional youth unemployment can be predicted one year ahead.** 'Same as last year' has a test "
        f"RMSE of {stage1['persistence_test_rmse']:.2f} points. The best structural model reaches "
        f"{best_structural['test']['rmse']:.2f} ({best_structural['test_rmse_vs_persistence_pct']:+.0f}%) and the best "
        f"autoregressive model {best_autoregressive['test']['rmse']:.2f} "
        f"({best_autoregressive['test_rmse_vs_persistence_pct']:+.0f}%). Persistence is the benchmark any model has "
        "to beat: the rate of the year before explains most of the rate of the year.")

    structural_importance = importance[importance["specification"] == "structural"].sort_values("rank")
    digital = structural_importance[structural_importance["group"] == "digital"]
    positive = structural_importance["rmse_increase"].clip(lower=0)
    digital_share = 100 * positive[structural_importance["group"] == "digital"].sum() / positive.sum()
    lasso_main = stage1["lasso_tuning"]["structural"]["main"]
    add("2. **Which indicators carry the prediction.** In the structural model the two leading features are "
        f"{' and '.join(structural_importance.head(2)['label'].str.lower())}; the {len(digital)} digital indicators "
        f"account for {digital_share:.1f}% of the summed permutation importance. The cross-validated LASSO keeps "
        f"{lasso_main['digital_survivors']} of the {lasso_main['digital_features']} digital indicators, but that "
        "count depends on the penalty (section 5), so it is not evidence for or against them.")

    ai_share = stage2["ai_granularity_share_pct"].get("NUTS2", 0)
    no_material_gain = (effect["significant_improvements"] <= effect["combinations"] // 2
                        and abs(effect["median_change_test_rmse"]) < MATERIAL_CHANGE_POINTS)
    if no_material_gain:
        add("3. **Enterprise AI adoption and digital labour demand do not materially improve the prediction with the "
            f"data available today.** The median change in test RMSE is {effect['median_change_test_rmse']:+.3f} "
            f"points and it is a significant improvement in {effect['significant_improvements']} of "
            f"{effect['combinations']} cases. A likely reason is measurement: AI adoption is published by region for "
            f"only {ai_share:.0f}% of the {stage2['sample_rows']} region-years of the modelling sample, covers two "
            f"years, and rises from {stage2['ai_adoption_shift']['mean_train']:.1f}% to "
            f"{stage2['ai_adoption_shift']['mean_test']:.1f}% between them (section 2).")
    else:
        add("3. **Enterprise AI adoption and digital labour demand improve the prediction** significantly in "
            f"{effect['significant_improvements']} of {effect['combinations']} cases (median change in test RMSE "
            f"{effect['median_change_test_rmse']:+.3f} points).")

    model_errors = next(entry for entry in stage1["error_direction"].values() if entry["is_preferred_overall"] == "yes")
    persistence_errors = stage1["error_direction"]["Baseline B1: persistence"]
    level = "too low" if model_errors["mean_error_bias"] > 0 else "too high"
    add("4. **Level and ranking are different questions for a funder.** In the Stage 1 test years the preferred model "
        f"predicts {level} on average ({model_errors['mean_error_bias']:+.2f} points; the target changed by "
        f"{stage1['mean_yearly_change_fit_years']:+.2f} points a year in the fitting years and by "
        f"{stage1['mean_yearly_change_test_years']:+.2f} in the test years). With a fixed line at "
        f"{lowest_rate_in_high_need_group(model_errors['high_need_threshold_pct']):.1f}% it places "
        f"{model_errors['high_need_correctly_flagged']} of "
        f"the {model_errors['high_need_region_years']} high-need region-years above the line with "
        f"{model_errors['false_alarms']} false alarms (recall {model_errors['recall_pct']:.0f}%, precision "
        f"{model_errors['precision_pct']:.0f}%); persistence places {persistence_errors['high_need_correctly_flagged']} "
        f"with {persistence_errors['false_alarms']} (recall {persistence_errors['recall_pct']:.0f}%, precision "
        f"{persistence_errors['precision_pct']:.0f}%). Ranked instead, "
        f"{model_errors['high_need_among_top_predictions']} of the model's {model_errors['high_need_region_years']} "
        f"highest predictions are high-need region-years, against "
        f"{persistence_errors['high_need_among_top_predictions']} for persistence. A fixed eligibility line is "
        "sensitive to the average level of a forecast; a ranking is not.")

    split = stage1["preferred_overall"]["reliability_split"]
    unflagged, flagged = split["without_low_reliability_flag"], split["with_low_reliability_flag"]
    reasons = data["largest_errors"]["possible_reasons"]
    add(f"5. **How much of the gain over persistence is noise reduction.** On the {unflagged['n_test']} test values "
        f"without the low-reliability flag the preferred model differs from persistence by "
        f"{unflagged['rmse_minus_persistence']:+.2f} points of RMSE (interval "
        f"{interval_text(unflagged['ci95_low'], unflagged['ci95_high'])}); on the {flagged['n_test']} flagged values "
        f"by {flagged['rmse_minus_persistence']:+.2f} ({interval_text(flagged['ci95_low'], flagged['ci95_high'])}). "
        f"Of the ten largest test errors, {int(reasons.str.contains('rate moved').sum())} coincide with a one-year "
        f"move of {LARGE_ERROR_THRESHOLD:.0f} points or more in the published rate, "
        f"{int(reasons.str.contains('low reliability').sum())} with a low-reliability flag on this or the previous "
        f"year's value and {int(reasons.str.contains('small population').sum())} with a population below "
        f"{SMALL_POPULATION_THRESHOLD:,} (table 26).")
    drop_flagged = robustness[robustness["check"].str.startswith("drop low-reliability")].set_index("specification")
    add("   Refitted and tested without the flagged values, the models stand at "
        f"{drop_flagged.loc['structural', 'rmse_vs_persistence_pct']:+.1f}% (structural) and "
        f"{drop_flagged.loc['autoregressive', 'rmse_vs_persistence_pct']:+.1f}% (autoregressive) against a persistence "
        f"RMSE of {drop_flagged['persistence_rmse_same_rows'].iloc[0]:.2f}.")


def write_decisions(add, data: dict) -> None:
    """Section 7, second part: decisions taken and choices that go beyond the original plan."""
    add("\n### Decisions taken\n")
    add("- 22 November 2026: dropped household broadband and both e-government indicators (fail the 30% rule) and the "
        "optional household income feature.")
    add(f"- 22 November 2026: a value that is not published yet takes the last published one, carried forward by at "
        f"most {MAX_CARRY_FORWARD_YEARS} years and flagged as imputed.")
    add("- 25 November 2026: no gap is interpolated (the original plan), so that no predictor contains information "
        "from a later year.")
    add("- 25 November 2026, review against the course material: one fill order for every gap (the region's own last "
        "published value, then the country-year median, then the NUTS 1 or national value), instead of different "
        "orders inside and at the end of a series.")
    add("- 25 November 2026, same review: the total unemployment rate is never taken from other regions; a row "
        "without it is dropped and a region without it gets no 2026 prediction.")
    add("- 25 November 2026, same review: between tied models of the same family the lower GroupKFold RMSE decides; "
        "whether the gain over persistence is significant is reported as supporting evidence.")
    add("\n### Implementation choices that go beyond the original plan (to agree in the team)\n")
    add("- `isoc_r_cux_i` holds 'individuals who have never used a computer (2006-2017)'; there is no online "
        "job-search indicator at regional level, so none was included.")
    add("- Rows without a lagged target are left out of all model comparisons so that baselines and models use "
        "identical rows.")
    add("- The granularity fill uses the parent value only for years before a country's first regional publication "
        "(or when it never publishes regionally). AI adoption follows the planned rule (regional, else NUTS 1, else "
        "national, every year).")
    add(f"- A country-year median is used only if at least {MIN_REGIONS_FOR_MEDIAN} regions of the country are "
        "published in that year; otherwise the region takes the published NUTS 1 or national value.")
    add("- Population density is computed as population / area where Eurostat publishes no NUTS 2 value (including "
        "every region in the latest year). The land-area table `reg_area3` was added to the pull list for the two "
        "regions without any published density. Total population enters in logs.")
    add("- The lagged total unemployment rate is part of the structural specification, as planned; the robustness "
        "table shows the structural model without it.")
    add("- Standard errors of the linear regression are clustered by region instead of plain heteroscedasticity-robust "
        f"errors, because a region appears in up to {len(STAGE1_TRAIN_YEARS) + 1} years of the fitting sample.")
    add(f"- Tie-breaking beyond 'interpretability' (tolerance {TIE_TOLERANCE} points): see the decision of 25 November "
        "above. In Stage 2 a model keeps the AI and job-ad features only if they lower its test RMSE significantly; "
        "the same rule is then applied to the candidates.")
    same_on_validation = data["stage1"]["preferred_overall"]["same_choice_on_validation"]
    add("- The preferred model is chosen on the test set, as planned, so its reported test error is slightly "
        "optimistic as an estimate for future years. "
        + (f"The {STAGE1_VALIDATION_YEAR} validation year picks the same model, so the choice itself does not depend "
           "on the test years." if same_on_validation else
           f"The {STAGE1_VALIDATION_YEAR} validation year would pick another model (section 5)."))
    add("- The band around the 2026 prediction is proportional to the predicted rate (section 6).")
    add("- The scatter of AI adoption against youth unemployment is coloured by three country groups with country "
        "codes as labels, because 27 colours cannot be told apart.")
    add("- Two files were added to the planned layout: `src/modelling.py` (shared model code) and "
        "`src/07_report_inputs.py` (this file's generator).")
    add(f"- {JUNIOR_POSITIONS_NOTE}")


def write_explanations(add, data: dict) -> None:
    """Section 7, third part: one plain sentence for every method that the course did not teach."""
    stage1 = data["stage1"]
    test_regions = data["predictions1"]["geo"].nunique()
    fit_rows = stage1["train_rows"] + stage1["validation_rows"]
    fit_share = 100 * fit_rows / (fit_rows + stage1["test_rows"])
    add("\n### Methods beyond the course, each in one plain sentence (for the report and for questions)\n")
    add(f"- **Split by time instead of at random:** we predict the future, so the test years come after the training "
        f"years; a random split would let the model see 2025 while predicting 2024. The fitting and test rows are "
        f"{fit_rows:,} and {stage1['test_rows']}, i.e. {fit_share:.0f}% and {100 - fit_share:.0f}%.")
    add("- **Persistence baseline:** predict next year's rate with this year's rate; any model has to beat this.")
    add("- **Regression tree:** like the classification tree of the course, but each leaf predicts the average rate "
        "of the region-years that fall into it; its size is limited by a maximum depth and a minimum leaf size.")
    add("- **Random forest:** many trees, each grown on a random resample of the rows and a random subset of the "
        "features; the prediction is the average of the trees, which removes the instability of a single tree.")
    add("- **Gradient boosting:** small trees built one after another, each correcting the errors left by the ones "
        "before it.")
    add("- **GroupKFold:** ordinary 5-fold cross-validation, except that all years of a region stay in the same fold, "
        "so the model is always tested on regions it has never seen.")
    add(f"- **Bootstrap test of a difference in RMSE:** we redrew the {test_regions} test regions "
        f"{BOOTSTRAP_REPETITIONS:,} times with replacement and recomputed both RMSEs each time; a gain is called "
        f"significant at the {100 * SIGNIFICANCE_LEVEL:.0f}% level if the model has the lower RMSE in at least 97.5% "
        "of the redraws.")
    add("- **Permutation importance:** shuffle one column in the test rows and measure how much the RMSE rises; a "
        "feature the model does not need gives a rise of zero.")
    add("- **Partial dependence:** set one feature to the same value for all regions, average the predictions, and "
        "repeat over the range of that feature.")
    add("- **Standard errors clustered by region:** a region appears in several years, so its rows are not independent "
        "observations; clustering treats each region as one unit, which is the stricter choice.")
    add("- **Standardising before the LASSO:** the penalty treats all coefficients alike, so features are first put on "
        "the same scale; otherwise a feature measured in large units would be penalised less.")
    add("- **Filling with the last published value or the country median:** a region resembles its own recent past "
        "and the other regions of its country more than the EU average, and neither uses a later year, which a "
        "forecaster would not have.")
    add("- **Eurostat flags and NUTS levels:** 'u' marks an estimate built on few survey answers and 'b' a year in "
        "which the survey method changed; NUTS 2 regions are the EU's standard regions, and where a country "
        "publishes an indicator only for larger areas every region inside takes that figure, with a column "
        "recording it.")
    add("- **Proportional forecast band:** the range of actual divided by predicted rates that held for 80% of the "
        "test regions, applied to each 2026 prediction.")
    add("\n### Existing analyses consulted (must be listed in the report)\n")
    for reference in EXISTING_ANALYSES:
        add(f"- {reference}")


# --------------------------------------------------------------------------- #
# Sections 8 and 9: every table and every figure
# --------------------------------------------------------------------------- #
def write_tables_and_figures(add) -> tuple[int, int]:
    """Sections 8 and 9; returns the number of tables and figures written."""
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
    captions_text = require_output(FIGURES_DIR / "captions.md").read_text(encoding="utf-8")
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
def load_inputs() -> dict:
    """Everything the sections read: the two panels, the tables and the four JSON summaries."""
    row_counts = read_table("tab_09_panel_row_counts").set_index(["panel", "step"])["rows"]

    def rows_at(panel: str, step_number: int) -> int:
        """Row count after one numbered preparation step of tab_09."""
        return int(next(value for (panel_name, step), value in row_counts.items()
                        if panel_name == panel and step.startswith(f"{step_number}.")))

    return {
        "panel1": pd.read_csv(require_output(PROCESSED_DATA_DIR / "panel_stage1.csv")),
        "panel2": pd.read_csv(require_output(PROCESSED_DATA_DIR / "panel_stage2.csv")),
        "dictionary": pd.read_csv(require_output(PROCESSED_DATA_DIR / "data_dictionary.csv")),
        "pull_log": pd.read_csv(require_output(PULL_LOG_PATH)),
        "panel_summary": read_summary("panel_summary"),
        "descriptives": read_summary("descriptives_summary"),
        "stage1": read_summary("stage1_summary"),
        "stage2": read_summary("stage2_summary"),
        "rows_at": rows_at,
        "downloads": read_table("tab_01_download_summary"),
        "flags": read_table("tab_10_target_flags"),
        "missing_rule": read_table("tab_05_missing_rule_30pct"),
        "granularity": read_table("tab_07_granularity_shares").set_index(["panel", "feature"]),
        "code_changes": read_table("tab_03_nuts_code_changes"),
        "by_year": read_table("tab_12_sample_composition_by_year"),
        "outliers": read_table("tab_14_iqr_outliers"),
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
        "predictions1": read_table("tab_28_stage1_test_predictions"),
        "comparison2": read_table("tab_29_stage2_model_comparison"),
        "indicator_groups": read_table("tab_35_stage1_indicator_groups"),
        "importance2": read_table("tab_31_stage2_permutation_importance"),
        "sensitivity2": read_table("tab_32_stage2_sensitivity_without_country"),
        "forecast": read_table("tab_34_forecast_2026_by_region"),
    }


def main() -> None:
    """Write outputs/report_inputs.md section by section."""
    data = load_inputs()
    lines: list[str] = []
    add = lines.append
    write_header(add, data)
    write_question(add, data)
    write_data(add, data)
    write_preparation(add, data)
    write_descriptives(add, data)
    write_stage1_comparison(add, data)
    write_stage1_linear_models(add, data)
    write_indicator_groups(add, data)
    write_stage1_errors(add, data)
    write_stage2_comparison(add, data)
    write_forecast(add, data)
    write_insights(add, data)
    write_decisions(add, data)
    write_explanations(add, data)
    tables_written, figures_written = write_tables_and_figures(add)

    report_text = "\n".join(lines) + "\n"
    REPORT_INPUTS_PATH.write_text(report_text, encoding="utf-8")
    print(f"saved {REPORT_INPUTS_PATH.relative_to(REPO_ROOT)}: {report_text.count(chr(10))} lines, {tables_written} tables, "
          f"{figures_written} figures")


if __name__ == "__main__":
    main()
