"""Step 8: write outputs/report_outline.md, the guide to the data, the results and the figures.

Reads
    data/processed/panel_stage1.csv, panel_stage2.csv, region_year_indicators.csv,
    data_dictionary.csv, nuts_lookup.csv
    outputs/tables/tab_*.csv
    outputs/tables/panel_summary.json, descriptives_summary.json, stage1_summary.json, stage2_summary.json

Writes
    outputs/report_outline.md   a small README for the team members who write the report and the
                                deck and do not code: how the analysis was made, the data in
                                numbers, what we found, every figure with what it shows and how to
                                use it, and how this maps onto the six parts the brief asks for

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
    FIGURES_DIR,
    LAGGED_TARGET_COLUMN,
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
    format_parameters,
    in_sentence,
    join_names,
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
# A rise in the error of the full model below this many points is not called a rise: it is
# within what a different random seed or a few changed rows do to a forest.
NOTICEABLE_RISE = 0.1
AI_DEFINITION = ("the share of enterprises with 10 or more employees that use at least one AI technology, an "
                 "official Eurostat statistic")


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
        "downloads": read_table("tab_01_download_summary"), "missing_rule": read_table("tab_05_missing_rule_30pct"),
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
    add("# Part B guide: what we did with the data, what we found and how to use it")
    add("")
    add("For Dana and Johannes. This guide explains the dataset, the results and every figure, so that the report "
        "and the deck can be written without reading the code. The numbers in it are filled in by the code "
        "(`src/08_report_outline.py`) from the results; the sentences around them were written for these results. "
        "Every number, table and caption in full is in [report_inputs.md](report_inputs.md).")
    add("\n## 1. In short\n")
    add(f"- **Our research question:** *{RESEARCH_QUESTION}* (AI adoption = {AI_DEFINITION}.)")
    add("- **Answer, in three steps** (section 5.1 has the table):")
    add("  1. **Each group predicts youth unemployment on its own, some far better than others.** A model that sees "
        "only one group explains this share of the differences between regions: "
        + "; ".join(f"{group} {100 * groups.loc[group, 'alone_test_r2']:.0f}% ({strength_word(groups.loc[group, 'alone_test_r2'])})"
                    for group in GROUP_ORDER)
        + f"; AI adoption and ICT job ads {100 * ai_alone['alone_test_r2']:.0f}% "
        f"({strength_word(ai_alone['alone_test_r2'])}).")
    add(f"  2. **The direction is as expected.** For digital adoption, "
        f"{direction_text(int(digital['indicators_with_negative_correlation']), int(digital['indicators']), digital['correlation_with_target_min'], digital['correlation_with_target_max'])}. "
        f"More enterprises using AI goes with {'lower' if ai_alone['correlation_ai_adoption'] < 0 else 'higher'} youth "
        f"unemployment (correlation {ai_alone['correlation_ai_adoption']:+.2f}).")
    add(f"  3. **Together they are off by {facts['structural_rmse']:.2f} percentage points** "
        f"({100 * facts['structural_r2']:.0f}% explained; 'same as last year' is off by "
        f"{facts['persistence_rmse']:.2f}), and the economic indicators carry almost all of it: without them the "
        f"error rises to {economic['without_group_test_rmse']:.2f}, without digital adoption it is "
        f"{digital['without_group_test_rmse']:.2f}, and adding AI adoption changes it by "
        f"{effect['median_change_test_rmse']:+.3f}. Digital and AI adoption do predict youth unemployment, but they "
        "tell the model what income and employment already tell it.")
    add(f"- **Best model:** a {facts['model_name']}: error {facts['model_rmse']:.2f} points "
        f"({percent_change(facts['model_rmse'], facts['persistence_rmse'])} than 'same as last year'; "
        f"{significance_word(facts['gain_all']['ci95_high'])}), R squared {facts['model_r2']:.2f}.")
    add(f"- **Output for the policymaker:** a predicted rate for 2026 for {info['regions']} regions. Highest: "
        + join_names([f"{row.region_name} ({row.predicted_2026:.0f}%)" for row in top_regions.itertuples()]) + ".")


def write_how_it_was_made(add, data: dict) -> None:
    """Section 2: the eight scripts in one table."""
    add("\n## 2. How it was made\n")
    add(f"Everything is coded in Python. There are {len(SCRIPTS)} scripts; they run one after another and each one "
        "saves its results as files. Nobody has to run them to write the report: all results are already in the "
        "folder `outputs/` and the data in the folder `data/`. Nothing was typed or changed by hand.\n")
    add("| Step | Script | What it does | What it produces |")
    add("|---|---|---|---|")
    for step, (script, purpose, table_ranges, figure_range) in enumerate(SCRIPTS, start=1):
        tables = count_outputs(TABLES_DIR, "tab", table_ranges, ".csv")
        figures = count_outputs(FIGURES_DIR, "fig", [figure_range] if figure_range else None, ".png")
        products = [f"{tables} tables ({ranges_text('tab', table_ranges)})"] if tables else []
        products += [f"{figures} figures ({ranges_text('fig', [figure_range])})"] if figures else []
        if script.startswith("01"):
            products.insert(0, f"{len(data['downloads'])} raw tables in `data/raw/`")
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


def write_data_in_numbers(add, data: dict) -> None:
    """Section 3: from how many values to how many rows, step by step."""
    panel, panel_summary, stage1, stage2 = data["panel"], data["panel_summary"], data["stage1"], data["stage2"]
    missing, gaps = panel_summary["target_missing"]["stage 1"], panel_summary["feature_gaps"]["stage 1"]
    stage1_flags = data["flags"][data["flags"]["panel"].str.startswith("stage 1")].iloc[0]
    dropped = data["missing_rule"][data["missing_rule"]["fails_30pct_rule"] == "yes"]
    left_out_by_decision = int((data["missing_rule"]["decision"] == "drop").sum()) - len(dropped)
    pull_dates = sorted(set(data["downloads"]["pull_date"].astype(str)))
    top_country, top_count = next(iter(missing["missing_by_country"].items()))
    add("\n## 3. The data in numbers\n")
    add(f"- **Source:** Eurostat, the statistical office of the EU ({len(data['downloads'])} tables, downloaded on "
        f"{join_names(pull_dates)}): **{int(data['downloads']['observations'].sum()):,} values** in total. "
        f"{model_tables_used(data['dictionary'])} of the {len(data['downloads'])} tables end up in the dataset; the "
        "others were checked and left out.")
    add(f"- **Unit:** one row is one region in one year. The EU has {len(data['lookup'])} regions (NUTS 2 level) in "
        f"{data['lookup']['country'].nunique()} countries; with {panel['year'].nunique()} target years "
        f"({panel['year'].min()}-{panel['year'].max()}) that gives **{missing['grid_region_years']:,} possible rows**.")
    add(f"- **Rows with a published youth unemployment rate: {missing['published']:,}** "
        f"({100 * missing['published'] / missing['grid_region_years']:.1f}%). The other {missing['missing']} have no "
        f"rate: Eurostat withheld {missing['missing_withheld_low_reliability']} of them because too few young "
        f"unemployed people were in the survey sample ({top_country} alone: {top_count}). We never fill in a "
        "missing rate.")
    add(f"- **Rows in the dataset: {len(panel):,}** ({panel['geo'].nunique()} regions), after one row is dropped that "
        "has no total unemployment rate for the year before.")
    add(f"- **Rows the models use: {stage1['sample_rows']:,}** (those that also have last year's rate): "
        f"{stage1['train_rows']:,} to fit the models ({TRAIN_SPAN}), {stage1['validation_rows']} to choose their "
        f"settings ({STAGE1_VALIDATION_YEAR}) and {stage1['test_rows']} to test them ({TEST_SPAN}).")
    add(f"- **Columns:** {len(STRUCTURAL_FEATURES)} indicators of the year before, plus country and year. That is "
        f"{gaps['feature_cells']:,} indicator values; {gaps['imputed_cells']:,} of them "
        f"({gaps['imputed_cells_pct']:.1f}%) were missing and are filled in by a fixed rule (the region's own last "
        f"published value, otherwise the median of its country in that year) and marked. {len(dropped)} indicators "
        f"were left out because more than {MISSING_SHARE_LIMIT_PCT:.0f}% of their values were missing"
        + (f", and {left_out_by_decision} more by decision (household income, which says the same as GDP)."
           if left_out_by_decision else "."))
    add(f"- **Second, smaller dataset for AI adoption:** {len(data['panel2'])} rows for {STAGE2_TRAIN_YEAR} and "
        f"{STAGE2_TEST_YEAR} ({stage2['sample_rows']} used by the models), with two more columns: enterprise AI "
        "adoption and the share of online job ads for ICT specialists. AI adoption exists only since "
        f"{STAGE2_TRAIN_YEAR - 1}.")
    add(f"- **Quality of the rate itself:** {stage1_flags['low_reliability_u_pct']:.1f}% of the published rates "
        "carry Eurostat's low-reliability mark (few survey answers behind them).")
    add("")
    add(example_row_sentence(data))
    add("\n**What was done to the data, step by step** (for the data preparation part of the report):\n")
    add("1. **Download and check.** Each Eurostat table is downloaded with fixed filters and saved unchanged; "
        f"check after import: {int(data['downloads']['duplicate_series'].sum())} duplicate rows (Table 1).")
    add(f"2. **One list of regions.** Region codes of older years are mapped to today's list; "
        f"{len(data['code_changes'])} regions were renamed or split over time (Table 3).")
    add("3. **Figures of larger areas.** Where a country publishes an indicator only for a larger area, each "
        "region in it takes that figure, and a column records it (Table 7).")
    add("4. **Missing rates.** Region-years without a published youth unemployment rate are left out (Table 9).")
    add("5. **Missing indicator values.** Dropped if more than "
        f"{MISSING_SHARE_LIMIT_PCT:.0f}% are missing, otherwise filled in by the fixed rule and marked (Tables 5 "
        f"and 8). {gaps['withheld_pct_of_imputed']:.0f}% of the filled values are estimates Eurostat withheld "
        "because the sample was too small, so they are not missing at random; the rest are indicators that a "
        "country reports only every second year or only for larger areas.")
    add("6. **Outliers.** Checked with boxplots and the 1.5 x IQR rule; none removed, because very high youth "
        "unemployment is real (Figure 5, Table 14). GDP per inhabitant, population and population density are "
        "taken in logs because of their long right tails.")
    add("7. **The year before.** Every indicator is moved one year, so that a row holds the rate of year t and "
        "the indicators of year t-1; figures of the same year as the rate are never used.")
    add("8. **Country and year.** The country enters as a category (one column per country for the linear "
        "models), the year as a number, plus a mark for the COVID years.")


def write_variables_and_files(add, data: dict) -> None:
    """Section 4: the variables in one table, and where the files are."""
    add("\n## 4. What is in the data and where to find it\n")
    add("Every predictor is the value of the year before the rate it predicts. This table is the concise data "
        "dictionary for the report (the full one, with every column, is `data/processed/data_dictionary.csv`):\n")
    add(as_markdown(concise_dictionary(data["dictionary"])))
    add("")
    add(f"AI adoption means {AI_DEFINITION}. Like every other figure in the data it is published by Eurostat; this "
        "one comes from Eurostat's survey of enterprises.\n")
    add("| File | What it is | How to open it |")
    add("|---|---|---|")
    add("| `data/processed/panel_stage1.csv` | The dataset: one row per region and year | Excel |")
    add("| `data/processed/data_dictionary.csv` | What every column means | Excel |")
    add("| `data/README.md` | Every data file explained, with the Eurostat links | Any text editor |")
    add("| `outputs/tables/tab_34_forecast_2026_by_region.csv` | The 2026 prediction per region | Excel |")
    add("| `outputs/tables/` | Every table, as CSV (for Excel) and as Markdown (to paste) | Excel or a text editor |")
    add("| `outputs/figures/` | Every figure as a PNG file (300 dpi), and `captions.md` | Any image viewer |")
    add("\nTo look up a region, filter the column `region_name` (or the region code in `geo`) in one of the two "
        "CSV files above.")


# --------------------------------------------------------------------------- #
# Section 5: what we found
# --------------------------------------------------------------------------- #
def explained_text(r_squared: float) -> str:
    """'explains 41% of the differences between regions', or that it explains none."""
    if r_squared <= 0:
        return "explains none of the differences between regions (R squared below zero)"
    return f"explains {100 * r_squared:.0f}% of the differences between regions"


def short_direction(negative: int, indicators: int) -> str:
    """One cell of the answer table: which way the indicators of a group point."""
    if negative == indicators:
        return "higher values, lower youth unemployment"
    if negative == 0:
        return "higher values, higher youth unemployment"
    return f"mixed ({negative} of {indicators} point to lower youth unemployment)"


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

    add("\n## 5. What we found\n")
    add("**5.1 Answer to our research question: how do the indicators predict youth unemployment?**\n")
    add("We asked it in three ways for each group of indicators (Table 35). *Alone*: a model that sees only that "
        "group, no other indicator and no country. *Direction*: do higher values go with lower or higher youth "
        "unemployment. *Without*: the full model with that group left out. Errors are RMSE in percentage points on "
        f"the test years. For comparison: a guess from the country average is off by {country_rmse:.2f}, 'same as "
        f"last year' by {facts['persistence_rmse']:.2f}.\n")
    add("| Group of indicators | Indicators | Error alone | Explained alone (R squared) | Direction "
        "| Error of the full model without it |")
    add("|---|---:|---:|---:|---|---:|")
    for group in GROUP_ORDER:
        row = groups.loc[group]
        add(f"| {group.capitalize()} | {int(row['indicators'])} | {row['alone_test_rmse']:.2f} | "
            f"{row['alone_test_r2']:.2f} | "
            f"{short_direction(int(row['indicators_with_negative_correlation']), int(row['indicators']))} | "
            f"{row['without_group_test_rmse']:.2f} |")
    both_negative = ai_alone["correlation_ai_adoption"] < 0 and ai_alone["correlation_ict_job_ads"] < 0
    add(f"| AI adoption and ICT job ads* | {len(STAGE2_EXTRA_FEATURES)} | {ai_alone['alone_test_rmse']:.2f} | "
        f"{ai_alone['alone_test_r2']:.2f} | "
        f"{'higher values, lower youth unemployment' if both_negative else 'mixed'} | "
        f"unchanged ({effect['median_change_test_rmse']:+.3f}) |")
    together = groups.loc["all four groups together"]
    add(f"| All four groups together | {int(together['indicators'])} | {together['alone_test_rmse']:.2f} | "
        f"{together['alone_test_r2']:.2f} | - | - |")
    add(f"| Full model (the four groups, country and year) | | {full_rmse:.2f} | {facts['structural_r2']:.2f} | - | - |")
    add("")
    add(f"*AI adoption and ICT job ads are measured on the smaller dataset ({STAGE2_TRAIN_YEAR}-{STAGE2_TEST_YEAR}, "
        f"tested on {STAGE2_TEST_YEAR}); their last column is the change in error when they are added to the other "
        "indicators (5.4).\n")
    economic, digital, education = (groups.loc["economy and labour market"], groups.loc["digital adoption"],
                                    groups.loc["education"])
    stage2_country_rmse = data["stage2"]["country_mean_test_rmse"]
    add(f"- **The economic indicators predict best.** Alone they are off by {economic['alone_test_rmse']:.2f} points "
        f"({explained_text(economic['alone_test_r2'])}), and they are the one group the model cannot do without: "
        f"{without_text(economic)}. Above all it is last year's total unemployment rate and the employment rate.")
    add(f"- **Digital adoption predicts {strength_word(digital['alone_test_r2'])} on its own.** "
        f"{direction_text(int(digital['indicators_with_negative_correlation']), int(digital['indicators']), digital['correlation_with_target_min'], digital['correlation_with_target_max']).capitalize()}. "
        f"A model with only these indicators is off by {digital['alone_test_rmse']:.2f} points "
        f"({explained_text(digital['alone_test_r2'])}; {versus_country_average(digital['alone_test_rmse'])} than a "
        f"guess from the country average). Left out of the full model, {without_text(digital)}: what digital "
        "adoption tells the model, income and employment already tell it.")
    add(f"- **Education predicts {strength_word(education['alone_test_r2'])} on its own.** Alone: "
        f"{education['alone_test_rmse']:.2f} points ({explained_text(education['alone_test_r2'])}); left out of the "
        f"full model, {without_text(education)}.")
    add(f"- **AI adoption predicts {strength_word(ai_alone['alone_test_r2'])} on its own.** More enterprises using "
        f"AI goes with {'lower' if ai_alone['correlation_ai_adoption'] < 0 else 'higher'} youth unemployment "
        f"(correlation {ai_alone['correlation_ai_adoption']:+.2f}). A model with only AI adoption and ICT job ads is "
        f"off by {ai_alone['alone_test_rmse']:.2f} points on {STAGE2_TEST_YEAR} "
        f"({explained_text(ai_alone['alone_test_r2'])}), which is "
        f"{'better' if ai_alone['alone_test_rmse'] < stage2_country_rmse else 'less accurate'} than a guess from the "
        f"country average on those rows ({stage2_country_rmse:.2f}). Added to the other indicators it changes the "
        f"error by {effect['median_change_test_rmse']:+.3f} points in the median, which is nothing measurable.")
    add(f"- **In one sentence for the report:** the economic indicators predict regional youth unemployment "
        f"{strength_word(economic['alone_test_r2'])}, digital adoption {strength_word(digital['alone_test_r2'])}, "
        f"education {strength_word(education['alone_test_r2'])} and AI adoption "
        f"{strength_word(ai_alone['alone_test_r2'])}, each in the direction one would expect; taken together, the "
        "prediction rests on the economic indicators, and digital and AI adoption add nothing beyond them.")
    interval = facts["structural_interval"]
    add(f"- **Was the predictive goal achieved?** Predicting one year ahead: yes. The indicators alone reach "
        f"{facts['structural_rmse']:.2f} points against {facts['persistence_rmse']:.2f} for 'same as last year' (95% "
        f"interval of the difference {interval['rmse_minus_persistence_ci95_low']:+.2f} to "
        f"{interval['rmse_minus_persistence_ci95_high']:+.2f}, so "
        f"{significance_word(interval['rmse_minus_persistence_ci95_high'])}); with last year's youth rate added, "
        f"{facts['model_rmse']:.2f} ({significance_word(facts['gain_all']['ci95_high'])}). Improving the prediction "
        "with AI adoption: no, not with the figures available today.")
    add("- This is about prediction. It does not say what causes youth unemployment, and a group that adds "
        "nothing to the prediction can still matter for young people's jobs.")


def write_models(add, data: dict, facts: dict) -> None:
    """Section 5.2: why these models, the results table and the preferred model."""
    stage1, comparison = data["stage1"], data["comparison"]
    preferred, by_spec = stage1["preferred_overall"], stage1["preferred_by_specification"]
    part = comparison[comparison["specification"] == preferred["specification"]].set_index("model")
    preferred_unseen = part.loc[preferred["model_label"], "group_kfold_rmse"]
    better_unseen = part[part["group_kfold_rmse"] < preferred_unseen - 0.005]["group_kfold_rmse"].sort_values()
    add("\n**5.2 The models** (lower RMSE is better; Table 17, Figure 6)\n")
    add("Why these models (the brief asks for at least three and for a reason for each):\n")
    add("- Two baselines, 'same as last year' and the country average: a model is only useful if it beats the first.")
    add("- Linear regression: the reference model of the course; its coefficients can be read.")
    add("- LASSO: linear regression that drops indicators which add little; our answer to the strong overlap "
        "between the indicators.")
    add("- Decision tree: the easiest model to explain to a policymaker.")
    add("- Random forest and gradient boosting: many trees combined, more stable than one tree, and able to pick "
        "up patterns that are not straight lines.")
    add("- Measures: RMSE is the main one (in percentage points; large misses count more, and those are the costly "
        "ones); MAE is the average miss; R squared is the share of the differences between regions explained.\n")
    add(as_markdown(results_table(comparison)))
    add("")
    add("MAE, R squared and the error on unseen regions are those of the version with last year's youth rate.\n")
    add(f"- **Preferred model:** the {facts['model_name']}. It is off by {facts['model_rmse']:.2f} points where "
        f"'same as last year' is off by {facts['persistence_rmse']:.2f} "
        f"({percent_change(facts['model_rmse'], facts['persistence_rmse'])}; "
        f"{significance_word(facts['gain_all']['ci95_high'])}).")
    same_family = by_spec["structural"]["model"] == by_spec["autoregressive"]["model"]
    if preferred["specification"] == "autoregressive" and same_family:
        add("- **Why this one:** it has the lowest error on the test years, the criterion we fixed beforehand"
            + (f", and the {STAGE1_VALIDATION_YEAR} validation year picks the same model"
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
    add(f"- **Direction:** the model predicts {average_error_text(errors['mean_error_bias'])} on average. Youth "
        f"unemployment fell by {abs(stage1['mean_yearly_change_fit_years']):.2f} points a year in the years the "
        "model learned from and stopped falling in the test years. Too low is the costly direction: a region in "
        "trouble is missed.")
    add(f"- **Fixed threshold against ranking:** 'high need' means the quarter of region-years with the highest "
        f"actual rate ({facts['high_need_line']:.1f}% or more, {errors['high_need_region_years']} region-years). "
        f"With a fixed line at {facts['high_need_line']:.1f}% the model finds {errors['high_need_correctly_flagged']} "
        f"of them (recall {errors['recall_pct']:.0f}%, precision {errors['precision_pct']:.0f}%); 'same as last "
        f"year' finds {persistence_errors['high_need_correctly_flagged']} (recall "
        f"{persistence_errors['recall_pct']:.0f}%, precision {persistence_errors['precision_pct']:.0f}%). Ranked by "
        f"predicted rate, the model has {errors['high_need_among_top_predictions']} of them among its "
        f"{errors['high_need_region_years']} highest predictions, 'same as last year' "
        f"{persistence_errors['high_need_among_top_predictions']}.")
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
    add("\n**5.4 AI adoption and ICT job ads added to the other indicators** (Figure 12, Table 29)\n")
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
        f"{regional_ai_share:.0f}% of the rows the models use, exists for two years, and rose from "
        f"{shift['mean_train']:.0f}% to {shift['mean_test']:.0f}% between them.")
    add("\n**5.5 The 2026 prediction** (Figure 15, Table 34)\n")
    add(f"- {info['regions']} regions have a prediction: mean {info['mean']:.1f}%, from {info['min']:.1f}% to "
        f"{info['max']:.1f}%. Each comes with a margin of {margin} of the predicted rate. The margin was set so that "
        f"it contains {100 * info['interval_coverage']:.0f}% of the {STAGE2_TEST_YEAR} test values; it could not be "
        "checked on another year.")
    add(f"- The prediction comes from the preferred model refitted on {STAGE2_TRAIN_YEAR} and {STAGE2_TEST_YEAR}. "
        f"Fitted on {STAGE2_TRAIN_YEAR} alone and tested on {STAGE2_TEST_YEAR}, it was off by "
        f"{on_test_year['stage2_rmse']:.2f} points and {average_error_text(on_test_year['stage2_mean_error'])} on "
        f"average; the model fitted on {facts['fit_years']} was off by {on_test_year['stage1_rmse']:.2f} points and "
        f"{average_error_text(on_test_year['stage1_mean_error'])}.")
    if info["structural_fallback_regions"]:
        add(f"- {info['structural_fallback_regions']} of the {info['regions']} predictions are for regions without a "
            f"published {STAGE2_TEST_YEAR} rate. They come from the version of the model without last year's youth "
            "rate, and neither the prediction nor its margin can be checked against a recent value.")
    if info["regions_without_prediction"]:
        add(f"- No prediction for {join_names(info['regions_without_prediction'])}: Eurostat has published no recent "
            "total unemployment rate for them, and we do not make one up from other regions.")
    add("\n**5.6 Recommendations for the policymaker, each with its evidence**\n")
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
        f"instead of {100 * info['interval_coverage']:.0f}%. Errors are also larger in poorer regions "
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
    """For every figure: title, what it shows, what we see (with the numbers) and how to use it."""
    panel, descriptives = data["panel"], data["descriptives"]
    effect, info, errors = facts["effect"], facts["forecast"], facts["model_errors"]
    by_year, target = panel.groupby("year")[TARGET_COLUMN].median(), panel[TARGET_COLUMN]
    regions_per_year = panel.groupby("year").size()
    thinnest_year = int(regions_per_year.idxmin())

    map_year = int(data["region_year"]["year"].max())
    latest = data["region_year"][data["region_year"]["year"] == map_year].dropna(subset=[TARGET_COLUMN])
    highest, lowest = latest.nlargest(3, TARGET_COLUMN), latest.nsmallest(1, TARGET_COLUMN).iloc[0]
    high_regions = latest[latest[TARGET_COLUMN] >= 20]
    high_by_country = high_regions["country"].map(EU27_COUNTRY_NAMES).value_counts()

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
         "see": f"The rate is skewed to the right: mean {target.mean():.1f}%, median {target.median():.1f}%, and "
                f"{descriptives['share_above_very_high_rate_pct']:.0f}% of region-years above "
                f"{descriptives['very_high_rate_pct']:.0f}%. The median fell from {by_year.iloc[0]:.1f}% in "
                f"{by_year.index[0]} to {by_year.iloc[-1]:.1f}% in {by_year.index[-1]}, with a rise in the COVID years. "
                f"Fewer regions have a published rate in {thinnest_year} ({regions_per_year[thinnest_year]} against "
                f"{regions_per_year[thinnest_year - 1]} the year before), so part of that rise is a change in which "
                "regions are counted.",
         "use": "Report section 3 (descriptive analysis), main text. Deck slide 4. Say that the high values are real "
                "and are the cases where an error costs most."},
        {"stem": "fig_02_map_youth_unemployment_2025", "title": f"Map of the youth unemployment rate in {map_year}",
         "shows": f"The rate of every region in {map_year}; hatched regions have no published rate.",
         "see": f"{len(latest)} of {len(data['lookup'])} regions have a published rate. Highest: "
                + join_names([f"{row.region_name} ({getattr(row, TARGET_COLUMN):.0f}%)" for row in highest.itertuples()])
                + f"; lowest: {lowest['region_name']} ({lowest[TARGET_COLUMN]:.1f}%). {len(high_regions)} regions are at "
                  "20% or more: "
                + join_names([f"{count} in {country}" for country, count in high_by_country.head(4).items()])
                + (" and the rest elsewhere." if len(high_by_country) > 4 else "."),
         "use": "Deck slide 2, to show the problem. Report: appendix, or section 1 if there is room."},
        {"stem": "fig_03_correlation_heatmap", "title": "Correlations between the indicators and the target",
         "shows": "How strongly each indicator moves with the youth unemployment rate and with the other indicators.",
         "see": f"Strongest with the target: total unemployment rate ({correlations['unemp_rate_15_74_lag1']:+.2f}) "
                f"and employment rate ({correlations['employment_rate_20_64_lag1']:+.2f}); the digital indicators lie "
                f"between {digital.min():+.2f} and {digital.max():+.2f}. {len(data['high_pairs'])} pairs of indicators "
                "correlate at 0.80 or more (not counting last year's youth rate), so the indicators overlap strongly.",
         "use": "Report appendix; quote the three numbers in section 3. It explains why we do not read single "
                "regression coefficients as separate effects."},
        {"stem": "fig_04_ai_oja_vs_youth_unemployment", "title": "AI adoption and ICT job ads against youth unemployment",
         "shows": f"Each point is a region in {STAGE2_TEST_YEAR}: enterprise AI adoption (left) and the share of online "
                  "job ads for ICT specialists (right) of the year before, against the youth unemployment rate.",
         "see": f"Both relations are weak (correlation {ai_correlation:+.2f} and {job_ad_correlation:+.2f}). Only "
                f"{regional_ai} of {len(stage2_latest)} regions have their own AI adoption figure; the others repeat "
                "the figure of their country, which is why they form vertical lines.",
         "use": "Report appendix; optional on deck slide 8. It shows why the AI adoption test is weak."},
        {"stem": "fig_05_feature_boxplots", "title": "Outlier check of every variable",
         "shows": "A boxplot of the target and of every indicator, on one scale; points outside the whiskers "
                  "(1.5 x IQR) are in orange.",
         "see": f"The target has {int(target_outliers['n_above'])} values above the upper limit of "
                f"{target_outliers['upper_fence']:.1f}%. They are real high rates, not errors, so nothing was removed.",
         "use": "Report appendix; one sentence in section 3 on how outliers were handled."},
        {"stem": "fig_06_stage1_model_comparison", "title": "Test error of the five models",
         "shows": "The test error (RMSE) of each model in both versions; the vertical line is 'same as last year'.",
         "see": f"'Same as last year' is off by {facts['persistence_rmse']:.2f} points. {better} of the "
                f"{len(MODEL_KEYS) * 2} model versions do better, {significant} of them significantly; the best is "
                f"the random forest with {facts['model_rmse']:.2f}.",
         "use": "Report section 4, main text (or use the results table of 5.2 instead). Deck slide 6."},
        {"stem": "fig_07_stage1_ols_diagnostics", "title": "Checks of the linear regression",
         "shows": "Left: residuals against fitted values. Right: Q-Q plot of the residuals.",
         "see": "The assumptions are not met: the spread of the residuals is not constant (Breusch-Pagan p "
                f"{p_value_text(ols['breusch_pagan_p'])}), the residuals are not normal (Shapiro-Wilk p "
                f"{p_value_text(ols['shapiro_wilk_p'])}) and consecutive years are correlated (Durbin-Watson "
                f"{ols['durbin_watson']:.2f}). {vif_high} coefficients have a VIF above {VIF_THRESHOLD:.0f}.",
         "use": "Report appendix. One sentence in section 4: the regression is kept for comparison, its standard "
                "errors are corrected, and single coefficients are not interpreted."},
        {"stem": "fig_08_stage1_decision_tree", "title": "The decision tree",
         "shows": "The tree of the version without last year's youth rate: each box is a split or a predicted rate.",
         "see": f"The tree is small ({format_parameters(tree_settings)}) and easy to read, but less accurate: test "
                f"RMSE {tree_rmse:.2f} against {facts['persistence_rmse']:.2f} for 'same as last year'.",
         "use": "Report appendix; optional on deck slide 5 to explain what a tree does."},
        {"stem": "fig_09_stage1_permutation_importance", "title": "Which indicators the model relies on",
         "shows": "Two panels: the model without (left) and with (right) last year's youth rate. Each bar is how "
                  "much the test error rises when one indicator is shuffled: the longer the bar, the more the model "
                  "needs it. The twelve most important indicators are shown.",
         "see": "Without last year's youth rate, the top three are "
                + join_names([f"{in_sentence(row.label)} (+{row.rmse_increase:.2f})" for row in top_importance.itertuples()])
                + f". Added up by group (from Table 22, not drawn in the figure): {shares_text(facts['importance_by_group'])}.",
         "use": "This figure answers the research question. Deck slide 7; report appendix, or main text if there "
                "is room."},
        {"stem": "fig_10_stage1_partial_dependence", "title": "How the prediction reacts to GDP and education",
         "shows": "The average prediction when only GDP per inhabitant (left) or tertiary education (right) changes.",
         "see": f"Both lines are almost flat: the panel shows the average prediction plus and minus the model's "
                f"typical error of {facts['model_rmse']:.1f} points. In the importance ranking GDP per inhabitant is number "
                f"{int(importance_rank['log_gdp_pps_per_inhabitant_lag1'])} of {len(importance_rank)} and tertiary "
                f"education number {int(importance_rank['tertiary_attainment_25_64_lag1'])}.",
         "use": "Report appendix. It supports the sentence that income and education add little once the "
                "labour-market indicators are known."},
        {"stem": "fig_11_stage1_predicted_vs_actual", "title": "Predicted against actual rates on the test years",
         "shows": f"Each point is a region-year of {TEST_SPAN}; on the line the prediction is exact, above the line "
                  "the model predicted too low.",
         "see": f"Typical error {facts['model_rmse']:.2f} points; on average "
                f"{average_error_text(errors['mean_error_bias'])}. Largest errors: "
                + join_names([f"{row.region} ({row.geo}) {row.year} ({row.residual:+.1f})" for row in largest.itertuples()])
                + ". The figure labels the points with these region codes.",
         "use": "Report section 4, main text, for the discussion of prediction errors. Deck slide 7."},
        {"stem": "fig_12_stage2_with_vs_without_ai", "title": "Does adding AI adoption and ICT job ads help?",
         "shows": f"The test error of each model in {STAGE2_TEST_YEAR} without (hollow) and with (filled) the two "
                  "indicators.",
         "see": f"The markers almost coincide: lower in {effect['test_rmse_lower']}, unchanged in "
                f"{effect['test_rmse_unchanged']}, higher in {effect['test_rmse_higher']} of {effect['combinations']} "
                f"model versions; median change {effect['median_change_test_rmse']:+.3f} points; a significant "
                f"improvement in {effect['significant_improvements']}."
                + (" The one visible rise is the decision tree, whose settings changed; it does not use the two "
                   "indicators." if data["stage2"].get("largest_increase_note") else ""),
         "use": "Deck slide 8; report appendix, with one paragraph in section 4."},
        {"stem": "fig_13_stage2_partial_dependence_ai_oja",
         "title": "How the prediction reacts to AI adoption and ICT job ads",
         "shows": "The average prediction when only AI adoption (left) or the ICT job-ad share (right) changes.",
         "see": "Both lines are almost flat. In the importance ranking AI adoption is number "
                f"{int(importance2_rank['ai_ent_share_lag1'])} of {len(importance2_rank)} and the ICT job-ad share "
                f"number {int(importance2_rank['oja_ict_specialist_share_lag1'])}.",
         "use": "Report appendix."},
        {"stem": "fig_14_map_stage1_test_residuals", "title": "Map of the model's errors",
         "shows": "Per region, actual minus predicted rate on the test years: red = predicted too low, blue = too high.",
         "see": f"{int((mean_residual > 1).sum())} regions were predicted more than 1 point too low and "
                f"{int((mean_residual < -1).sum())} more than 1 point too high; "
                f"{int((mean_residual.abs() <= 1).sum())} are within 1 point.",
         "use": "Report appendix; optional on deck slide 7 instead of Figure 11."},
        {"stem": "fig_15_map_prediction_2026", "title": "The 2026 prediction",
         "shows": "The predicted youth unemployment rate of 2026 per region; hatched regions have no prediction.",
         "see": f"{info['regions']} regions, mean {info['mean']:.1f}%. Highest: "
                + join_names([f"{row.region_name} ({row.predicted_2026:.0f}%)" for row in forecast.head(3).itertuples()])
                + f". Every figure has a margin of {margin}. {info['structural_fallback_regions']} predictions are "
                  "for regions without a published 2025 rate and come from the model without last year's youth rate.",
         "use": "This is the output for the policymaker. Report section 5, main text. Deck slide 9."},
        {"stem": "fig_16_maps_observed_2025_predicted_2026", "title": "Observed 2025, predicted 2026 and the change",
         "shows": "Three maps side by side: the first two share a colour scale, the third shows the predicted change.",
         "see": f"The geography barely changes: mean predicted change {change.mean():+.2f} points; "
                f"{int((change > 0.5).sum())} regions are predicted to rise by more than 0.5 points and "
                f"{int((change < -0.5).sum())} to fall by more than 0.5.",
         "use": "Alternative for deck slide 9; report appendix. It is too wide for the main text."},
    ]


def write_figures(add, data: dict, facts: dict) -> None:
    """Section 6: every figure with its picture and three short notes."""
    add("\n## 6. The figures and how to use them\n")
    add("All figures are PNG files in `outputs/figures/`. Each one has a longer description in "
        "`outputs/figures/captions.md`. In the report, give every figure a number, a caption and one sentence on "
        "what it shows.\n")
    number = 0
    for note in figure_notes(data, facts):
        if not (FIGURES_DIR / f"{note['stem']}.png").exists():
            continue
        number += 1
        add(f"### Figure {number}. {note['title']}\n")
        add(f"![Figure {number}](figures/{note['stem']}.png)\n")
        add(f"- **What it shows.** {note['shows']}")
        add(f"- **What we see.** {note['see']}")
        add(f"- **How to use it.** {note['use']}")
        add("")


# --------------------------------------------------------------------------- #
# Sections 7 to 10: from this guide to the report and the deck
# --------------------------------------------------------------------------- #
def write_report_plan(add, facts: dict) -> None:
    """Section 7: the six parts of the brief, where each is in this guide, and the ten slides."""
    info = facts["forecast"]
    add("\n## 7. From this guide to the report and the deck\n")
    add("The brief asks for a report of at most 5 pages (appendix and references do not count) and a deck of at "
        "most 10 slides. The lengths below follow the points of the grading rubric.\n")
    add("| Report section | What the brief asks (points) | Length | Where it is in this guide | Figure or table |")
    add("|---|---|---|---|---|")
    add("| First lines | Title and dataset access link | 3 lines | Below this table | - |")
    add("| 1. Data description | Dataset, variables, stakeholder, limitations, biases (3) | 0.75 page, first "
        "lines included | Sections 3, 4 and 8; stakeholder below this table | Concise data dictionary |")
    add("| 2. Objective and predictive question | Objective, one predictive question, use, cost of errors (3) "
        "| 0.5 page | Below this table | - |")
    add("| 3. Data preparation and descriptives | Preparation steps, missing values, key descriptives (5) | 1 page "
        "| Section 3 (the eight steps), Figures 1 to 5 | Figure 1 |")
    add("| 4. Predictive modelling and performance | Three or more models and why, evaluation, errors, preferred "
        "model (8) | 1.75 pages | Sections 5.2 to 5.5, Figures 6 to 14 | Results table, Figure 11 |")
    add("| 5. Insights, conclusions, recommendations | Results, goal achieved, recommendations, limitations (3) "
        "| 1 page | Sections 5.1 (answer and goal), 5.6 and 8 | Figure 15 |")
    add("| References and appendix | Existing analyses consulted; everything else | not counted | "
        "report_inputs.md, section 7 | The other figures and tables |")
    add("")
    add("**The first lines of the report**\n")
    add(f"- Title, for example: *{SUGGESTED_TITLE}* (the brief asks for a short title that describes the dataset; it "
        "also has to be entered in the course's project list).")
    add("- **Dataset access link:** ______________________________ (left blank; to be filled in by the team).")
    add("- The data come from the Eurostat open database, https://ec.europa.eu/eurostat/data/database. The exact "
        "files we used are in the folder `data/` that goes with the code.")
    add("\n**Objective and predictive question** (section 2 of the report)\n")
    add("- **Objective:** youth employment funding (European Social Fund Plus, Youth Guarantee) should reach the "
        "regions where young people have the hardest time finding work.")
    add("- **Stakeholder:** regional and national policymakers who allocate that funding and plan training programmes.")
    add(f"- **Research question (our wording):** {RESEARCH_QUESTION}")
    add(f"- **The one focused predictive question** (the brief asks for exactly one): {PREDICTIVE_QUESTION} It is "
        "the research question made testable: what is predicted (the rate of year t), from what (the indicators of "
        "year t-1) and how the contribution of AI adoption is measured (the same models with and without it).")
    add("- **How the prediction is used:** official regional figures arrive after the year has ended; a prediction "
        "one year ahead shows where to direct money and training before the official figure exists.")
    add("- **Consequences of errors:** predicting too low means a region in trouble is missed; predicting too high "
        "moves money away from other regions. This is why we use RMSE, which punishes large misses.")
    add("\n**The deck in ten slides**\n")
    add("| Slide | Content | Figure |")
    add("|---|---|---|")
    add("| 1 | Title, team, the research question | - |")
    add("| 2 | Why it matters: who decides what with the prediction, and what an error costs | Figure 2 |")
    add("| 3 | The data: Eurostat, region x year, the target, the groups of indicators | Concise data dictionary |")
    add("| 4 | Preparation: from possible rows to used rows, missing values | Figure 1 |")
    add("| 5 | Models and evaluation: two baselines, five models, split by time, RMSE | Optional: Figure 8 |")
    add(f"| 6 | Results: 'same as last year' {facts['persistence_rmse']:.2f}, best model {facts['model_rmse']:.2f} "
        "| Figure 6 |")
    add("| 7 | What drives the prediction, and where it fails | Figure 9 and Figure 11 (or 14) |")
    add("| 8 | AI adoption and ICT job ads: no measurable improvement, and why the test is weak | Figure 12 |")
    add(f"| 9 | The 2026 prediction for {info['regions']} regions | Figure 15 (or 16) |")
    add("| 10 | Answer to the research question, recommendations, limitations | - |")


def write_limits_and_methods(add, data: dict, facts: dict) -> None:
    """Sections 8 to 10: limitations and potential biases, the words used in the figures, the checklist."""
    missing = data["panel_summary"]["target_missing"]["stage 1"]
    ict = data["granularity"].loc[("stage 1", "hh_internet_access_lag1")]
    stage2, info = data["stage2"], facts["forecast"]
    shift, regional_ai_share = stage2["ai_adoption_shift"], stage2["ai_granularity_share_pct"].get("NUTS2", 0)
    margin = f"{100 * (info['band_low_factor'] - 1):+.0f}% to {100 * (info['band_high_factor'] - 1):+.0f}%"
    add("\n## 8. Limitations and potential biases\n")
    add("Use four or five of these in the report (sections 1 and 5), each with its number. The first two are "
        "biases: they tilt the data in one direction.\n")
    add("- **Bias: regions with low youth unemployment are under-represented.** The rate is a survey estimate, and "
        f"Eurostat withholds it when it is too small to measure: {missing['missing']} of "
        f"{missing['grid_region_years']:,} region-years are missing, mostly regions with low unemployment. The "
        "results describe regions with a published rate.")
    add("- **Bias: only larger enterprises.** AI adoption is measured for enterprises with 10 or more employees, so "
        "the smallest firms are not in the figure.")
    add(f"- **Some figures are not regional.** The internet-use indicators are regional for {ict['NUTS2_pct']:.0f}% "
        f"of the rows and enterprise AI adoption for only {regional_ai_share:.0f}% of the rows the models use; the "
        "rest carry the figure of a larger area or of the whole country.")
    add(f"- **The AI adoption statistic is new.** It exists only since {STAGE2_TRAIN_YEAR - 1} and it rose fast: "
        f"from {shift['mean_train']:.0f}% to {shift['mean_test']:.0f}% in one year and to "
        f"{shift['mean_forecast']:.0f}% in the next. We can only say that it did not improve this prediction; what "
        "it does to young people's jobs would need regional figures over more years.")
    add("- **Prediction, not cause.** The models show which indicators help to predict youth unemployment, not what "
        "raises or lowers it. The indicators overlap, so a group that adds nothing to the prediction is not "
        "thereby unimportant.")
    add(f"- **The 2026 figures are estimates.** Each has a margin of {margin}; neighbouring regions on the map often "
        "differ by less."
        + (f" {len(info['regions_without_prediction'])} regions have no prediction because Eurostat publishes no "
           "recent unemployment rate for them." if info["regions_without_prediction"] else ""))
    add("- **The model was chosen on the test years**, so its test error is slightly optimistic; the validation "
        "year picks the same model.")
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
        "year of the rate and the year before.")
    add("- **RMSE:** the typical size of the error in percentage points; large misses count more. **MAE:** the "
        "average miss. **R squared:** the share of the differences between regions that the model explains.")
    add("- **Persistence (baseline):** 'same as last year'. A model is only worth using if it beats it.")
    add("- **Structural specification:** the model sees only the indicators of the year before. **Autoregressive "
        "specification:** the same, plus last year's youth unemployment rate.")
    add("- **Split by time:** we predict the future, so the test years come after the training years.")
    add("- **Random forest:** the average of many decision trees, each grown on a random part of the data, which "
        "makes it more stable than a single tree.")
    add("- **GroupKFold (unseen regions):** cross-validation in which all years of a region stay together, so the "
        "model is tested on regions it has never seen.")
    add(f"- **Statistically significant (bootstrap interval):** we redrew the test regions "
        f"{BOOTSTRAP_REPETITIONS:,} times at random and recomputed both errors each time; a gain is significant if "
        "the model wins in at least 97.5% of the redraws.")
    add("- **Permutation importance (Figure 9):** shuffle one indicator and see how much worse the model gets.")
    add(f"- **High need:** the quarter of region-years with the highest actual rate ({facts['high_need_line']:.1f}% "
        "or more). **Recall:** the share of those the model finds. **Precision:** the share of the model's picks "
        "that are right.")
    add("\nThe full list of methods is in section 7 of [report_inputs.md](report_inputs.md), with the list of "
        "existing analyses that the brief requires us to disclose.")
    add("\n## 10. Checklist before submitting\n")
    add("- [ ] Dataset access link in the first lines of the report.")
    add("- [ ] Project title entered in the course's project list.")
    add("- [ ] Report at most 5 pages without appendix and references; deck at most 10 slides.")
    add("- [ ] All six parts of the brief have their own heading or paragraph.")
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
    write_how_it_was_made(add, data)
    write_data_in_numbers(add, data)
    write_variables_and_files(add, data)
    write_findings(add, data, facts)
    write_figures(add, data, facts)
    write_report_plan(add, facts)
    write_limits_and_methods(add, data, facts)
    outline_text = "\n".join(lines) + "\n"
    OUTLINE_PATH.write_text(outline_text, encoding="utf-8")
    print(f"saved {OUTLINE_PATH.relative_to(REPO_ROOT)}: {outline_text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
