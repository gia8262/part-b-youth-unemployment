"""Step 8: write outputs/report_outline.md, the short guide for the report and deck writers.

Reads
    data/processed/panel_stage1.csv, data_dictionary.csv, nuts_lookup.csv
    outputs/tables/tab_*.csv
    outputs/tables/panel_summary.json, descriptives_summary.json, stage1_summary.json, stage2_summary.json

Writes
    outputs/report_outline.md   what to write in each section of the five-page report, which figure
                                and table goes where, the results in plain words, a ten-slide plan
                                for the deck, how to use the data, and what not to claim

outputs/report_inputs.md (step 7) is the full reference with every number, table and caption.
This file is the short version for people who have not seen the code. Every number in it is
read from the outputs of scripts 01-06, so it always matches them. The sentences around the
numbers, in particular the recommendations, are written here for the results of November 2026:
read them again if the results change.

Run from the repository root:  python src/08_report_outline.py
"""

from __future__ import annotations

import pandas as pd

from modelling import BOOTSTRAP_REPETITIONS, LARGE_ERROR_THRESHOLD
from utils import (
    COVID_TARGET_YEARS,
    DEMOGRAPHIC_FEATURES,
    DIGITAL_FEATURES,
    ECONOMIC_FEATURES,
    EDUCATION_FEATURES,
    FIGURES_DIR,
    MAX_CARRY_FORWARD_YEARS,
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
    TARGET_COLUMN,
    as_markdown,
    feature_label,
    in_sentence,
    join_names,
    read_summary,
    read_table,
    require_output,
)

OUTLINE_PATH = REPO_ROOT / "outputs" / "report_outline.md"
TRAIN_SPAN = f"{STAGE1_TRAIN_YEARS[0]}-{STAGE1_TRAIN_YEARS[-1]}"
TEST_SPAN = f"{STAGE1_TEST_YEARS[0]}-{STAGE1_TEST_YEARS[-1]}"
SUGGESTED_TITLE = "Predicting regional youth unemployment in the EU with Eurostat data"

# Plain names of the two baselines for readers who have not seen the code.
BASELINE_NAMES = {"Baseline B1: persistence": "Baseline: same as last year",
                  "Baseline B2: country mean": "Baseline: country average"}

# Every figure: what it shows, and where it belongs in the report and in the deck.
FIGURE_PLAN = [
    ("fig_01_target_distribution", "How the youth unemployment rate is spread across regions and how it moved by year",
     "Main text, section 3", "Slide 4"),
    ("fig_02_map_youth_unemployment_2025", "Where youth unemployment is high and low in 2025",
     "Appendix (main text if space allows)", "Slide 2"),
    ("fig_03_correlation_heatmap", "How strongly each indicator moves with the target and with the other indicators",
     "Appendix", "-"),
    ("fig_04_ai_oja_vs_youth_unemployment", "AI adoption and ICT job ads against youth unemployment, by country group",
     "Appendix", "Optional, slide 8"),
    ("fig_05_feature_boxplots", "Outlier inspection of every variable (boxplots, 1.5 x IQR)", "Appendix", "-"),
    ("fig_06_stage1_model_comparison", "Test error of the five models against 'same as last year'",
     "Main text, section 4 (or the results table)", "Slide 6"),
    ("fig_07_stage1_ols_diagnostics", "Residual plot and Q-Q plot of the linear regression", "Appendix", "-"),
    ("fig_08_stage1_decision_tree", "The decision tree: the easiest model to explain", "Appendix", "Optional, slide 5"),
    ("fig_09_stage1_permutation_importance", "Which indicators the preferred model relies on",
     "Appendix (main text if space allows)", "Slide 7"),
    ("fig_10_stage1_partial_dependence", "How the prediction responds to GDP and tertiary education", "Appendix", "-"),
    ("fig_11_stage1_predicted_vs_actual", "Predicted against actual rates on the test years, with the largest errors",
     "Main text, section 4", "Slide 7"),
    ("fig_12_stage2_with_vs_without_ai", "Test error of each model with and without AI adoption and ICT job ads",
     "Appendix", "Slide 8"),
    ("fig_13_stage2_partial_dependence_ai_oja", "How the prediction responds to AI adoption and ICT job ads",
     "Appendix", "-"),
    ("fig_14_map_stage1_test_residuals", "Where the model predicted too low (red) and too high (blue)",
     "Appendix", "Optional, slide 7"),
    ("fig_15_map_prediction_2026", "The 2026 prediction for every region: the output for the stakeholder",
     "Main text, section 5", "Slide 9"),
    ("fig_16_maps_observed_2025_predicted_2026", "Observed 2025, predicted 2026 and the predicted change side by side",
     "Appendix", "Alternative for slide 9"),
]

# The tables worth using, with the place where each belongs.
TABLE_PLAN = [
    ("Concise data dictionary (section 3.1 above)", "Main text, section 1"),
    ("Results table (section 3.4 above, a short version of tab_17)", "Main text, section 4"),
    ("tab_01_download_summary", "Appendix: the Eurostat tables with their links"),
    ("data_dictionary.csv in data/processed/", "Appendix: the full data dictionary"),
    ("tab_05_missing_rule_30pct, tab_09_panel_row_counts", "Appendix: missing values and rows per step"),
    ("tab_13_descriptive_statistics", "Appendix: descriptive statistics"),
    ("tab_17, tab_18", "Appendix: full model comparison and tuned settings"),
    ("tab_19, tab_20", "Appendix: regression coefficients and VIF"),
    ("tab_23, tab_24, tab_26", "Appendix: error direction, errors by country, ten largest errors"),
    ("tab_27_stage1_robustness", "Appendix: robustness checks"),
    ("tab_29_stage2_model_comparison", "Appendix: with and without AI adoption and ICT job ads"),
    ("tab_34_forecast_2026_by_region", "Appendix (top ten in the main text or on a slide)"),
]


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
        ("AI and digital labour demand (Stage 2 only)", STAGE2_EXTRA_FEATURES, "% of enterprises; % of online job ads"),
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
    """The Stage 1 comparison in one short table: one row per model, both specifications side by side."""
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


def load_inputs() -> dict:
    """The summaries and tables the outline quotes."""
    panel = pd.read_csv(require_output(PROCESSED_DATA_DIR / "panel_stage1.csv"))
    return {
        "panel": panel,
        "regions": len(pd.read_csv(require_output(PROCESSED_DATA_DIR / "nuts_lookup.csv"))),
        "dictionary": pd.read_csv(require_output(PROCESSED_DATA_DIR / "data_dictionary.csv")),
        "panel_summary": read_summary("panel_summary"), "descriptives": read_summary("descriptives_summary"),
        "stage1": read_summary("stage1_summary"), "stage2": read_summary("stage2_summary"),
        "downloads": read_table("tab_01_download_summary"), "missing_rule": read_table("tab_05_missing_rule_30pct"),
        "granularity": read_table("tab_07_granularity_shares").set_index(["panel", "feature"]),
        "flags": read_table("tab_10_target_flags"), "correlations": read_table("tab_15_correlation_with_target"),
        "high_pairs": read_table("tab_16_high_feature_correlations"),
        "comparison": read_table("tab_17_stage1_model_comparison"),
        "importance": read_table("tab_22_stage1_permutation_importance"),
        "residuals_country": read_table("tab_24_stage1_residuals_by_country"),
        "residuals_gdp": read_table("tab_25_stage1_residuals_by_gdp_tercile"),
        "largest_errors": read_table("tab_26_stage1_ten_largest_errors"),
        "robustness": read_table("tab_27_stage1_robustness"),
        "code_changes": read_table("tab_03_nuts_code_changes"),
        "forecast": read_table("tab_34_forecast_2026_by_region"),
    }


def headline_facts(data: dict) -> dict:
    """The numbers that several sections of the outline quote."""
    stage1, stage2 = data["stage1"], data["stage2"]
    preferred = stage1["preferred_overall"]
    split = preferred["reliability_split"]
    importance = data["importance"]
    structural_importance = importance[importance["specification"] == "structural"].sort_values("rank")
    positive = structural_importance["rmse_increase"].clip(lower=0)
    preferred_importance = importance[importance["specification"] == preferred["specification"]].sort_values("rank")
    model_errors = next(entry for entry in stage1["error_direction"].values() if entry["is_preferred_overall"] == "yes")
    robustness = data["robustness"].set_index(["specification", "check"])
    without_unemployment = robustness.loc[("structural", "without lagged total unemployment rate 15-74")]
    ages_15_24 = robustness.xs("target 15-24 instead of 15-29", level="check")
    return {
        "persistence_rmse": stage1["persistence_test_rmse"], "model_rmse": preferred["test"]["rmse"],
        "model_mae": preferred["test"]["mae"], "model_r2": preferred["test"]["r2"],
        "model_name": f"{in_sentence(preferred['model_label'])} that also uses last year's youth rate"
                      if preferred["specification"] == "autoregressive" else in_sentence(preferred["model_label"]),
        "gain_all": split["all_test_rows"], "gain_unflagged": split["without_low_reliability_flag"],
        "gain_flagged": split["with_low_reliability_flag"],
        "structural_rmse": stage1["preferred_by_specification"]["structural"]["test"]["rmse"],
        "structural_model": stage1["preferred_by_specification"]["structural"]["model_label"],
        "structural_r2": stage1["preferred_by_specification"]["structural"]["test"]["r2"],
        "importance_by_group": importance_shares_by_group(structural_importance),
        "rmse_without_unemployment": float(without_unemployment["test_rmse"]),
        "top_features": [in_sentence(label) for label in preferred_importance["label"].head(3)],
        "digital_share": float(100 * positive[structural_importance["group"] == "digital"].sum() / positive.sum()),
        "model_errors": model_errors,
        "persistence_errors": stage1["error_direction"]["Baseline B1: persistence"],
        "ages_15_24_significant": bool((ages_15_24["rmse_minus_persistence_ci95_high"] < 0).any()),
        "effect": stage2["ai_oja_effect"], "forecast": stage2["forecast_2026"],
    }


# --------------------------------------------------------------------------- #
# Sections of the outline
# --------------------------------------------------------------------------- #
def write_introduction(add, data: dict, facts: dict) -> None:
    """Title, what this file is, and the project in a few sentences."""
    descriptives, forecast = data["descriptives"], data["forecast"]
    effect, info = facts["effect"], facts["forecast"]
    top_regions = forecast.dropna(subset=["predicted_2026"]).head(3)
    add("# Report and deck outline: Part B, predicting regional youth unemployment in the EU")
    add("")
    add("For Dana and Johannes. This is the short guide: what to write in each section of the report, which figure "
        "and table to use, what the results mean in plain words, and a plan for the ten slides. It is generated by "
        "`src/08_report_outline.py` from the results, so the numbers always match the code. The full reference with "
        "every number, table and caption is [report_inputs.md](report_inputs.md).")
    add("")
    add("Limits from the brief: report of at most 5 pages (appendices and references do not count) with the dataset "
        "access link at the top; deck of at most 10 slides. The code folder is handed in with the report.")
    add("\n## 1. The project in seven sentences\n")
    add(f"1. **Our research question.** *{RESEARCH_QUESTION}* To answer it we predict each region's youth "
        "unemployment rate (age 15-29) one year ahead from its indicators of the year before, and test whether "
        "enterprise AI adoption and digital job ads improve that prediction.")
    add(f"2. **Data.** {len(data['downloads'])} Eurostat tables, combined into one table with a row per region and "
        f"year: {len(data['panel']):,} region-years from {data['panel']['geo'].nunique()} of the {data['regions']} EU "
        f"regions (NUTS 2), {data['panel']['year'].min()}-{data['panel']['year'].max()}.")
    add(f"3. **The benchmark is hard to beat.** Youth unemployment changes slowly (correlation with the year before "
        f"{descriptives['persistence_correlation']:.2f}), so 'same as last year' is already off by only "
        f"{facts['persistence_rmse']:.2f} percentage points (RMSE) on the test years {TEST_SPAN}.")
    add(f"4. **Best model.** A {facts['model_name']} is off by {facts['model_rmse']:.2f} points, an error "
        f"{percent_change(facts['model_rmse'], facts['persistence_rmse'])} than the benchmark's, and explains "
        f"{100 * facts['model_r2']:.0f}% of the differences between regions (R squared). The gain is "
        f"{significance_word(facts['gain_all']['ci95_high'])}.")
    add(f"5. **What carries the prediction.** {join_names(facts['top_features']).capitalize()}. The "
        f"{len(DIGITAL_FEATURES)} digital adoption indicators together account for about "
        f"{facts['digital_share']:.0f}% of the model's predictive power.")
    add(f"6. **AI adoption and digital job ads.** Adding them changes the test error by {effect['median_change_test_rmse']:+.3f} "
        f"points in the median and is statistically significant in {effect['significant_improvements']} of "
        f"{effect['combinations']} model versions: no measurable improvement with the data available today.")
    add(f"7. **Output for the stakeholder.** A predicted rate for 2026 for {info['regions']} regions (table 34, "
        "figure 15). Highest: "
        + join_names([f"{row.region_name} ({row.predicted_2026:.0f}%)" for row in top_regions.itertuples()]) + ".")


def write_page_plan(add) -> None:
    """How the five pages are divided over the six components of the brief."""
    add("\n## 2. How to use the five pages\n")
    add("The brief lists six components; the first (choosing the dataset) is covered by the link at the top and by "
        "section 1 of the report. The lengths follow the points of the grading rubric.\n")
    add("| Report section | Brief component (points) | Length | Figure or table in the main text |")
    add("|---|---|---|---|")
    add("| Title, team, dataset access link | Data selection | 3 lines | - |")
    add("| 1. Data description | Dataset, limitations, biases (3) | 0.75 page | Concise data dictionary |")
    add("| 2. Objective and predictive question | Objective and goal (3) | 0.5 page | - |")
    add("| 3. Data preparation and descriptive analysis | Preparation and descriptives (5) | 1 page | Figure 1 |")
    add("| 4. Predictive modelling and performance | Models, evaluation, selection (8) | 1.75 pages "
        "| Results table, figure 11 |")
    add("| 5. Insights, conclusions, recommendations | Insights (3) | 1 page | Figure 15 |")
    add("| References, existing analyses consulted, appendix | Not counted | as needed | Everything else |")
    add("")
    add("Three figures and two small tables are the most that fit into five pages. Insert a map at about half the "
        "page width; figure 1 is drawn for the full width.")


def write_data_section(add, data: dict) -> None:
    """Section 3.1: what to write in the data description."""
    panel, panel_summary, granularity = data["panel"], data["panel_summary"], data["granularity"]
    missing = panel_summary["target_missing"]["stage 1"]
    stage1_flags = data["flags"][data["flags"]["panel"].str.startswith("stage 1")].iloc[0]
    ict = granularity.loc[("stage 1", "hh_internet_access_lag1")]
    ai = granularity.loc[("stage 2", "ai_ent_share_lag1")]
    top_country, top_count = next(iter(missing["missing_by_country"].items()))
    add("\n## 3. What to write, section by section\n")
    add("### The first lines of the report\n")
    add(f"- Title, for example: *{SUGGESTED_TITLE}* (the brief asks for a short title that describes the dataset; it "
        "also has to be entered in the course's project list).")
    add("- **Dataset access link:** ______________________________ (left blank; to be filled in by the team).")
    add("- The brief says: 'Please include access link to the dataset at the beginning of the project report.' The "
        "data come from the Eurostat open database, https://ec.europa.eu/eurostat/data/database. The exact files "
        "we used are in the folder `data/` that goes with the code; `data/README.md` explains every file in it.")
    add("\n### 3.1 Data description (3 points)\n")
    add(f"- **What it is.** A table we built from {len(data['downloads'])} official Eurostat tables, downloaded "
        "through Eurostat's public interface. One row is one region in one year. Every figure in it is a statistic "
        "published by Eurostat or computed from published ones.")
    add(f"- **Unit of observation.** NUTS 2 region x year. NUTS 2 regions are the EU's standard regions "
        f"({data['regions']} in the 27 member states).")
    add("- **Target.** The youth unemployment rate: unemployed people aged 15-29 as a percentage of the labour force "
        "of that age. We use 15-29 instead of 15-24 because the regional figures for 15-24 are less reliable, and "
        "15-29 covers people at the start of their career.")
    add(f"- **Size.** {len(panel):,} region-years, {panel['geo'].nunique()} regions, target years "
        f"{panel['year'].min()}-{panel['year'].max()}; each predictor is the value of the year before.")
    add("- **Main variables.** Use this table as the concise data dictionary (the full one goes into the appendix):\n")
    add(as_markdown(concise_dictionary(data["dictionary"])))
    add("")
    add("- **Limitations and potential biases** (pick the four or five that matter most; each has its number):")
    add(f"  - The target is a survey estimate. {stage1_flags['low_reliability_u_pct']:.1f}% of the values carry "
        "Eurostat's low-reliability flag (few survey answers behind them).")
    add(f"  - Selection bias: {missing['missing']} of {missing['grid_region_years']:,} possible region-years have no "
        f"published rate, {missing['missing_withheld_low_reliability']} of them because Eurostat withholds rates "
        f"that are too small to measure ({top_country} alone: {top_count}). The sample therefore over-represents "
        "regions with higher unemployment.")
    add(f"  - Coarse figures for some countries: the internet-use indicators are regional for {ict['NUTS2_pct']:.0f}% "
        f"of region-years, and enterprise AI adoption for only {ai['NUTS2_pct']:.0f}%; the rest carry the figure "
        "of a larger area or of the whole country.")
    add(f"  - AI adoption (the share of enterprises that use at least one AI technology, from Eurostat's survey of "
        f"enterprises) is measured only since {STAGE2_TRAIN_YEAR - 1} and only for enterprises with 10 or more "
        "employees.")
    add(f"  - Region borders changed over time ({len(data['code_changes'])} regions affected); online job ads cover "
        "only jobs advertised online.")
    add("  - Junior positions (our side interest): Eurostat publishes no figures on junior or entry-level vacancies "
        "by region. The closest official measure is the share of online job ads for ICT specialists, which we use.")
    add("  - The indicators are related to youth unemployment; that does not make them causes of it.")


def write_objective_section(add) -> None:
    """Section 3.2: the objective and the predictive question."""
    add("\n### 3.2 Objective and predictive question (3 points)\n")
    add("- **Societal objective.** Youth employment funding (European Social Fund Plus, Youth Guarantee) should reach "
        "the regions where young people have the hardest time finding work.")
    add("- **Stakeholder.** Regional and national policymakers who allocate that funding and plan training programmes.")
    add(f"- **Research question (our wording; keep it as it is).** {RESEARCH_QUESTION}")
    add(f"- **The one focused predictive question** (the brief asks for exactly one). {PREDICTIVE_QUESTION} It is "
        "the research question made testable: it says what is predicted (the rate of year t), from what (the "
        "indicators of year t-1) and how the contribution of AI adoption is measured (the same models with and "
        "without it).")
    add("- **How the prediction is used.** Official regional figures arrive after the year has ended. A prediction "
        "one year ahead shows where to direct money and training before the official figure exists.")
    add("- **Consequences of errors.** Predicting too low means a region in trouble is missed; predicting too high "
        "moves money away from other regions. This is why we report both error directions and use RMSE, which "
        "punishes large misses.")


def write_preparation_section(add, data: dict) -> None:
    """Section 3.3: preparation steps and the descriptives worth showing."""
    panel_summary, descriptives, missing_rule = data["panel_summary"], data["descriptives"], data["missing_rule"]
    missing, gaps = panel_summary["target_missing"]["stage 1"], panel_summary["feature_gaps"]["stage 1"]
    dropped = missing_rule[missing_rule["fails_30pct_rule"] == "yes"]
    correlations = data["correlations"].set_index("feature")["pearson_r"]
    digital = data["correlations"][data["correlations"]["group"] == "digital"]["pearson_r"]
    dropped_rows = panel_summary["rows_dropped_predictor_not_published"]["stage 1"]
    add("\n### 3.3 Data preparation and descriptive analysis (5 points)\n")
    add("**Preparation steps** (one or two sentences each in the report):\n")
    add(f"1. **Download and check.** Each table is downloaded with fixed filters and saved unchanged. Check after "
        f"import: {int(data['downloads']['duplicate_series'].sum())} duplicate rows.")
    add(f"2. **One region list.** Old region codes are mapped to the current list ({len(data['code_changes'])} "
        "regions affected).")
    add("3. **Figures of larger areas.** Where a country publishes an indicator only for larger areas, each region "
        "takes that figure and a column records it.")
    add(f"4. **Missing target.** Region-years without a published rate are left out ({missing['missing']} of "
        f"{missing['grid_region_years']:,}); the target is never filled in.")
    add(f"5. **Missing predictors.** An indicator missing for more than {MISSING_SHARE_LIMIT_PCT:.0f}% of region-years "
        f"is dropped ({len(dropped)} indicators). Of the remaining cells {gaps['imputed_cells_pct']:.1f}% are missing. "
        f"They take the region's own last published value (at most {MAX_CARRY_FORWARD_YEARS} years old), otherwise "
        "the median of the regions of its country in that year, and are flagged. No value of a later year is used.")
    add(f"6. **Why they are missing.** {gaps['withheld_pct_of_imputed']:.0f}% of the filled cells are estimates "
        "Eurostat withheld because the sample was too small (not missing at random); the rest are indicators a "
        "country reports only every second year or only for larger areas (missing at random given the country).")
    add("7. **Outliers.** Checked with boxplots and the 1.5 x IQR rule; none removed, because very high youth "
        "unemployment is real. GDP per inhabitant, population and population density are logged (long right tails).")
    add("8. **No leakage.** Every predictor is the value of the year before; the NEET rate and unemployment figures "
        "of the same year are excluded. The code checks every cell.")
    add(f"9. **Result.** {missing['grid_region_years']:,} possible region-years -> {missing['published']:,} with a "
        f"published target -> {len(data['panel']):,} with all predictors"
        + (f" ({join_names(dropped_rows)} dropped: no total unemployment rate)" if dropped_rows else "")
        + f" -> {data['stage1']['sample_rows']:,} that also have last year's rate (the sample every model uses).")
    add("\n**Descriptives to show:** figure 1, and three numbers in the text.\n")
    add("![Figure 1](figures/fig_01_target_distribution.png)\n")
    add(f"- Figure 1: the rate is skewed to the right (mean {data['panel'][TARGET_COLUMN].mean():.1f}%, median "
        f"{data['panel'][TARGET_COLUMN].median():.1f}%); {descriptives['share_above_very_high_rate_pct']:.0f}% of "
        f"region-years are above {descriptives['very_high_rate_pct']:.0f}%. These high values are where an error "
        "costs most.")
    add(f"- Persistence: the rate correlates {descriptives['persistence_correlation']:.2f} with the rate of the year "
        f"before, and {descriptives['variance_share_between_regions_pct']:.0f}% of all variation is between regions, "
        "not over time. Any model has to beat 'same as last year'.")
    add(f"- Strongest relations with the target: total unemployment rate {correlations['unemp_rate_15_74_lag1']:+.2f}, "
        f"employment rate {correlations['employment_rate_20_64_lag1']:+.2f}; the digital indicators between "
        f"{digital.min():+.2f} and {digital.max():+.2f}.")
    add(f"- The indicators overlap strongly ({len(data['high_pairs'])} pairs correlate at 0.80 or more), which is why "
        "we do not read single regression coefficients as separate effects.")
    add("- If there is room: the map of 2025 (figure 2) shows the geography at a glance; otherwise it opens the deck.")


def write_modelling_section(add, data: dict, facts: dict) -> None:
    """Section 3.4: models, evaluation, results, errors, Stage 2 and the forecast."""
    stage1, stage2 = data["stage1"], data["stage2"]
    errors, persistence_errors, effect, info = (facts["model_errors"], facts["persistence_errors"], facts["effect"],
                                                facts["forecast"])
    residuals_country = data["residuals_country"].sort_values("rmse", ascending=False)
    residuals_gdp = data["residuals_gdp"]
    reasons = data["largest_errors"]["possible_reasons"]
    shift, on_test_year = stage2["ai_adoption_shift"], stage2["stage1_model_on_test_year"]
    add("\n### 3.4 Predictive modelling and performance (8 points)\n")
    add("**Models and why** (the brief asks for at least three; we compare five and two baselines):\n")
    add("- Baselines: 'same as last year' and the country average. A model is only useful if it beats the first.")
    add("- Linear regression: the reference model of the course; coefficients can be read.")
    add("- LASSO: linear regression with a penalty that removes indicators that add little; our answer to the strong "
        "overlap between indicators.")
    add("- Decision tree: easy to explain to a policymaker.")
    add("- Random forest and gradient boosting: many trees combined; they capture non-linear patterns and are more "
        "stable than one tree (not taught in the course: see section 8).")
    add("- Each model runs in two versions: with the indicators of the year before only (*structural*), and with "
        "last year's youth unemployment rate added (*autoregressive*).")
    add("\n**Training and evaluation.**\n")
    add(f"- Split by time, because we predict the future: fit on target years {TRAIN_SPAN}, choose the model settings "
        f"on {STAGE1_VALIDATION_YEAR}, test on {TEST_SPAN} ({stage1['train_rows']:,} / {stage1['validation_rows']} / "
        f"{stage1['test_rows']} region-years). The test years are never used for tuning.")
    add("- A second check: 5-fold cross-validation in which all years of a region stay together, so the model is "
        "tested on regions it has never seen.")
    add("- Measures: RMSE (main measure, in percentage points, punishes large misses), MAE and R squared.")
    add("\n**Results** (this table is the short version of table 17; lower RMSE is better):\n")
    add(as_markdown(results_table(data["comparison"])))
    add("")
    add("MAE, R squared and the error on unseen regions are those of the version with last year's youth rate.\n")
    add("![Figure 11](figures/fig_11_stage1_predicted_vs_actual.png)\n")
    add(f"- **Preferred model.** {stage1['preferred_overall_selection_sentence']}")
    add(f"- In plain words: the forest is off by {facts['model_rmse']:.2f} points where 'same as last year' is off by "
        f"{facts['persistence_rmse']:.2f}. The version without last year's youth rate reaches "
        f"{facts['structural_rmse']:.2f}; without any unemployment figure of the year before it reaches "
        f"{facts['rmse_without_unemployment']:.2f}.")
    add("\n**Prediction errors to discuss** (the brief asks for this explicitly):\n")
    add(f"- **Direction.** The model predicts {abs(errors['mean_error_bias']):.2f} points too "
        f"{'low' if errors['mean_error_bias'] > 0 else 'high'} on average: youth unemployment fell by "
        f"{abs(stage1['mean_yearly_change_fit_years']):.2f} points a year in the fitting years and stopped falling in "
        "the test years, and the model carried the fall forward. Too low is the costly direction for the stakeholder.")
    add(f"- **Fixed threshold against ranking.** With a fixed line at {errors['high_need_threshold_pct']:.0f}% the "
        f"model finds {errors['high_need_correctly_flagged']} of the {errors['high_need_region_years']} high-need "
        f"region-years (recall {errors['recall_pct']:.0f}%, precision {errors['precision_pct']:.0f}%); 'same as last "
        f"year' finds {persistence_errors['high_need_correctly_flagged']} (recall {persistence_errors['recall_pct']:.0f}%, "
        f"precision {persistence_errors['precision_pct']:.0f}%). Ranked by predicted rate, the model has "
        f"{errors['high_need_among_top_predictions']} of them among its {errors['high_need_region_years']} highest "
        f"predictions, 'same as last year' {persistence_errors['high_need_among_top_predictions']}.")
    add(f"- **Where errors are large.** By country: {residuals_country.iloc[0]['country_name']} (RMSE "
        f"{residuals_country.iloc[0]['rmse']:.1f}) and {residuals_country.iloc[1]['country_name']} "
        f"({residuals_country.iloc[1]['rmse']:.1f}). By income: RMSE {residuals_gdp.iloc[0]['rmse']:.1f} in the "
        f"poorest third of regions against {residuals_gdp.iloc[-1]['rmse']:.1f} in the richest third.")
    add(f"- **The ten largest errors** (table 26): {int(reasons.str.contains('rate moved').sum())} of them are "
        f"region-years in which the published rate itself jumped by {LARGE_ERROR_THRESHOLD:.0f} points or more in one "
        f"year, and {int(reasons.str.contains('small population').sum())} are regions with a small population: noisy "
        "survey figures that no model can follow.")
    add(f"- **Noise.** On values without the low-reliability flag the gain over 'same as last year' is "
        f"{facts['gain_unflagged']['rmse_minus_persistence']:+.2f} points "
        f"({significance_word(facts['gain_unflagged']['ci95_high'])}); on flagged values "
        f"{facts['gain_flagged']['rmse_minus_persistence']:+.2f} ({significance_word(facts['gain_flagged']['ci95_high'])}). "
        "Much of what the model adds is smoothing noisy figures of small regions.")
    add("\n**Stage 2: AI adoption and digital job ads** (one short paragraph in the report):\n")
    add(f"- Same models on target years {STAGE2_TRAIN_YEAR}-{STAGE2_TEST_YEAR} (fit on {STAGE2_TRAIN_YEAR}, test on "
        f"{STAGE2_TEST_YEAR}, {stage2['sample_rows']} region-years), each once without and once with the two indicators, "
        "on exactly the same rows.")
    add(f"- Result: the error is lower in {effect['test_rmse_lower']}, unchanged in {effect['test_rmse_unchanged']} "
        f"and higher in {effect['test_rmse_higher']} of {effect['combinations']} model versions; median change "
        f"{effect['median_change_test_rmse']:+.3f} points; statistically significant in "
        f"{effect['significant_improvements']}.")
    add(f"- Why this is a weak test, and say so: AI adoption is regional for only "
        f"{stage2['ai_granularity_share_pct'].get('NUTS2', 0):.0f}% of region-years, exists for two years, and rose "
        f"from {shift['mean_train']:.0f}% to {shift['mean_test']:.0f}% between them.")
    add("\n**The 2026 prediction** (the output for the stakeholder):\n")
    add(f"- Model: the preferred Stage 2 model, fitted on the two latest years, applied to the {STAGE2_TEST_YEAR} "
        f"indicators. On {STAGE2_TEST_YEAR} it was off by {on_test_year['stage2_rmse']:.2f} points and "
        f"{average_error_text(on_test_year['stage2_mean_error'])} on average; the model fitted on ten years was "
        f"{average_error_text(on_test_year['stage1_mean_error'])}.")
    add(f"- {info['regions']} regions have a prediction: mean {info['mean']:.1f}%, from {info['min']:.1f}% to "
        f"{info['max']:.1f}%. Each comes with a band of {100 * (info['band_low_factor'] - 1):+.0f}% to "
        f"{100 * (info['band_high_factor'] - 1):+.0f}% of the predicted rate, which held for "
        f"{100 * info['interval_coverage']:.0f}% of the test values.")
    if info["regions_without_prediction"]:
        add(f"- No prediction for {join_names(info['regions_without_prediction'])}: Eurostat has published no "
            "recent total unemployment rate for them, and we do not make one up from other regions.")


def write_insights_section(add, data: dict, facts: dict) -> None:
    """Section 3.5: results, whether the goal was achieved, recommendations, limitations."""
    stage2 = data["stage2"]
    effect, info, errors = facts["effect"], facts["forecast"], facts["model_errors"]
    residuals_gdp, on_test_year = data["residuals_gdp"], stage2["stage1_model_on_test_year"]
    by_flag = info["band_coverage_by_flag"]
    add("\n### 3.5 Insights, conclusions and recommendations (3 points)\n")
    add("*These are our reading of the numbers. Agree on them in the team before they go into the report.*\n")
    add("![Figure 15](figures/fig_15_map_prediction_2026.png)\n")
    add("**Answer to our research question** (how do the indicators predict youth unemployment?):\n")
    add(f"- Together they predict it well: without last year's youth rate, the best model "
        f"({in_sentence(facts['structural_model'])}) is off by {facts['structural_rmse']:.2f} points and explains "
        f"{100 * facts['structural_r2']:.0f}% of the differences between regions (R squared).")
    add("- The groups of indicators contribute very unequally. Share of the model's predictive power (permutation "
        "importance on the test years, table 22): "
        + "; ".join(f"{name} {share:.0f}%" for name, share in facts["importance_by_group"].items()) + ".")
    add("- **Economic indicators** carry the prediction, above all last year's total unemployment rate and the "
        "employment rate. **Education** and **digital adoption** add little once those are known, and **AI "
        f"adoption** adds nothing measurable (median change in the error {effect['median_change_test_rmse']:+.3f} "
        "points). This is about prediction: it does not say that education or digital adoption are unimportant "
        "for young people's jobs.")
    add("\n**Was the predictive goal achieved?** Answer both halves of the predictive question:\n")
    add(f"- **Predicting one year ahead: yes, with a modest gain.** The preferred model is off by "
        f"{facts['model_rmse']:.2f} points against {facts['persistence_rmse']:.2f} for 'same as last year' "
        f"({percent_change(facts['model_rmse'], facts['persistence_rmse'])}; "
        f"{significance_word(facts['gain_all']['ci95_high'])}). Most of the predictive power is last year's "
        "unemployment itself.")
    add(f"- **Do AI adoption and digital job ads improve it: no, not with today's data.** Median change in the "
        f"error {effect['median_change_test_rmse']:+.3f} points, significant in {effect['significant_improvements']} of "
        f"{effect['combinations']} model versions. This says the available figures do not help the prediction; it "
        "does not say that AI has no effect on young people's jobs.")
    add("\n**Recommendations for the stakeholder, each with its evidence:**\n")
    add(f"1. **Use the forecast to rank regions, not to apply a fixed threshold.** The model's average level was "
        f"{abs(errors['mean_error_bias']):.2f} points too {'low' if errors['mean_error_bias'] > 0 else 'high'}, so a "
        f"fixed line misses regions (recall {errors['recall_pct']:.0f}%), while its ranking finds "
        f"{errors['high_need_among_top_predictions']} of the {errors['high_need_region_years']} high-need region-years.")
    add(f"2. **Use the model above all for small regions with noisy figures.** There it improves on last year's "
        f"figure by {abs(facts['gain_flagged']['rmse_minus_persistence']):.2f} points; for regions with solid "
        f"figures the gain is {abs(facts['gain_unflagged']['rmse_minus_persistence']):.2f} and not significant.")
    add(f"3. **Read every prediction with its band, and with more caution in poorer regions.** The error is "
        f"{residuals_gdp.iloc[0]['rmse']:.1f} points in the poorest third of regions against "
        f"{residuals_gdp.iloc[-1]['rmse']:.1f} in the richest, and for low-reliability values the band held only "
        f"{by_flag['flagged_inside_pct']:.0f}% of the time instead of {100 * info['interval_coverage']:.0f}%.")
    add(f"4. **Refit the model every year on recent years.** In {STAGE2_TEST_YEAR} the model fitted on ten years "
        f"was {average_error_text(on_test_year['stage1_mean_error'])} on average, because it had learned from years "
        f"of falling unemployment; the one fitted on the latest year was "
        f"{average_error_text(on_test_year['stage2_mean_error'])}.")
    add(f"5. **Do not use regional AI adoption for targeting yet.** It is regional for only "
        f"{stage2['ai_granularity_share_pct'].get('NUTS2', 0):.0f}% of region-years and adds nothing measurable; better "
        "regional figures on AI adoption over more years would be needed to test it properly.")
    add("\n**Main limitations** (three or four sentences): the target is a noisy survey figure and is missing for "
        "low-unemployment regions; several countries publish digital and AI adoption figures only for large areas; "
        "the AI adoption "
        "test rests on two years; the model was chosen on the test years, so its test error is slightly optimistic; "
        "everything is association, not cause.")
    add("\n### References and appendix (not counted in the five pages)\n")
    add("- The brief requires listing existing analyses that were consulted: the list is at the end of section 7 of "
        "[report_inputs.md](report_inputs.md).")
    add("- Appendix: the full data dictionary, the tables and figures marked 'Appendix' in sections 4 and 5 below, "
        "and the one-sentence explanations of the methods (section 8).")


def write_figures_and_tables(add) -> None:
    """Sections 4 and 5: where each figure and table goes."""
    add("\n## 4. Figures: what each one shows and where it goes\n")
    add("All figures are PNG files in `outputs/figures/` (300 dpi). Each has a full caption in "
        "`outputs/figures/captions.md`; shorten it to one or two sentences and say what the figure shows.\n")
    add("| File | What it shows | Report | Deck |")
    add("|---|---|---|---|")
    for stem, message, report_place, deck_place in FIGURE_PLAN:
        if (FIGURES_DIR / f"{stem}.png").exists():
            add(f"| `{stem}.png` | {message} | {report_place} | {deck_place} |")
    add("\n## 5. Tables: which ones to use\n")
    add("All tables are in `outputs/tables/` as CSV (opens in Excel) and as Markdown (to paste).\n")
    add("| Table | Where |")
    add("|---|---|")
    for table, place in TABLE_PLAN:
        add(f"| {table} | {place} |")


def write_deck_plan(add, facts: dict) -> None:
    """Section 6: one line per slide."""
    info = facts["forecast"]
    add("\n## 6. The deck in ten slides\n")
    add("| Slide | Content | Figure |")
    add("|---|---|---|")
    add("| 1 | Title, team, the question in one sentence | - |")
    add("| 2 | Why it matters: who decides what with the prediction, and what an error costs | Figure 2 (map 2025) |")
    add("| 3 | The data: Eurostat tables, region x year, the target, five groups of indicators | Concise dictionary |")
    add("| 4 | Preparation: rows per step, how missing values were handled, three limitations | Figure 1 |")
    add("| 5 | Models and evaluation: two baselines, five models, split by time, RMSE | Optional: figure 8 |")
    add(f"| 6 | Results: 'same as last year' {facts['persistence_rmse']:.2f}, best model {facts['model_rmse']:.2f} "
        "| Figure 6 |")
    add("| 7 | What drives the prediction, and where it fails | Figure 9 and figure 11 (or 14) |")
    add("| 8 | AI adoption and digital job ads: no measurable improvement, and why the test is weak | Figure 12 |")
    add(f"| 9 | The 2026 prediction for {info['regions']} regions | Figure 15 |")
    add("| 10 | Was the goal achieved, five recommendations, limitations | - |")


def write_how_to_use(add) -> None:
    """Section 7: how to use the data and the outputs without reading the code."""
    add("\n## 7. How to use the data and the outputs\n")
    add("- **Where things are.** `data/` is the dataset (described in `data/README.md`). `outputs/figures/` holds "
        "the figures, `outputs/tables/` the tables, and [report_inputs.md](report_inputs.md) every number with its "
        "sentence.")
    add("- **To quote a number**, copy it from this file or from report_inputs.md. Do not retype numbers from memory "
        "or from a figure.")
    add("- **To look up a region**, open `outputs/tables/tab_34_forecast_2026_by_region.csv` in Excel (2025 rate, "
        "2026 prediction and band per region) or filter `data/processed/panel_stage1.csv` on the column `geo` "
        "(region code) or `region_name`.")
    add("- **To see what a column means**, open `data/processed/data_dictionary.csv`.")
    add("- **If the code is run again**, both guide files are rewritten and a few numbers can change in the last "
        "decimal. Copy numbers into the report after the last run.")
    add("- **To run everything**, follow the eight commands in `README.md` (about 15 minutes in total).")


def write_explanations_and_cautions(add, data: dict, facts: dict) -> None:
    """Sections 8 to 10: explaining the methods, what not to claim, and the final checklist."""
    test_regions = data["stage1"]["test_rows"]
    add("\n## 8. How to explain the methods the course did not teach\n")
    add("We must be able to explain every output. These five sentences cover what the report needs; the full list "
        "(14 methods) is in section 7 of [report_inputs.md](report_inputs.md).\n")
    add("- **Split by time:** we predict the future, so the test years come after the training years.")
    add("- **'Same as last year' as baseline:** the simplest forecast; a model is only worth using if it beats it.")
    add("- **Random forest:** the average of many decision trees, each grown on a random part of the data, which "
        "makes it more stable than a single tree.")
    add("- **Testing on unseen regions:** cross-validation in which all years of a region stay in the same fold.")
    add(f"- **'Statistically significant' for a difference in RMSE:** we redrew the test regions "
        f"{BOOTSTRAP_REPETITIONS:,} times at random and recomputed both errors each time ({test_regions} test "
        "region-years); the gain is significant if the model wins in at least 97.5% of the redraws.")
    add("\n## 9. What we must not claim\n")
    add("- **No causes.** The model shows which indicators help to predict, not what creates or reduces youth "
        "unemployment.")
    add("- **Not 'AI does not matter'.** We found that the available figures on AI adoption do not improve this "
        "prediction. "
        "That is a statement about the data, not about AI.")
    add("- **Not 'digital adoption does not matter'** either: its indicators overlap with income and education, so "
        "the model can do without them once those are known.")
    add("- **Not precise forecasts.** Every 2026 figure has an error band; neighbouring regions on the map often "
        "differ by less than the band.")
    add("- **Not 'the model always beats last year's value'.** The gain is clear for noisy figures of small regions "
        "and not significant for solid ones"
        + ("." if facts["ages_15_24_significant"] else
           "; for the age group 15-24 the model is not significantly better than 'same as last year' (table 27)."))
    add("- **No filled-in targets and no invented values.** A region without a published rate is not in the sample, "
        "and regions without a published total unemployment rate get no prediction.")
    add("\n## 10. Checklist before submitting\n")
    add("- [ ] Dataset access link in the first lines of the report, and it opens for someone outside the team.")
    add("- [ ] Project title entered in the course's project list.")
    add("- [ ] Report at most 5 pages without appendix and references; deck at most 10 slides.")
    add("- [ ] All six components of the brief have their own heading or paragraph.")
    add("- [ ] Every figure and table in the main text has a number, a caption and one sentence on what it shows.")
    add("- [ ] Existing analyses consulted are listed.")
    add("- [ ] Numbers copied after the last run of the code; the code folder runs from start to end.")
    add("- [ ] Every team member can explain each method in one sentence (section 8).")


def main() -> None:
    """Write outputs/report_outline.md section by section."""
    data = load_inputs()
    facts = headline_facts(data)
    lines: list[str] = []
    add = lines.append
    write_introduction(add, data, facts)
    write_page_plan(add)
    write_data_section(add, data)
    write_objective_section(add)
    write_preparation_section(add, data)
    write_modelling_section(add, data, facts)
    write_insights_section(add, data, facts)
    write_figures_and_tables(add)
    write_deck_plan(add, facts)
    write_how_to_use(add)
    write_explanations_and_cautions(add, data, facts)
    OUTLINE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {OUTLINE_PATH.relative_to(REPO_ROOT)}: {len(lines)} lines")


if __name__ == "__main__":
    main()
