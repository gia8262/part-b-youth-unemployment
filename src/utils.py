"""Shared helpers for the Part B pipeline (youth unemployment in EU NUTS 2 regions).

Used by every numbered script in src/. Nothing here downloads or changes data on
import; the module only defines constants and small functions:

  - paths, the EU27 country list and the year windows of the design (see README.md);
  - geography: classify a Eurostat geo code (national / NUTS 1 / NUTS 2 / ...) and
    keep EU27 NUTS 2 regions only;
  - Eurostat format: melt the wide "<period>_value / <period>_flag" table returned
    by eurostat.get_data_df(flags=True) into long format (geo, period, value, flag),
    clean flag strings and test for single flag letters;
  - NUTS harmonisation: the mapping of old region codes to the NUTS 2024 codes;
  - the column names of the modelling panels (target, feature groups) and readable
    labels for tables and figures;
  - output: save every table as CSV and Markdown, one figure style for all figures,
    captions.md, and the NUTS 2 map used by the descriptive and the map scripts.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Paths (all relative to the repository root, so scripts run from anywhere)
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
PULL_LOG_PATH = RAW_DATA_DIR / "pull_log.csv"

# --------------------------------------------------------------------------- #
# Design constants (see "What the project does" in README.md)
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42

# Eurostat uses EL (not GR) for Greece.
EU27_COUNTRY_CODES = [
    "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR", "HU",
    "IE", "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK",
]
EU27_COUNTRY_NAMES = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "CY": "Cyprus", "CZ": "Czechia",
    "DE": "Germany", "DK": "Denmark", "EE": "Estonia", "EL": "Greece", "ES": "Spain",
    "FI": "Finland", "FR": "France", "HR": "Croatia", "HU": "Hungary", "IE": "Ireland",
    "IT": "Italy", "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia", "MT": "Malta",
    "NL": "Netherlands", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "SE": "Sweden",
    "SI": "Slovenia", "SK": "Slovakia",
}

# Features are observed in t-1 and the target in t, so pulls start one year before
# the first feature year (2015) to give linear interpolation a left-hand neighbour.
FIRST_PULL_YEAR = 2014
FIRST_FEATURE_YEAR = 2015
STAGE1_TARGET_YEARS = list(range(2016, 2026))   # 2016 ... 2025
STAGE2_TARGET_YEARS = [2024, 2025]
FORECAST_TARGET_YEAR = 2026                     # predicted from 2025 features
COVID_TARGET_YEARS = [2020, 2021]


# --------------------------------------------------------------------------- #
# Geography helpers
# --------------------------------------------------------------------------- #
def classify_geo_level(geo_code: str) -> str:
    """Return the territorial level of a Eurostat geo code.

    'national' (2 characters), 'NUTS1' (3), 'NUTS2' (4), 'NUTS3' (5),
    'extra_regio' (any code whose regional part is all Z, e.g. ATZZ) or
    'aggregate' (EU27_2020, EA20 and other non-NUTS codes).
    """
    code = str(geo_code)
    if not code[:2].isalpha() or not code.isalnum() or len(code) > 5:
        return "aggregate"
    if len(code) > 2 and set(code[2:]) == {"Z"}:
        return "extra_regio"
    return {2: "national", 3: "NUTS1", 4: "NUTS2", 5: "NUTS3"}.get(len(code), "aggregate")


def country_of(geo_code: str) -> str:
    """First two letters of a geo code = the country code."""
    return str(geo_code)[:2]


def is_eu27_nuts2(geo_code: str) -> bool:
    """True for 4-character NUTS 2 codes of EU27 countries (no aggregates, no extra-regio)."""
    return classify_geo_level(geo_code) == "NUTS2" and country_of(geo_code) in EU27_COUNTRY_CODES


def add_geo_columns(long_table: pd.DataFrame) -> pd.DataFrame:
    """Add 'country' and 'geo_level' columns derived from the 'geo' column."""
    table = long_table.copy()
    table["country"] = table["geo"].map(country_of)
    table["geo_level"] = table["geo"].map(classify_geo_level)
    return table


# --------------------------------------------------------------------------- #
# Eurostat format helpers
# --------------------------------------------------------------------------- #
def clean_flag(raw_flag) -> str:
    """Reduce a raw Eurostat flag cell to its letters.

    The API returns '' (no flag), 'b', 'u', 'bu', or ': u' where ':' means the
    value itself is not available. The colon is dropped here because a missing
    value is already visible as NaN in the value column.
    """
    if raw_flag is None or (isinstance(raw_flag, float) and pd.isna(raw_flag)):
        return ""
    return str(raw_flag).replace(":", "").strip()


def has_flag(flag_series: pd.Series, flag_letter: str) -> pd.Series:
    """Boolean series: does the (cleaned) flag contain this letter, e.g. 'u' or 'b'?"""
    return flag_series.fillna("").astype(str).str.contains(flag_letter, regex=False)


def melt_eurostat_wide_to_long(wide_table: pd.DataFrame) -> pd.DataFrame:
    """Melt a table from eurostat.get_data_df(flags=True) into long format.

    Input columns: the dataset's dimensions, 'geo\\TIME_PERIOD', and one
    '<period>_value' and '<period>_flag' column per period.
    Output columns: the dimensions, 'geo', 'period' (e.g. '2021' or '2021-Q3'),
    'value' (float, NaN when not available) and 'flag' (cleaned letters).
    Rows with neither a value nor a flag are dropped; rows with a flag but no
    value (suppressed, e.g. ': u') are kept so they can be counted.
    """
    geo_column = next(col for col in wide_table.columns if str(col).lower().startswith("geo"))
    value_columns = [col for col in wide_table.columns if str(col).endswith("_value")]
    flag_columns = [col for col in wide_table.columns if str(col).endswith("_flag")]
    dimension_columns = [
        col for col in wide_table.columns
        if col != geo_column and col not in value_columns and col not in flag_columns
    ]
    id_columns = dimension_columns + [geo_column]

    long_values = wide_table.melt(
        id_vars=id_columns, value_vars=value_columns, var_name="period", value_name="value"
    )
    long_values["period"] = long_values["period"].str.replace("_value", "", regex=False)

    long_flags = wide_table.melt(
        id_vars=id_columns, value_vars=flag_columns, var_name="period", value_name="flag"
    )
    long_flags["period"] = long_flags["period"].str.replace("_flag", "", regex=False)

    long_table = long_values.merge(long_flags, on=id_columns + ["period"], how="left", validate="1:1")
    long_table = long_table.rename(columns={geo_column: "geo"})
    long_table["value"] = pd.to_numeric(long_table["value"], errors="coerce")
    long_table["flag"] = long_table["flag"].map(clean_flag)
    long_table["geo"] = long_table["geo"].astype(str).str.strip()

    is_empty_cell = long_table["value"].isna() & (long_table["flag"] == "")
    return long_table.loc[~is_empty_cell].reset_index(drop=True)


def read_raw_dataset(dataset_code: str) -> pd.DataFrame:
    """Read a cached raw pull (data/raw/<code>.csv) exactly as it was saved."""
    raw_path = RAW_DATA_DIR / f"{dataset_code}.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} not found. Run `python src/01_download_eurostat.py` first."
        )
    # keep_default_na=False so that text such as 'NA' is never read as missing;
    # only truly empty cells become NaN.
    return pd.read_csv(raw_path, keep_default_na=False, na_values=[""], low_memory=False)


def read_raw_dataset_long(dataset_code: str) -> pd.DataFrame:
    """Read a cached raw pull and return it in long format with geo helper columns."""
    return add_geo_columns(melt_eurostat_wide_to_long(read_raw_dataset(dataset_code)))


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
def print_section(title: str) -> None:
    """Print a visible section header in the console log."""
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def save_table(table: pd.DataFrame, file_stem: str, index: bool = False, float_format: str = "%.3f") -> None:
    """Save a table to outputs/tables/ as both CSV and Markdown (same file stem)."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / f"{file_stem}.csv", index=index, float_format=float_format)
    markdown_text = table.to_markdown(index=index, floatfmt=float_format.replace("%", ""))
    (TABLES_DIR / f"{file_stem}.md").write_text(markdown_text + "\n", encoding="utf-8")
    print(f"  saved outputs/tables/{file_stem}.csv and .md  ({len(table)} rows)")


# --------------------------------------------------------------------------- #
# NUTS version harmonisation
# --------------------------------------------------------------------------- #
# The pipeline works on the NUTS 2024 classification (244 EU27 NUTS 2 regions).
# Several Eurostat tables still carry codes of earlier NUTS versions for some
# years. The two dictionaries below come from Eurostat's correspondence tables
# (NUTS 2013-2016, 2016-2021 and 2021-2024, sheet "Changes NUTS-2") and were
# checked against the GISCO boundary files of each version.

# (1) Same region under a new code. The old code's values are relabelled for
#     every variable, including the target. NL31/NL33 are "boundary shifts" in
#     the 2021-2024 correspondence: one municipality (Vijfheerenlanden) moved
#     from Zuid-Holland to Utrecht; NL35 covers 99% of the old NL31 area.
NUTS_RECODES = {
    "NL31": "NL35",   # Utrecht (NUTS 2021 -> 2024, boundary shift)
    "NL33": "NL36",   # Zuid-Holland (NUTS 2021 -> 2024, boundary shift)
    "PL11": "PL71",   # Lodzkie (NUTS 2013 -> 2016, recode)
    "PL31": "PL81",   # Lubelskie
    "PL32": "PL82",   # Podkarpackie
    "PL33": "PL72",   # Swietokrzyskie
    "PL34": "PL84",   # Podlaskie
}

# (2) Region that was split or substantially reshaped: new code -> the old
#     region it (mostly) came from. A new region has no own series before the
#     change, so FEATURES inherit the old region's value for those years and
#     the cell is flagged 'predecessor' in the granularity column. The TARGET
#     is never inherited: a new region enters the panel only with its own
#     published unemployment rate.
NUTS_PREDECESSORS = {
    "PT19": "PT16",   # Centro: lost Oeste and Medio Tejo to PT1D (NUTS 2024)
    "PT1D": "PT16",   # Oeste e Vale do Tejo: new, 53% of its area from old Centro, rest from old Alentejo
    "PT1A": "PT17",   # Grande Lisboa: split of Area Metropolitana de Lisboa
    "PT1B": "PT17",   # Peninsula de Setubal: split of Area Metropolitana de Lisboa
    "PT1C": "PT18",   # Alentejo: lost Leziria do Tejo to PT1D
    "HR02": "HR04",   # Panonska Hrvatska: split of Kontinentalna Hrvatska (NUTS 2021)
    "HR05": "HR04",   # Grad Zagreb
    "HR06": "HR04",   # Sjeverna Hrvatska
    "HU11": "HU10",   # Budapest: split of Kozep-Magyarorszag (NUTS 2016)
    "HU12": "HU10",   # Pest
    "LT01": "LT00",   # Sostines regionas: split of Lithuania (NUTS 2016)
    "LT02": "LT00",   # Vidurio ir vakaru Lietuvos regionas
    "IE04": "IE01",   # Northern and Western: from Border, Midland and Western (NUTS 2016)
    "IE05": "IE02",   # Southern: from Southern and Eastern
    "IE06": "IE02",   # Eastern and Midland: Dublin and Mid-East (about 80% of its population) came from IE02
    "PL91": "PL12",   # Warszawski stoleczny: split of Mazowieckie (NUTS 2016)
    "PL92": "PL12",   # Mazowiecki regionalny
}

# Codes for "region unknown / not regionalised" that some tables carry.
NUTS_UNKNOWN_REGION_CODES = {"FRXX", "HUXX"}


def apply_nuts_recodes(long_table: pd.DataFrame) -> pd.DataFrame:
    """Relabel old codes of unchanged regions (NUTS_RECODES) in a long table.

    If a value exists for the same year under both the old and the new code,
    the one published under the current code is kept.
    """
    table = long_table.copy()
    table["published_under_old_code"] = table["geo"].isin(NUTS_RECODES)
    table["geo"] = table["geo"].replace(NUTS_RECODES)
    key_columns = [col for col in table.columns if col not in {"value", "flag", "published_under_old_code"}]
    # Current-code rows with a value first, so drop_duplicates keeps them.
    table["sort_missing"] = table["value"].isna()
    table = table.sort_values(["sort_missing", "published_under_old_code"]).drop_duplicates(key_columns, keep="first")
    return table.drop(columns="sort_missing").sort_values(key_columns).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Column names of the modelling panels (written by 02_build_panel.py)
# --------------------------------------------------------------------------- #
TARGET_COLUMN = "youth_unemp_rate_15_29"
LAGGED_TARGET_COLUMN = "youth_unemp_rate_15_29_lag1"
ROBUSTNESS_TARGET_COLUMN = "robustness_target_youth_unemp_rate_15_24"
ROBUSTNESS_LAGGED_TARGET_COLUMN = "youth_unemp_rate_15_24_lag1"

DIGITAL_FEATURES = [
    "hh_internet_access_lag1", "internet_daily_use_lag1", "internet_use_last_3m_lag1",
    "internet_banking_lag1", "social_network_use_lag1", "online_purchase_12m_lag1",
]
ECONOMIC_FEATURES = [
    "log_gdp_pps_per_inhabitant_lag1", "employment_rate_20_64_lag1", "unemp_rate_15_74_lag1",
    "emp_share_info_comm_lag1", "emp_share_industry_lag1", "emp_share_high_tech_lag1",
    "emp_share_knowledge_services_lag1", "rd_expenditure_pct_gdp_lag1",
]
DEMOGRAPHIC_FEATURES = [
    "youth_population_share_lag1", "log_population_total_lag1", "log_population_density_lag1",
]
EDUCATION_FEATURES = [
    "tertiary_attainment_25_64_lag1", "tertiary_attainment_25_34_lag1",
    "early_leavers_18_24_lag1", "adult_learning_25_64_lag1",
]
# The 21 numeric lag-1 predictors of the structural specification (Stage 1).
STRUCTURAL_FEATURES = DIGITAL_FEATURES + ECONOMIC_FEATURES + DEMOGRAPHIC_FEATURES + EDUCATION_FEATURES
# Stage 2 adds enterprise AI adoption and digital labour demand.
STAGE2_EXTRA_FEATURES = ["ai_ent_share_lag1", "oja_ict_specialist_share_lag1"]
AI_GRANULARITY_COLUMN = "ai_granularity_lag1"

FEATURE_GROUP = {
    **{feature: "digital" for feature in DIGITAL_FEATURES},
    **{feature: "economic" for feature in ECONOMIC_FEATURES},
    **{feature: "demographic" for feature in DEMOGRAPHIC_FEATURES},
    **{feature: "education" for feature in EDUCATION_FEATURES},
    **{feature: "AI and labour demand" for feature in STAGE2_EXTRA_FEATURES},
}

# Readable labels for tables and figures.
FEATURE_LABELS = {
    TARGET_COLUMN: "Youth unemployment rate 15-29",
    LAGGED_TARGET_COLUMN: "Youth unemployment rate 15-29 (t-1)",
    ROBUSTNESS_TARGET_COLUMN: "Youth unemployment rate 15-24",
    "hh_internet_access_lag1": "Households with internet access",
    "internet_daily_use_lag1": "Daily internet users",
    "internet_use_last_3m_lag1": "Internet users, last 3 months",
    "internet_banking_lag1": "Internet banking users",
    "social_network_use_lag1": "Social network users",
    "online_purchase_12m_lag1": "Online shoppers, last 12 months",
    "log_gdp_pps_per_inhabitant_lag1": "GDP per inhabitant (log PPS)",
    "employment_rate_20_64_lag1": "Employment rate 20-64",
    "unemp_rate_15_74_lag1": "Total unemployment rate 15-74",
    "emp_share_info_comm_lag1": "Employment share: information and communication",
    "emp_share_industry_lag1": "Employment share: industry",
    "emp_share_high_tech_lag1": "Employment share: high-tech sectors",
    "emp_share_knowledge_services_lag1": "Employment share: knowledge-intensive services",
    "rd_expenditure_pct_gdp_lag1": "R&D expenditure (% of GDP)",
    "youth_population_share_lag1": "Population share aged 15-29",
    "log_population_total_lag1": "Population (log)",
    "log_population_density_lag1": "Population density (log)",
    "tertiary_attainment_25_64_lag1": "Tertiary attainment 25-64",
    "tertiary_attainment_25_34_lag1": "Tertiary attainment 25-34",
    "early_leavers_18_24_lag1": "Early leavers from education 18-24",
    "adult_learning_25_64_lag1": "Adult learning participation 25-64",
    "ai_ent_share_lag1": "Enterprises using AI",
    "oja_ict_specialist_share_lag1": "ICT-specialist share of online job ads",
    AI_GRANULARITY_COLUMN: "Territorial level of the AI figure",
    "year": "Year",
    "covid_flag": "COVID year (2020-2021)",
    "country": "Country",
}


def feature_label(column: str) -> str:
    """Readable label of a panel column (falls back to the column name)."""
    return FEATURE_LABELS.get(column, column)


# Three country groups for colouring scatter plots. 27 countries cannot be told
# apart by colour, so colour shows the group and a text label names the country.
COUNTRY_GROUPS = {
    "Southern Europe": ["CY", "EL", "ES", "IT", "MT", "PT"],
    "Central and Eastern Europe": ["BG", "CZ", "EE", "HR", "HU", "LT", "LV", "PL", "RO", "SI", "SK"],
    "Northern and Western Europe": ["AT", "BE", "DE", "DK", "FI", "FR", "IE", "LU", "NL", "SE"],
}
COUNTRY_GROUP_OF = {country: group for group, countries in COUNTRY_GROUPS.items() for country in countries}


# --------------------------------------------------------------------------- #
# Figure style: one look for every figure in the report and the deck
# --------------------------------------------------------------------------- #
# Colour roles. Categorical colours are used in this fixed order; the first three
# stay distinguishable for colour-blind readers in scatter plots and maps.
COLOR_BLUE, COLOR_ORANGE, COLOR_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
COLOR_TEXT, COLOR_TEXT_MUTED = "#0b0b0b", "#52514e"
COLOR_GRID, COLOR_NO_DATA = "#e6e5e1", "#c4c3bc"
COUNTRY_GROUP_COLORS = {
    "Southern Europe": COLOR_ORANGE,
    "Central and Eastern Europe": COLOR_AQUA,
    "Northern and Western Europe": COLOR_BLUE,
}
# Sequential scale (one hue, light to dark) for magnitudes such as unemployment rates.
SEQUENTIAL_BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
# Diverging scale (blue - neutral grey - red) for signed values such as residuals.
DIVERGING_BLUE_RED = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f3aaa6", "#e0605e", "#a82424"]
# On maps the neutral class is a slightly darker grey, so that EU regions in that class
# stay visible next to the white neighbouring countries.
DIVERGING_BLUE_RED_MAP = DIVERGING_BLUE_RED[:3] + ["#dddcd6"] + DIVERGING_BLUE_RED[4:]


def apply_plot_style() -> None:
    """Set matplotlib defaults shared by all figures (call once per script)."""
    import matplotlib

    matplotlib.use("Agg")   # write files, never open a window
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "axes.labelcolor": COLOR_TEXT_MUTED, "text.color": COLOR_TEXT,
        "axes.edgecolor": "#b9b8b2", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": COLOR_GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": COLOR_TEXT_MUTED, "ytick.color": COLOR_TEXT_MUTED, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "legend.frameon": False, "legend.fontsize": 8.5,
    })


def save_figure(figure, file_stem: str) -> None:
    """Save a figure to outputs/figures/<file_stem>.png at 300 dpi and close it."""
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES_DIR / f"{file_stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"  saved outputs/figures/{file_stem}.png")


def write_caption(file_stem: str, title: str, paragraph: str) -> None:
    """Add or replace the caption of one figure in outputs/figures/captions.md.

    The file holds one '## <file_stem>' section per figure, sorted by figure number,
    so each script can update its own captions without touching the others.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    captions_path = FIGURES_DIR / "captions.md"
    header = ("# Figure captions\n\nOne paragraph of interpretation per figure, generated by the scripts in "
              "`src/` from the data (re-running a script rewrites its captions).\n")
    sections = {}
    if captions_path.exists():
        for block in captions_path.read_text(encoding="utf-8").split("\n## ")[1:]:
            stem, _, body = block.partition("\n")
            sections[stem.strip()] = body.strip()
    sections[file_stem] = f"**{title}**\n\n{' '.join(paragraph.split())}"
    body_text = "".join(f"\n## {stem}\n\n{sections[stem]}\n" for stem in sorted(sections))
    captions_path.write_text(header + body_text, encoding="utf-8")


def load_nuts2_boundaries():
    """EU27 and neighbouring NUTS 2 boundaries (GISCO NUTS 2024) in the ETRS89-LAEA projection."""
    import geopandas as gpd

    boundary_path = RAW_DATA_DIR / "NUTS_RG_20M_2024_4326_LEVL_2.geojson"
    if not boundary_path.exists():
        raise FileNotFoundError(f"{boundary_path} not found. Run `python src/02_build_panel.py` first.")
    boundaries = gpd.read_file(boundary_path)[["NUTS_ID", "CNTR_CODE", "geometry"]].to_crs(epsg=3035)
    return boundaries.rename(columns={"NUTS_ID": "geo", "CNTR_CODE": "country"})


def plot_nuts2_choropleth(axis, values: pd.Series, class_breaks: list[float], class_colors: list[str],
                          legend_title: str, class_labels: list[str] | None = None,
                          no_data_label: str = "no published value") -> None:
    """Draw a classed NUTS 2 map of the EU27 on a matplotlib axis.

    values        Series indexed by NUTS 2 code
    class_breaks  upper bounds of all classes except the last, e.g. [5, 10, 15] gives 4 classes
    class_colors  one colour per class (len(class_breaks) + 1)
    The frame shows continental Europe; the outermost regions (Canarias, Madeira, Acores,
    French overseas departments) lie outside it.
    """
    import numpy as np
    from matplotlib.patches import Patch

    boundaries = load_nuts2_boundaries()
    eu27 = boundaries[boundaries["geo"].map(is_eu27_nuts2)].copy()
    # Neighbouring countries are drawn as context; Iceland is left out because it lies
    # under the legend.
    neighbours = boundaries[~boundaries["country"].isin(EU27_COUNTRY_CODES + ["IS"])]
    eu27["value"] = eu27["geo"].map(values)

    # Neighbours: white with a thin outline, so they cannot be mistaken for a data class.
    neighbours.plot(ax=axis, color="white", edgecolor="#c9c8c2", linewidth=0.35)
    without_value = eu27[eu27["value"].isna()]
    if len(without_value):
        without_value.plot(ax=axis, color=COLOR_NO_DATA, edgecolor="white", linewidth=0.3, hatch="////")
    with_value = eu27.dropna(subset=["value"]).copy()
    with_value["class_index"] = np.digitize(with_value["value"], class_breaks, right=True)
    for class_index, class_color in enumerate(class_colors):
        in_class = with_value[with_value["class_index"] == class_index]
        if len(in_class):
            in_class.plot(ax=axis, color=class_color, edgecolor="white", linewidth=0.3)

    if class_labels is None:
        class_labels = ([f"up to {class_breaks[0]:g}"]
                        + [f"{low:g} to {high:g}" for low, high in zip(class_breaks[:-1], class_breaks[1:])]
                        + [f"above {class_breaks[-1]:g}"])
    legend_handles = [Patch(facecolor=color, edgecolor="white", label=label)
                      for color, label in zip(class_colors, class_labels)]
    if len(without_value):
        legend_handles.append(Patch(facecolor=COLOR_NO_DATA, edgecolor="white", hatch="////", label=no_data_label))
    axis.legend(handles=legend_handles, title=legend_title, loc="upper left", fontsize=8,
                title_fontsize=8.5, alignment="left", borderaxespad=0.2)
    axis.set_xlim(2.45e6, 6.65e6)
    axis.set_ylim(1.30e6, 5.45e6)
    axis.set_axis_off()
