# Part B guide: what we did with the data, what we found and how to write it up

For Dana and Johannes. This guide explains, without any code, how the analysis was done, what the dataset looks like, what every result and every figure means and where its numbers come from, and what to write in each part of the report. The numbers in it are filled in by the code (`src/08_report_outline.py`) from the results; the sentences around them were written for these results.

**How to read this guide**

- This guide also exists as a Word file and as a PDF, in which all tables and figures are shown. As a plain file (`outputs/report_outline.md`) it reads best in a viewer that shows Markdown, such as GitHub.
- Every result is given in the same way: the number, where it comes from, and what it means.
- 'Table 17' is a file in `outputs/tables/` (`tab_17_...csv`); 'Figure 6' is a picture in `outputs/figures/`. Section 4.4 lists all tables, section 6 all figures. To put a table into Word, open its `.csv` in Excel and copy from there. Every table is also printed in [report_inputs.md](report_inputs.md), tables of more than 30 rows only in part. The numbers of tables and figures in this guide are file numbers: in the report, number them in the order in which they appear.
- 'Points' always means percentage points of the youth unemployment rate. An error of 2 points means: predicted 12%, actual 14% (or 10%).
- Sections 2 to 6 explain what we did and found. Section 7 says what to write in each part of the report, in the order of the project brief. Sections 8 to 10 hold the limitations, the technical words and a checklist.

## 1. In short

- **Our research question:** *How do the levels of digital and AI adoption, together with economic and education indicators, predict youth unemployment in European regions?* (AI adoption = the share of enterprises with 10 or more employees that use at least one AI technology, an official Eurostat statistic.)
- **Answer, in three steps** (section 5.1 has the table):
  1. **What each group predicts on its own.** A model that sees only one group explains this share of the differences between regions it has not seen before (in brackets: for regions it already knows, where it can also recognise the region): economy and labour market 78% (81%); demography 0% (51%); digital adoption 30% (37%); education 0% (16%); AI adoption and ICT job ads together 8% (12%, on the smaller dataset, where the two do worse than a guess from the country average).
  2. **The direction.** For digital adoption, higher values go with lower youth unemployment for all 6 indicators (correlations -0.46 to -0.27), as expected. For AI adoption the link is weak (correlation -0.22 on the rows of the smaller dataset), too weak to call a direction.
  3. **Together, with country and year added, they are off by 2.60 percentage points** (86% explained; the four groups without country and year: 2.67; 'same as last year': 2.96, a gap that is not statistically significant). The economic indicators carry almost all of it: without them the error rises to 3.20, without digital adoption it is 2.65. In a separate test on 2024-2025, adding AI adoption and ICT job ads changes the error by -0.001 points (the median of 10 model versions). Digital adoption does predict youth unemployment on its own, but it tells the model what last year's unemployment and employment rates already tell it.
- **Best model:** a random forest that also uses last year's youth rate: error 2.58 points (13% lower than 'same as last year'; statistically significant), R squared 0.86.
- **Output for the policymaker:** a predicted rate for 2026 for 241 regions. Highest: Ciudad de Melilla (39%), Ciudad de Ceuta (38%) and Mayotte (32%).
- **What we produced:** a dataset of 2,147 rows (one region in one year), 35 tables and 16 figures with the results, and the 2026 prediction per region (Table 34). All of it is in the folders `data/` and `outputs/`.

## 2. How the analysis was done

**2.1 The analysis step by step**

We followed the order the course teaches for a data project (CRISP-DM, session 1): understand the question, understand and prepare the data, build models, evaluate them. In brackets: where the course covers a step. Methods the course does not cover are explained in one sentence each in section 9.

1. **We fixed the question and what one row is.** One row is one region in one year. What we predict (the target) is the youth unemployment rate of that region in that year: the unemployed aged 15 to 29 as a percentage of all people of that age who work or look for work. We took the ages 15-29 and not 15-24 because Eurostat publishes the 15-24 rate for fewer regions (1,873 of our 2,147 rows have it), and because 15-29 fits our interest in people at the start of their career.
2. **We gathered the data.** All data come from Eurostat, the statistical office of the EU. The code asked Eurostat's public database for 23 tables on 2026-11-22, each with a fixed filter (for example: men and women together, ages 15-29), and saved the answers unchanged: 269,617 values (section 3.2, Table 1).
3. **We built one table out of them.** We kept the 244 regions of the 27 EU countries, moved old region codes to today's codes, turned quarterly figures into yearly ones and counts into shares, and where a country publishes a figure only for a larger area gave that figure to every region in it, with a note in the data (section 3.3).
4. **We dealt with missing values** (course, session 3: why values are missing, removing rows, filling in with the median). The rate we predict is never filled in: the 292 of 2,440 region-years without a published rate were removed. An indicator was left out when more than 30% of its values were missing (3 indicators); the remaining gaps (2.9% of the indicator values) were filled in by a fixed rule and marked (section 3.4).
5. **We checked for duplicates and outliers** (course, session 3). No region-year occurs twice. With boxplots and the 1.5 x IQR rule, 119 rates lie above the upper limit; they are real, so we kept them. GDP, population and population density are taken in logs (Figure 5, Table 14).
6. **We gave every row the indicators of the year before.** The rate of 2025 stands next to the indicators of 2024. This is what makes it a prediction: when the policymaker has to decide, only last year's figures exist. A figure of the same year as the rate would give the answer away (data leakage; course, session 1), so none is used. The code checked this for all 45,087 indicator values.
7. **We described the data** (descriptive analytics; part 4 of the brief): how the rate is distributed, a map, the correlations between the indicators and the rate, AI adoption against the rate, and the outlier check (Figures 1 to 5, Tables 11 to 16).
8. **We split the data by time, not at random** (course, session 5: training and test data, validation set). The years 2016-2022 are for fitting the models (1,500 rows, 71%), 2023 for choosing their settings (198 rows, 9%) and 2024-2025 for the final test (404 rows, 19%). The course's typical split is 80% for training and 20% for testing, depending on the context. Ours has that ratio, 81% (2016-2023) and 19% (2024-2025), but it is cut by year and not by drawing rows at random: the policymaker predicts the next year, and a random draw would let a model learn from 2025 to predict 2023. The settings of the models were never chosen on the test years; which of the finished models we prefer was decided on them (section 5.2).
9. **We set two yardsticks before any model** (baselines). 'Same as last year': predict that the rate stays what it was. 'Country average': predict the average of the region's country. A model is only worth using if it beats 'same as last year'.
10. **We fitted five models, each in two versions** (the brief asks for at least three). Linear regression and LASSO (course, sessions 4 and 5), a decision tree (session 4 shows it for classification; ours predicts a number: each end box gives the average rate of its rows), and a random forest and gradient boosting, which combine many trees (not in the course). Version one sees only the indicators of the year before; version two also sees last year's youth unemployment rate. The settings of the decision tree, the forest and gradient boosting, such as the depth of a tree, were chosen on 2023; the penalty of LASSO by 5-fold cross-validation on 2016-2022; linear regression has no setting. Then every model was fitted again on 2016-2023 and tested once on 2024-2025 (Tables 17 and 18).
11. **We measured the errors** (course, session 5: MAE and RMSE). RMSE is our main measure, because a large miss is what costs the policymaker most; MAE and R squared stand next to it (all three are explained at the start of section 5). Two additions: 5-fold cross-validation (session 5) with whole regions held out, to see how a model does on regions it has never seen; and a check whether a gain over the yardstick is real or luck, by redrawing the test regions 2,000 times.
12. **We checked the assumptions of the linear regression** (course, session 4): residual plot, Breusch-Pagan, Durbin-Watson, Q-Q plot and Shapiro-Wilk, VIF. They are not met, so the regression stays in the comparison for its predictions, but its single coefficients are not interpreted (Figure 7, Tables 19 to 21).
13. **We looked inside the preferred model.** Which indicators it relies on (shuffle one indicator and see how much worse the prediction gets), what each group of indicators predicts on its own and what is lost without it (section 5.1), and where the model is wrong: too low or too high, by country, by income, the ten largest errors, and how well it finds the regions with the highest rates (recall and precision; course, session 5) (Figures 9 to 11 and 14, Tables 22 to 26 and 35).
14. **We tested AI adoption on a second, smaller dataset.** AI adoption by region exists only since 2023, so this test uses the rates of 2024 and 2025: models fitted on 2024 (199 rows) and tested on 2025 (205 rows). Every model was fitted twice on exactly the same rows, without and with AI adoption and the share of ICT job ads (Figures 12 and 13, Tables 29 to 33).
15. **We predicted 2026.** The prediction comes from a second forest of the same kind as the preferred model, fitted only on the 404 rows of 2024 and 2025 and then given the indicators of 2025. We refitted it on the latest years because the model fitted on 2016-2023 was 0.78 points too low on average in 2025. It does not use AI adoption. The result is a predicted rate for 241 regions, each with a margin (Table 34, Figures 15 and 16).
16. **We repeated the analysis under other choices**, to see whether the result depends on them: the rate for ages 15-24, without the low-reliability rates, without the COVID years, without filling in missing values, and without the total unemployment rate (section 5.6, Table 27).
17. **We saved everything as files.** 35 tables and 16 figures, the full reference (report_inputs.md) and this guide. Running the scripts again gives the same files.

**2.2 Which script did what**

Everything is coded in Python. There are 8 scripts; they run one after another and each one saves its results as files. Nobody has to run them to write the report: all results are already in the folder `outputs/` and the data in the folder `data/`. Nothing was typed or changed by hand.

| Step | Script | What it does | What it produces |
|---|---|---|---|
| 1 | `01_download_eurostat.py` | Downloads the Eurostat tables and saves them unchanged | 23 raw tables in `data/raw/`, 2 tables (tab_01 to tab_02) |
| 2 | `02_build_panel.py` | Cleans the tables and joins them into one table per region and year | the dataset in `data/processed/`, 8 tables (tab_03 to tab_10) |
| 3 | `03_descriptives.py` | Describes the data: distributions, map, correlations, outliers | 6 tables (tab_11 to tab_16), 5 figures (fig_01 to fig_05) |
| 4 | `04_models_stage1.py` | Fits and compares the five models; error analysis; each group of indicators on its own | 13 tables (tab_17 to tab_28, tab_35), 6 figures (fig_06 to fig_11) |
| 5 | `05_models_stage2.py` | Tests whether enterprise AI adoption and ICT job ads improve the prediction; predicts 2026 | 6 tables (tab_29 to tab_34), 2 figures (fig_12 to fig_13) |
| 6 | `06_figures_maps.py` | Draws the maps of the errors and of the 2026 prediction | 3 figures (fig_14 to fig_16) |
| 7 | `07_report_inputs.py` | Collects every number, table and caption in outputs/report_inputs.md | `outputs/report_inputs.md` |
| 8 | `08_report_outline.py` | Writes this guide | `outputs/report_outline.md` |

Running everything takes about 15 minutes; the commands are in `README.md`.

## 3. The data: numbers, filters, level and quality

**3.1 The data in numbers**

- **Source:** Eurostat, the statistical office of the EU (23 tables, downloaded on 2026-11-22): **269,617 values** in total. 18 of the 23 tables end up in the data (15 in the main dataset and 3 more in the second one); the others were checked and left out.
- **Unit:** one row is one region in one year. The EU has 244 regions (NUTS 2 level) in 27 countries; with 10 target years (2016-2025) that gives **2,440 possible rows**.
- **Rows with a published youth unemployment rate: 2,148** (88.0%). The other 292 have no rate: Eurostat withheld 274 of them because too few young unemployed people were in the survey sample (160 of the 292 are in Germany). We never fill in a missing rate.
- **Rows in the dataset: 2,147** (240 regions), after one row is dropped that has no total unemployment rate for the year before.
- **Size of the dataset file:** 2,147 rows x 55 columns = 118,085 cells (`data/processed/panel_stage1.csv`; section 4.1 shows the first rows and says what the columns are).
- **Rows the models use: 2,102** (those that also have last year's rate): 1,500 to fit the models (2016-2022), 198 to choose their settings (2023) and 404 to test them (2024-2025).
- **Columns:** 21 indicators of the year before, plus country and year. That is 45,087 indicator values; 1,288 of them (2.9%) were missing and are filled in by a fixed rule (the region's own last published value, otherwise the median of its country in that year) and marked. 3 indicators were left out because more than 30% of their values were missing, and 1 more by decision (household income, which is closely related to GDP and is published later).
- **Second, smaller dataset for AI adoption:** 417 rows for 2024 and 2025 (404 used by the models), with two more columns: enterprise AI adoption and the share of online job ads for ICT specialists. AI adoption by region exists only since 2023.
- **Quality of the rate itself:** 18.5% of the published rates carry Eurostat's low-reliability mark (few survey answers behind them).

**One row, as an example:** Zuid-Holland in 2025 has a youth unemployment rate of 9.2%. The same row holds the indicators of 2024: youth unemployment rate 8.0%, total unemployment rate 4.1%, employment rate 82.5%, GDP per inhabitant 51,500 PPS, 45% of adults with tertiary education, 99% of households with internet, 23% of enterprises using AI (national figure).

**3.2 How the data was filtered** (Table 1 lists every table with its exact filter)

A Eurostat table holds many versions of the same figure: by sex, by age group, by sector, in several units, for every country and region. We asked each table only for the version we need and saved the answer unchanged. Nothing was filtered by hand: the filters are written in the code (`src/01_download_eurostat.py`) and repeated in Table 1.

| Eurostat table | What we asked for | Values | Use |
|---|---|---:|---|
| `lfst_r_lfu3rt` | Unemployment rate of men and women together, all education levels together, for the ages 15-29, 15-24 and 15-74 | 15,445 | The rate we predict (15-29), one check (15-24) and a predictor (15-74) |
| `isoc_r_iacc_h` | Households with internet access at home, % of households (the table has no other breakdown) | 3,972 | Predictor |
| `isoc_r_broad_h` | Households with broadband, % of households | 2,599 | Left out: Eurostat stopped the table after 2021 |
| `isoc_r_iuse_i` | Four of the table's indicators (daily internet use, use in the last 3 months, internet banking, social networks), % of individuals aged 16-74 | 15,865 | 4 predictors |
| `isoc_r_blt12_i` | Bought goods or services online in the last 12 months, % of individuals aged 16-74 | 3,977 | Predictor |
| `isoc_r_gov_i` | Contact with public authorities online, old and new definition, and sending filled-in forms to them, % of individuals aged 16-74 | 6,539 | Left out: the definition changed in 2022 and neither version covers enough years |
| `isoc_r_cux_i` | Individuals who have never used a computer (looked at for an indicator on online job search; it has none) | 961 | Left out: Eurostat stopped the table after 2017 |
| `isoc_r_eb_ain2` | Enterprises with 10 or more employees, all sectors of the survey without the financial sector, that use at least one AI technology, % of enterprises, by region | 411 | AI adoption (second dataset) |
| `isoc_eb_ai` | The same figure by country | 139 | AI adoption where there is no regional figure |
| `isoc_sk_oja1` | Share of online job ads that are for ICT specialists, per quarter (the table has no other breakdown) | 8,885 | ICT job ads (second dataset) |
| `nama_10r_2gdp` | GDP per inhabitant in purchasing power standards (PPS) | 4,685 | Predictor |
| `nama_10r_2hhinc` | Net disposable income of households per inhabitant, in PPS | 3,791 | Left out by decision: closely related to GDP (correlation 0.87) and published later |
| `lfst_r_lfe2emprt` | Employment rate of men and women together, ages 20-64 | 5,543 | Predictor |
| `lfst_r_lfe2en2` | Employed persons aged 15-64: all sectors, information and communication, and industry | 16,125 | 2 predictors (each sector as a share of all employment) |
| `htec_emp_reg2` | Employment in high-technology sectors and in knowledge-intensive services, % of employment | 10,752 | 2 predictors |
| `rd_e_gerdreg` | R&D expenditure of all sectors together, % of GDP | 3,578 | Predictor |
| `demo_r_pjangrp3` | Population on 1 January: everyone, and the ages 15-19, 20-24 and 25-29 | 94,134 | 2 predictors (population; share aged 15-29) |
| `demo_r_d3dens` | Population density, persons per km2 (the table has no other breakdown) | 20,334 | Predictor |
| `reg_area3` | Land area in km2 | 24,911 | Helper: population density where it is not published |
| `edat_lfse_04` | Share with tertiary education, men and women together, ages 25-64 and 25-34 | 11,045 | 2 predictors |
| `edat_lfse_16` | Early leavers from education and training, ages 18-24, men and women together | 4,955 | Predictor |
| `trng_lfse_04` | Adults aged 25-64 in education or training in the last 4 weeks | 5,524 | Predictor |
| `edat_lfse_22` | Young people aged 15-29 not in employment, education or training (NEET) | 5,447 | Description only: never a predictor, because it overlaps with the rate we predict |

- **Tables kept:** 18 of the 23 tables are behind a column of the data (15 of the main dataset, 3 more of the second one); the other 5 were downloaded and checked but are not used for the prediction, for the reason in the last column.
- **Areas kept:** only the 244 regions of the 27 EU countries at NUTS 2 level (the 2024 list of regions). The tables arrive with much more: the unemployment table, for example, has figures for 500 areas (EU totals, countries inside and outside the EU, and regions at two levels). 249 of them are codes of EU regions at NUTS 2 level, old and current ones; they lead to 243 of the 244 regions of today's list. Left out: countries outside the EU, EU totals, smaller regions (NUTS 3) and codes that are not a place ('extra-regio', 'not regionalised'). Figures of a country or of a larger area (NUTS 1) are kept aside and used only where a country publishes no regional figure (3.3).
- **Years kept:** rates of 2016-2025 and, for each rate, the indicators of the year before (2015-2024). The download starts in 2014, one year earlier, only so that a gap in 2015 can take the region's own last published value. The second dataset holds the rates of 2024 and 2025, because AI adoption by region is published since 2023.
- **Indicators kept:** 27 candidate indicators came out of the tables; 23 are in the data (21 in the main dataset and 2 more in the second one). 3 were left out because more than 30% of their values were missing (households with broadband, and both definitions of contact with public authorities online) and 1 by decision (household income). Table 5 has the missing share of every candidate.
- **Never a predictor:** any figure of the same year as the rate, and the NEET rate (young people not in employment, education or training), because they partly measure the same thing as the rate we predict.
- **Rows kept** (Table 9):

| Step | Main dataset (2016-2025) | Dataset with AI adoption (2024-2025) |
|---|---:|---:|
| Possible rows: every region in every year | 2,440 | 488 |
| of which with a published youth unemployment rate | 2,148 | 418 |
| of which complete after filling in (the rows of the dataset; 1 row is dropped because its total unemployment rate of the year before is not published) | 2,147 | 417 |
| of which with last year's rate also published (the rows the models use) | 2,102 | 404 |

**3.3 To which level the data was brought** (Tables 2 and 7)

The data exists at three stages, all in the folder `data/`:

1. **As downloaded** (`data/raw/`): the 23 Eurostat tables, 269,617 values, each with Eurostat's quality mark where it has one. Not changed.
2. **Cleaned** (`data/processed/region_year_indicators.csv`): one table with every indicator of every region in its own year, before any gap is filled in (2,928 rows: 244 regions x 12 years). Figures of larger areas are already given to their regions. Used for the maps (Figures 2 and 16).
3. **Ready for the models** (`data/processed/panel_stage1.csv`, 2,147 rows, and `panel_stage2.csv`, 417 rows): each row holds the rate of one year and the indicators of the year before, gaps filled in and marked.

Everything was brought to one common level: **one row per NUTS 2 region and year**. NUTS 2 is the level the EU uses for its regional policy (a Dutch province, a Spanish autonomous community), and the youth unemployment rate at this level has been used to decide which regions get EU youth employment funding. To get there:

- **Quarters to years.** The share of ICT job ads is published per quarter; the yearly value is the average of the four quarters, and a year with fewer than four quarters is not used.
- **Counts to shares.** Employment by sector becomes a share of all employment, and the population aged 15-29 a share of the whole population, so that large and small regions can be compared.
- **Logs.** GDP per inhabitant, population and population density are taken in logs, because a few regions have very high values.
- **Old region codes to new ones.** 24 regions changed over the years (Table 3). 7 only got a new code (two of them, Utrecht and Zuid-Holland, with one municipality moved between them): all their figures are moved to today's code. 17 were split or reshaped: for the years before their own figures start, they take the indicators of the old region, but never its youth unemployment rate.
- **Figures of a larger area.** Where a country publishes an indicator only for a larger area or for the whole country, every region in it takes that figure. It then looks regional but is not, so a column next to each indicator (its name ends in `_granularity`) records where each value comes from:

| Group of indicators | The region's own figure | Figure of a larger area (NUTS 1) | National figure | Figure of the region before its borders changed | Computed | Filled in |
|---|---:|---:|---:|---:|---:|---:|
| Digital adoption (6) | 76.5% | 18.1% | - | 3.2% | - | 2.2% |
| Economy and labour market (8) | 93.6% | 0.7% | 0.9% | 0.5% | - | 4.3% |
| Demography (3) | 99.2% | - | - | - | 0.8% | - |
| Education (4) | 96.5% | - | - | 0.4% | - | 3.1% |
| Enterprise AI adoption* (1) | 28.5% | 4.8% | 66.7% | - | - | - |
| ICT job ads* (1) | 96.4% | - | - | 2.4% | - | 1.2% |

Shares of the values of each group in the rows of the dataset. *On the second dataset (2024-2025). 'Computed' is population density worked out from population and area where Eurostat does not publish it; 'filled in' is explained in 3.4.

- **The internet figures** are published by region except in Austria (larger area 2015, regional 2016-2025), Germany (larger area), Greece (larger area) and Poland (larger area 2015-2022, regional 2023-2025). Where a region has a figure of its own from one of the two years before, the dataset uses that figure and not the one of the larger area, and marks it as filled in (3.4). This is why the first example row in 4.1 says 'filled in'.
- **Enterprise AI adoption** is regional in every year in 6 countries (Austria, Spain, Croatia, Hungary, Slovenia and Slovakia), regional in some of the years in 7 (Bulgaria, Czechia, Denmark, Lithuania, Poland, Romania and Sweden; Czechia, Poland and Sweden only in 2025, a figure that enters the 2026 prediction but no row of the second dataset), published for larger areas in Belgium, and national only in the other 13 (Cyprus, Germany, Estonia, Greece, Finland, France, Ireland, Italy, Luxembourg, Latvia, Malta, Netherlands and Portugal). 5 of those (Cyprus, Estonia, Luxembourg, Latvia and Malta) consist of a single region, so their national figure is also their regional figure.
- **The rate we predict** is always the region's own published figure; it is never taken from a larger area and never filled in.

**3.4 How good the data is** (Tables 5, 8 and 10)

- **Official figures, nothing by hand.** All 23 tables are official Eurostat statistics, downloaded by the code on 2026-11-22 and saved unchanged. Table 1 records for each table the day Eurostat last updated it (between 2024-06-16 and 2026-11-19).
- **Most figures are survey estimates.** The unemployment, employment and education figures come from the EU Labour Force Survey, the internet figures from the EU survey on ICT use in households, and AI adoption from the EU survey of enterprises. An estimate from a sample has a margin of error, and the margin is wider in small regions. GDP and population come from national accounts and population counts. The job-ad figures are collected from job websites and Eurostat calls them experimental.
- **Eurostat's own quality marks on the rate we predict** (Table 10). Of the 2,147 rates in the dataset, 398 (18.5%) are marked 'low reliability' (few survey answers behind them), 350 (16.3%) 'break in series' (the way the figure is measured changed in that year) and 222 'definition differs'; 1,346 carry no mark (a rate can carry more than one). We kept them all and kept the mark in the column `target_flag`. Check: with the low-reliability rates taken out of fitting and testing, the model is off by 2.42 points against 2.65 for 'same as last year' on the same rows (Table 27): still ahead, but the gain is smaller and no longer statistically significant. Part of what the model adds is smoothing these noisy rates (5.3).
- **Missing rates are not random.** 292 of the 2,440 possible rows (12.0%) have no published rate, 274 of them because Eurostat withheld an estimate that was too uncertain to publish. These are regions with little unemployment: where the total unemployment rate is known, its median is 3.3% in the rows without a youth rate against 6.2% in the rows with one. Most are in Germany (160), Poland (43) and Portugal (31); 4 regions have no published rate in any of the ten years (Burgenland (AT11), Oberpfalz (DE23), Trier (DEB2) and Åland (FI20)). The other 18 missing rates are not marked as withheld: Mayotte 2021-2023, Centro (PT) 2016-2018, Grande Lisboa 2016-2018, Península de Setúbal 2016-2018, Alentejo 2016-2018 and Oeste e Vale do Tejo 2016-2018 (5 of these 6 regions were redrawn in the 2024 list of regions and have no rate for their first years). We never fill in a rate, so these rows are not in the dataset.
- **Missing indicator values are few and marked.** 1,288 of the 45,087 indicator values (2.9%) were missing and are filled in by a fixed rule: the region's last figure if it is at most 2 years old (in a few cases a figure it already carried from its former region or from its country); otherwise the median of its country in that year, if at least 3 regions of the country have a figure; otherwise the figure of the larger area or of the country. The rule never looks at a later year. One indicator is the exception: last year's total unemployment rate, the most important predictor, is only ever filled in with the region's own recent figure and never from other regions; a row without it is dropped (1 row). 32% of the rows have at least one filled-in value. Most affected: R&D expenditure (% of GDP) (17.9%), early leavers from education 18-24 (11.3%), employment share: information and communication (8.8%) and employment share: high-tech sectors (6.5%); every other indicator 3.2% or less. Each filled-in value is named in the column `imputed_features` of its row and listed in `data/processed/imputation_log.csv`. Check: gradient boosting, a model that can work with empty cells, is off by 2.80 points with the gaps left empty and 2.80 with the gaps filled in (Table 27), so the filling does not drive the result.
- **Checks the code runs every time.** No table has a duplicate row (0 found) and no region-year occurs twice in the dataset (0 found). Every one of the 45,087 indicator values in the dataset was looked up a second time, by another route, in the figures of the year before: 0 differ, so every row holds the indicators of the year before its rate.
- **Extreme values are real.** 119 rates lie above the boxplot limit of 35.2%, all of them in Greece (39), Spain (35), Italy (25) and France (20). They are real high youth unemployment, not errors, and none was removed (Figure 5, Table 14).
- **How recent.** Rates and most indicators run to 2025. GDP per inhabitant and R&D expenditure are published up to 2024; for the 2026 prediction, which needs the indicators of 2025, their latest published figure is used. One figure of 2025 is not comparable with earlier years: social network users in France (26 regions) carries Eurostat's break-in-series mark and lies 26 points above the last figure published before it (2023). It enters only the 2026 prediction.
- **What the data cannot show** is in section 8 (limitations and potential biases).

**3.5 What was done to the data, step by step** (for the data preparation part of the report)

The eight steps in one line each; the details are in the sections named.

1. **Download and check.** Fixed filters for every table, saved unchanged; 0 duplicate rows (3.2, Table 1).
2. **One list of regions.** Old region codes moved to today's list; 24 regions changed over the years (3.3, Table 3).
3. **Figures of larger areas.** Given to every region inside, with a column that records it (3.3, Table 7).
4. **Missing rates.** Region-years without a published rate are left out, never filled in (3.4, Table 9).
5. **Missing indicator values.** Left out above 30% missing, otherwise filled in by the fixed rule and marked. 46% of the filled values are estimates Eurostat withheld for a small sample (not missing at random); the rest are figures a country did not publish for a year, publishes only every second year or only for larger areas (3.4, Tables 5 and 8).
6. **Outliers.** Boxplots and the 1.5 x IQR rule; none removed. GDP per inhabitant, population and population density in logs (3.4, Figure 5, Table 14).
7. **The year before.** Every indicator is moved one year, so that a row holds the rate of year t and the indicators of year t-1 (2.1, step 6).
8. **Country and year.** The country as a category, the year as a number, a mark for the COVID years.

## 4. What is in the data and where to find it

**4.1 The first rows of the dataset**

This is what the dataset looks like when `data/processed/panel_stage1.csv` is opened in Excel: the first 5 of its 2,147 rows and 8 of its 55 columns, with the column names written out.

| Region | Code | Year | Youth unemployment rate (%) | The same, year before (%) | Total unemployment rate, year before (%) | Employment rate, year before (%) | Households with internet, year before (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Niederösterreich | AT12 | 2016 | 8.5 | 8.2 | 5.2 | 76.3 | 77.8 |
| Niederösterreich | AT12 | 2017 | 7.8 | 8.5 | 5.2 | 76.5 | 82.5 |
| Niederösterreich | AT12 | 2018 | 5.5 | 7.8 | 4.8 | 78.1 | 88.9 |
| Niederösterreich | AT12 | 2019 | 6.6 | 5.5 | 3.8 | 78.1 | 86.0 |
| Niederösterreich | AT12 | 2020 | 7.1 | 6.6 | 4.0 | 78.4 | 91.7 |

**How to read the first row:** in 2016, Niederösterreich (AT12) had a youth unemployment rate of 8.5%. Everything else in the row is from 2015: a youth rate of 8.2%, a total unemployment rate of 5.2%, an employment rate of 76.3%, and 78% of households with internet (this one is filled in: the region's own figure of 2014, because none was published for 2015). In all, 6 of the row's 21 indicators were filled in, which the row records in its last two columns; 68% of the rows have none. The models learn from rows like this one how the figures of one year relate to the rate of the next.

The 55 columns are of 8 kinds:

| Kind of column | Columns | What they are |
|---|---:|---|
| Which region and which year | 6 | Region code, region name, country code, country name, the year of the rate, and a mark for the COVID years 2020 and 2021 |
| The rate we predict | 1 | Youth unemployment rate, ages 15-29, in that year |
| Eurostat's marks on that rate | 3 | Eurostat's letters (u = low reliability, b = break in series), and the same as 0/1 columns |
| The youth rate of the year before | 2 | Last year's rate for ages 15-29 (used by the second version of each model) and last year's rate for ages 15-24 (used only in the check with the 15-24 rate) |
| The 15-24 rate of the same year | 2 | The rate for ages 15-24 and Eurostat's mark on it; predicted once as a check, never a predictor |
| The indicators of the year before | 21 | Digital adoption, economy and labour market, demography, education (section 4.2); names end in `_lag1` |
| Where each indicator value comes from | 18 | The region itself, a larger area, the country, or filled in (section 3.3). GDP, population and the share of young people have no such column: they are always the region's own published figure |
| Which values were filled in | 2 | How many indicators of the row were filled in, and their names |

**4.2 The variables** (the concise data dictionary the brief asks for)

Every predictor is the value of the year before the rate it predicts. By group, for the main text of the report:

| Group | Variables | Unit | Eurostat tables |
|---|---|---|---|
| Target | Youth unemployment rate, age 15-29, in year t | % of the labour force aged 15-29 | lfst_r_lfu3rt |
| Digital adoption (6) | households with internet access; daily internet users; internet users, last 3 months; internet banking users; social network users; online shoppers, last 12 months | % of households or of individuals aged 16-74 | isoc_r_iacc_h, isoc_r_iuse_i, isoc_r_blt12_i |
| Economy and labour market (8) | GDP per inhabitant; employment rate 20-64; total unemployment rate 15-74; employment share: information and communication; employment share: industry; employment share: high-tech sectors; employment share: knowledge-intensive services; R&D expenditure (% of GDP) | %; GDP per inhabitant in PPS (log) | nama_10r_2gdp, lfst_r_lfe2emprt, lfst_r_lfu3rt, lfst_r_lfe2en2, htec_emp_reg2, rd_e_gerdreg |
| Demography (3) | population share aged 15-29; population; population density | %; persons and persons per km2 (log) | demo_r_pjangrp3, demo_r_d3dens, reg_area3 |
| Education (4) | tertiary attainment 25-64; tertiary attainment 25-34; early leavers from education 18-24; adult learning participation 25-64 | % of the age group | edat_lfse_04, edat_lfse_16, trng_lfse_04 |
| AI adoption and ICT job ads, second dataset only (2) | enterprises using AI; ICT-specialist share of online job ads | % of enterprises; % of online job ads | isoc_r_eb_ain2, isoc_eb_ai, isoc_sk_oja1 |
| Context | country; year; flag for the COVID years 2020-2021 | category; year; 0/1 | derived |

AI adoption means the share of enterprises with 10 or more employees that use at least one AI technology, an official Eurostat statistic. Like every other figure in the data it is published by Eurostat; this one comes from Eurostat's survey of enterprises.

Variable by variable, in the form the course uses for a data dictionary (session 2: variable, type, description), for the appendix. Names that end in `_lag1` are figures of the year before the rate. The full version with every column is `data/processed/data_dictionary.csv`:

| Variable | Type | Description | Unit |
|---|---|---|---|
| `country` | categorical | Country code (first two letters of the NUTS code; EL = Greece) | code |
| `year` | integer | The year of the rate (the indicators are those of the year before) | year |
| `covid_flag` | binary (0/1) | 1 if the year of the rate is 2020 or 2021 | 0/1 |
| `youth_unemp_rate_15_29` | numeric | Youth unemployment rate: unemployed aged 15-29 as % of the labour force aged 15-29, in that year | % of labour force 15-29 |
| `youth_unemp_rate_15_29_lag1` | numeric | The rate we predict, of the year before; never filled in | % of labour force 15-29 |
| `unemp_rate_15_74_lag1` | numeric | Total unemployment rate, age 15-74, of the year before | % of labour force 15-74 |
| `hh_internet_access_lag1` | numeric | Households with internet access at home, of the year before | % of households |
| `internet_daily_use_lag1` | numeric | Individuals using the internet daily, of the year before | % of individuals 16-74 |
| `internet_use_last_3m_lag1` | numeric | Individuals who used the internet in the last 3 months, of the year before | % of individuals 16-74 |
| `internet_banking_lag1` | numeric | Individuals using internet banking, of the year before | % of individuals 16-74 |
| `social_network_use_lag1` | numeric | Individuals participating in social networks, of the year before | % of individuals 16-74 |
| `online_purchase_12m_lag1` | numeric | Individuals who ordered goods or services online in the last 12 months, of the year before | % of individuals 16-74 |
| `log_gdp_pps_per_inhabitant_lag1` | numeric | Gross domestic product per inhabitant in purchasing power standards (EU27 from 2020), of the year before | natural log of PPS per inhabitant |
| `employment_rate_20_64_lag1` | numeric | Employment rate, age 20-64, of the year before | % of population 20-64 |
| `emp_share_info_comm_lag1` | numeric | Employment in information and communication as a share of total employment, age 15-64, of the year before | % of employment |
| `emp_share_industry_lag1` | numeric | Employment in industry except construction as a share of total employment, age 15-64, of the year before | % of employment |
| `emp_share_high_tech_lag1` | numeric | Employment in high-technology sectors (high-tech manufacturing and knowledge-intensive high-tech services), of the year before | % of employment |
| `emp_share_knowledge_services_lag1` | numeric | Employment in knowledge-intensive services, of the year before | % of employment |
| `rd_expenditure_pct_gdp_lag1` | numeric | Gross domestic expenditure on R&D, all sectors, of the year before | % of GDP |
| `youth_population_share_lag1` | numeric | Population aged 15-29 as a share of total population on 1 January, of the year before | % of population |
| `log_population_total_lag1` | numeric | Total population on 1 January, of the year before | natural log of persons |
| `log_population_density_lag1` | numeric | Population density (NUTS 2 rows of the table; computed as population / land area where not published), of the year before | natural log of persons per km2 |
| `tertiary_attainment_25_64_lag1` | numeric | Population aged 25-64 with tertiary education, of the year before | % of population 25-64 |
| `tertiary_attainment_25_34_lag1` | numeric | Population aged 25-34 with tertiary education, of the year before | % of population 25-34 |
| `early_leavers_18_24_lag1` | numeric | Early leavers from education and training, age 18-24, of the year before | % of population 18-24 |
| `adult_learning_25_64_lag1` | numeric | Participation in education and training in the last 4 weeks, age 25-64, of the year before | % of population 25-64 |
| `ai_ent_share_lag1` | numeric | Enterprises with 10 or more employees using at least one AI technology (regional table; national value from isoc_eb_ai where no regional value is published), of the year before | % of enterprises |
| `oja_ict_specialist_share_lag1` | numeric | Online job advertisements for ICT specialists as a share of all online job ads, mean of the four quarters (Eurostat calls it experimental), of the year before | % of online job ads |
| `ai_granularity_lag1` | categorical | Where the AI adoption figure comes from: the region itself, a larger area or the country (used as a predictor by the tree models of the second dataset) | category |

**4.3 The files**

| File | What it is | How to open it |
|---|---|---|
| `data/processed/panel_stage1.csv` | The dataset: one row per region and year | Excel |
| `data/processed/panel_stage2.csv` | The second, smaller dataset with AI adoption and ICT job ads | Excel |
| `data/processed/data_dictionary.csv` | What every column means | Excel |
| `data/README.md` | Every data file explained, with the Eurostat links | Any text editor |
| `outputs/tables/tab_34_forecast_2026_by_region.csv` | The 2026 prediction per region | Excel |
| `outputs/tables/` | Every table, as CSV (for Excel) and as Markdown (to paste) | Excel or a text editor |
| `outputs/figures/` | Every figure as a PNG file (300 dpi), and `captions.md` | Any image viewer |
| `outputs/report_inputs.md` | Every number, every table (long ones in part) and every caption | Any text editor |

To look up a region, filter the column `region_name` (or the region code in `geo`) in one of the CSV files above.

**4.4 Every table the analysis produced**

When this guide says 'Table 17', this is the file. Each exists as `.csv` and as `.md`. All are printed in report_inputs.md, those of more than 30 rows only in part: the `.csv` file is the full table.

| Table | File in `outputs/tables/` | What it holds |
|---:|---|---|
| 1 | `tab_01_download_summary` | The Eurostat tables we downloaded: what each holds, the filter, how many values came back, the link |
| 2 | `tab_02_ict_ai_granularity_by_country` | Per country: whether the internet and AI adoption figures are regional, for a larger area or national |
| 3 | `tab_03_nuts_code_changes` | The regions whose code or borders changed, and how each was handled |
| 4 | `tab_04_geo_code_check_by_dataset` | Per Eurostat table: for how many of the regions it has figures |
| 5 | `tab_05_missing_rule_30pct` | Per candidate indicator: the share of missing values, and whether it was kept or left out |
| 6 | `tab_06_missing_by_country` | The share of missing values per country and indicator, before anything was filled in |
| 7 | `tab_07_granularity_shares` | Per indicator: the share of values that are the region's own, of a larger area, or filled in |
| 8 | `tab_08_imputation_summary` | How many values of each indicator were filled in, and by which step of the rule |
| 9 | `tab_09_panel_row_counts` | How many rows are left after each preparation step |
| 10 | `tab_10_target_flags` | Eurostat's quality marks on the youth unemployment rate |
| 11 | `tab_11_sample_composition_by_country` | Rows and regions per country |
| 12 | `tab_12_sample_composition_by_year` | Rows per year, with the mean, median and spread of the rate |
| 13 | `tab_13_descriptive_statistics` | Mean, standard deviation, minimum, median and maximum of the rate and of every indicator |
| 14 | `tab_14_iqr_outliers` | Outlier check: values outside the boxplot limits (1.5 x IQR), per variable |
| 15 | `tab_15_correlation_with_target` | Correlation of every indicator with the rate |
| 16 | `tab_16_high_feature_correlations` | Pairs of indicators that correlate at 0.80 or more |
| 17 | `tab_17_stage1_model_comparison` | The two baselines and the five models in both versions, compared on the test years |
| 18 | `tab_18_stage1_hyperparameters` | The settings chosen for each model, and how they were chosen |
| 19 | `tab_19_stage1_ols_coefficients` | The linear regression: coefficients, p-values, VIF and the tests of its assumptions |
| 20 | `tab_20_stage1_ols_vif` | VIF of every indicator (check for multicollinearity) |
| 21 | `tab_21_stage1_lasso_coefficients` | LASSO: which indicators keep a coefficient, under two ways of choosing the penalty |
| 22 | `tab_22_stage1_permutation_importance` | How much the test error rises when one indicator is shuffled (importance of each indicator) |
| 23 | `tab_23_stage1_error_direction` | Too low or too high: direction of the errors, and how well the high-need regions are found |
| 24 | `tab_24_stage1_residuals_by_country` | Error of the preferred model per country |
| 25 | `tab_25_stage1_residuals_by_gdp_tercile` | Error of the preferred model for poor, middle and rich regions (thirds by GDP per inhabitant) |
| 26 | `tab_26_stage1_ten_largest_errors` | The ten largest errors, with region, year and a likely reason |
| 27 | `tab_27_stage1_robustness` | The checks: the result under other choices (15-24 rate, without low-reliability rates, and so on) |
| 28 | `tab_28_stage1_test_predictions` | The actual rate and the prediction of every model for each test row |
| 29 | `tab_29_stage2_model_comparison` | Each model on the second dataset, without and with AI adoption and ICT job ads |
| 30 | `tab_30_stage2_hyperparameters` | The settings chosen for each model on the second dataset |
| 31 | `tab_31_stage2_permutation_importance` | Importance of each indicator on the second dataset |
| 32 | `tab_32_stage2_sensitivity_without_country` | The AI adoption test repeated without the country as a predictor |
| 33 | `tab_33_stage2_error_direction` | Direction of the errors on the second dataset |
| 34 | `tab_34_forecast_2026_by_region` | The 2026 prediction for every region, with its margin |
| 35 | `tab_35_stage1_indicator_groups` | Each group of indicators on its own (regions the model knows and regions it has not seen), its direction, and the full model without it |

## 5. What we found

**How to read the results**

- **The test years.** Unless it says otherwise, every error is measured on the 404 region-years of 2024-2025 (206 regions). The models were fitted on 2016-2023 (1,698 rows) and did not see these two years.
- **RMSE, the main measure,** is the typical size of a miss in percentage points, with large misses counted more heavily (course, session 5). For scale: the rates in the test years average 13.4% and differ from region to region by 7.0 points (standard deviation). **MAE** is the plain average miss. **R squared** is the share of the differences between regions that a model reproduces: 0 means no better than giving every region the average, 1 means exact, and below 0 means worse than giving every region the average.
- **The yardstick.** 'Same as last year' (the rate stays what it was) is off by 2.96 points. A model has to beat that to be worth using.
- **Statistically significant** means: the model beats the yardstick in at least 97.5% of 2,000 random redraws of the test regions, so the gain is unlikely to be luck. A '95% interval of the difference' is the range in which the difference to the yardstick falls in 95% of these redraws; if the whole range lies below zero, the gain is significant.
- **How many predictors.** The dataset has 21 indicators. The models also get the year, the mark for the COVID years and the country: 23 numbers plus the country, 24 predictors in all, and one more in the version with last year's youth rate. Counts such as 'of 23' or 'of 24' below refer to these.

**5.1 Answer to our research question: how do the indicators predict youth unemployment?**

We asked it in four ways for each group of indicators (Table 35):

- *Alone, regions the model knows.* A forest that sees only that group (no other indicator, no country), fitted on 2016-2023 and tested on 2024-2025. It predicts the next year of regions it has seen in earlier years.
- *Alone, regions not seen.* The same test rows, but every region is predicted by a forest that was fitted without that region (the regions are left out in five groups, one group at a time). A forest can recognise a region it has seen by figures that hardly change from year to year, such as its population, and repeat that region's earlier rate. With the region left out it cannot. This number says what the levels of the indicators tell about a region, which is what our research question asks.
- *Direction.* Do higher values go with lower or higher youth unemployment: the correlation of each indicator with the rate over all 2,147 rows (Table 15, Figure 3). Below 0.3 we call no direction.
- *Without.* The full model with that group left out.

Errors are RMSE in percentage points on the test years. For comparison: a guess from the country average is off by 6.75, 'same as last year' by 2.96.

| Group of indicators | Indicators | Error alone | Explained alone (R squared) | Explained alone, regions not seen (R squared) | Direction | Error of the full model without it |
|---|---:|---:|---:|---:|---|---:|
| Economy and labour market | 8 | 3.06 | 0.81 | 0.78 | higher values, lower youth unemployment; except total unemployment rate 15-74: higher values, higher youth unemployment | 3.20 |
| Demography | 3 | 4.85 | 0.51 | -0.33 | no clear direction (correlations -0.25 to -0.07) | 2.64 |
| Digital adoption | 6 | 5.54 | 0.37 | 0.30 | higher values, lower youth unemployment | 2.65 |
| Education | 4 | 6.36 | 0.16 | -0.01 | higher values, lower youth unemployment; except early leavers from education 18-24: higher values, higher youth unemployment | 2.63 |
| AI adoption and ICT job ads* | 2 | 6.40 | 0.12 | 0.08 | no clear direction (correlations -0.29 to -0.22) | unchanged (-0.001) |
| All four groups together | 21 | 2.67 | 0.85 | 0.83 | - | - |
| Full model (the four groups, country and year) | | 2.60 | 0.86 | 0.84 | - | - |

*AI adoption and ICT job ads are measured on the smaller dataset: fitted on 2024 and tested on 2025, with and without the region in the fitting data. Their last column is the change in error when they are added to the other indicators (5.4).

**Where the numbers come from:** Table 35. Each 'alone' model is a random forest with the settings of the full model, fitted on the 1,698 rows of 2016-2023 and tested on the 404 rows of 2024-2025; 'regions not seen' predicts the same 404 rows with forests fitted without the region. The direction is taken from Table 15 (all 2,147 rows); Table 35 repeats it on the 2,102 rows the models use, so its last digit can differ. The row on AI adoption is saved in `outputs/tables/stage2_summary.json`.

**What it means:**

- **The economic indicators predict strongly.** Alone they are off by 3.06 points and explain 81% of the differences between regions when the model knows the regions, and 78% when it has not seen them. They are the one group the model cannot do without: the error rises from 2.60 to 3.20. Above all it is last year's total unemployment rate and the employment rate.
- **Digital adoption predicts moderately.** Higher values go with lower youth unemployment for all 6 indicators (correlations -0.46 to -0.27). A model with only these indicators is off by 5.54 points (better than a guess from the country average) and explains 37% of the differences between regions when the model knows the regions, and 30% when it has not seen them. Left out of the full model, the error hardly moves (2.65 against 2.60): what digital adoption tells the model, last year's unemployment and employment rates already tell it.
- **Education alone does not predict regions the model has not seen.** Alone: 6.36 points; it explains 16% of the differences between regions when the model knows the regions, and nothing when it has not seen them. Left out of the full model, the error hardly moves (2.63 against 2.60).
- **Demography alone does not predict regions the model has not seen.** Population, population density and the share of young people alone are off by 4.85 points and explain 51% of the differences between regions when the model knows the regions, and nothing when it has not seen them. The first number is not what it seems: population and density hardly change from year to year, so the forest recognises each region by them and repeats its earlier rate. The levels themselves say little about youth unemployment. Left out of the full model, the error hardly moves (2.64 against 2.60).
- **AI adoption and ICT job ads together predict weakly.** A model with only these two indicators is off by 6.40 points on 2025, which is less accurate than a guess from the country average on those rows (4.87); it explains 12% there and 8% for regions it has not seen. The link with the rate is weak (correlations -0.22 for AI adoption and -0.29 for the job-ad share, on the 404 rows of the second dataset). AI adoption was not tested without the job-ad share. Added to the other indicators, the two change the error by -0.001 points in the median, which is nothing measurable.
- **Why two 'alone' numbers.** For demography the share explained falls by more than 20 percentage points when the regions are new to the model. For the report, quote the number for regions not seen when the question is how the levels of a group predict youth unemployment, and the test-year number when the question is how well next year can be predicted for regions we know.
- **In one sentence for the report:** how the levels of each group predict youth unemployment in a region the model has not seen: the economic indicators strongly, digital adoption moderately, AI adoption with ICT job ads weakly, demography and education not at all; regions with more digital adoption have lower youth unemployment; taken together, the prediction rests on last year's unemployment and employment rates, and digital and AI adoption add nothing beyond them.
- **Was the predictive goal achieved?** Predicting one year ahead: yes, with a caveat. From the indicators of the year before alone the model reaches 2.60 points against 2.96 for 'same as last year' (95% interval of the difference -0.68 to +0.02, so not statistically significant); with last year's youth rate added, 2.58 (statistically significant). On rates without Eurostat's low-reliability mark the gain is 0.16 points (not statistically significant; 5.3). Improving the prediction with AI adoption: no, not with the figures available today.
- This is about prediction. It does not say what causes youth unemployment, and a group that adds nothing to the prediction can still matter for young people's jobs.

**5.2 The models** (lower RMSE is better; Table 17, Figure 6)

**Where the numbers come from:** Table 17. Every model was fitted on the 1,698 rows of 2016-2023 and then predicted the 404 rows of 2024-2025. Before that, the settings of the decision tree, the forest and gradient boosting were chosen on 2023 and the penalty of LASSO by 5-fold cross-validation on 2016-2022; linear regression has no setting (Table 18). The last column is a different test: 5-fold cross-validation on 2016-2022 in which all years of a region are held out together, so the model predicts regions it has never seen.

Why these models (the brief asks for at least three and for a reason for each):

- Two baselines, 'same as last year' and the country average: a model is only useful if it beats the first.
- Linear regression: the reference model of the course and the benchmark for the others.
- LASSO: linear regression with a penalty that shrinks the coefficients; the course's answer to indicators that overlap strongly, as ours do.
- Decision tree: the easiest model to explain to a policymaker. The course shows it for classification; ours predicts a number.
- Random forest and gradient boosting: many trees combined, more stable than one tree, and able to pick up patterns that are not straight lines.
- Measures: RMSE is the main one, because large misses count more in it and those are the costly ones; MAE and R squared stand next to it (explained at the start of this section).

| Model                       |   Test RMSE, indicators of t-1 |   Test RMSE, plus last year's youth rate |   MAE |   R squared |   RMSE on regions not seen in training |
|:----------------------------|-------------------------------:|-----------------------------------------:|------:|------------:|---------------------------------------:|
| Baseline: same as last year |                           2.96 |                                     2.96 |  1.90 |        0.82 |                                   2.93 |
| Baseline: country average   |                           6.75 |                                     6.75 |  4.84 |        0.06 |                                   6.65 |
| Linear regression (OLS)     |                           3.08 |                                     2.81 |  2.02 |        0.84 |                                   2.39 |
| LASSO                       |                           3.05 |                                     2.79 |  1.97 |        0.84 |                                   2.38 |
| Decision tree               |                           3.41 |                                     3.03 |  1.97 |        0.81 |                                   2.90 |
| Random forest               |                           2.60 |                                     2.58 |  1.76 |        0.86 |                                   2.77 |
| Gradient boosting           |                           2.75 |                                     2.80 |  1.82 |        0.84 |                                   2.63 |

MAE, R squared and the error on unseen regions are those of the version with last year's youth rate.

- **Preferred model:** the random forest that also uses last year's youth rate. It is off by 2.58 points where 'same as last year' is off by 2.96 (13% lower; statistically significant).
- **Why this one:** it has the lowest error on the test years, the criterion we fixed beforehand, and the 2023 validation year picks the same model (2.20 points there, against 2.22 for the next best; Table 17). With and without last year's youth rate the forest is practically tied (2.58 against 2.60); we keep the version with it because its gain over 'same as last year' is statistically significant and it predicts regions it has never seen better (2.77 against 3.08).
- **To mention in the report:** on regions never seen in training, LASSO (2.38), linear regression (OLS) (2.39) and gradient boosting (2.63) have a lower error than the forest (2.77). The forest is best at the policymaker's task, predicting the next year for regions we know.
- Without last year's youth rate the forest reaches 2.60; without any unemployment figure of the year before, 2.79 (Table 27).
- **How to read the table:** compare every number with 'same as last year' in the first row. Seeing only the indicators, linear regression (OLS), LASSO and decision tree are behind it; random forest and gradient boosting are ahead of it in both versions. A gain that is statistically significant is reached by 1 of the 10 model versions: the random forest with last year's youth rate.

**What the linear regression itself shows** (Table 19, Figure 7)

- In the years it was fitted on it reproduces 93.5% of the differences between region-years (R squared, 1,698 rows), but on the test years it is behind 'same as last year' (3.08 against 2.96): a good fit to the past is not yet a good prediction, which is why models are judged on years they have not seen (course, session 5).
- The regression has 23 numeric predictors (the 21 indicators, the year and the COVID mark) and the country. 8 of the 23 coefficients are statistically significant, with standard errors that are corrected for the unequal spread of the residuals and for the fact that the years of one region are not independent (clustered by region). The two largest belong to total unemployment rate 15-74 and employment rate 20-64, the same two indicators the forest relies on (Figure 9). We do not quote their sizes: both have a VIF above 10 (15.0 and 14.8).
- 13 of the 23 predictors have a VIF above 10 (course, session 4: multicollinearity); the highest are internet users, last 3 months (33), daily internet users (31) and internet banking users (31). The indicators overlap so much that the coefficient of a single one cannot be read on its own. This does not harm the predictions, and it is why we answer the research question with groups of indicators (5.1) and not with single coefficients.

**What LASSO shows** (Table 21)

- LASSO is a regression that shrinks the coefficients and sets those it does not need to zero (course, session 5). How many it keeps depends on how strict the penalty is. With the penalty chosen by cross-validation, which is the LASSO in the results table, it keeps 23 of the 23 numeric predictors; with a stricter penalty, the one that does best on the 2023 validation year, it keeps 2 (employment rate 20-64 and total unemployment rate 15-74). The test error is almost the same (3.05 and 3.01).
- **What it means:** nearly everything a straight-line model can use sits in these 2 indicators; the others, the digital ones included, add little on top.

**5.3 Where the model is wrong** (Figure 11, Figure 14, Tables 23 to 26)

**Where the numbers come from:** the 404 predictions of the preferred model in Table 28 (actual rate minus predicted rate for every test row), summed up in Table 23 (too low or too high), Table 24 (per country), Table 25 (poor, middle and rich regions) and Table 26 (the ten largest errors).

- **Direction:** the model predicts 0.72 points too low on average. In the years the model learned from, a region's rate was on average 0.87 points lower than the year before; in the test years the average change was -0.02 (both in `outputs/tables/stage1_summary.json`; the means per year are in Table 12). The model carries the fall of the earlier years into years in which it had stopped. Too low is the costly direction: a region in trouble is missed.
- **Fixed threshold against ranking:** 'high need' means the quarter of region-years with the highest actual rate (17.1% or more, 101 region-years). With a fixed line at the cut-off of that quarter (17.025%) the model finds 68 of them (recall 67%, precision 83%); 'same as last year' finds 79 (recall 78%, precision 79%). Ranked by predicted rate, the model has 81 of them among its 101 highest predictions, 'same as last year' 79.
- **Large misses:** the model is more than 3 points too low for 56 region-years and more than 3 points too high for 14; 'same as last year' for 32 and 36. The model's large misses are mostly on the low side.
- **Where errors are large:** Greece (RMSE 5.7) and Romania (4.2); RMSE 3.5 in the poorest third of regions against 1.7 in the richest third.
- **The ten largest errors:** 9 are region-years in which the published rate itself jumped by 3 points or more in one year, and 6 are in regions with a small population: noisy survey figures that no model can follow.
- **Noise:** on rates without the low-reliability mark the gain over 'same as last year' is 0.16 points (not statistically significant); on marked rates 0.96 (statistically significant). Much of what the model adds is smoothing noisy figures.

**5.4 AI adoption and ICT job ads added to the other indicators** (Figure 12, Table 29)

**Where the numbers come from:** Table 29, from the second dataset (404 rows). Each of the five models, in both versions, was fitted on the 199 rows of 2024 and tested on the 205 rows of 2025, twice: without and with the two indicators, on exactly the same rows. The difference between the two errors is what the indicators add. With one year to learn from there is no validation year: the settings were chosen by 5-fold cross-validation inside the rows of 2024 (Table 30).

- No measurable improvement: with the two indicators added, the error is lower in 5, unchanged in 1 and higher in 4 of 10 model versions (median change -0.001 points; a statistically significant improvement in 0). The one visible rise, for the decision tree, comes from a change in the tree's settings, not from the two indicators.
- On their own the two indicators predict only weakly (5.1): 6.40 points. Added to the others they change nothing, because the other indicators already hold that information.
- The test is weak, and the report should say so: AI adoption is published by region for only 29% of the rows the models use, and only two years of it enter the test (2023 and 2024). Between them its average over the regions in our data rose from 8% to 13%, so 34% of the test regions have a level above anything the model was fitted on.
- The same test without the country as a predictor gives the same answer: the error changes by -0.009 points (Table 32). So the country is not what hides an effect of AI adoption.
- The best model on this dataset is a random forest with last year's youth rate and without the two indicators: 2.59 points against 3.01 for 'same as last year'. The best model of another kind, LASSO with last year's youth rate, is off by 2.64 points; the gap between the two is not statistically significant.
- **What it means:** knowing how many enterprises in a region use AI does not help to predict next year's youth unemployment once the other indicators are known. That is a statement about prediction with the figures that exist today, not about what AI does to young people's jobs.

**5.5 The 2026 prediction** (Figure 15, Table 34)

**Where the numbers come from:** Table 34, one row per region. The prediction does not come from the model of section 5.2 but from a second forest of the same kind (5.4), fitted on the 404 rows of 2024 and 2025 and then given the indicators of 2025 (`data/processed/panel_stage2_forecast_2026.csv`). In Table 34 the columns `interval_low` and `interval_high` are the margin and `predicted_2026_runner_up` is the prediction of the best model of another kind (5.4). The test errors for 2025 are in Table 29, and how often the margin held in `outputs/tables/stage2_summary.json`.

- 241 regions have a prediction: mean 12.5%, from 4.7% to 39.1%. Each comes with a margin of about -18% to +23% of the predicted rate (-18% to +22% for the 30 regions predicted without last year's youth rate): for a prediction of 12.5% that is 10.3% to 15.3%. The margin was set so that it contains 80% of the 2025 test values, so about one actual rate in five falls outside it; it could not be checked on another year.
- Why a second forest: fitted on 2024 alone and tested on 2025, it was off by 2.59 points and 0.01 points too low on average; the model fitted on 2016-2023 was off by 2.69 points and 0.78 points too low.
- The five highest predictions: Ciudad de Melilla 39.1% (32.2 to 47.9), Ciudad de Ceuta 38.4% (31.6 to 47.1), Mayotte 31.5% (25.9 to 38.6), Guyane 29.5% (24.3 to 36.2) and Guadeloupe 28.6% (23.5 to 35.1).
- How much the prediction depends on the model: made with the best model of another kind (LASSO with last year's youth rate) instead, the regional predictions differ by 0.77 points on average (largest difference 5.8) and the two sets of predictions move closely together (correlation 0.99).
- 30 of the 241 predictions are for regions without a published 2025 rate. They come from the version of the model without last year's youth rate, and neither the prediction nor its margin can be checked against a recent value.
- No prediction for Trier (DEB2), Åland (FI20) and Lubuskie (PL43): Eurostat has published no recent total unemployment rate for them, and we do not make one up from other regions.
- **What it means:** the regions predicted highest for 2026 are the ones that are highest today. The prediction is a ranking a year ahead, with a margin around every number, not an exact forecast.

**5.6 Checks: does the result depend on our choices?** (Table 27)

**Where the numbers come from:** Table 27. The preferred model was fitted and tested again with one choice changed each time. Its main run is 2.58 points against 2.96 for 'same as last year' on the same 404 test rows (statistically significant).

- **The rate for ages 15-24 instead of 15-29:** 3.79 points against 3.99 for 'same as last year' on the same 341 test rows (not statistically significant). The same picture with larger errors: the 15-24 rate rests on fewer survey answers and is noisier.
- **Without the low-reliability rates** (taken out of fitting and testing): 2.42 points against 2.65 for 'same as last year' on the same 316 test rows (not statistically significant). The model stays ahead, but by less: part of its gain is smoothing noisy rates (5.3).
- **Without the COVID years 2020-2021 in the fitting data:** 2.68 points (main run 2.58). The two unusual years do not drive the result; leaving them out does not help.
- **Without filling in missing values:** gradient boosting, which can work with empty cells, is off by 2.80 points with the gaps left empty and 2.80 with the gaps filled in. The filling does not drive the result.
- **Without the total unemployment rate of the year before** (the model without last year's youth rate): 2.79 points instead of 2.60. It is the most useful single indicator; without any unemployment figure the model is no longer clearly ahead of 'same as last year' (2.96).
- **What it means:** in 5 of these 5 checks the model that was fitted stays ahead of 'same as last year', and in 0 of them is the gain statistically significant. Only the main run of the preferred model is significant. The direction of the result does not depend on our choices; how sure we can be of it does, and the gain is largest where the published rates are noisy.

**5.7 Recommendations for the policymaker, each with its evidence**

**Where the numbers come from:** the recommendations use the numbers of 5.3 to 5.5. How often the margin held for rates with and without the low-reliability mark (47 and 158 test values of 2025) is in `outputs/tables/stage2_summary.json` and in section 6 of report_inputs.md.

1. **If the forecast is used to pick regions, rank them; do not apply a fixed threshold.** The model's level was 0.72 points too low, so a fixed line misses regions (recall 67%), while its ranking finds 81 of the 101 high-need region-years. Ranking by last year's published rate finds 79, so for picking the top quarter the model adds little; its gain is in the size of the error.
2. **Use the model above all where the published rate is unreliable.** For rates with Eurostat's low-reliability mark it improves on last year's figure by 0.96 points; for the other rates the gain is 0.16 and not significant.
3. **Read every prediction with its margin, and with extra caution where the rate is unreliable.** For rates with the low-reliability mark the margin held 66% of the time instead of 80% (for the other rates 84%). Errors are also larger in poorer regions (3.5 points in the poorest third against 1.7 in the richest), where rates are higher.
4. **Refit the model every year on recent years.** In 2025 the model fitted on 2016-2023 was 0.78 points too low on average, because it had learned from years of falling unemployment; the one fitted on the latest year was 0.01 points too low. The size of the two errors (2.69 and 2.59) does not differ significantly.
5. **Do not use the regional figures on enterprise AI adoption as a funding criterion yet.** They are published by region for only 29% of the rows the models use and add nothing measurable to the prediction; regional figures over more years would be needed to test them properly.

## 6. The figures: how each was made and how to use it

All figures are PNG files in `outputs/figures/`; each has a longer description in `outputs/figures/captions.md`. Figures 1 to 5 describe the data (script 3), 6 to 11 the main models (script 4), 12 and 13 the test of AI adoption (script 5), 14 to 16 are the maps (script 6). For every figure: what it shows, how it was made and from which data, where its numbers can be looked up, what we see, what that means, and where to use it. In the report, give every figure a number, a caption and one sentence on what it shows.

### Figure 1. The youth unemployment rate: distribution and by year

![Figure 1](figures/fig_01_target_distribution.png)

- **What it shows.** Left: how many region-years have which rate. Right: the rates per year as boxplots.
- **How it was made.** From the dataset (`panel_stage1.csv`): all 2,147 youth unemployment rates of 2016-2025. Left a histogram of all of them, right one boxplot per year. Nothing is modelled here; it is the data as published.
- **Where the numbers are.** Table 12 (per year) and Table 13 (mean, median, minimum and maximum).
- **What we see.** The rate is skewed to the right: mean 14.7%, median 12.2%, and 13% of region-years above 25%. The median fell from 14.0% in 2016 to 12.1% in 2025, with a rise in the COVID years. Fewer regions have a published rate in 2020 (199 against 230 the year before), so part of that rise is a change in which regions are counted.
- **What it means.** Most regions have a moderate rate and a minority a very high one. A model can be right on average and still miss these high cases, which are the ones the policymaker cares about. That is the reason for a measure that counts large misses more (RMSE).
- **How to use it.** Report part 4 (descriptive analysis), main text. Deck slide 4. Say that the high values are real and are the cases where an error costs most.

### Figure 2. Map of the youth unemployment rate in 2025

![Figure 2](figures/fig_02_map_youth_unemployment_2025.png)

- **What it shows.** The rate of every region in 2025; hatched regions have no published rate.
- **How it was made.** From the cleaned table (`region_year_indicators.csv`): the published rate of 2025 for each region, coloured on Eurostat's official map of the regions. The small boxes under the map are the overseas regions and the cities of Ceuta and Melilla.
- **Where the numbers are.** The column `youth_unemp_rate_15_29` for 2025 in `region_year_indicators.csv`. The 2025 medians per country are in the caption of this figure in `captions.md`; Table 11 has the mean per country over all years.
- **What we see.** 211 of 244 regions have a published rate. Highest: Ciudad de Ceuta (43%), Ciudad de Melilla (40%) and Mayotte (35%); lowest: Zeeland (3.6%). 30 regions are at 20% or more: 9 in Spain, 6 in Greece, 5 in France, 5 in Italy; the rest elsewhere.
- **What it means.** Youth unemployment differs strongly between regions, also inside one country: the gap between the highest and the lowest region is 29 points in Spain and 26 points in France. That is why a prediction per region, and not per country, helps to direct money.
- **How to use it.** Deck slide 2, to show the problem. Report: appendix, or part 2 if there is room.

### Figure 3. Correlations between the indicators and the target

![Figure 3](figures/fig_03_correlation_heatmap.png)

- **What it shows.** How strongly each indicator moves with the youth unemployment rate and with the other indicators.
- **How it was made.** From the dataset: the correlation (between -1 and +1) of every pair of columns: the rate, last year's rate and the 21 indicators of the year before, over the 2,147 rows. Only the lower half is drawn. Dark red means two columns rise together, dark blue that one rises when the other falls. Numbers are printed in the first column (each indicator with the rate) and for pairs at 0.80 or more.
- **Where the numbers are.** Table 15 (each indicator with the rate) and Table 16 (the pairs at 0.80 or more).
- **What we see.** Strongest with the target: total unemployment rate (+0.93) and employment rate (-0.83); the digital indicators lie between -0.46 and -0.27. 12 pairs of indicators correlate at 0.80 or more (not counting last year's youth rate), so the indicators overlap strongly.
- **What it means.** Last year's labour market says most about this year's youth unemployment. Regions with more digital adoption have lower youth unemployment, but the digital indicators also move with each other and with income, so they largely tell the same story and their separate contributions cannot be told apart.
- **How to use it.** Report appendix; quote the three numbers in part 4. It explains why we do not read single regression coefficients as separate effects.

### Figure 4. AI adoption and ICT job ads against youth unemployment

![Figure 4](figures/fig_04_ai_oja_vs_youth_unemployment.png)

- **What it shows.** Each point is a region in 2025: enterprise AI adoption (left) and the share of online job ads for ICT specialists (right) of the year before, against the youth unemployment rate.
- **How it was made.** From the second dataset (`panel_stage2.csv`): its 211 rows of 2025. The two indicators of 2024 are on the horizontal axis, the rate of 2025 on the vertical one. A filled marker is a region with its own AI adoption figure, a hollow one repeats the figure of its country or of a larger area.
- **Where the numbers are.** The columns `ai_ent_share_lag1`, `oja_ict_specialist_share_lag1` and `youth_unemp_rate_15_29` of `panel_stage2.csv`; the correlations are also in `captions.md`.
- **What we see.** Both relations are weak (correlation -0.25 and -0.30 on these 211 rows of 2025). Only 63 of 211 regions have their own AI adoption figure; the others repeat the figure of their country, which is why they form vertical lines.
- **What it means.** Regions with more enterprises using AI tend to have somewhat lower youth unemployment, but the link is weak, and for most countries the figure can only tell countries apart, not regions.
- **How to use it.** Report appendix; optional on deck slide 8. It shows why the AI adoption test is weak.

### Figure 5. Outlier check of every variable

![Figure 5](figures/fig_05_feature_boxplots.png)

- **What it shows.** A boxplot of the target and of every indicator, on one scale; points outside the whiskers (1.5 x IQR) are in orange.
- **How it was made.** From the dataset: one boxplot per column. Every column is first put on the same scale (standardised), so that all boxes fit on one axis. The whiskers end at 1.5 times the interquartile range, the rule of the course (session 3).
- **Where the numbers are.** Table 14 (the limits and the number of values outside them, per variable).
- **What we see.** The target has 119 values above the upper limit of 35.2%. They are real high rates, not errors, so nothing was removed.
- **What it means.** The extreme values are regions with very high youth unemployment, which is what the project is about. Removing them would remove the cases that matter most.
- **How to use it.** Report appendix; one sentence in part 4 on how outliers were handled.

### Figure 6. Test error of the five models

![Figure 6](figures/fig_06_stage1_model_comparison.png)

- **What it shows.** The test error (RMSE) of each model in both versions; the vertical line is 'same as last year'.
- **How it was made.** Each model was fitted on the 1,698 rows of 2016-2023 and then predicted the 404 rows of 2024-2025. A bar is the RMSE of those predictions. Two bars per model: without and with last year's youth rate.
- **Where the numbers are.** Table 17, column `test_rmse`.
- **What we see.** 'Same as last year' is off by 2.96 points. 6 of the 10 model versions do better, 1 of them significantly; the best is the random forest with 2.58.
- **What it means.** 'Same as last year' is hard to beat, because the rate of a region changes little from one year to the next. A model earns its place only by the part it predicts better than that.
- **How to use it.** Report part 5, main text (or use the results table of 5.2 instead). Deck slide 6.

### Figure 7. Checks of the linear regression

![Figure 7](figures/fig_07_stage1_ols_diagnostics.png)

- **What it shows.** Left: residuals against fitted values. Right: Q-Q plot of the residuals.
- **How it was made.** From the linear regression without last year's youth rate, fitted on the 1,698 rows of 2016-2023. A residual is the actual rate minus the rate the regression gives for the same row. These are the two plots the course uses to check the assumptions (session 4).
- **Where the numbers are.** Table 19 (the test results are in its last columns) and Table 20 (VIF).
- **What we see.** The assumptions are not met: the spread of the residuals is not constant (Breusch-Pagan p < 0.001), the residuals are not normal (Shapiro-Wilk p < 0.001) and consecutive years are correlated (Durbin-Watson 1.45). 13 coefficients have a VIF above 10.
- **What it means.** The regression can still be used to predict. Its usual p-values cannot be trusted, which is why Table 19 uses corrected standard errors; and because the indicators overlap (VIF), a single coefficient still cannot be read on its own. That is why we answer the research question with the groups of indicators (5.1) and not with regression coefficients.
- **How to use it.** Report appendix. One sentence in part 5: the regression is kept for comparison, its standard errors are corrected for the unequal spread and for repeated regions, and single coefficients are not interpreted.

### Figure 8. The decision tree

![Figure 8](figures/fig_08_stage1_decision_tree.png)

- **What it shows.** The tree of the version without last year's youth rate: each box is a split or a predicted rate.
- **How it was made.** The decision tree fitted on the 1,698 rows of 2016-2023. Its size was chosen on the 2023 validation year. Read it from the top: each box asks a yes/no question about one indicator, and the box at the end of a path gives the predicted rate.
- **Where the numbers are.** Table 18 (the chosen settings) and Table 17 (its error).
- **What we see.** The tree is small (at most 3 questions deep, at least 5 rows in every end box) and easy to read, but less accurate: test RMSE 3.41 against 2.96 for 'same as last year'.
- **What it means.** A few questions about last year's unemployment and employment already sort regions into low and high, but one small tree gives only a handful of different predictions, which is too coarse. A forest averages many such trees.
- **How to use it.** Report appendix; optional on deck slide 5 to explain what a tree does.

### Figure 9. Which indicators the model relies on

![Figure 9](figures/fig_09_stage1_permutation_importance.png)

- **What it shows.** Two panels: the model without (left) and with (right) last year's youth rate. Each bar is how much the test error rises when one indicator is shuffled: the longer the bar, the more the model needs it. The twelve most important indicators are shown.
- **How it was made.** For the random forest in both versions, on the 404 test rows: the values of one indicator are shuffled between the rows, so that it no longer says anything about its region, and the error is measured again. This is repeated 30 times per indicator; the bar is the average rise.
- **Where the numbers are.** Table 22.
- **What we see.** Left panel (without last year's youth rate), the top three: total unemployment rate 15-74 (+3.19), employment rate 20-64 (+1.00) and country (+0.27). Right panel (the preferred model, with last year's youth rate): youth unemployment rate 15-29 (t-1) (+2.04), total unemployment rate 15-74 (+1.11) and employment rate 20-64 (+0.38). The rises of the left panel added up by group, as shares of their sum (from Table 22, not drawn in the figure): economy and labour market 88%; country and year 5%; demography 3%; education 2%; digital adoption 1%. The ranking has 24 entries: the 21 indicators, the year, the COVID mark and the country.
- **What it means.** The prediction rests on last year's labour market. Digital adoption carries about 1% of the importance: not because it is unrelated to youth unemployment (on its own it does predict, see 5.1), but because it adds almost nothing once unemployment and employment are known. Shuffling is not the same as leaving out: shuffled, the total unemployment rate costs 3.19 points, because the model is misled by wrong values; left out altogether it costs 0.18 (5.6), because the model then leans on the indicators that overlap with it.
- **How to use it.** It supports the answer of 5.1. Deck slide 7; report appendix, or main text if there is room.

### Figure 10. How the prediction reacts to GDP and education

![Figure 10](figures/fig_10_stage1_partial_dependence.png)

- **What it shows.** The average prediction when only GDP per inhabitant (left) or tertiary education (right) changes.
- **How it was made.** For both versions of the forest (two lines), on the 1,698 rows of 2016-2023: the value of one indicator is changed step by step, from low to high, for all rows at once, while every other indicator keeps its own value, and the average prediction is drawn at each step. Right panel: the share with tertiary education among those aged 25-64.
- **Where the numbers are.** How far each line moves from its lowest to its highest point is given in the caption of this figure in `outputs/figures/captions.md`; the importance ranks are in Table 22.
- **What we see.** Both lines are almost flat. The vertical axis is drawn as wide as the model's typical error (2.6 points above and below the average prediction), and the lines move over a small part of it. In the importance ranking of the forest without last year's youth rate, GDP per inhabitant is number 24 of 24 and tertiary education 25-64 number 15.
- **What it means.** Once the labour-market indicators are known, a richer or better educated region is not predicted to have a noticeably different rate. It shows how the model uses the indicator, not what would happen if a region became richer.
- **How to use it.** Report appendix. It supports the sentence that income and education add little once the labour-market indicators are known.

### Figure 11. Predicted against actual rates on the test years

![Figure 11](figures/fig_11_stage1_predicted_vs_actual.png)

- **What it shows.** Each point is a region-year of 2024-2025; on the line the prediction is exact, above the line the model predicted too low.
- **How it was made.** The 404 test rows: the prediction of the preferred model on the horizontal axis, the rate that was actually published on the vertical one.
- **Where the numbers are.** Table 28 (every prediction), Table 23 (too low or too high) and Table 26 (the largest errors).
- **What we see.** Typical error 2.58 points; on average 0.72 points too low. Largest errors: Dytiki Makedonia (EL53) 2024, predicted 15.5 points too high, Ionia Nisia (EL62) 2025, predicted 12.4 points too high and Martinique (FRY2) 2025, predicted 9.7 points too low. The figure labels the points with these region codes.
- **What it means.** For most regions the prediction is close to what happened. 9 of the ten largest misses are region-years in which the published rate itself rose or fell by 3 points or more in one year, and 6 are in regions with a small population.
- **How to use it.** Report part 5, main text, for the discussion of prediction errors. Deck slide 7.

### Figure 12. Does adding AI adoption and ICT job ads help?

![Figure 12](figures/fig_12_stage2_with_vs_without_ai.png)

- **What it shows.** The test error of each model in 2025 without (hollow) and with (filled) the two indicators.
- **How it was made.** On the second dataset: each model was fitted on the 199 rows of 2024 and tested on the 205 rows of 2025, once without and once with the two indicators, on exactly the same rows.
- **Where the numbers are.** Table 29.
- **What we see.** The markers almost coincide: lower in 5, unchanged in 1, higher in 4 of 10 model versions; median change -0.001 points; a significant improvement in 0. The one visible rise is the decision tree, whose settings changed; it does not use the two indicators.
- **What it means.** The two indicators add nothing to the prediction (5.4 explains what that does and does not say).
- **How to use it.** Deck slide 8; report appendix, with one paragraph in part 5.

### Figure 13. How the prediction reacts to AI adoption and ICT job ads

![Figure 13](figures/fig_13_stage2_partial_dependence_ai_oja.png)

- **What it shows.** The average prediction when only AI adoption (left) or the ICT job-ad share (right) changes.
- **How it was made.** The same method as Figure 10, on the 404 rows of the second dataset, for the forest that includes the two indicators, in both versions (two lines).
- **Where the numbers are.** How far each line moves is given in the caption of this figure in `outputs/figures/captions.md`; the importance ranks are in Table 31.
- **What we see.** Both lines are almost flat. In the importance ranking of the forest without last year's youth rate, AI adoption is number 20 of 25 and the ICT job-ad share number 8. (The 25 are the 21 indicators, the country, the two added indicators and the level of the AI adoption figure; year and COVID mark do not vary within one training year.)
- **What it means.** The model's prediction hardly moves when AI adoption changes: it does not use the indicator.
- **How to use it.** Report appendix.

### Figure 14. Map of the model's errors

![Figure 14](figures/fig_14_map_stage1_test_residuals.png)

- **What it shows.** Per region, actual minus predicted rate on the test years: red = predicted too low, blue = too high.
- **How it was made.** For each of the 206 regions in the test rows: the actual rate minus the prediction of the preferred model, averaged over 2024-2025, coloured on the map of the regions.
- **Where the numbers are.** Table 28 (column `preferred_residual`); per country in Table 24.
- **What we see.** 82 regions were predicted more than 1 point too low and 18 more than 1 point too high; 106 are within 1 point.
- **What it means.** The errors are not spread evenly: more regions were predicted too low than too high. Too low is the direction that matters for the policymaker, because a region in trouble is then missed.
- **How to use it.** Report appendix; optional on deck slide 7 instead of Figure 11.

### Figure 15. The 2026 prediction

![Figure 15](figures/fig_15_map_prediction_2026.png)

- **What it shows.** The predicted youth unemployment rate of 2026 per region; hatched regions have no prediction.
- **How it was made.** A second forest of the same kind as the preferred model (5.5), fitted on the 404 rows of 2024 and 2025 and then given the indicators of 2025 (`panel_stage2_forecast_2026.csv`). The colours are the predicted rates.
- **Where the numbers are.** Table 34, columns `predicted_2026`, `interval_low` and `interval_high`.
- **What we see.** 241 regions, mean 12.5%. Highest: Ciudad de Melilla (39%), Ciudad de Ceuta (38%) and Mayotte (32%). Every prediction has a margin of about -18% to +23% of the predicted rate, built to contain four actual rates out of five. 30 predictions are for regions without a published 2025 rate and come from the model without last year's youth rate.
- **What it means.** This is what the policymaker gets a year ahead: which regions are expected to have the highest youth unemployment. Neighbouring colours often differ by less than the margin, so the map is for ranking regions, not for exact numbers.
- **How to use it.** This is the output for the policymaker. Report part 6, main text. Deck slide 9.

### Figure 16. Observed 2025, predicted 2026 and the change

![Figure 16](figures/fig_16_maps_observed_2025_predicted_2026.png)

- **What it shows.** Three maps side by side: the first two share a colour scale, the third shows the predicted change.
- **How it was made.** Left the published rates of 2025, in the middle the prediction for 2026 in the same colours, right the difference between the two for the 211 regions that have a 2025 rate.
- **Where the numbers are.** Table 34, columns `observed_2025`, `predicted_2026` and `predicted_change_from_2025`.
- **What we see.** The geography barely changes: mean predicted change -0.02 points; 76 regions are predicted to rise by more than 0.5 points and 48 to fall by more than 0.5.
- **What it means.** The model expects little change overall and pulls unusually high and unusually low rates back towards normal values. A predicted fall in a small region with a very high rate reflects that smoothing, not specific news about the region.
- **How to use it.** Alternative for deck slide 9; report appendix. It is too wide for the main text.


## 7. What to write in the report, part by part

The brief asks for a report of at most 5 pages (appendices and references do not count) with the access link to the dataset at the beginning, the code with comments, and a deck of at most 10 slides. Part B is worth 25 points. Below, for each part of the brief: its words, what to write (with the numbers), what to show, and what the course calls it. The lengths roughly follow the points and leave a little room for the first lines and the headings.

| Part of the brief | Points | Length | Where it is in this guide | Show in the main text |
|---|---:|---|---|---|
| First lines: title and dataset access link | - | 3 lines | Below | - |
| 1 and 2. Data selection and data description | 3 | 0.7 page | Sections 3, 4 and 8 | Concise data dictionary |
| 3. Objective and predictive question | 3 | 0.5 page | Below | - |
| 4. Data preparation and descriptive analysis | 5 | 1.1 pages | Sections 3.2 to 3.5, Figures 1 to 5 | Figure 1 |
| 5. Predictive modelling and performance | 8 | 1.8 pages | Sections 2.1 and 5.2 to 5.6, Figures 6 to 14 | Results table of 5.2, Figure 11 |
| 6. Insights, conclusions, recommendations | 3 | 0.8 page | Sections 1, 5.1, 5.5, 5.7 and 8 | The table of 5.1; Figure 15 if there is room |
| Presentation deck | 3 | 10 slides | Below | - |
| References and appendix | - | not counted | Below | Everything else |

**The first lines of the report**

> The brief asks: "Please include access link to the dataset at the beginning of the project report."

- Title, for example: *Predicting regional youth unemployment in the EU with Eurostat data* (the brief asks for a short title that describes the dataset; it also has to be entered in the course's project list).
- **Dataset access link:** ______________________________ (left blank; to be filled in by the team).
- The link has to open the exact files we analysed (the brief: "you must give us access to the exact data used in your analysis"): the folder `data/` with the raw tables and the two datasets, in a place the graders can reach.
- The data come from the Eurostat open database, https://ec.europa.eu/eurostat/data/database. That address is the source of the data, not the dataset link.

**Parts 1 and 2 of the brief: the dataset** (3 points, about 0.7 page)

> The brief asks: "Select, scrape, collect, or access a dataset that supports a meaningful data analytics problem. [...] you must give us access to the exact data used in your analysis. The dataset must be sufficiently rich to require meaningful data preparation, modeling, and evaluation. It must also have a clear unit of observation, a defined target variable, and a legitimate business or societal context. [...] You need to disclose any existing analyses that you consulted."

> The brief asks: "Describe the dataset, what it represents, and its main variables. Explain the relevant stakeholder and the decision your analysis could inform. Discuss important limitations and potential biases. Include a concise data dictionary for the variables used."

What to write:

1. **Where the data come from.** Official statistics of Eurostat, 23 tables downloaded on 2026-11-22, of which 18 are used; the exact files are handed in with the code (sections 3.1 and 3.2).
2. **What one row is** (the brief's 'unit of observation'). One EU region (NUTS 2 level) in one year: 2,147 rows, 240 regions in 27 countries, 2016-2025 (sections 3.1 and 4.1).
3. **The target variable.** The youth unemployment rate: the unemployed aged 15-29 as a percentage of the labour force of that age, in that region and year.
4. **The main variables.** 21 indicators of the year before in four groups (digital adoption 6, economy and labour market 8, demography 3, education 4), plus country and year; in the second dataset also enterprise AI adoption and the share of ICT job ads. Paste the concise data dictionary of section 4.2.
5. **Why this dataset is rich enough.** It had to be built from 23 Eurostat tables (269,617 values) published at three territorial levels, with 24 regions whose codes or borders changed and with gaps: of 2,440 possible rows, 2,102 could be used. Ten years of data allow a test on later years.
6. **Stakeholder and decision.** One sentence here, the rest in part 3: policymakers who decide where youth employment funding goes.
7. **Limitations and potential biases.** Four or five from section 8, each with its number. Name the two biases: regions with low youth unemployment are under-represented (292 of 2,440 region-years have no published rate), and AI adoption covers only enterprises with 10 or more employees.
8. **Existing analyses consulted.** The brief requires them; list them in the references (below).

What to show: the concise data dictionary by group (section 4.2); the full one in the appendix. Limits of the data go here (part 2), limits of the analysis in part 6, so that none is written twice.

Words of the course: data dictionary (session 2); data quality and bias (sessions 1 and 3).

**Part 3 of the brief: objective and predictive question** (3 points, about 0.5 page)

> The brief asks: "Define a specific business or societal objective and formulate one focused predictive analytics question. State what you aim to predict and how the stakeholder would use the prediction. Explain why the prediction is useful and the consequences of prediction errors."

What to write:

1. **Objective.** Youth employment funding (European Social Fund Plus, Youth Guarantee) should reach the regions where young people have the hardest time finding work.
2. **Stakeholder.** Regional and national policymakers who allocate that funding and plan training programmes.
3. **Research question (our wording).** How do the levels of digital and AI adoption, together with economic and education indicators, predict youth unemployment in European regions?
4. **The one focused predictive question** (the brief asks for exactly one). Can a region's youth unemployment rate in year t be predicted from its digital adoption, economic and education indicators observed in year t-1, and does adding enterprise AI adoption and digital labour demand improve that prediction? It is the research question made testable: what is predicted (the rate of year t), from what (the indicators of year t-1) and how the contribution of AI adoption is measured (the same models with and without it). 'Digital labour demand' is the share of online job ads for ICT specialists. In the report, give the research question as the topic and this as the one predictive question; the comparison with and without AI adoption is its built-in test. Say also that demography, country and year are used as background predictors, although the question does not name them.
5. **What we predict.** The youth unemployment rate of each region one year ahead.
6. **How the prediction is used and why it is useful.** Official regional figures arrive after the year has ended; a prediction one year ahead shows where to direct money and training before the official figure exists.
7. **Consequences of errors.** Predicting too low means a region in trouble is missed; predicting too high moves money away from other regions. This is why we use RMSE, which counts large misses more, and why we report in which direction the model errs (section 5.3).

Words of the course: predictive analytics; business understanding, the first step of CRISP-DM (session 1).

**Part 4 of the brief: data preparation and descriptive analysis** (5 points, about 1.1 pages)

> The brief asks: "Prepare the data for analysis and explain the main steps, including how you addressed relevant data-quality issues such as missing values. Present only the descriptive statistics and visualizations that are important for understanding the data and the predictive problem. Explain what each result shows."

What to write:

1. **The main steps, in order** (section 3.5): download with fixed filters; keep the EU regions; one list of region codes; figures of larger areas; missing values; outliers; the year-before rule; country and year. Three or four sentences are enough, with a reference to the appendix.
2. **Missing values, the issue the brief names.** Say why they are missing and what we did. The rate: 292 of 2,440 region-years have none, 274 because Eurostat withheld a small, uncertain estimate; that is not missing at random (MNAR in the course's words). The rate is what we predict, so it cannot be filled in and these rows were removed. The course notes that removing rows works well only when values are missing completely at random, so say what it costs here: regions with low youth unemployment are under-represented (section 8). The indicators: 3 left out for more than 30% missing; 2.9% of the remaining values filled in by a fixed rule and marked. 46% of those gaps are small estimates Eurostat withheld (MNAR again); the rest are figures a country did not publish for a year, publishes only every second year or only for larger areas (MAR: it depends on country and year, which we observe). The result is the same without the filling (section 3.4).
3. **Duplicates and outliers.** No duplicate rows. 119 rates lie above the boxplot limit (1.5 x IQR); they are real and were kept; three variables are taken in logs.
4. **No figure of the same year as the rate.** Every indicator is from the year before, so the model has no information that would not exist at the moment of predicting.
5. **The descriptive results that matter, each with what it shows.** (a) The rate is skewed: mean 14.7%, median 12.2%, falling from a median of 14.0% in 2016 to 12.1% in 2025 (Figure 1): the high rates are real and are the costly cases. (b) The indicators most closely tied to the rate are last year's total unemployment rate (+0.93) and employment rate (-0.83); the digital indicators lie between -0.46 and -0.27 (Figure 3). (c) 12 pairs of indicators correlate at 0.80 or more: the indicators overlap, which is why single regression coefficients are not interpreted. (d) Not every figure is regional: the internet figures are regional for 77% of the rows, enterprise AI adoption for 29% (section 3.3).

What to show: Figure 1 in the main text. If there is room, the table of rows kept (section 3.2). Figures 2 to 5 and Tables 5, 9, 10 and 13 in the appendix. The appendix does not need every table: one that the text never refers to can stay out.

Words of the course: MCAR, MAR and MNAR, removing rows and filling in (imputation), duplicates, boxplot and IQR (session 3); data leakage (session 1).

**Part 5 of the brief: predictive modelling and performance** (8 points, about 1.8 pages)

> The brief asks: "Build and compare at least three suitable predictive models. Use an appropriate training and evaluation strategy to assess their predictive performance. Briefly justify your model choices and performance measures. Compare the results, discuss important prediction errors, and select a preferred model. Explain why it is the most appropriate model."

What to write:

1. **The models and why each** (section 5.2): two baselines and five models, each in two versions (without and with last year's youth rate). One reason per model.
2. **Training and evaluation strategy.** Split by time. Settings were chosen with 2016-2022 (1,500 rows) for fitting and 2023 (198 rows) for comparing (the LASSO penalty by cross-validation on 2016-2022). Every model was then fitted again on 2016-2023 (1,698 rows) and tested once on 2024-2025 (404 rows). By time and not at random, because the task is to predict the next year. In addition, 5-fold cross-validation with whole regions held out (section 2.1, steps 8 to 11).
3. **Performance measures and why.** RMSE as the main measure (same unit as the rate, large misses count more), MAE and R squared next to it.
4. **The comparison.** The results table of section 5.2. 'Same as last year' is off by 2.96 points; the best model, the random forest that also uses last year's youth rate, by 2.58 (13% lower; statistically significant).
5. **Important prediction errors** (section 5.3). The model predicts 0.72 points too low on average; at a fixed line it finds 67% of the high-need region-years; the errors are largest in poorer regions and where the published rate itself jumps.
6. **The preferred model and why it is the most appropriate** (section 5.2, 'Why this one').
7. **The test of AI adoption** (section 5.4). Adding AI adoption and ICT job ads lowers the error in 5 of 10 model versions and never significantly; say why the test is weak.
8. **One sentence each** on the regression assumptions (not met, so coefficients are not interpreted; Figure 7) and on the checks (section 5.6).

What to show: the results table of section 5.2 and Figure 11 (or Figure 6) in the main text. Figures 7 to 10 and 12 to 14 and Tables 17 to 33 in the appendix.

Words of the course: overfitting, training, validation and test data, k-fold cross-validation, LASSO, MAE and RMSE, recall and precision (session 5); regression assumptions, VIF and the decision tree (session 4, which shows the tree for classification; ours predicts a number). Not in the course, so give each one a sentence from section 9 where the report uses it: random forest, gradient boosting, cross-validation with whole regions held out, the check by redrawing regions (bootstrap), standard errors clustered by region, importance by shuffling, partial dependence, and the margin of the 2026 prediction.

**Part 6 of the brief: insights, conclusions and recommendations** (3 points, about 0.8 page)

> The brief asks: "Summarize the main results and insights. State whether the predictive analytics goal was achieved. Provide evidence-based recommendations for the stakeholder and discuss the main limitations of the analysis."

What to write:

1. **The main results.** The answer to the research question in three steps (section 1, table in 5.1). For how the levels of a group predict, quote the number for regions not seen (5.1 explains why).
2. **Whether the goal was achieved.** Predicting one year ahead: yes, with a caveat. From the indicators of the year before alone the model is off by 2.60 points against 2.96 for 'same as last year' (not statistically significant); with last year's youth rate added, 2.58 (statistically significant). Improving the prediction with AI adoption: no (section 5.1, last points).
3. **The 2026 prediction** (section 5.5). Two sentences: it comes from a forest refitted on 2024 and 2025; every number has a margin; it is a ranking a year ahead, not an exact forecast.
4. **Recommendations with their evidence.** Three to five of section 5.7; each already has its number.
5. **The main limitations of the analysis.** Three or four of section 8: prediction is not cause; some figures are not regional; the published rates are noisy and partly missing; the model was chosen on the test years.

What to show: the table of section 5.1, which answers the research question. Figure 15, the 2026 prediction for 241 regions, in the main text if there is room, otherwise in the appendix and on deck slide 9.

**The code** (a deliverable of its own)

> The brief asks: "Code file that includes the code to your analysis with appropriate comments."

- Hand in the folder `src/` (8 scripts and two helper files) together with `README.md` and the folder `data/`. The scripts are commented and run from start to end without any manual step.

**The deck** (3 points, at most 10 slides)

| Slide | Content | Figure |
|---|---|---|
| 1 | Title, team, the research question | - |
| 2 | Why it matters: who decides what with the prediction, and what an error costs | Figure 2 |
| 3 | The data: Eurostat, region x year, the target, the groups of indicators | Concise data dictionary |
| 4 | Preparation: from possible rows to used rows, missing values | Table of rows kept (3.2), Figure 1 |
| 5 | Models and evaluation: two baselines, five models, split by time, RMSE | Optional: Figure 8 |
| 6 | Results: 'same as last year' 2.96, best model 2.58 | Figure 6 |
| 7 | What drives the prediction, and where it fails | Figure 9 and Figure 11 (or 14) |
| 8 | AI adoption and ICT job ads: no measurable improvement, and why the test is weak | Figure 12 |
| 9 | The 2026 prediction for 241 regions | Figure 15 (or 16) |
| 10 | Answer to the research question, recommendations, limitations | - |

**References and appendix** (not counted in the 5 pages)

- Appendix: the figures and tables that the text refers to but that are not in the main text, and the data dictionary variable by variable (section 4.2).
- References: Eurostat as the source of the data, and the 8 existing analyses we consulted, which the brief requires us to disclose. None of them answers our question for these regions with AI adoption. Open each one once before the report is handed in and check the entry against it:
  - Paglialunga, E., Resce, G. and Zanoni, A. (2025), "Predicting Regional Unemployment in the EU", Economics & Statistics Discussion Paper 25/101, University of Molise, https://ideas.repec.org/p/mol/ecsdps/esdp25101.html (machine learning on 198 NUTS 2 regions, 2000-2019: tree-based models outperform regression).
  - Celbiş, M. G. (2023), "Unemployment in Rural Europe: A Machine Learning Perspective", Applied Spatial Analysis and Policy 16, 1071-1095, https://doi.org/10.1007/s12061-022-09464-0 (individual-level data, tree ensembles, SHAP).
  - Buarque, Casas, Fernández-Macías, González-Vázquez, Hynes, Kogler and Salotti (2026), "The geography of artificial intelligence in European regions: innovation, exposure and use", Regional Studies 60(1), https://publications.jrc.ec.europa.eu/repository/handle/JRC143682 (maps AI adoption across NUTS 2 regions, uses the same Eurostat table on enterprises using AI).
  - OECD (2025), "Emerging divides in the transition to artificial intelligence", https://www.oecd.org/en/publications/emerging-divides-in-the-transition-to-artificial-intelligence_7376c776-en.html (regional AI adoption against regional innovation).
  - Grigorescu, Alistar and Lincaru (2025), "Digital Skills, Ethics, and Integrity: The Impact of Risky Internet Use, a Multivariate and Spatial Approach to Understanding NEET Vulnerability", Systems 13(8), 649, https://doi.org/10.3390/systems13080649 (NEET and digital indicators, country level).
  - Whelan, A., Staffa, E. and Banahan, C. (2023), "Determinants of Regional Youth Employment", Cowork4YOUTH project report, https://www.cedefop.europa.eu/files/determinants_of_regional_youth_employment.pdf (regional panel models for Greece, Ireland, Italy and Spain).
  - Eurostat, Statistics Explained, "Unemployment statistics at regional level", https://ec.europa.eu/eurostat/statistics-explained/index.php/Unemployment_statistics_at_regional_level
  - Eurostat, Statistics Explained, "Digital society statistics at regional level", https://ec.europa.eu/eurostat/statistics-explained/index.php/Digital_society_statistics_at_regional_level

## 8. Limitations and potential biases

Use four or five of these in part 2 of the report (limits of the data) and three or four in part 6 (limits of the analysis), each with its number. The first two are biases: they tilt the data in one direction.

- **Bias: regions with low youth unemployment are under-represented.** The rate is a survey estimate, and Eurostat withholds it when it is too small to measure: 292 of 2,440 region-years are missing, mostly regions with low unemployment. The results describe regions with a published rate.
- **Bias: only larger enterprises.** AI adoption is measured for enterprises with 10 or more employees, so the smallest firms are not in the figure.
- **Some figures are not regional.** The internet-use indicators are regional for 77% of the rows and enterprise AI adoption for only 29% of the rows the models use; the rest carry the figure of a larger area or of the whole country.
- **The AI adoption statistic is new.** By region it exists only since 2023, and it rose fast: its average over the regions in our data went from 8% (2023) to 13% (2024) and 20% (2025). We can only say that it did not improve this prediction; what it does to young people's jobs would need regional figures over more years.
- **Prediction, not cause.** The models show which indicators help to predict youth unemployment, not what raises or lowers it. The indicators overlap, so a group that adds nothing to the prediction is not thereby unimportant.
- **The 2026 figures are estimates.** Each has a margin of -18% to +23% of the predicted rate, built to contain four actual rates out of five; neighbouring regions on the map often differ by less. 3 regions have no prediction because Eurostat publishes no recent unemployment rate for them.
- **The model was chosen on the test years.** The settings of the models were chosen on earlier years, but which of the ten finished models we prefer was decided on the test years, so its test error is slightly optimistic. On the 2023 validation year the same model was best (5.2).
- **Region borders changed.** 24 regions were renamed or split over the years; for a split region the indicators of earlier years are those of the old, larger region.
- **Online job ads** cover only jobs advertised online and over-represent some sectors and countries; Eurostat labels that table as experimental.
- **Junior positions** (our side interest) could not be studied: Eurostat publishes no figures on junior or entry-level vacancies by region. The closest official measure is the share of online job ads for ICT specialists, which we use.

## 9. Words used in the figures and in the methods

The figures and tables use a few technical words. This is what they mean:

- **NUTS 2:** the EU's standard regions, such as a Dutch province. **PPS:** euros corrected for price differences between countries. **ICT:** information and communication technology. **t and t-1:** the year of the rate and the year before. **EU-LFS:** the EU Labour Force Survey, the source of the unemployment, employment and education figures. **NACE:** the EU's list of economic sectors. **ISCED:** the international scale of education levels; levels 5 to 8 are tertiary education.
- **RMSE:** the typical size of the error in percentage points; large misses count more. **MAE:** the average miss. **R squared:** the share of the differences between regions that the model explains.
- **Standard deviation:** how far values typically lie from their average. **Correlation:** a number between -1 and +1 that says how closely two columns move together.
- **Persistence (baseline):** 'same as last year'. A model is only worth using if it beats it.
- **Training, validation and test data:** the rows a model learns from, the rows on which its settings are chosen, and the rows it is finally judged on. **Settings (hyperparameters):** choices that are not learned from the data, such as how deep a tree may grow.
- **Overfitting:** a model that follows the training rows so closely that it predicts new rows worse.
- **Data leakage:** a predictor that contains information which would not exist at the moment of predicting. We avoid it by using only figures of the year before.
- **Missing completely at random, at random, not at random (MCAR, MAR, MNAR):** the course's three reasons why a value is missing. Not at random means that whether a value is missing depends on the value itself, as with the small rates that Eurostat withholds. **Filled in (imputed):** a missing value replaced by an estimate.
- **VIF:** how much an indicator overlaps with the other indicators; above 10 its regression coefficient cannot be read on its own. **LASSO:** a regression that sets the coefficients it does not need to zero.
- **Structural specification:** the model sees only the indicators of the year before. **Autoregressive specification:** the same, plus last year's youth unemployment rate.
- **Split by time:** we predict the future, so the test years come after the training years.
- **Regression tree:** a decision tree that predicts a number instead of a class: each end box gives the average rate of the rows that fall into it. **Standard errors clustered by region:** the uncertainty of the regression coefficients, computed so that the ten years of one region do not count as ten independent observations.
- **Random forest:** the average of many decision trees, each grown on a random part of the data, which makes it more stable than a single tree. **Gradient boosting:** many small trees built one after another, each correcting the errors of those before it.
- **GroupKFold (unseen regions):** cross-validation in which all years of a region stay together, so the model is tested on regions it has never seen.
- **Statistically significant (bootstrap interval):** we redrew the test regions 2,000 times at random and recomputed both errors each time; a gain is significant if the model wins in at least 97.5% of the redraws.
- **Permutation importance (Figure 9):** shuffle one indicator and see how much worse the model gets. **Partial dependence (Figures 10 and 13):** change one indicator for all rows and see how the average prediction moves.
- **High need:** the quarter of region-years with the highest actual rate (17.1% or more). **Recall:** the share of those the model finds. **Precision:** the share of the model's picks that are right.
- **Margin of the 2026 prediction:** the range around a predicted rate (-18% to +23% of it) that contained four out of five actual rates in the test year.

The full list of methods is in section 7 of [report_inputs.md](report_inputs.md), with the list of existing analyses that the brief requires us to disclose.

## 10. Checklist before submitting

- [ ] Submitted before 8 December 2026, 23:45 (the brief: late submissions are penalised).
- [ ] Dataset access link in the first lines of the report; it opens the exact files we analysed.
- [ ] Project title entered in the course's project list.
- [ ] Report at most 5 pages without appendix and references; deck at most 10 slides.
- [ ] All six parts of the brief have their own heading or paragraph.
- [ ] Part 2: stakeholder, decision, limitations, potential biases and a concise data dictionary are there.
- [ ] Part 3: exactly one predictive question; what is predicted, how it is used, what errors cost.
- [ ] Part 4: the main preparation steps and how missing values were handled; each descriptive result comes with what it shows.
- [ ] Part 5: at least three models with a reason for each; the evaluation strategy; the measures and why; the comparison; prediction errors; the preferred model and why.
- [ ] Part 6: main results; whether the goal was achieved; recommendations with evidence; limitations.
- [ ] Every figure and table in the main text has a number, a caption and one sentence on what it shows.
- [ ] Existing analyses consulted are listed.
- [ ] Numbers copied from this guide or from report_inputs.md, not retyped from a figure.
- [ ] The code folder is handed in with its folder `data/`.
