# Part B guide: what we did with the data, what we found and how to use it

For Dana and Johannes. This guide explains the dataset, the results and every figure, so that the report and the deck can be written without reading the code. The numbers in it are filled in by the code (`src/08_report_outline.py`) from the results; the sentences around them were written for these results. Every number, table and caption in full is in [report_inputs.md](report_inputs.md).

## 1. In short

- **Our research question:** *How do the levels of digital and AI adoption, together with economic and education indicators, predict youth unemployment in European regions?* (AI adoption = the share of enterprises with 10 or more employees that use at least one AI technology, an official Eurostat statistic.)
- **Answer, in three steps** (section 5.1 has the table):
  1. **Each group predicts youth unemployment on its own, some far better than others.** A model that sees only one group explains this share of the differences between regions: economy and labour market 81% (strongly); demography 51% (moderately); digital adoption 37% (moderately); education 16% (weakly); AI adoption and ICT job ads 12% (weakly).
  2. **The direction is as expected.** For digital adoption, higher values go with lower youth unemployment for all 6 indicators (correlations -0.45 to -0.28). More enterprises using AI goes with lower youth unemployment (correlation -0.22).
  3. **Together they are off by 2.60 percentage points** (86% explained; 'same as last year' is off by 2.96), and the economic indicators carry almost all of it: without them the error rises to 3.20, without digital adoption it is 2.65, and adding AI adoption changes it by -0.001. Digital and AI adoption do predict youth unemployment, but they tell the model what income and employment already tell it.
- **Best model:** a random forest that also uses last year's youth rate: error 2.58 points (13% lower than 'same as last year'; statistically significant), R squared 0.86.
- **Output for the policymaker:** a predicted rate for 2026 for 241 regions. Highest: Ciudad de Melilla (39%), Ciudad de Ceuta (38%) and Mayotte (32%).

## 2. How it was made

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

## 3. The data in numbers

- **Source:** Eurostat, the statistical office of the EU (23 tables, downloaded on 2026-11-22): **269,617 values** in total. 18 of the 23 tables end up in the dataset; the others were checked and left out.
- **Unit:** one row is one region in one year. The EU has 244 regions (NUTS 2 level) in 27 countries; with 10 target years (2016-2025) that gives **2,440 possible rows**.
- **Rows with a published youth unemployment rate: 2,148** (88.0%). The other 292 have no rate: Eurostat withheld 274 of them because too few young unemployed people were in the survey sample (Germany alone: 160). We never fill in a missing rate.
- **Rows in the dataset: 2,147** (240 regions), after one row is dropped that has no total unemployment rate for the year before.
- **Rows the models use: 2,102** (those that also have last year's rate): 1,500 to fit the models (2016-2022), 198 to choose their settings (2023) and 404 to test them (2024-2025).
- **Columns:** 21 indicators of the year before, plus country and year. That is 45,087 indicator values; 1,288 of them (2.9%) were missing and are filled in by a fixed rule (the region's own last published value, otherwise the median of its country in that year) and marked. 3 indicators were left out because more than 30% of their values were missing, and 1 more by decision (household income, which says the same as GDP).
- **Second, smaller dataset for AI adoption:** 417 rows for 2024 and 2025 (404 used by the models), with two more columns: enterprise AI adoption and the share of online job ads for ICT specialists. AI adoption exists only since 2023.
- **Quality of the rate itself:** 18.5% of the published rates carry Eurostat's low-reliability mark (few survey answers behind them).

**One row, as an example:** Zuid-Holland in 2025 has a youth unemployment rate of 9.2%. The same row holds the indicators of 2024: youth unemployment rate 8.0%, total unemployment rate 4.1%, employment rate 82.5%, GDP per inhabitant 51,500 PPS, 45% of adults with tertiary education, 99% of households with internet, 23% of enterprises using AI (national figure).

**What was done to the data, step by step** (for the data preparation part of the report):

1. **Download and check.** Each Eurostat table is downloaded with fixed filters and saved unchanged; check after import: 0 duplicate rows (Table 1).
2. **One list of regions.** Region codes of older years are mapped to today's list; 24 regions were renamed or split over time (Table 3).
3. **Figures of larger areas.** Where a country publishes an indicator only for a larger area, each region in it takes that figure, and a column records it (Table 7).
4. **Missing rates.** Region-years without a published youth unemployment rate are left out (Table 9).
5. **Missing indicator values.** Dropped if more than 30% are missing, otherwise filled in by the fixed rule and marked (Tables 5 and 8). 46% of the filled values are estimates Eurostat withheld because the sample was too small, so they are not missing at random; the rest are indicators that a country reports only every second year or only for larger areas.
6. **Outliers.** Checked with boxplots and the 1.5 x IQR rule; none removed, because very high youth unemployment is real (Figure 5, Table 14). GDP per inhabitant, population and population density are taken in logs because of their long right tails.
7. **The year before.** Every indicator is moved one year, so that a row holds the rate of year t and the indicators of year t-1; figures of the same year as the rate are never used.
8. **Country and year.** The country enters as a category (one column per country for the linear models), the year as a number, plus a mark for the COVID years.

## 4. What is in the data and where to find it

Every predictor is the value of the year before the rate it predicts. This table is the concise data dictionary for the report (the full one, with every column, is `data/processed/data_dictionary.csv`):

| Group                                                | Variables                                                                                                                                                                                                                                                              | Unit                                         | Eurostat tables                                                                             |
|:-----------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------|:--------------------------------------------------------------------------------------------|
| Target                                               | Youth unemployment rate, age 15-29, in year t                                                                                                                                                                                                                          | % of the labour force aged 15-29             | lfst_r_lfu3rt                                                                               |
| Digital adoption (6)                                 | households with internet access; daily internet users; internet users, last 3 months; internet banking users; social network users; online shoppers, last 12 months                                                                                                    | % of households or of individuals aged 16-74 | isoc_r_iacc_h, isoc_r_iuse_i, isoc_r_blt12_i                                                |
| Economy and labour market (8)                        | GDP per inhabitant; employment rate 20-64; total unemployment rate 15-74; employment share: information and communication; employment share: industry; employment share: high-tech sectors; employment share: knowledge-intensive services; R&D expenditure (% of GDP) | %; GDP per inhabitant in PPS (log)           | nama_10r_2gdp, lfst_r_lfe2emprt, lfst_r_lfu3rt, lfst_r_lfe2en2, htec_emp_reg2, rd_e_gerdreg |
| Demography (3)                                       | population share aged 15-29; population; population density                                                                                                                                                                                                            | %; persons and persons per km2 (log)         | demo_r_pjangrp3, demo_r_d3dens, reg_area3                                                   |
| Education (4)                                        | tertiary attainment 25-64; tertiary attainment 25-34; early leavers from education 18-24; adult learning participation 25-64                                                                                                                                           | % of the age group                           | edat_lfse_04, edat_lfse_16, trng_lfse_04                                                    |
| AI adoption and ICT job ads, second dataset only (2) | enterprises using AI; ICT-specialist share of online job ads                                                                                                                                                                                                           | % of enterprises; % of online job ads        | isoc_r_eb_ain2, isoc_eb_ai, isoc_sk_oja1                                                    |
| Context                                              | country; year; flag for the COVID years 2020-2021                                                                                                                                                                                                                      | category; year; 0/1                          | derived                                                                                     |

AI adoption means the share of enterprises with 10 or more employees that use at least one AI technology, an official Eurostat statistic. Like every other figure in the data it is published by Eurostat; this one comes from Eurostat's survey of enterprises.

| File | What it is | How to open it |
|---|---|---|
| `data/processed/panel_stage1.csv` | The dataset: one row per region and year | Excel |
| `data/processed/data_dictionary.csv` | What every column means | Excel |
| `data/README.md` | Every data file explained, with the Eurostat links | Any text editor |
| `outputs/tables/tab_34_forecast_2026_by_region.csv` | The 2026 prediction per region | Excel |
| `outputs/tables/` | Every table, as CSV (for Excel) and as Markdown (to paste) | Excel or a text editor |
| `outputs/figures/` | Every figure as a PNG file (300 dpi), and `captions.md` | Any image viewer |

To look up a region, filter the column `region_name` (or the region code in `geo`) in one of the two CSV files above.

## 5. What we found

**5.1 Answer to our research question: how do the indicators predict youth unemployment?**

We asked it in three ways for each group of indicators (Table 35). *Alone*: a model that sees only that group, no other indicator and no country. *Direction*: do higher values go with lower or higher youth unemployment. *Without*: the full model with that group left out. Errors are RMSE in percentage points on the test years. For comparison: a guess from the country average is off by 6.75, 'same as last year' by 2.96.

| Group of indicators | Indicators | Error alone | Explained alone (R squared) | Direction | Error of the full model without it |
|---|---:|---:|---:|---|---:|
| Economy and labour market | 8 | 3.06 | 0.81 | mixed (7 of 8 point to lower youth unemployment) | 3.20 |
| Demography | 3 | 4.85 | 0.51 | higher values, lower youth unemployment | 2.64 |
| Digital adoption | 6 | 5.54 | 0.37 | higher values, lower youth unemployment | 2.65 |
| Education | 4 | 6.36 | 0.16 | mixed (3 of 4 point to lower youth unemployment) | 2.63 |
| AI adoption and ICT job ads* | 2 | 6.40 | 0.12 | higher values, lower youth unemployment | unchanged (-0.001) |
| All four groups together | 21 | 2.67 | 0.85 | - | - |
| Full model (the four groups, country and year) | | 2.60 | 0.86 | - | - |

*AI adoption and ICT job ads are measured on the smaller dataset (2024-2025, tested on 2025); their last column is the change in error when they are added to the other indicators (5.4).

- **The economic indicators predict best.** Alone they are off by 3.06 points (explains 81% of the differences between regions), and they are the one group the model cannot do without: the error rises from 2.60 to 3.20. Above all it is last year's total unemployment rate and the employment rate.
- **Digital adoption predicts moderately on its own.** Higher values go with lower youth unemployment for all 6 indicators (correlations -0.45 to -0.28). A model with only these indicators is off by 5.54 points (explains 37% of the differences between regions; better than a guess from the country average). Left out of the full model, the error hardly moves (2.65 against 2.60): what digital adoption tells the model, income and employment already tell it.
- **Education predicts weakly on its own.** Alone: 6.36 points (explains 16% of the differences between regions); left out of the full model, the error hardly moves (2.63 against 2.60).
- **AI adoption predicts weakly on its own.** More enterprises using AI goes with lower youth unemployment (correlation -0.22). A model with only AI adoption and ICT job ads is off by 6.40 points on 2025 (explains 12% of the differences between regions), which is less accurate than a guess from the country average on those rows (4.87). Added to the other indicators it changes the error by -0.001 points in the median, which is nothing measurable.
- **In one sentence for the report:** the economic indicators predict regional youth unemployment strongly, digital adoption moderately, education weakly and AI adoption weakly, each in the direction one would expect; taken together, the prediction rests on the economic indicators, and digital and AI adoption add nothing beyond them.
- **Was the predictive goal achieved?** Predicting one year ahead: yes. The indicators alone reach 2.60 points against 2.96 for 'same as last year' (95% interval of the difference -0.68 to +0.02, so not statistically significant); with last year's youth rate added, 2.58 (statistically significant). Improving the prediction with AI adoption: no, not with the figures available today.
- This is about prediction. It does not say what causes youth unemployment, and a group that adds nothing to the prediction can still matter for young people's jobs.

**5.2 The models** (lower RMSE is better; Table 17, Figure 6)

Why these models (the brief asks for at least three and for a reason for each):

- Two baselines, 'same as last year' and the country average: a model is only useful if it beats the first.
- Linear regression: the reference model of the course; its coefficients can be read.
- LASSO: linear regression that drops indicators which add little; our answer to the strong overlap between the indicators.
- Decision tree: the easiest model to explain to a policymaker.
- Random forest and gradient boosting: many trees combined, more stable than one tree, and able to pick up patterns that are not straight lines.
- Measures: RMSE is the main one (in percentage points; large misses count more, and those are the costly ones); MAE is the average miss; R squared is the share of the differences between regions explained.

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
- **Why this one:** it has the lowest error on the test years, the criterion we fixed beforehand, and the 2023 validation year picks the same model. With and without last year's youth rate the forest is practically tied (2.58 against 2.60); we keep the version with it because its gain over 'same as last year' is statistically significant and it predicts regions it has never seen better (2.77 against 3.08).
- **To mention in the report:** on regions never seen in training, LASSO (2.38), linear regression (OLS) (2.39) and gradient boosting (2.63) have a lower error than the forest (2.77). The forest is best at the policymaker's task, predicting the next year for regions we know.
- Without last year's youth rate the forest reaches 2.60; without any unemployment figure of the year before, 2.79 (Table 27).

**5.3 Where the model is wrong** (Figure 11, Figure 14, Tables 23 to 26)

- **Direction:** the model predicts 0.72 points too low on average. Youth unemployment fell by 0.87 points a year in the years the model learned from and stopped falling in the test years. Too low is the costly direction: a region in trouble is missed.
- **Fixed threshold against ranking:** 'high need' means the quarter of region-years with the highest actual rate (17.1% or more, 101 region-years). With a fixed line at 17.1% the model finds 68 of them (recall 67%, precision 83%); 'same as last year' finds 79 (recall 78%, precision 79%). Ranked by predicted rate, the model has 81 of them among its 101 highest predictions, 'same as last year' 79.
- **Where errors are large:** Greece (RMSE 5.7) and Romania (4.2); RMSE 3.5 in the poorest third of regions against 1.7 in the richest third.
- **The ten largest errors:** 9 are region-years in which the published rate itself jumped by 3 points or more in one year, and 6 are in regions with a small population: noisy survey figures that no model can follow.
- **Noise:** on rates without the low-reliability mark the gain over 'same as last year' is 0.16 points (not statistically significant); on marked rates 0.96 (statistically significant). Much of what the model adds is smoothing noisy figures.

**5.4 AI adoption and ICT job ads added to the other indicators** (Figure 12, Table 29)

- No measurable improvement: with the two indicators added, the error is lower in 5, unchanged in 1 and higher in 4 of 10 model versions (median change -0.001 points; a statistically significant improvement in 0). The one visible rise, for the decision tree, comes from a change in the tree's settings, not from the two indicators.
- On their own the two indicators predict only weakly (5.1): 6.40 points. Added to the others they change nothing, because the other indicators already hold that information.
- The test is weak, and the report should say so: AI adoption is published by region for only 29% of the rows the models use, exists for two years, and rose from 8% to 13% between them.

**5.5 The 2026 prediction** (Figure 15, Table 34)

- 241 regions have a prediction: mean 12.5%, from 4.7% to 39.1%. Each comes with a margin of -18% to +23% of the predicted rate. The margin was set so that it contains 80% of the 2025 test values; it could not be checked on another year.
- The prediction comes from the preferred model refitted on 2024 and 2025. Fitted on 2024 alone and tested on 2025, it was off by 2.59 points and 0.01 points too low on average; the model fitted on 2016-2023 was off by 2.69 points and 0.78 points too low.
- 30 of the 241 predictions are for regions without a published 2025 rate. They come from the version of the model without last year's youth rate, and neither the prediction nor its margin can be checked against a recent value.
- No prediction for Trier (DEB2), Åland (FI20) and Lubuskie (PL43): Eurostat has published no recent total unemployment rate for them, and we do not make one up from other regions.

**5.6 Recommendations for the policymaker, each with its evidence**

1. **If the forecast is used to pick regions, rank them; do not apply a fixed threshold.** The model's level was 0.72 points too low, so a fixed line misses regions (recall 67%), while its ranking finds 81 of the 101 high-need region-years. Ranking by last year's published rate finds 79, so for picking the top quarter the model adds little; its gain is in the size of the error.
2. **Use the model above all where the published rate is unreliable.** For rates with Eurostat's low-reliability mark it improves on last year's figure by 0.96 points; for the other rates the gain is 0.16 and not significant.
3. **Read every prediction with its margin, and with extra caution where the rate is unreliable.** For rates with the low-reliability mark the margin held 66% of the time instead of 80%. Errors are also larger in poorer regions (3.5 points in the poorest third against 1.7 in the richest), where rates are higher.
4. **Refit the model every year on recent years.** In 2025 the model fitted on 2016-2023 was 0.78 points too low on average, because it had learned from years of falling unemployment; the one fitted on the latest year was 0.01 points too low. The size of the two errors (2.69 and 2.59) does not differ significantly.
5. **Do not use the regional figures on enterprise AI adoption as a funding criterion yet.** They are published by region for only 29% of the rows the models use and add nothing measurable to the prediction; regional figures over more years would be needed to test them properly.

## 6. The figures and how to use them

All figures are PNG files in `outputs/figures/`. Each one has a longer description in `outputs/figures/captions.md`. In the report, give every figure a number, a caption and one sentence on what it shows.

### Figure 1. The youth unemployment rate: distribution and by year

![Figure 1](figures/fig_01_target_distribution.png)

- **What it shows.** Left: how many region-years have which rate. Right: the rates per year as boxplots.
- **What we see.** The rate is skewed to the right: mean 14.7%, median 12.2%, and 13% of region-years above 25%. The median fell from 14.0% in 2016 to 12.1% in 2025, with a rise in the COVID years. Fewer regions have a published rate in 2020 (199 against 230 the year before), so part of that rise is a change in which regions are counted.
- **How to use it.** Report section 3 (descriptive analysis), main text. Deck slide 4. Say that the high values are real and are the cases where an error costs most.

### Figure 2. Map of the youth unemployment rate in 2025

![Figure 2](figures/fig_02_map_youth_unemployment_2025.png)

- **What it shows.** The rate of every region in 2025; hatched regions have no published rate.
- **What we see.** 211 of 244 regions have a published rate. Highest: Ciudad de Ceuta (43%), Ciudad de Melilla (40%) and Mayotte (35%); lowest: Zeeland (3.6%). 30 regions are at 20% or more: 9 in Spain, 6 in Greece, 5 in France and 5 in Italy and the rest elsewhere.
- **How to use it.** Deck slide 2, to show the problem. Report: appendix, or section 1 if there is room.

### Figure 3. Correlations between the indicators and the target

![Figure 3](figures/fig_03_correlation_heatmap.png)

- **What it shows.** How strongly each indicator moves with the youth unemployment rate and with the other indicators.
- **What we see.** Strongest with the target: total unemployment rate (+0.93) and employment rate (-0.83); the digital indicators lie between -0.46 and -0.27. 12 pairs of indicators correlate at 0.80 or more (not counting last year's youth rate), so the indicators overlap strongly.
- **How to use it.** Report appendix; quote the three numbers in section 3. It explains why we do not read single regression coefficients as separate effects.

### Figure 4. AI adoption and ICT job ads against youth unemployment

![Figure 4](figures/fig_04_ai_oja_vs_youth_unemployment.png)

- **What it shows.** Each point is a region in 2025: enterprise AI adoption (left) and the share of online job ads for ICT specialists (right) of the year before, against the youth unemployment rate.
- **What we see.** Both relations are weak (correlation -0.25 and -0.30). Only 63 of 211 regions have their own AI adoption figure; the others repeat the figure of their country, which is why they form vertical lines.
- **How to use it.** Report appendix; optional on deck slide 8. It shows why the AI adoption test is weak.

### Figure 5. Outlier check of every variable

![Figure 5](figures/fig_05_feature_boxplots.png)

- **What it shows.** A boxplot of the target and of every indicator, on one scale; points outside the whiskers (1.5 x IQR) are in orange.
- **What we see.** The target has 120 values above the upper limit of 35.2%. They are real high rates, not errors, so nothing was removed.
- **How to use it.** Report appendix; one sentence in section 3 on how outliers were handled.

### Figure 6. Test error of the five models

![Figure 6](figures/fig_06_stage1_model_comparison.png)

- **What it shows.** The test error (RMSE) of each model in both versions; the vertical line is 'same as last year'.
- **What we see.** 'Same as last year' is off by 2.96 points. 6 of the 10 model versions do better, 1 of them significantly; the best is the random forest with 2.58.
- **How to use it.** Report section 4, main text (or use the results table of 5.2 instead). Deck slide 6.

### Figure 7. Checks of the linear regression

![Figure 7](figures/fig_07_stage1_ols_diagnostics.png)

- **What it shows.** Left: residuals against fitted values. Right: Q-Q plot of the residuals.
- **What we see.** The assumptions are not met: the spread of the residuals is not constant (Breusch-Pagan p < 0.001), the residuals are not normal (Shapiro-Wilk p < 0.001) and consecutive years are correlated (Durbin-Watson 1.45). 13 coefficients have a VIF above 10.
- **How to use it.** Report appendix. One sentence in section 4: the regression is kept for comparison, its standard errors are corrected, and single coefficients are not interpreted.

### Figure 8. The decision tree

![Figure 8](figures/fig_08_stage1_decision_tree.png)

- **What it shows.** The tree of the version without last year's youth rate: each box is a split or a predicted rate.
- **What we see.** The tree is small (max_depth 3, min_samples_leaf 5) and easy to read, but less accurate: test RMSE 3.41 against 2.96 for 'same as last year'.
- **How to use it.** Report appendix; optional on deck slide 5 to explain what a tree does.

### Figure 9. Which indicators the model relies on

![Figure 9](figures/fig_09_stage1_permutation_importance.png)

- **What it shows.** Two panels: the model without (left) and with (right) last year's youth rate. Each bar is how much the test error rises when one indicator is shuffled: the longer the bar, the more the model needs it. The twelve most important indicators are shown.
- **What we see.** Without last year's youth rate, the top three are total unemployment rate 15-74 (+3.19), employment rate 20-64 (+1.00) and country (+0.27). Added up by group (from Table 22, not drawn in the figure): economy and labour market 88%; country and year 5%; demography 3%; education 2%; digital adoption 1%.
- **How to use it.** This figure answers the research question. Deck slide 7; report appendix, or main text if there is room.

### Figure 10. How the prediction reacts to GDP and education

![Figure 10](figures/fig_10_stage1_partial_dependence.png)

- **What it shows.** The average prediction when only GDP per inhabitant (left) or tertiary education (right) changes.
- **What we see.** Both lines are almost flat: the panel shows the average prediction plus and minus the model's typical error of 2.6 points. In the importance ranking GDP per inhabitant is number 24 of 24 and tertiary education number 15.
- **How to use it.** Report appendix. It supports the sentence that income and education add little once the labour-market indicators are known.

### Figure 11. Predicted against actual rates on the test years

![Figure 11](figures/fig_11_stage1_predicted_vs_actual.png)

- **What it shows.** Each point is a region-year of 2024-2025; on the line the prediction is exact, above the line the model predicted too low.
- **What we see.** Typical error 2.58 points; on average 0.72 points too low. Largest errors: Dytiki Makedonia (EL53) 2024 (-15.5), Ionia Nisia (EL62) 2025 (-12.4) and Martinique (FRY2) 2025 (+9.7). The figure labels the points with these region codes.
- **How to use it.** Report section 4, main text, for the discussion of prediction errors. Deck slide 7.

### Figure 12. Does adding AI adoption and ICT job ads help?

![Figure 12](figures/fig_12_stage2_with_vs_without_ai.png)

- **What it shows.** The test error of each model in 2025 without (hollow) and with (filled) the two indicators.
- **What we see.** The markers almost coincide: lower in 5, unchanged in 1, higher in 4 of 10 model versions; median change -0.001 points; a significant improvement in 0. The one visible rise is the decision tree, whose settings changed; it does not use the two indicators.
- **How to use it.** Deck slide 8; report appendix, with one paragraph in section 4.

### Figure 13. How the prediction reacts to AI adoption and ICT job ads

![Figure 13](figures/fig_13_stage2_partial_dependence_ai_oja.png)

- **What it shows.** The average prediction when only AI adoption (left) or the ICT job-ad share (right) changes.
- **What we see.** Both lines are almost flat. In the importance ranking AI adoption is number 20 of 25 and the ICT job-ad share number 8.
- **How to use it.** Report appendix.

### Figure 14. Map of the model's errors

![Figure 14](figures/fig_14_map_stage1_test_residuals.png)

- **What it shows.** Per region, actual minus predicted rate on the test years: red = predicted too low, blue = too high.
- **What we see.** 82 regions were predicted more than 1 point too low and 18 more than 1 point too high; 106 are within 1 point.
- **How to use it.** Report appendix; optional on deck slide 7 instead of Figure 11.

### Figure 15. The 2026 prediction

![Figure 15](figures/fig_15_map_prediction_2026.png)

- **What it shows.** The predicted youth unemployment rate of 2026 per region; hatched regions have no prediction.
- **What we see.** 241 regions, mean 12.5%. Highest: Ciudad de Melilla (39%), Ciudad de Ceuta (38%) and Mayotte (32%). Every figure has a margin of -18% to +23%. 30 predictions are for regions without a published 2025 rate and come from the model without last year's youth rate.
- **How to use it.** This is the output for the policymaker. Report section 5, main text. Deck slide 9.

### Figure 16. Observed 2025, predicted 2026 and the change

![Figure 16](figures/fig_16_maps_observed_2025_predicted_2026.png)

- **What it shows.** Three maps side by side: the first two share a colour scale, the third shows the predicted change.
- **What we see.** The geography barely changes: mean predicted change -0.02 points; 76 regions are predicted to rise by more than 0.5 points and 48 to fall by more than 0.5.
- **How to use it.** Alternative for deck slide 9; report appendix. It is too wide for the main text.


## 7. From this guide to the report and the deck

The brief asks for a report of at most 5 pages (appendix and references do not count) and a deck of at most 10 slides. The lengths below follow the points of the grading rubric.

| Report section | What the brief asks (points) | Length | Where it is in this guide | Figure or table |
|---|---|---|---|---|
| First lines | Title and dataset access link | 3 lines | Below this table | - |
| 1. Data description | Dataset, variables, stakeholder, limitations, biases (3) | 0.75 page, first lines included | Sections 3, 4 and 8; stakeholder below this table | Concise data dictionary |
| 2. Objective and predictive question | Objective, one predictive question, use, cost of errors (3) | 0.5 page | Below this table | - |
| 3. Data preparation and descriptives | Preparation steps, missing values, key descriptives (5) | 1 page | Section 3 (the eight steps), Figures 1 to 5 | Figure 1 |
| 4. Predictive modelling and performance | Three or more models and why, evaluation, errors, preferred model (8) | 1.75 pages | Sections 5.2 to 5.5, Figures 6 to 14 | Results table, Figure 11 |
| 5. Insights, conclusions, recommendations | Results, goal achieved, recommendations, limitations (3) | 1 page | Sections 5.1 (answer and goal), 5.6 and 8 | Figure 15 |
| References and appendix | Existing analyses consulted; everything else | not counted | report_inputs.md, section 7 | The other figures and tables |

**The first lines of the report**

- Title, for example: *Predicting regional youth unemployment in the EU with Eurostat data* (the brief asks for a short title that describes the dataset; it also has to be entered in the course's project list).
- **Dataset access link:** ______________________________ (left blank; to be filled in by the team).
- The data come from the Eurostat open database, https://ec.europa.eu/eurostat/data/database. The exact files we used are in the folder `data/` that goes with the code.

**Objective and predictive question** (section 2 of the report)

- **Objective:** youth employment funding (European Social Fund Plus, Youth Guarantee) should reach the regions where young people have the hardest time finding work.
- **Stakeholder:** regional and national policymakers who allocate that funding and plan training programmes.
- **Research question (our wording):** How do the levels of digital and AI adoption, together with economic and education indicators, predict youth unemployment in European regions?
- **The one focused predictive question** (the brief asks for exactly one): Can a region's youth unemployment rate in year t be predicted from its digital adoption, economic and education indicators observed in year t-1, and does adding enterprise AI adoption and digital labour demand improve that prediction? It is the research question made testable: what is predicted (the rate of year t), from what (the indicators of year t-1) and how the contribution of AI adoption is measured (the same models with and without it).
- **How the prediction is used:** official regional figures arrive after the year has ended; a prediction one year ahead shows where to direct money and training before the official figure exists.
- **Consequences of errors:** predicting too low means a region in trouble is missed; predicting too high moves money away from other regions. This is why we use RMSE, which punishes large misses.

**The deck in ten slides**

| Slide | Content | Figure |
|---|---|---|
| 1 | Title, team, the research question | - |
| 2 | Why it matters: who decides what with the prediction, and what an error costs | Figure 2 |
| 3 | The data: Eurostat, region x year, the target, the groups of indicators | Concise data dictionary |
| 4 | Preparation: from possible rows to used rows, missing values | Figure 1 |
| 5 | Models and evaluation: two baselines, five models, split by time, RMSE | Optional: Figure 8 |
| 6 | Results: 'same as last year' 2.96, best model 2.58 | Figure 6 |
| 7 | What drives the prediction, and where it fails | Figure 9 and Figure 11 (or 14) |
| 8 | AI adoption and ICT job ads: no measurable improvement, and why the test is weak | Figure 12 |
| 9 | The 2026 prediction for 241 regions | Figure 15 (or 16) |
| 10 | Answer to the research question, recommendations, limitations | - |

## 8. Limitations and potential biases

Use four or five of these in the report (sections 1 and 5), each with its number. The first two are biases: they tilt the data in one direction.

- **Bias: regions with low youth unemployment are under-represented.** The rate is a survey estimate, and Eurostat withholds it when it is too small to measure: 292 of 2,440 region-years are missing, mostly regions with low unemployment. The results describe regions with a published rate.
- **Bias: only larger enterprises.** AI adoption is measured for enterprises with 10 or more employees, so the smallest firms are not in the figure.
- **Some figures are not regional.** The internet-use indicators are regional for 77% of the rows and enterprise AI adoption for only 29% of the rows the models use; the rest carry the figure of a larger area or of the whole country.
- **The AI adoption statistic is new.** It exists only since 2023 and it rose fast: from 8% to 13% in one year and to 20% in the next. We can only say that it did not improve this prediction; what it does to young people's jobs would need regional figures over more years.
- **Prediction, not cause.** The models show which indicators help to predict youth unemployment, not what raises or lowers it. The indicators overlap, so a group that adds nothing to the prediction is not thereby unimportant.
- **The 2026 figures are estimates.** Each has a margin of -18% to +23%; neighbouring regions on the map often differ by less. 3 regions have no prediction because Eurostat publishes no recent unemployment rate for them.
- **The model was chosen on the test years**, so its test error is slightly optimistic; the validation year picks the same model.
- **Region borders changed.** 24 regions were renamed or split over the years; for a split region the indicators of earlier years are those of the old, larger region.
- **Online job ads** cover only jobs advertised online and over-represent some sectors and countries; Eurostat labels that table as experimental.
- **Junior positions** (our side interest) could not be studied: Eurostat publishes no figures on junior or entry-level vacancies by region. The closest official measure is the share of online job ads for ICT specialists, which we use.

## 9. Words used in the figures and in the methods

The figures and tables use a few technical words. This is what they mean:

- **NUTS 2:** the EU's standard regions, such as a Dutch province. **PPS:** euros corrected for price differences between countries. **ICT:** information and communication technology. **t and t-1:** the year of the rate and the year before.
- **RMSE:** the typical size of the error in percentage points; large misses count more. **MAE:** the average miss. **R squared:** the share of the differences between regions that the model explains.
- **Persistence (baseline):** 'same as last year'. A model is only worth using if it beats it.
- **Structural specification:** the model sees only the indicators of the year before. **Autoregressive specification:** the same, plus last year's youth unemployment rate.
- **Split by time:** we predict the future, so the test years come after the training years.
- **Random forest:** the average of many decision trees, each grown on a random part of the data, which makes it more stable than a single tree.
- **GroupKFold (unseen regions):** cross-validation in which all years of a region stay together, so the model is tested on regions it has never seen.
- **Statistically significant (bootstrap interval):** we redrew the test regions 2,000 times at random and recomputed both errors each time; a gain is significant if the model wins in at least 97.5% of the redraws.
- **Permutation importance (Figure 9):** shuffle one indicator and see how much worse the model gets.
- **High need:** the quarter of region-years with the highest actual rate (17.1% or more). **Recall:** the share of those the model finds. **Precision:** the share of the model's picks that are right.

The full list of methods is in section 7 of [report_inputs.md](report_inputs.md), with the list of existing analyses that the brief requires us to disclose.

## 10. Checklist before submitting

- [ ] Dataset access link in the first lines of the report.
- [ ] Project title entered in the course's project list.
- [ ] Report at most 5 pages without appendix and references; deck at most 10 slides.
- [ ] All six parts of the brief have their own heading or paragraph.
- [ ] Every figure and table in the main text has a number, a caption and one sentence on what it shows.
- [ ] Existing analyses consulted are listed.
- [ ] Numbers copied from this guide or from report_inputs.md, not retyped from a figure.
- [ ] The code folder is handed in with its folder `data/`.
