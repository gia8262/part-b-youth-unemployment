| specification   | model         | feature                           | label                                           | group          |   rmse_increase |   rmse_increase_sd |   rank |
|:----------------|:--------------|:----------------------------------|:------------------------------------------------|:---------------|----------------:|-------------------:|-------:|
| structural      | Random forest | unemp_rate_15_74_lag1             | Total unemployment rate 15-74                   | economic       |           3.210 |              0.109 |      1 |
| structural      | Random forest | employment_rate_20_64_lag1        | Employment rate 20-64                           | economic       |           0.992 |              0.056 |      2 |
| structural      | Random forest | country                           | Country                                         | context        |           0.258 |              0.036 |      3 |
| structural      | Random forest | log_population_total_lag1         | Population (log)                                | demographic    |           0.074 |              0.017 |      4 |
| structural      | Random forest | adult_learning_25_64_lag1         | Adult learning participation 25-64              | education      |           0.064 |              0.009 |      5 |
| structural      | Random forest | log_population_density_lag1       | Population density (log)                        | demographic    |           0.056 |              0.016 |      6 |
| structural      | Random forest | social_network_use_lag1           | Social network users                            | digital        |           0.034 |              0.008 |      7 |
| structural      | Random forest | youth_population_share_lag1       | Population share aged 15-29                     | demographic    |           0.031 |              0.013 |      8 |
| structural      | Random forest | online_purchase_12m_lag1          | Online shoppers, last 12 months                 | digital        |           0.026 |              0.011 |      9 |
| structural      | Random forest | early_leavers_18_24_lag1          | Early leavers from education 18-24              | education      |           0.023 |              0.012 |     10 |
| structural      | Random forest | emp_share_industry_lag1           | Employment share: industry                      | economic       |           0.013 |              0.008 |     11 |
| structural      | Random forest | rd_expenditure_pct_gdp_lag1       | R&D expenditure (% of GDP)                      | economic       |           0.011 |              0.005 |     12 |
| structural      | Random forest | tertiary_attainment_25_64_lag1    | Tertiary attainment 25-64                       | education      |           0.010 |              0.005 |     13 |
| structural      | Random forest | emp_share_high_tech_lag1          | Employment share: high-tech sectors             | economic       |           0.008 |              0.013 |     14 |
| structural      | Random forest | emp_share_knowledge_services_lag1 | Employment share: knowledge-intensive services  | economic       |           0.008 |              0.004 |     15 |
| structural      | Random forest | internet_use_last_3m_lag1         | Internet users, last 3 months                   | digital        |           0.007 |              0.002 |     16 |
| structural      | Random forest | internet_banking_lag1             | Internet banking users                          | digital        |           0.003 |              0.006 |     17 |
| structural      | Random forest | emp_share_info_comm_lag1          | Employment share: information and communication | economic       |           0.003 |              0.003 |     18 |
| structural      | Random forest | internet_daily_use_lag1           | Daily internet users                            | digital        |           0.002 |              0.002 |     19 |
| structural      | Random forest | tertiary_attainment_25_34_lag1    | Tertiary attainment 25-34                       | education      |           0.001 |              0.005 |     20 |
| structural      | Random forest | hh_internet_access_lag1           | Households with internet access                 | digital        |           0.001 |              0.003 |     21 |
| structural      | Random forest | covid_flag                        | COVID year (2020-2021)                          | context        |           0.000 |              0.000 |     22 |
| structural      | Random forest | year                              | Year                                            | context        |           0.000 |              0.000 |     23 |
| structural      | Random forest | log_gdp_pps_per_inhabitant_lag1   | GDP per inhabitant (log PPS)                    | economic       |          -0.011 |              0.014 |     24 |
| autoregressive  | Random forest | youth_unemp_rate_15_29_lag1       | Youth unemployment rate 15-29 (t-1)             | autoregressive |           2.001 |              0.099 |      1 |
| autoregressive  | Random forest | unemp_rate_15_74_lag1             | Total unemployment rate 15-74                   | economic       |           1.142 |              0.056 |      2 |
| autoregressive  | Random forest | employment_rate_20_64_lag1        | Employment rate 20-64                           | economic       |           0.370 |              0.039 |      3 |
| autoregressive  | Random forest | country                           | Country                                         | context        |           0.067 |              0.019 |      4 |
| autoregressive  | Random forest | log_population_total_lag1         | Population (log)                                | demographic    |           0.048 |              0.013 |      5 |
| autoregressive  | Random forest | adult_learning_25_64_lag1         | Adult learning participation 25-64              | education      |           0.027 |              0.004 |      6 |
| autoregressive  | Random forest | log_population_density_lag1       | Population density (log)                        | demographic    |           0.025 |              0.016 |      7 |
| autoregressive  | Random forest | social_network_use_lag1           | Social network users                            | digital        |           0.016 |              0.004 |      8 |
| autoregressive  | Random forest | early_leavers_18_24_lag1          | Early leavers from education 18-24              | education      |           0.015 |              0.008 |      9 |
| autoregressive  | Random forest | online_purchase_12m_lag1          | Online shoppers, last 12 months                 | digital        |           0.007 |              0.009 |     10 |
| autoregressive  | Random forest | tertiary_attainment_25_64_lag1    | Tertiary attainment 25-64                       | education      |           0.006 |              0.004 |     11 |
| autoregressive  | Random forest | emp_share_knowledge_services_lag1 | Employment share: knowledge-intensive services  | economic       |           0.004 |              0.003 |     12 |
| autoregressive  | Random forest | rd_expenditure_pct_gdp_lag1       | R&D expenditure (% of GDP)                      | economic       |           0.004 |              0.004 |     13 |
| autoregressive  | Random forest | emp_share_industry_lag1           | Employment share: industry                      | economic       |           0.004 |              0.007 |     14 |
| autoregressive  | Random forest | internet_use_last_3m_lag1         | Internet users, last 3 months                   | digital        |           0.003 |              0.001 |     15 |
| autoregressive  | Random forest | youth_population_share_lag1       | Population share aged 15-29                     | demographic    |           0.002 |              0.007 |     16 |
| autoregressive  | Random forest | hh_internet_access_lag1           | Households with internet access                 | digital        |           0.002 |              0.002 |     17 |
| autoregressive  | Random forest | tertiary_attainment_25_34_lag1    | Tertiary attainment 25-34                       | education      |           0.000 |              0.003 |     18 |
| autoregressive  | Random forest | covid_flag                        | COVID year (2020-2021)                          | context        |           0.000 |              0.000 |     19 |
| autoregressive  | Random forest | year                              | Year                                            | context        |           0.000 |              0.000 |     20 |
| autoregressive  | Random forest | internet_daily_use_lag1           | Daily internet users                            | digital        |          -0.000 |              0.001 |     21 |
| autoregressive  | Random forest | emp_share_info_comm_lag1          | Employment share: information and communication | economic       |          -0.003 |              0.003 |     22 |
| autoregressive  | Random forest | internet_banking_lag1             | Internet banking users                          | digital        |          -0.004 |              0.005 |     23 |
| autoregressive  | Random forest | emp_share_high_tech_lag1          | Employment share: high-tech sectors             | economic       |          -0.007 |              0.010 |     24 |
| autoregressive  | Random forest | log_gdp_pps_per_inhabitant_lag1   | GDP per inhabitant (log PPS)                    | economic       |          -0.023 |              0.011 |     25 |
