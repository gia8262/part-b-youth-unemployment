| specification   | model         | feature                           | label                                           | group          |   rmse_increase |   rmse_increase_sd |   rank |
|:----------------|:--------------|:----------------------------------|:------------------------------------------------|:---------------|----------------:|-------------------:|-------:|
| structural      | Random forest | unemp_rate_15_74_lag1             | Total unemployment rate 15-74                   | economic       |           3.212 |              0.109 |      1 |
| structural      | Random forest | employment_rate_20_64_lag1        | Employment rate 20-64                           | economic       |           1.006 |              0.057 |      2 |
| structural      | Random forest | country                           | Country                                         | context        |           0.245 |              0.034 |      3 |
| structural      | Random forest | log_population_total_lag1         | Population (log)                                | demographic    |           0.068 |              0.016 |      4 |
| structural      | Random forest | adult_learning_25_64_lag1         | Adult learning participation 25-64              | education      |           0.056 |              0.008 |      5 |
| structural      | Random forest | log_population_density_lag1       | Population density (log)                        | demographic    |           0.056 |              0.016 |      6 |
| structural      | Random forest | youth_population_share_lag1       | Population share aged 15-29                     | demographic    |           0.033 |              0.014 |      7 |
| structural      | Random forest | rd_expenditure_pct_gdp_lag1       | R&D expenditure (% of GDP)                      | economic       |           0.031 |              0.006 |      8 |
| structural      | Random forest | social_network_use_lag1           | Social network users                            | digital        |           0.028 |              0.008 |      9 |
| structural      | Random forest | early_leavers_18_24_lag1          | Early leavers from education 18-24              | education      |           0.021 |              0.011 |     10 |
| structural      | Random forest | online_purchase_12m_lag1          | Online shoppers, last 12 months                 | digital        |           0.015 |              0.010 |     11 |
| structural      | Random forest | tertiary_attainment_25_64_lag1    | Tertiary attainment 25-64                       | education      |           0.012 |              0.005 |     12 |
| structural      | Random forest | emp_share_knowledge_services_lag1 | Employment share: knowledge-intensive services  | economic       |           0.012 |              0.004 |     13 |
| structural      | Random forest | emp_share_industry_lag1           | Employment share: industry                      | economic       |           0.009 |              0.008 |     14 |
| structural      | Random forest | internet_use_last_3m_lag1         | Internet users, last 3 months                   | digital        |           0.007 |              0.002 |     15 |
| structural      | Random forest | emp_share_high_tech_lag1          | Employment share: high-tech sectors             | economic       |           0.006 |              0.013 |     16 |
| structural      | Random forest | emp_share_info_comm_lag1          | Employment share: information and communication | economic       |           0.005 |              0.003 |     17 |
| structural      | Random forest | internet_daily_use_lag1           | Daily internet users                            | digital        |           0.003 |              0.002 |     18 |
| structural      | Random forest | hh_internet_access_lag1           | Households with internet access                 | digital        |           0.002 |              0.003 |     19 |
| structural      | Random forest | internet_banking_lag1             | Internet banking users                          | digital        |           0.000 |              0.005 |     20 |
| structural      | Random forest | covid_flag                        | COVID year (2020-2021)                          | context        |           0.000 |              0.000 |     21 |
| structural      | Random forest | year                              | Year                                            | context        |           0.000 |              0.000 |     22 |
| structural      | Random forest | tertiary_attainment_25_34_lag1    | Tertiary attainment 25-34                       | education      |          -0.001 |              0.004 |     23 |
| structural      | Random forest | log_gdp_pps_per_inhabitant_lag1   | GDP per inhabitant (log PPS)                    | economic       |          -0.007 |              0.013 |     24 |
| autoregressive  | Random forest | youth_unemp_rate_15_29_lag1       | Youth unemployment rate 15-29 (t-1)             | autoregressive |           2.007 |              0.098 |      1 |
| autoregressive  | Random forest | unemp_rate_15_74_lag1             | Total unemployment rate 15-74                   | economic       |           1.123 |              0.054 |      2 |
| autoregressive  | Random forest | employment_rate_20_64_lag1        | Employment rate 20-64                           | economic       |           0.377 |              0.038 |      3 |
| autoregressive  | Random forest | country                           | Country                                         | context        |           0.071 |              0.019 |      4 |
| autoregressive  | Random forest | log_population_total_lag1         | Population (log)                                | demographic    |           0.047 |              0.013 |      5 |
| autoregressive  | Random forest | adult_learning_25_64_lag1         | Adult learning participation 25-64              | education      |           0.028 |              0.005 |      6 |
| autoregressive  | Random forest | log_population_density_lag1       | Population density (log)                        | demographic    |           0.026 |              0.016 |      7 |
| autoregressive  | Random forest | early_leavers_18_24_lag1          | Early leavers from education 18-24              | education      |           0.021 |              0.008 |      8 |
| autoregressive  | Random forest | rd_expenditure_pct_gdp_lag1       | R&D expenditure (% of GDP)                      | economic       |           0.016 |              0.006 |      9 |
| autoregressive  | Random forest | social_network_use_lag1           | Social network users                            | digital        |           0.013 |              0.004 |     10 |
| autoregressive  | Random forest | emp_share_industry_lag1           | Employment share: industry                      | economic       |           0.008 |              0.007 |     11 |
| autoregressive  | Random forest | online_purchase_12m_lag1          | Online shoppers, last 12 months                 | digital        |           0.008 |              0.010 |     12 |
| autoregressive  | Random forest | youth_population_share_lag1       | Population share aged 15-29                     | demographic    |           0.007 |              0.008 |     13 |
| autoregressive  | Random forest | tertiary_attainment_25_64_lag1    | Tertiary attainment 25-64                       | education      |           0.006 |              0.004 |     14 |
| autoregressive  | Random forest | emp_share_knowledge_services_lag1 | Employment share: knowledge-intensive services  | economic       |           0.005 |              0.003 |     15 |
| autoregressive  | Random forest | hh_internet_access_lag1           | Households with internet access                 | digital        |           0.003 |              0.002 |     16 |
| autoregressive  | Random forest | internet_use_last_3m_lag1         | Internet users, last 3 months                   | digital        |           0.002 |              0.001 |     17 |
| autoregressive  | Random forest | tertiary_attainment_25_34_lag1    | Tertiary attainment 25-34                       | education      |           0.001 |              0.003 |     18 |
| autoregressive  | Random forest | internet_daily_use_lag1           | Daily internet users                            | digital        |           0.001 |              0.001 |     19 |
| autoregressive  | Random forest | covid_flag                        | COVID year (2020-2021)                          | context        |           0.000 |              0.000 |     20 |
| autoregressive  | Random forest | year                              | Year                                            | context        |           0.000 |              0.000 |     21 |
| autoregressive  | Random forest | emp_share_info_comm_lag1          | Employment share: information and communication | economic       |          -0.002 |              0.003 |     22 |
| autoregressive  | Random forest | internet_banking_lag1             | Internet banking users                          | digital        |          -0.004 |              0.004 |     23 |
| autoregressive  | Random forest | emp_share_high_tech_lag1          | Employment share: high-tech sectors             | economic       |          -0.005 |              0.010 |     24 |
| autoregressive  | Random forest | log_gdp_pps_per_inhabitant_lag1   | GDP per inhabitant (log PPS)                    | economic       |          -0.020 |              0.011 |     25 |
