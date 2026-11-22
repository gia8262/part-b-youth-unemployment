| specification   | model         | feature                           | label                                           | group                |   rmse_increase |   rmse_increase_sd |   rank |
|:----------------|:--------------|:----------------------------------|:------------------------------------------------|:---------------------|----------------:|-------------------:|-------:|
| structural      | Random forest | unemp_rate_15_74_lag1             | Total unemployment rate 15-74                   | economic             |           3.760 |              0.247 |      1 |
| structural      | Random forest | employment_rate_20_64_lag1        | Employment rate 20-64                           | economic             |           1.030 |              0.122 |      2 |
| structural      | Random forest | emp_share_knowledge_services_lag1 | Employment share: knowledge-intensive services  | economic             |           0.085 |              0.030 |      3 |
| structural      | Random forest | log_gdp_pps_per_inhabitant_lag1   | GDP per inhabitant (log PPS)                    | economic             |           0.059 |              0.018 |      4 |
| structural      | Random forest | log_population_total_lag1         | Population (log)                                | demographic          |           0.056 |              0.014 |      5 |
| structural      | Random forest | emp_share_industry_lag1           | Employment share: industry                      | economic             |           0.048 |              0.027 |      6 |
| structural      | Random forest | early_leavers_18_24_lag1          | Early leavers from education 18-24              | education            |           0.039 |              0.020 |      7 |
| structural      | Random forest | oja_ict_specialist_share_lag1     | ICT-specialist share of online job ads          | AI and labour demand |           0.035 |              0.010 |      8 |
| structural      | Random forest | log_population_density_lag1       | Population density (log)                        | demographic          |           0.034 |              0.008 |      9 |
| structural      | Random forest | country                           | Country                                         | context              |           0.029 |              0.006 |     10 |
| structural      | Random forest | adult_learning_25_64_lag1         | Adult learning participation 25-64              | education            |           0.017 |              0.009 |     11 |
| structural      | Random forest | youth_population_share_lag1       | Population share aged 15-29                     | demographic          |           0.013 |              0.006 |     12 |
| structural      | Random forest | ai_granularity_lag1               | Territorial level of the AI figure              | context              |           0.011 |              0.004 |     13 |
| structural      | Random forest | online_purchase_12m_lag1          | Online shoppers, last 12 months                 | digital              |           0.010 |              0.012 |     14 |
| structural      | Random forest | social_network_use_lag1           | Social network users                            | digital              |           0.009 |              0.013 |     15 |
| structural      | Random forest | emp_share_info_comm_lag1          | Employment share: information and communication | economic             |           0.006 |              0.003 |     16 |
| structural      | Random forest | emp_share_high_tech_lag1          | Employment share: high-tech sectors             | economic             |           0.005 |              0.015 |     17 |
| structural      | Random forest | internet_banking_lag1             | Internet banking users                          | digital              |           0.003 |              0.004 |     18 |
| structural      | Random forest | rd_expenditure_pct_gdp_lag1       | R&D expenditure (% of GDP)                      | economic             |           0.003 |              0.017 |     19 |
| structural      | Random forest | ai_ent_share_lag1                 | Enterprises using AI                            | AI and labour demand |           0.002 |              0.007 |     20 |
| structural      | Random forest | tertiary_attainment_25_34_lag1    | Tertiary attainment 25-34                       | education            |           0.000 |              0.006 |     21 |
| structural      | Random forest | tertiary_attainment_25_64_lag1    | Tertiary attainment 25-64                       | education            |           0.000 |              0.006 |     22 |
| structural      | Random forest | hh_internet_access_lag1           | Households with internet access                 | digital              |          -0.003 |              0.007 |     23 |
| structural      | Random forest | internet_use_last_3m_lag1         | Internet users, last 3 months                   | digital              |          -0.004 |              0.004 |     24 |
| structural      | Random forest | internet_daily_use_lag1           | Daily internet users                            | digital              |          -0.013 |              0.007 |     25 |
| autoregressive  | Random forest | youth_unemp_rate_15_29_lag1       | Youth unemployment rate 15-29 (t-1)             | autoregressive       |           2.237 |              0.169 |      1 |
| autoregressive  | Random forest | unemp_rate_15_74_lag1             | Total unemployment rate 15-74                   | economic             |           1.723 |              0.166 |      2 |
| autoregressive  | Random forest | employment_rate_20_64_lag1        | Employment rate 20-64                           | economic             |           0.409 |              0.071 |      3 |
| autoregressive  | Random forest | emp_share_knowledge_services_lag1 | Employment share: knowledge-intensive services  | economic             |           0.110 |              0.039 |      4 |
| autoregressive  | Random forest | log_population_total_lag1         | Population (log)                                | demographic          |           0.054 |              0.015 |      5 |
| autoregressive  | Random forest | early_leavers_18_24_lag1          | Early leavers from education 18-24              | education            |           0.034 |              0.018 |      6 |
| autoregressive  | Random forest | emp_share_industry_lag1           | Employment share: industry                      | economic             |           0.026 |              0.020 |      7 |
| autoregressive  | Random forest | log_gdp_pps_per_inhabitant_lag1   | GDP per inhabitant (log PPS)                    | economic             |           0.023 |              0.009 |      8 |
| autoregressive  | Random forest | oja_ict_specialist_share_lag1     | ICT-specialist share of online job ads          | AI and labour demand |           0.015 |              0.008 |      9 |
| autoregressive  | Random forest | log_population_density_lag1       | Population density (log)                        | demographic          |           0.014 |              0.005 |     10 |
| autoregressive  | Random forest | country                           | Country                                         | context              |           0.008 |              0.004 |     11 |
| autoregressive  | Random forest | emp_share_info_comm_lag1          | Employment share: information and communication | economic             |           0.006 |              0.004 |     12 |
| autoregressive  | Random forest | youth_population_share_lag1       | Population share aged 15-29                     | demographic          |           0.005 |              0.005 |     13 |
| autoregressive  | Random forest | hh_internet_access_lag1           | Households with internet access                 | digital              |           0.003 |              0.004 |     14 |
| autoregressive  | Random forest | internet_banking_lag1             | Internet banking users                          | digital              |           0.002 |              0.003 |     15 |
| autoregressive  | Random forest | ai_granularity_lag1               | Territorial level of the AI figure              | context              |           0.002 |              0.002 |     16 |
| autoregressive  | Random forest | adult_learning_25_64_lag1         | Adult learning participation 25-64              | education            |           0.002 |              0.004 |     17 |
| autoregressive  | Random forest | ai_ent_share_lag1                 | Enterprises using AI                            | AI and labour demand |           0.001 |              0.005 |     18 |
| autoregressive  | Random forest | social_network_use_lag1           | Social network users                            | digital              |           0.001 |              0.005 |     19 |
| autoregressive  | Random forest | tertiary_attainment_25_34_lag1    | Tertiary attainment 25-34                       | education            |          -0.000 |              0.004 |     20 |
| autoregressive  | Random forest | internet_use_last_3m_lag1         | Internet users, last 3 months                   | digital              |          -0.001 |              0.004 |     21 |
| autoregressive  | Random forest | emp_share_high_tech_lag1          | Employment share: high-tech sectors             | economic             |          -0.003 |              0.008 |     22 |
| autoregressive  | Random forest | tertiary_attainment_25_64_lag1    | Tertiary attainment 25-64                       | education            |          -0.005 |              0.004 |     23 |
| autoregressive  | Random forest | online_purchase_12m_lag1          | Online shoppers, last 12 months                 | digital              |          -0.005 |              0.008 |     24 |
| autoregressive  | Random forest | rd_expenditure_pct_gdp_lag1       | R&D expenditure (% of GDP)                      | economic             |          -0.006 |              0.019 |     25 |
| autoregressive  | Random forest | internet_daily_use_lag1           | Daily internet users                            | digital              |          -0.008 |              0.008 |     26 |
