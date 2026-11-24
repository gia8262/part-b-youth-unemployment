| specification   | model         | feature                           | label                                           | group                |   rmse_increase |   rmse_increase_sd |   rank |
|:----------------|:--------------|:----------------------------------|:------------------------------------------------|:---------------------|----------------:|-------------------:|-------:|
| structural      | Random forest | unemp_rate_15_74_lag1             | Total unemployment rate 15-74                   | economic             |           3.773 |              0.247 |      1 |
| structural      | Random forest | employment_rate_20_64_lag1        | Employment rate 20-64                           | economic             |           1.024 |              0.120 |      2 |
| structural      | Random forest | emp_share_knowledge_services_lag1 | Employment share: knowledge-intensive services  | economic             |           0.082 |              0.030 |      3 |
| structural      | Random forest | log_population_total_lag1         | Population (log)                                | demographic          |           0.075 |              0.015 |      4 |
| structural      | Random forest | log_gdp_pps_per_inhabitant_lag1   | GDP per inhabitant (log PPS)                    | economic             |           0.059 |              0.017 |      5 |
| structural      | Random forest | early_leavers_18_24_lag1          | Early leavers from education 18-24              | education            |           0.049 |              0.021 |      6 |
| structural      | Random forest | log_population_density_lag1       | Population density (log)                        | demographic          |           0.037 |              0.008 |      7 |
| structural      | Random forest | oja_ict_specialist_share_lag1     | ICT-specialist share of online job ads          | AI and labour demand |           0.037 |              0.010 |      8 |
| structural      | Random forest | emp_share_industry_lag1           | Employment share: industry                      | economic             |           0.035 |              0.022 |      9 |
| structural      | Random forest | country                           | Country                                         | context              |           0.033 |              0.008 |     10 |
| structural      | Random forest | adult_learning_25_64_lag1         | Adult learning participation 25-64              | education            |           0.016 |              0.009 |     11 |
| structural      | Random forest | online_purchase_12m_lag1          | Online shoppers, last 12 months                 | digital              |           0.011 |              0.013 |     12 |
| structural      | Random forest | social_network_use_lag1           | Social network users                            | digital              |           0.011 |              0.011 |     13 |
| structural      | Random forest | youth_population_share_lag1       | Population share aged 15-29                     | demographic          |           0.011 |              0.004 |     14 |
| structural      | Random forest | ai_granularity_lag1               | Territorial level of the AI figure              | context              |           0.006 |              0.003 |     15 |
| structural      | Random forest | rd_expenditure_pct_gdp_lag1       | R&D expenditure (% of GDP)                      | economic             |           0.006 |              0.013 |     16 |
| structural      | Random forest | emp_share_high_tech_lag1          | Employment share: high-tech sectors             | economic             |           0.004 |              0.015 |     17 |
| structural      | Random forest | emp_share_info_comm_lag1          | Employment share: information and communication | economic             |           0.004 |              0.002 |     18 |
| structural      | Random forest | internet_banking_lag1             | Internet banking users                          | digital              |           0.003 |              0.003 |     19 |
| structural      | Random forest | tertiary_attainment_25_64_lag1    | Tertiary attainment 25-64                       | education            |           0.001 |              0.005 |     20 |
| structural      | Random forest | ai_ent_share_lag1                 | Enterprises using AI                            | AI and labour demand |           0.001 |              0.006 |     21 |
| structural      | Random forest | tertiary_attainment_25_34_lag1    | Tertiary attainment 25-34                       | education            |          -0.001 |              0.005 |     22 |
| structural      | Random forest | hh_internet_access_lag1           | Households with internet access                 | digital              |          -0.002 |              0.005 |     23 |
| structural      | Random forest | internet_use_last_3m_lag1         | Internet users, last 3 months                   | digital              |          -0.003 |              0.005 |     24 |
| structural      | Random forest | internet_daily_use_lag1           | Daily internet users                            | digital              |          -0.014 |              0.008 |     25 |
| autoregressive  | Random forest | youth_unemp_rate_15_29_lag1       | Youth unemployment rate 15-29 (t-1)             | autoregressive       |           1.700 |              0.139 |      1 |
| autoregressive  | Random forest | unemp_rate_15_74_lag1             | Total unemployment rate 15-74                   | economic             |           1.490 |              0.143 |      2 |
| autoregressive  | Random forest | employment_rate_20_64_lag1        | Employment rate 20-64                           | economic             |           0.578 |              0.087 |      3 |
| autoregressive  | Random forest | log_gdp_pps_per_inhabitant_lag1   | GDP per inhabitant (log PPS)                    | economic             |           0.068 |              0.027 |      4 |
| autoregressive  | Random forest | emp_share_knowledge_services_lag1 | Employment share: knowledge-intensive services  | economic             |           0.065 |              0.025 |      5 |
| autoregressive  | Random forest | log_population_total_lag1         | Population (log)                                | demographic          |           0.063 |              0.014 |      6 |
| autoregressive  | Random forest | early_leavers_18_24_lag1          | Early leavers from education 18-24              | education            |           0.052 |              0.018 |      7 |
| autoregressive  | Random forest | log_population_density_lag1       | Population density (log)                        | demographic          |           0.035 |              0.007 |      8 |
| autoregressive  | Random forest | emp_share_industry_lag1           | Employment share: industry                      | economic             |           0.027 |              0.022 |      9 |
| autoregressive  | Random forest | country                           | Country                                         | context              |           0.021 |              0.007 |     10 |
| autoregressive  | Random forest | oja_ict_specialist_share_lag1     | ICT-specialist share of online job ads          | AI and labour demand |           0.015 |              0.007 |     11 |
| autoregressive  | Random forest | online_purchase_12m_lag1          | Online shoppers, last 12 months                 | digital              |           0.014 |              0.018 |     12 |
| autoregressive  | Random forest | youth_population_share_lag1       | Population share aged 15-29                     | demographic          |           0.010 |              0.006 |     13 |
| autoregressive  | Random forest | adult_learning_25_64_lag1         | Adult learning participation 25-64              | education            |           0.006 |              0.006 |     14 |
| autoregressive  | Random forest | emp_share_info_comm_lag1          | Employment share: information and communication | economic             |           0.005 |              0.003 |     15 |
| autoregressive  | Random forest | social_network_use_lag1           | Social network users                            | digital              |           0.004 |              0.009 |     16 |
| autoregressive  | Random forest | rd_expenditure_pct_gdp_lag1       | R&D expenditure (% of GDP)                      | economic             |           0.002 |              0.016 |     17 |
| autoregressive  | Random forest | ai_granularity_lag1               | Territorial level of the AI figure              | context              |           0.001 |              0.001 |     18 |
| autoregressive  | Random forest | tertiary_attainment_25_34_lag1    | Tertiary attainment 25-34                       | education            |           0.000 |              0.005 |     19 |
| autoregressive  | Random forest | hh_internet_access_lag1           | Households with internet access                 | digital              |           0.000 |              0.005 |     20 |
| autoregressive  | Random forest | ai_ent_share_lag1                 | Enterprises using AI                            | AI and labour demand |          -0.001 |              0.004 |     21 |
| autoregressive  | Random forest | tertiary_attainment_25_64_lag1    | Tertiary attainment 25-64                       | education            |          -0.001 |              0.006 |     22 |
| autoregressive  | Random forest | internet_use_last_3m_lag1         | Internet users, last 3 months                   | digital              |          -0.002 |              0.006 |     23 |
| autoregressive  | Random forest | internet_banking_lag1             | Internet banking users                          | digital              |          -0.002 |              0.002 |     24 |
| autoregressive  | Random forest | emp_share_high_tech_lag1          | Employment share: high-tech sectors             | economic             |          -0.006 |              0.020 |     25 |
| autoregressive  | Random forest | internet_daily_use_lag1           | Daily internet users                            | digital              |          -0.008 |              0.011 |     26 |
