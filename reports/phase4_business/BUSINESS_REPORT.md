# TriageAI - business threshold analysis (validation only)

Generated 2026-12-05 by `scripts/make_business_report.py` from `reports/phase4_business/*.csv`. Model, calibration, data, groups and the 0.90 near-duplicate threshold are unchanged. The test set was not read.

> **Decision update:** after this analysis the project owner chose threshold **0.65** (`docs/phase4_protocol_addendum_v3.md`, taken before the test set was evaluated). The analysis and the recommendation below are kept unchanged as the record of what was advised at the time.

## 0. What was found and what is missing
* Found: frozen model `LogReg balanced C=300 + temperature scaling` (`artifacts/final_model.joblib`), `config/routing_config.json` (threshold 0.78, `test_metrics = null`), `docs/phase4_protocol.md`, validation split, `similarity_to_train_val_test.csv`, Phase 4 reports. The Phase 4 numbers were reproduced exactly (0.78: 199 auto-routed / 4 wrong on all validation; 91 / 4 on the realistic slice). No test lock file exists: the test set has not been evaluated.
* Not available (so assumed, not invented): the company's real ticket volume, its mix of familiar versus new tickets, its real labour cost and its real cost of a wrong route. All dollar figures below use the scenario assumptions you gave and are labelled as assumptions.
* The similarity file also holds test rows (text-only similarity computed in Phase 1); they were filtered out and not used.

## 1. Direct answers

* **Are most tickets similar?** 56.5% of validation tickets have a train ticket with cosine >= 0.50, so a small majority; but only 30.2% are very close (0.70-0.90). New tickets (< 0.50) are still 43.4%. Ranges: < 0.50 = 43.4% (1064), 0.50-0.70 = 26.3% (645), 0.70-0.90 = 30.2% (741).
* **Is confidence higher on similar tickets?** Only slightly: mean 0.412 / 0.444 / 0.554 (new / 0.50-0.70 / 0.70-0.90), although accuracy is 0.441 / 0.781 / 0.961. The calibration (strict groups) describes new-ticket reliability, so the model is **under-confident on familiar tickets**.
* **Are high-confidence tickets really correct?** At confidence >= 0.78: 195 correct, 4 wrong (98.0% accuracy; versus 66.2% below 0.78). All 4 errors are on new tickets: 0 errors among the 108 similar tickets above 0.78 (small samples, wide intervals).
* **How many tickets can be auto-routed?** (all validation) 0.78: 199 (8.1%, error 2.0%); 0.75: 218 (8.9%, error 3.2%); 0.70: 279 (11.4%, error 3.6%); 0.65: 376 (15.3%, error 4.3%); 0.60: 514 (21.0%, error 5.5%); 0.55: 663 (27.1%, error 7.1%); 0.50: 871 (35.5%, error 8.3%).
* **Is 0.78 too conservative?** For familiar tickets yes: 664 of the 741 tickets in the 0.70-0.90 range go to human review although accuracy below the threshold is 95.6%. For new tickets no: error already rises from 4.4% at 0.78 to 8.7% at 0.70 and 10.7% at 0.65. A single threshold cannot tell the two groups apart, because their confidences overlap.
* **Expected cost of errors and value:** section 4 (assumption-based). Under the stated assumptions the value is small and almost flat between 0.78 and 0.60; it is not statistically distinguishable between 0.78, 0.70 and 0.65.
* **Which threshold would I choose as the owner?** See section 6: keep **0.78** as the launch threshold, with a measured path to 0.70.
* **What risk do I take for more coverage?** Section 6.

## 2. Part A - similarity distribution and confidence

| similarity range | tickets | pct_of_validation | accuracy | mean_conf | median_conf | std_conf | tickets_conf_ge_078 | pct_conf_ge_078 | correct_among_ge_078 | wrong_among_ge_078 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2450 | 100.000 | 0.688 | 0.464 | 0.424 | 0.199 | 199 | 8.122 | 195 | 4 |
| <0.50 | 1064 | 43.400 | 0.441 | 0.412 | 0.344 | 0.205 | 91 | 8.553 | 87 | 4 |
| 0.50-0.70 | 645 | 26.300 | 0.781 | 0.444 | 0.416 | 0.173 | 31 | 4.806 | 31 | 0 |
| 0.70-0.90 | 741 | 30.200 | 0.961 | 0.554 | 0.530 | 0.178 | 77 | 10.391 | 77 | 0 |

Confidence distribution (number of tickets per confidence bin):

| range | [0.0,0.3) | [0.3,0.4) | [0.4,0.5) | [0.5,0.6) | [0.6,0.7) | [0.7,0.8) | [0.8,0.9) | [0.9,1.0) |
|---|---|---|---|---|---|---|---|---|
| all | 539 | 568 | 472 | 357 | 235 | 93 | 33 | 153 |
| <0.50 | 364 | 305 | 164 | 76 | 52 | 15 | 9 | 79 |
| 0.50-0.70 | 141 | 158 | 140 | 102 | 49 | 26 | 9 | 20 |
| 0.70-0.90 | 34 | 105 | 168 | 179 | 134 | 52 | 15 | 54 |

Figures: `confidence_histogram_by_range.png`, `confidence_boxplot_by_range.png`, `accuracy_by_similarity_range.png`.

## 3. Part B - thresholds
### 3.1 All validation tickets

| threshold | tickets | auto_routed | human_review | correct_auto | wrong_auto | coverage | routing_error | ci_low | ci_high |
|---|---|---|---|---|---|---|---|---|---|
| 0.780 | 2450.000 | 199.000 | 2251.000 | 195.000 | 4.000 | 0.081 | 0.020 | 0.008 | 0.051 |
| 0.750 | 2450.000 | 218.000 | 2232.000 | 211.000 | 7.000 | 0.089 | 0.032 | 0.016 | 0.065 |
| 0.700 | 2450.000 | 279.000 | 2171.000 | 269.000 | 10.000 | 0.114 | 0.036 | 0.020 | 0.065 |
| 0.650 | 2450.000 | 376.000 | 2074.000 | 360.000 | 16.000 | 0.153 | 0.043 | 0.026 | 0.068 |
| 0.600 | 2450.000 | 514.000 | 1936.000 | 486.000 | 28.000 | 0.210 | 0.054 | 0.038 | 0.078 |
| 0.550 | 2450.000 | 663.000 | 1787.000 | 616.000 | 47.000 | 0.271 | 0.071 | 0.054 | 0.093 |
| 0.500 | 2450.000 | 871.000 | 1579.000 | 799.000 | 72.000 | 0.355 | 0.083 | 0.066 | 0.103 |

Routing error = wrong auto-routed / auto-routed, with 95% Wilson interval; the number of auto-routed tickets behind each rate is in `auto_routed`.

### 3.2 By similarity range

| threshold | <0.50 auto/wrong | <0.50 coverage | <0.50 error (95% CI) | 0.50-0.70 auto/wrong | 0.50-0.70 coverage | 0.50-0.70 error (95% CI) | 0.70-0.90 auto/wrong | 0.70-0.90 coverage | 0.70-0.90 error (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| 0.780 | 91/4 | 8.6% | 4.4% (1.7%-10.8%) | 31/0 | 4.8% | 0.0% (0.0%-11.0%) | 77/0 | 10.4% | 0.0% (0.0%-4.8%) |
| 0.750 | 94/6 | 8.8% | 6.4% (3.0%-13.2%) | 36/1 | 5.6% | 2.8% (0.5%-14.2%) | 88/0 | 11.9% | 0.0% (0.0%-4.2%) |
| 0.700 | 103/9 | 9.7% | 8.7% (4.7%-15.8%) | 55/1 | 8.5% | 1.8% (0.3%-9.6%) | 121/0 | 16.3% | 0.0% (0.0%-3.1%) |
| 0.650 | 122/13 | 11.5% | 10.7% (6.3%-17.4%) | 73/2 | 11.3% | 2.7% (0.8%-9.4%) | 181/1 | 24.4% | 0.5% (0.1%-3.1%) |
| 0.600 | 155/25 | 14.6% | 16.1% (11.2%-22.7%) | 104/2 | 16.1% | 1.9% (0.5%-6.7%) | 255/1 | 34.4% | 0.4% (0.1%-2.2%) |
| 0.550 | 190/42 | 17.9% | 22.1% (16.8%-28.5%) | 142/4 | 22.0% | 2.8% (1.1%-7.0%) | 331/1 | 44.7% | 0.3% (0.1%-1.7%) |
| 0.500 | 231/60 | 21.7% | 26.0% (20.8%-32.0%) | 206/11 | 31.9% | 5.3% (3.0%-9.3%) | 434/1 | 58.6% | 0.2% (0.0%-1.3%) |

### 3.3 What the extra tickets cost (relative to 0.78)

| threshold | extra_vs_078 | extra_wrong | incremental_error | ci_low | ci_high | share_from_new |
|---|---|---|---|---|---|---|
| 0.750 | 19.000 | 3.000 | 0.158 | 0.055 | 0.376 | 0.158 |
| 0.700 | 80.000 | 6.000 | 0.075 | 0.035 | 0.154 | 0.150 |
| 0.650 | 177.000 | 12.000 | 0.068 | 0.039 | 0.115 | 0.175 |
| 0.600 | 315.000 | 24.000 | 0.076 | 0.052 | 0.111 | 0.203 |
| 0.550 | 464.000 | 43.000 | 0.093 | 0.070 | 0.122 | 0.213 |
| 0.500 | 672.000 | 68.000 | 0.101 | 0.081 | 0.126 | 0.208 |

The extra tickets are mostly familiar ones (only 15.0%-21.3% come from new tickets), but their error is close to the break-even error (8.0% if every auto-route saves time, 7.4% if only correct ones do), so the gain is thin.

## 4. Part C - business simulation (ASSUMPTIONS, not company data)
Assumptions: 3 min of manual classification per ticket at $8/hour = $0.40 per ticket; $5 per wrong route; $150/month operating cost. Coverage and error are the overall validation values, so this assumes the company's ticket mix resembles validation (see 4.3).

Variant A (as specified): every auto-routed ticket releases the manual time. Variant B (stricter): a wrong route releases nothing because it is re-handled.

### 4.1 Monthly figures

| threshold | tickets_per_month | auto_routed | human_review | expected_wrong_routes | expected_correct_routes | hours_released | gross_labor_value_saved | wrong_routing_cost | operating_cost | net_monthly_benefit_A | net_annual_benefit_A | net_monthly_benefit_B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8 | 10000.0 | 812.2 | 9187.8 | 16.3 | 795.9 | 40.6 | 324.9 | 81.6 | 150.0 | 93.3 | 1119.2 | 86.7 |
| 0.8 | 20000.0 | 1624.5 | 18375.5 | 32.6 | 1591.8 | 81.2 | 649.8 | 163.3 | 150.0 | 336.5 | 4038.4 | 323.5 |
| 0.8 | 50000.0 | 4061.2 | 45938.8 | 81.6 | 3979.6 | 203.1 | 1624.5 | 408.2 | 150.0 | 1066.3 | 12795.9 | 1033.7 |
| 0.8 | 100000.0 | 8122.4 | 91877.6 | 163.3 | 7959.2 | 406.1 | 3249.0 | 816.3 | 150.0 | 2282.7 | 27391.8 | 2217.3 |
| 0.8 | 10000.0 | 889.8 | 9110.2 | 28.6 | 861.2 | 44.5 | 355.9 | 142.9 | 150.0 | 63.1 | 756.7 | 51.6 |
| 0.8 | 20000.0 | 1779.6 | 18220.4 | 57.1 | 1722.5 | 89.0 | 711.8 | 285.7 | 150.0 | 276.1 | 3313.5 | 253.3 |
| 0.8 | 50000.0 | 4449.0 | 45551.0 | 142.9 | 4306.1 | 222.4 | 1779.6 | 714.3 | 150.0 | 915.3 | 10983.7 | 858.2 |
| 0.8 | 100000.0 | 8898.0 | 91102.0 | 285.7 | 8612.2 | 444.9 | 3559.2 | 1428.6 | 150.0 | 1980.6 | 23767.3 | 1866.3 |
| 0.7 | 10000.0 | 1138.8 | 8861.2 | 40.8 | 1098.0 | 56.9 | 455.5 | 204.1 | 150.0 | 101.4 | 1217.1 | 85.1 |
| 0.7 | 20000.0 | 2277.6 | 17722.5 | 81.6 | 2195.9 | 113.9 | 911.0 | 408.2 | 150.0 | 352.9 | 4234.3 | 320.2 |
| 0.7 | 50000.0 | 5693.9 | 44306.1 | 204.1 | 5489.8 | 284.7 | 2277.6 | 1020.4 | 150.0 | 1107.1 | 13285.7 | 1025.5 |
| 0.7 | 100000.0 | 11387.8 | 88612.2 | 408.2 | 10979.6 | 569.4 | 4555.1 | 2040.8 | 150.0 | 2364.3 | 28371.4 | 2201.0 |
| 0.7 | 10000.0 | 1534.7 | 8465.3 | 65.3 | 1469.4 | 76.7 | 613.9 | 326.5 | 150.0 | 137.3 | 1648.2 | 111.2 |
| 0.7 | 20000.0 | 3069.4 | 16930.6 | 130.6 | 2938.8 | 153.5 | 1227.8 | 653.1 | 150.0 | 424.7 | 5096.3 | 372.4 |
| 0.7 | 50000.0 | 7673.5 | 42326.5 | 326.5 | 7346.9 | 383.7 | 3069.4 | 1632.7 | 150.0 | 1286.7 | 15440.8 | 1156.1 |
| 0.7 | 100000.0 | 15346.9 | 84653.1 | 653.1 | 14693.9 | 767.4 | 6138.8 | 3265.3 | 150.0 | 2723.5 | 32681.6 | 2462.2 |
| 0.6 | 10000.0 | 2098.0 | 7902.0 | 114.3 | 1983.7 | 104.9 | 839.2 | 571.4 | 150.0 | 117.8 | 1413.1 | 72.0 |
| 0.6 | 20000.0 | 4195.9 | 15804.1 | 228.6 | 3967.3 | 209.8 | 1678.4 | 1142.9 | 150.0 | 385.5 | 4626.1 | 294.1 |
| 0.6 | 50000.0 | 10489.8 | 39510.2 | 571.4 | 9918.4 | 524.5 | 4195.9 | 2857.1 | 150.0 | 1188.8 | 14265.3 | 960.2 |
| 0.6 | 100000.0 | 20979.6 | 79020.4 | 1142.9 | 19836.7 | 1049.0 | 8391.8 | 5714.3 | 150.0 | 2527.6 | 30330.6 | 2070.4 |
| 0.6 | 10000.0 | 2706.1 | 7293.9 | 191.8 | 2514.3 | 135.3 | 1082.5 | 959.2 | 150.0 | -26.7 | -320.8 | -103.5 |
| 0.6 | 20000.0 | 5412.2 | 14587.8 | 383.7 | 5028.6 | 270.6 | 2164.9 | 1918.4 | 150.0 | 96.5 | 1158.4 | -56.9 |
| 0.6 | 50000.0 | 13530.6 | 36469.4 | 959.2 | 12571.4 | 676.5 | 5412.2 | 4795.9 | 150.0 | 466.3 | 5595.9 | 82.7 |
| 0.6 | 100000.0 | 27061.2 | 72938.8 | 1918.4 | 25142.9 | 1353.1 | 10824.5 | 9591.8 | 150.0 | 1082.7 | 12991.8 | 315.3 |
| 0.5 | 10000.0 | 3555.1 | 6444.9 | 293.9 | 3261.2 | 177.8 | 1422.0 | 1469.4 | 150.0 | -197.3 | -2368.2 | -314.9 |
| 0.5 | 20000.0 | 7110.2 | 12889.8 | 587.8 | 6522.4 | 355.5 | 2844.1 | 2938.8 | 150.0 | -244.7 | -2936.3 | -479.8 |
| 0.5 | 50000.0 | 17775.5 | 32224.5 | 1469.4 | 16306.1 | 888.8 | 7110.2 | 7346.9 | 150.0 | -386.7 | -4640.8 | -974.5 |
| 0.5 | 100000.0 | 35551.0 | 64449.0 | 2938.8 | 32612.2 | 1777.5 | 14220.4 | 14693.9 | 150.0 | -623.5 | -7481.6 | -1799.0 |

### 4.2 Capacity versus cash
`hours_released` is time capacity, not cash. It becomes savings only if it reduces overtime, contractors or avoids a hire (about 160 working hours per month is one person). If none of it converts to cash, the system only costs money (wrong routes plus operating cost). Net monthly benefit at 50,000 tickets per month if a share of the released hours turns into cash:


| threshold | hours_released | 0% converts | 50% converts | 100% converts |
|---|---|---|---|---|
| 1 | 203 | -558 | 254 | 1066 |
| 1 | 222 | -864 | 25 | 915 |
| 1 | 285 | -1170 | -32 | 1107 |
| 1 | 384 | -1783 | -248 | 1287 |
| 1 | 524 | -3007 | -909 | 1189 |
| 1 | 677 | -4946 | -2240 | 466 |
| 0 | 889 | -7497 | -3942 | -387 |

### 4.3 If the company's tickets are not like validation
Reweighting the three similarity ranges (using validation results per range). Routing error:

| threshold | all new tickets (100/0/0) | mostly familiar (20/30/50) | mostly new (70/15/15) | validation mix (43/26/30) |
|---|---|---|---|---|
| 0.780 | 0.044 | 0.009 | 0.032 | 0.020 |
| 0.750 | 0.064 | 0.017 | 0.048 | 0.032 |
| 0.700 | 0.087 | 0.017 | 0.059 | 0.036 |
| 0.650 | 0.107 | 0.023 | 0.069 | 0.043 |
| 0.600 | 0.161 | 0.025 | 0.096 | 0.054 |
| 0.550 | 0.221 | 0.032 | 0.128 | 0.071 |
| 0.500 | 0.260 | 0.040 | 0.147 | 0.083 |

Net monthly benefit (variant A, 50,000 tickets per month):

| threshold | all new tickets (100/0/0) | mostly familiar (20/30/50) | mostly new (70/15/15) | validation mix (43/26/30) |
|---|---|---|---|---|
| 1 | 621 | 1332 | 845 | 1066 |
| 1 | 207 | 1328 | 566 | 915 |
| 1 | -329 | 1843 | 413 | 1107 |
| 1 | -911 | 2418 | 223 | 1287 |
| 1 | -3111 | 3265 | -873 | 1189 |
| 1 | -6447 | 3745 | -2841 | 466 |
| 0 | -9906 | 4224 | -4954 | -387 |

### 4.4 Sensitivity to the cost of a wrong route (50,000 tickets per month, variant B)

| threshold | 2.0 | 5.0 | 10.0 | 20.0 |
|---|---|---|---|---|
| 1 | 1279 | 1034 | 626 | -191 |
| 1 | 1287 | 858 | 144 | -1285 |
| 1 | 1638 | 1026 | 5 | -2036 |
| 1 | 2136 | 1156 | -477 | -3742 |
| 1 | 2674 | 960 | -1897 | -7611 |
| 1 | 2960 | 83 | -4713 | -14305 |
| 0 | 3434 | -974 | -8321 | -23015 |

### 4.5 Statistical uncertainty (bootstrap over validation tickets, 50,000 tickets per month)

| threshold | coverage_lo | coverage_hi | error_lo | error_hi | net_monthly_A_lo | net_monthly_A_hi | prob_net_positive |
|---|---|---|---|---|---|---|---|
| 0.780 | 0.071 | 0.092 | 0.005 | 0.042 | 600.816 | 1470.408 | 1.000 |
| 0.750 | 0.078 | 0.100 | 0.010 | 0.057 | 356.122 | 1425.510 | 1.000 |
| 0.700 | 0.102 | 0.127 | 0.015 | 0.060 | 425.408 | 1719.388 | 1.000 |
| 0.650 | 0.140 | 0.168 | 0.023 | 0.064 | 454.082 | 2058.163 | 0.998 |
| 0.600 | 0.194 | 0.227 | 0.035 | 0.075 | 102.959 | 2205.102 | 0.988 |
| 0.550 | 0.254 | 0.289 | 0.052 | 0.092 | -925.612 | 1768.571 | 0.773 |
| 0.500 | 0.337 | 0.375 | 0.065 | 0.101 | -2027.959 | 1176.531 | 0.327 |

The intervals for 0.78, 0.75, 0.70, 0.65 and 0.60 overlap almost completely: validation cannot rank them economically.

## 5. Part D - comparison

| threshold | coverage | auto | overall_error | wrong_routes | wrong_per_10k_tickets | error_new | error_similar | net_50k_A | net_50k_range | net_if_all_new |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.780 | 8.1% | 199 | 2.0% (0.8%-5.1%) | 4 | 16 | 4.4% (4/91) | 0.0% (0/108) | 1066 | 601 to 1470 | 621 |
| 0.750 | 8.9% | 218 | 3.2% (1.6%-6.5%) | 7 | 29 | 6.4% (6/94) | 0.8% (1/124) | 915 | 356 to 1426 | 207 |
| 0.700 | 11.4% | 279 | 3.6% (2.0%-6.5%) | 10 | 41 | 8.7% (9/103) | 0.6% (1/176) | 1107 | 425 to 1719 | -329 |
| 0.650 | 15.3% | 376 | 4.3% (2.6%-6.8%) | 16 | 65 | 10.7% (13/122) | 1.2% (3/254) | 1287 | 454 to 2058 | -911 |
| 0.600 | 21.0% | 514 | 5.5% (3.8%-7.8%) | 28 | 114 | 16.1% (25/155) | 0.8% (3/359) | 1189 | 103 to 2205 | -3111 |
| 0.550 | 27.1% | 663 | 7.1% (5.4%-9.3%) | 47 | 192 | 22.1% (42/190) | 1.1% (5/473) | 466 | -926 to 1769 | -6447 |
| 0.500 | 35.5% | 871 | 8.3% (6.6%-10.3%) | 72 | 294 | 26.0% (60/231) | 1.9% (12/640) | -387 | -2028 to 1177 | -9906 |

## 6. Recommendation
**Keep 0.78 as the operating threshold for launch and for the final test evaluation.** Reasons, in order of weight:

1. **Robustness.** It is the only threshold whose routing error on new tickets (4.4%) stays below 5%, and the most robust if the company's tickets are all new (net $621 per month at 50,000 tickets, against $207 at 0.75, a loss of $329 at 0.70 and $911 at 0.65, under the assumptions). We do not know the company's mix; validation is a synthetic-looking dataset where 56.5% of tickets have a close relative in train.

2. **The gain from lowering is small and uncertain.** Going to 0.70 adds 80 auto-routed tickets (+40%) at an incremental error of 7.5% (95% CI 3.5%-15.4%), about the break-even level; estimated net benefit moves from $1066 to $1107 (50,000 tickets per month), inside the bootstrap interval. The sign flips with the assumed cost of a wrong route (at $10 per wrong route 0.70 is worth about nothing; at $2 it is clearly better).
3. **Error cost is more certain than the saving.** Each extra wrong route is a customer-facing failure; the time saved is capacity, not cash, unless it removes real labour cost.
4. **The protocol is respected.** 0.78 comes from a rule fixed before the results and the test set is still closed; choosing a different value now would be a new, post-hoc rule driven by differences that are inside validation noise.

**Fallback if the owner values volume more:** 0.70 (overall error 3.6%, CI 2.0%-6.5%; 10 wrong routes among 279 auto-routed tickets) is the lowest threshold I would consider, and only after a live audit of auto-routed tickets shows that the share of familiar tickets is high and the cost of a wrong route is low. 0.65 and below are not recommended: error on new tickets is above 10%, and the overall error exceeds 5% as soon as most tickets are new (mostly-new mix: 6.9% at 0.65).

### Risks of more coverage
* Moving 0.78 -> 0.65 more than doubles wrong routes per 10,000 tickets (16 -> 65) for 177 more tickets.
* Errors are concentrated on new tickets; if the company's traffic is less repetitive than validation, the realised error is higher than the overall figure.
* Intervals are wide (a few dozen wrong routes behind each rate); selecting among thresholds on the same validation set is optimistic.

### One threshold or a policy by similarity?
One threshold is enough for now. The data suggest a similarity-aware policy could be valuable: in the 0.70-0.90 range, threshold 0.50 would auto-route 58.6% of those tickets with 0.2% error, because familiarity predicts correctness better than the model's own confidence. It is **not** implemented here: it needs its own pre-declared analysis (similarity computed at prediction time from train only, folds that keep siblings apart, evaluation on an untouched set) and it may be an artefact of this dataset, where re-worded tickets share their queue by construction.

## 7. Limitations
* All dollar values depend on the scenario assumptions (3 minutes, $8 per hour, $5 per wrong route, $150 per month) and on the company's mix; none is measured.
* Thresholds were compared on the same validation set; no claim of statistical guarantee is made for the 5% target.
* Validation only. The test set remains closed and will be evaluated once with the frozen configuration.
