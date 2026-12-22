**R-squared first, Spearman beside it.** R-squared is against the test part's own mean, so 0.000 is the test-mean predictor and a negative number does worse than that constant. `n/a` is a rank statistic that does not exist: fewer than ten test designs, or a prediction with no variance, which is what a gene indicator returns for a gene it never saw.

**Design means, the task headline.**

| split | tag | designs | cultures | CGT R2 | ridge R2 | OLS R2 | CGT rho | ridge rho | OLS rho | rho gap vs ridge | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `combo_lgo_PP_0368` | pooled | 60 | 180 | +0.102 | +0.238 | +0.271 | +0.498 | +0.569 | +0.583 | -0.071 | inside measured scatter |
| `combo_lgo_PP_0437` | pooled | 20 | 60 | +0.022 | +0.122 | +0.106 | +0.647 | +0.735 | +0.703 | -0.088 | under ridge |
| `combo_lgo_PP_0528` | pooled | 52 | 156 | -1.801 | -0.540 | -0.531 | +0.265 | +0.443 | +0.451 | -0.177 | under ridge |
| `combo_lgo_PP_0751` | pooled | 87 | 261 | -0.066 | +0.125 | +0.282 | +0.467 | +0.490 | +0.535 | -0.024 | inside measured scatter |
| `combo_lgo_PP_0812` | pooled | 59 | 177 | -1.443 | -0.193 | -0.139 | +0.045 | +0.522 | +0.526 | -0.477 | under ridge |
| `combo_lgo_PP_0813` | pooled | 65 | 195 | -1.207 | +0.116 | +0.167 | +0.226 | +0.708 | +0.722 | -0.482 | under ridge |
| `combo_lgo_PP_0814` | pooled | 71 | 219 | +0.469 | -0.109 | +0.014 | +0.694 | +0.564 | +0.613 | +0.129 | over ridge |
| `combo_lgo_PP_0815` | pooled | 124 | 372 | -0.183 | -0.048 | -0.027 | +0.381 | +0.481 | +0.485 | -0.100 | under ridge |
| `combo_lgo_PP_1317` | pooled | 43 | 129 | -0.841 | -0.026 | -0.136 | +0.307 | +0.426 | +0.432 | -0.120 | under ridge |
| `combo_lgo_PP_1506` | pooled | 32 | 96 | +0.277 | -0.097 | -0.472 | +0.569 | +0.329 | +0.308 | +0.240 | over ridge |
| `combo_lgo_PP_1769` | pooled | 56 | 168 | -0.101 | -2.531 | -2.531 | +0.338 | +0.094 | +0.094 | +0.245 | over ridge |
| `combo_lgo_PP_2136` | pooled | 26 | 78 | -0.910 | +0.473 | +0.517 | +0.378 | +0.852 | +0.831 | -0.474 | under ridge |
| `combo_lgo_PP_4120` | pooled | 22 | 66 | -0.038 | -1.075 | -1.075 | +0.471 | +0.233 | +0.233 | +0.237 | over ridge |
| `combo_lgo_PP_4189` | pooled | 55 | 168 | +0.004 | +0.137 | +0.139 | +0.566 | +0.680 | +0.681 | -0.115 | under ridge |
| `combo_lgo_PP_4191` | pooled | 44 | 132 | -0.336 | -1.035 | -1.266 | +0.152 | +0.157 | +0.145 | -0.005 | inside measured scatter |
| `combo_lgo_PP_4192` | pooled | 19 | 60 | +0.195 | -0.156 | -0.163 | +0.623 | +0.598 | +0.598 | +0.025 | inside measured scatter |
| `dbtl_r1_grouped` | pooled | 57 | 180 | +0.067 | -0.802 | -0.874 | +0.634 | +0.647 | +0.647 | -0.013 | inside measured scatter |
| `dbtl_r1_temporal` | cohead | 57 | 180 | -0.053 | -0.802 | -0.874 | +0.442 | +0.647 | +0.647 | -0.205 | under ridge |
| `dbtl_r1_temporal` | pooled | 57 | 180 | +0.067 | -0.802 | -0.874 | +0.634 | +0.647 | +0.647 | -0.013 | inside measured scatter |
| `dbtl_r2_grouped` | pooled | 59 | 177 | +0.011 | -1.403 | -2.409 | +0.102 | +0.205 | +0.213 | -0.102 | under ridge |
| `dbtl_r2_temporal` | cohead | 59 | 177 | -0.556 | -2.413 | -2.409 | -0.080 | +0.177 | +0.213 | -0.257 | under ridge |
| `dbtl_r2_temporal` | pooled | 59 | 177 | -0.037 | -2.413 | -2.409 | +0.267 | +0.177 | +0.213 | +0.089 | over ridge |
| `dbtl_r3_grouped` | pooled | 54 | 162 | +0.517 | +0.118 | +0.413 | +0.718 | +0.506 | +0.600 | +0.212 | over ridge |
| `dbtl_r3_temporal` | cohead | 54 | 162 | +0.195 | +0.410 | +0.413 | +0.380 | +0.595 | +0.600 | -0.215 | under ridge |
| `dbtl_r3_temporal` | cohead | 54 | 162 | +0.210 | +0.410 | +0.413 | +0.390 | +0.595 | +0.600 | -0.205 | under ridge |
| `dbtl_r3_temporal` | pooled | 54 | 162 | +0.475 | +0.410 | +0.413 | +0.746 | +0.595 | +0.600 | +0.150 | over ridge |
| `dbtl_r3_temporal` | pooled | 54 | 162 | +0.272 | +0.410 | +0.413 | +0.554 | +0.595 | +0.600 | -0.041 | inside measured scatter |
| `dbtl_r4_grouped` | pooled | 57 | 171 | -0.092 | -0.155 | +0.165 | +0.252 | +0.271 | +0.423 | -0.018 | inside measured scatter |
| `dbtl_r4_temporal` | cohead | 57 | 171 | +0.014 | +0.165 | +0.165 | +0.318 | +0.423 | +0.423 | -0.105 | under ridge |
| `dbtl_r4_temporal` | cohead | 57 | 171 | +0.147 | +0.165 | +0.165 | +0.524 | +0.423 | +0.423 | +0.101 | over ridge |
| `dbtl_r4_temporal` | pooled | 57 | 171 | +0.133 | +0.165 | +0.165 | +0.444 | +0.423 | +0.423 | +0.020 | inside measured scatter |
| `dbtl_r5_grouped` | pooled | 58 | 174 | -0.034 | +0.334 | +0.269 | +0.753 | +0.631 | +0.626 | +0.122 | over ridge |
| `dbtl_r5_temporal` | cohead | 58 | 174 | -0.030 | +0.269 | +0.269 | +0.661 | +0.626 | +0.626 | +0.034 | inside measured scatter |
| `dbtl_r5_temporal` | cohead | 58 | 174 | +0.265 | +0.269 | +0.269 | +0.610 | +0.626 | +0.626 | -0.017 | inside measured scatter |
| `dbtl_r5_temporal` | pooled | 58 | 174 | +0.207 | +0.269 | +0.269 | +0.554 | +0.626 | +0.626 | -0.072 | inside measured scatter |
| `dbtl_r5_temporal` | pooled | 58 | 174 | -0.062 | +0.269 | +0.269 | +0.662 | +0.626 | +0.626 | +0.036 | inside measured scatter |
| `dbtl_r6_grouped` | pooled | 59 | 177 | -0.197 | +0.081 | +0.016 | +0.481 | +0.465 | +0.466 | +0.017 | inside measured scatter |
| `dbtl_r6_temporal` | cohead | 59 | 177 | +0.265 | +0.081 | +0.016 | +0.517 | +0.465 | +0.466 | +0.052 | inside measured scatter |
| `dbtl_r6_temporal` | cohead | 59 | 177 | +0.271 | +0.081 | +0.016 | +0.569 | +0.465 | +0.466 | +0.104 | over ridge |
| `dbtl_r6_temporal` | cohead_w01 | 59 | 177 | +0.074 | +0.081 | +0.016 | +0.416 | +0.465 | +0.466 | -0.049 | inside measured scatter |
| `dbtl_r6_temporal` | flux | 59 | 177 | +0.012 | +0.081 | +0.016 | +0.625 | +0.465 | +0.466 | +0.161 | over ridge |
| `dbtl_r6_temporal` | pooled | 59 | 177 | +0.219 | +0.081 | +0.016 | +0.487 | +0.465 | +0.466 | +0.023 | inside measured scatter |
| `dbtl_r6_temporal` | pooled | 59 | 177 | +0.259 | +0.081 | +0.016 | +0.505 | +0.465 | +0.466 | +0.040 | inside measured scatter |
| `dbtl_r6_temporal` | pooled | 59 | 177 | +0.185 | +0.081 | +0.016 | +0.533 | +0.465 | +0.466 | +0.068 | inside measured scatter |
| `dbtl_r6_temporal` | smoke | 59 | 177 | +0.213 | +0.081 | +0.016 | +0.522 | +0.465 | +0.466 | +0.057 | inside measured scatter |
| `design_random_s0` | cohead | 47 | 141 | +0.636 | +0.420 | +0.421 | +0.774 | +0.696 | +0.592 | +0.078 | over ridge |
| `design_random_s0` | cohead | 47 | 141 | +0.623 | +0.420 | +0.421 | +0.774 | +0.696 | +0.592 | +0.078 | over ridge |
| `design_random_s0` | cohead_w01 | 47 | 141 | +0.524 | +0.420 | +0.421 | +0.700 | +0.696 | +0.592 | +0.003 | inside measured scatter |
| `design_random_s0` | flux | 47 | 141 | +0.401 | +0.420 | +0.421 | +0.761 | +0.696 | +0.592 | +0.065 | inside measured scatter |
| `design_random_s0` | pooled | 47 | 141 | +0.415 | +0.420 | +0.421 | +0.718 | +0.696 | +0.592 | +0.021 | inside measured scatter |
| `design_random_s0` | pooled | 47 | 141 | +0.491 | +0.420 | +0.421 | +0.624 | +0.696 | +0.592 | -0.072 | inside measured scatter |
| `design_random_s0` | pooled | 47 | 141 | +0.452 | +0.420 | +0.421 | +0.567 | +0.696 | +0.592 | -0.129 | under ridge |
| `design_random_s1` | cohead | 45 | 138 | +0.397 | +0.396 | +0.458 | +0.665 | +0.697 | +0.675 | -0.033 | inside measured scatter |
| `design_random_s1` | pooled | 45 | 138 | +0.203 | +0.396 | +0.458 | +0.564 | +0.697 | +0.675 | -0.133 | under ridge |
| `design_random_s2` | cohead | 47 | 141 | +0.794 | +0.456 | +0.620 | +0.906 | +0.837 | +0.836 | +0.069 | inside measured scatter |
| `design_random_s2` | pooled | 47 | 141 | +0.802 | +0.456 | +0.620 | +0.918 | +0.837 | +0.836 | +0.081 | over ridge |
| `design_random_s3` | cohead | 46 | 141 | +0.459 | +0.298 | +0.276 | +0.570 | +0.575 | +0.476 | -0.005 | inside measured scatter |
| `design_random_s3` | pooled | 46 | 141 | +0.459 | +0.298 | +0.276 | +0.551 | +0.575 | +0.476 | -0.024 | inside measured scatter |
| `design_random_s4` | cohead | 45 | 138 | +0.694 | +0.501 | +0.482 | +0.843 | +0.725 | +0.686 | +0.117 | over ridge |
| `design_random_s4` | pooled | 45 | 138 | +0.734 | +0.501 | +0.482 | +0.832 | +0.725 | +0.686 | +0.107 | over ridge |
| `screen_gene_similarity_s0` | cohead | 11 | 36 | -0.719 | -0.162 | -0.155 | -0.323 | n/a | n/a | n/a | no floor |
| `screen_gene_similarity_s0` | pooled | 11 | 36 | -0.533 | -0.162 | -0.155 | -0.469 | n/a | n/a | n/a | no floor |

**Per culture, the same runs.**

| split | tag | CGT R2 | ridge R2 | OLS R2 | CGT rho | ridge rho | OLS rho | CGT MAE | ridge MAE | best epoch | epochs run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `combo_lgo_PP_0368` | pooled | +0.101 | +0.235 | +0.268 | +0.492 | +0.561 | +0.575 | 107.4 | 104.0 | 27 | 58 |
| `combo_lgo_PP_0437` | pooled | +0.021 | +0.116 | +0.101 | +0.587 | +0.675 | +0.651 | 64.6 | 58.3 | 85 | 116 |
| `combo_lgo_PP_0528` | pooled | -1.772 | -0.532 | -0.523 | +0.256 | +0.429 | +0.437 | 165.9 | 122.0 | 26 | 57 |
| `combo_lgo_PP_0751` | pooled | -0.065 | +0.123 | +0.278 | +0.464 | +0.487 | +0.531 | 123.9 | 122.1 | 30 | 61 |
| `combo_lgo_PP_0812` | pooled | -1.407 | -0.188 | -0.136 | +0.045 | +0.509 | +0.513 | 165.8 | 115.9 | 16 | 47 |
| `combo_lgo_PP_0813` | pooled | -1.185 | +0.114 | +0.164 | +0.235 | +0.700 | +0.713 | 168.1 | 101.8 | 12 | 43 |
| `combo_lgo_PP_0814` | pooled | +0.449 | -0.116 | +0.007 | +0.674 | +0.538 | +0.587 | 65.0 | 104.9 | 48 | 79 |
| `combo_lgo_PP_0815` | pooled | -0.182 | -0.048 | -0.027 | +0.380 | +0.477 | +0.480 | 156.7 | 148.5 | 67 | 98 |
| `combo_lgo_PP_1317` | pooled | -0.813 | -0.025 | -0.132 | +0.278 | +0.423 | +0.426 | 116.7 | 91.8 | 10 | 41 |
| `combo_lgo_PP_1506` | pooled | +0.276 | -0.097 | -0.470 | +0.556 | +0.314 | +0.293 | 92.5 | 123.5 | 68 | 99 |
| `combo_lgo_PP_1769` | pooled | -0.098 | -2.462 | -2.462 | +0.340 | +0.101 | +0.101 | 62.1 | 109.0 | 13 | 44 |
| `combo_lgo_PP_2136` | pooled | -0.839 | +0.436 | +0.476 | +0.410 | +0.836 | +0.820 | 121.9 | 68.3 | 17 | 48 |
| `combo_lgo_PP_4120` | pooled | -0.038 | -1.066 | -1.066 | +0.476 | +0.219 | +0.219 | 77.2 | 119.8 | 18 | 49 |
| `combo_lgo_PP_4189` | pooled | -0.021 | +0.128 | +0.129 | +0.520 | +0.654 | +0.653 | 82.2 | 75.2 | 47 | 78 |
| `combo_lgo_PP_4191` | pooled | -0.326 | -1.004 | -1.228 | +0.138 | +0.148 | +0.136 | 67.7 | 86.7 | 8 | 39 |
| `combo_lgo_PP_4192` | pooled | +0.189 | -0.134 | -0.140 | +0.654 | +0.592 | +0.592 | 44.6 | 52.9 | 29 | 60 |
| `dbtl_r1_grouped` | pooled | +0.069 | -0.833 | -0.711 | +0.628 | +0.638 | +0.638 | 57.1 | 80.9 | 7 | 38 |
| `dbtl_r1_temporal` | cohead | -0.080 | -0.833 | -0.711 | +0.437 | +0.638 | +0.638 | 60.7 | 80.9 | 0 | 31 |
| `dbtl_r1_temporal` | pooled | +0.069 | -0.833 | -0.711 | +0.629 | +0.638 | +0.638 | 57.1 | 80.9 | 7 | 38 |
| `dbtl_r2_grouped` | pooled | +0.010 | -1.266 | -2.174 | +0.121 | +0.192 | +0.202 | 69.3 | 104.8 | 2 | 33 |
| `dbtl_r2_temporal` | cohead | -0.502 | -2.178 | -2.174 | -0.081 | +0.171 | +0.202 | 88.8 | 132.7 | 7 | 38 |
| `dbtl_r2_temporal` | pooled | -0.034 | -2.178 | -2.174 | +0.268 | +0.171 | +0.202 | 70.9 | 132.7 | 4 | 35 |
| `dbtl_r3_grouped` | pooled | +0.497 | +0.113 | +0.397 | +0.702 | +0.489 | +0.590 | 40.1 | 57.4 | 21 | 52 |
| `dbtl_r3_temporal` | cohead | +0.187 | +0.394 | +0.397 | +0.362 | +0.584 | +0.590 | 52.9 | 45.5 | 4 | 35 |
| `dbtl_r3_temporal` | cohead | +0.202 | +0.394 | +0.397 | +0.393 | +0.584 | +0.590 | 52.0 | 45.5 | 3 | 34 |
| `dbtl_r3_temporal` | pooled | +0.456 | +0.394 | +0.397 | +0.727 | +0.584 | +0.590 | 41.4 | 45.5 | 9 | 40 |
| `dbtl_r3_temporal` | pooled | +0.261 | +0.394 | +0.397 | +0.552 | +0.584 | +0.590 | 46.1 | 45.5 | 14 | 45 |
| `dbtl_r4_grouped` | pooled | -0.091 | -0.153 | +0.163 | +0.240 | +0.260 | +0.412 | 126.0 | 123.5 | 34 | 65 |
| `dbtl_r4_temporal` | cohead | +0.014 | +0.163 | +0.163 | +0.303 | +0.412 | +0.412 | 110.6 | 105.3 | 20 | 51 |
| `dbtl_r4_temporal` | cohead | +0.145 | +0.163 | +0.163 | +0.513 | +0.412 | +0.412 | 103.4 | 105.3 | 19 | 50 |
| `dbtl_r4_temporal` | pooled | +0.132 | +0.163 | +0.163 | +0.430 | +0.412 | +0.412 | 106.5 | 105.3 | 35 | 66 |
| `dbtl_r5_grouped` | pooled | -0.034 | +0.328 | +0.264 | +0.741 | +0.624 | +0.620 | 100.4 | 87.9 | 24 | 55 |
| `dbtl_r5_temporal` | cohead | -0.030 | +0.264 | +0.264 | +0.651 | +0.620 | +0.620 | 105.8 | 90.4 | 24 | 55 |
| `dbtl_r5_temporal` | cohead | +0.259 | +0.264 | +0.264 | +0.605 | +0.620 | +0.620 | 94.5 | 90.4 | 2 | 33 |
| `dbtl_r5_temporal` | pooled | +0.202 | +0.264 | +0.264 | +0.559 | +0.620 | +0.620 | 104.8 | 90.4 | 8 | 39 |
| `dbtl_r5_temporal` | pooled | -0.061 | +0.264 | +0.264 | +0.653 | +0.620 | +0.620 | 100.8 | 90.4 | 38 | 69 |
| `dbtl_r6_grouped` | pooled | -0.196 | +0.081 | +0.016 | +0.476 | +0.457 | +0.459 | 157.6 | 160.6 | 66 | 97 |
| `dbtl_r6_temporal` | cohead | +0.264 | +0.081 | +0.016 | +0.513 | +0.457 | +0.459 | 136.8 | 160.6 | 9 | 40 |
| `dbtl_r6_temporal` | cohead | +0.270 | +0.081 | +0.016 | +0.567 | +0.457 | +0.459 | 131.8 | 160.6 | 8 | 39 |
| `dbtl_r6_temporal` | cohead_w01 | +0.074 | +0.081 | +0.016 | +0.412 | +0.457 | +0.459 | 147.1 | 160.6 | 18 | 49 |
| `dbtl_r6_temporal` | flux | +0.012 | +0.081 | +0.016 | +0.619 | +0.457 | +0.459 | 149.9 | 160.6 | 21 | 52 |
| `dbtl_r6_temporal` | pooled | +0.218 | +0.081 | +0.016 | +0.486 | +0.457 | +0.459 | 134.0 | 160.6 | 19 | 50 |
| `dbtl_r6_temporal` | pooled | +0.258 | +0.081 | +0.016 | +0.501 | +0.457 | +0.459 | 138.5 | 160.6 | 9 | 40 |
| `dbtl_r6_temporal` | pooled | +0.185 | +0.081 | +0.016 | +0.526 | +0.457 | +0.459 | 140.8 | 160.6 | 16 | 47 |
| `dbtl_r6_temporal` | smoke | +0.212 | +0.081 | +0.016 | +0.517 | +0.457 | +0.459 | 146.3 | 160.6 | 2 | 3 |
| `design_random_s0` | cohead | +0.614 | +0.405 | +0.406 | +0.759 | +0.684 | +0.584 | 68.8 | 88.7 | 68 | 99 |
| `design_random_s0` | cohead | +0.602 | +0.405 | +0.406 | +0.768 | +0.684 | +0.584 | 70.1 | 88.7 | 39 | 70 |
| `design_random_s0` | cohead_w01 | +0.505 | +0.405 | +0.406 | +0.691 | +0.684 | +0.584 | 81.1 | 88.7 | 63 | 94 |
| `design_random_s0` | flux | +0.387 | +0.405 | +0.406 | +0.752 | +0.684 | +0.584 | 95.2 | 88.7 | 10 | 41 |
| `design_random_s0` | pooled | +0.400 | +0.405 | +0.406 | +0.718 | +0.684 | +0.584 | 86.5 | 88.7 | 4 | 35 |
| `design_random_s0` | pooled | +0.474 | +0.405 | +0.406 | +0.614 | +0.684 | +0.584 | 82.5 | 88.7 | 50 | 81 |
| `design_random_s0` | pooled | +0.437 | +0.405 | +0.406 | +0.559 | +0.684 | +0.584 | 84.4 | 88.7 | 26 | 57 |
| `design_random_s1` | cohead | +0.392 | +0.390 | +0.453 | +0.660 | +0.700 | +0.673 | 84.4 | 87.5 | 9 | 40 |
| `design_random_s1` | pooled | +0.201 | +0.390 | +0.453 | +0.564 | +0.700 | +0.673 | 94.5 | 87.5 | 11 | 42 |
| `design_random_s2` | cohead | +0.782 | +0.448 | +0.610 | +0.898 | +0.828 | +0.829 | 55.5 | 84.8 | 27 | 58 |
| `design_random_s2` | pooled | +0.789 | +0.448 | +0.610 | +0.909 | +0.828 | +0.829 | 56.2 | 84.8 | 26 | 57 |
| `design_random_s3` | cohead | +0.443 | +0.286 | +0.267 | +0.567 | +0.583 | +0.488 | 96.0 | 113.8 | 26 | 57 |
| `design_random_s3` | pooled | +0.456 | +0.286 | +0.267 | +0.563 | +0.583 | +0.488 | 95.7 | 113.8 | 21 | 52 |
| `design_random_s4` | cohead | +0.669 | +0.484 | +0.465 | +0.824 | +0.720 | +0.684 | 57.3 | 80.8 | 49 | 80 |
| `design_random_s4` | pooled | +0.706 | +0.484 | +0.465 | +0.812 | +0.720 | +0.684 | 57.5 | 80.8 | 52 | 83 |
| `screen_gene_similarity_s0` | cohead | -0.707 | -0.140 | -0.133 | -0.307 | n/a | n/a | 75.0 | 52.1 | 1 | 32 |
| `screen_gene_similarity_s0` | pooled | -0.512 | -0.140 | -0.133 | -0.392 | n/a | n/a | 61.8 | 52.1 | 58 | 89 |

**The two scatters.** Across the 7 `design_random` splits, measured HERE on this store: CGT design R-squared +0.508 with standard deviation 0.202, CGT design Spearman +0.682 with standard deviation 0.145, ridge design R-squared +0.416 with standard deviation 0.062. That is split-to-split spread, a different random partition of the designs each time, NOT the initialization scatter of one fit.

**The initialization scatter is now MEASURED on this store**, and no longer carried over from the KG 4.0 trial. One configuration run at three or more seeds gives the standard deviation of its design score; each gap is compared against the LARGEST such group OF ITS OWN METRIC, so it is judged against the worst configuration measured rather than an average, and never against a standard deviation on another scale. Spearman 0.076 from dbtl_r6_temporal (pooled, 3 seeds) sd 0.023; design_random_s0 (pooled, 3 seeds) sd 0.076. R-squared 0.038 from dbtl_r6_temporal (pooled, 3 seeds) sd 0.037; design_random_s0 (pooled, 3 seeds) sd 0.038. The carried number was 0.062 on the Spearman scale, so the measured Spearman scatter is the WIDER of the two and fewer gaps are distinguishable than the carried number implied.
