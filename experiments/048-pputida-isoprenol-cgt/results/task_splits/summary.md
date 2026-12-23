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
| `dbtl_r1_temporal` | flux_cohead | 57 | 180 | +0.125 | -0.802 | -0.874 | +0.560 | +0.647 | +0.647 | -0.087 | under ridge |
| `dbtl_r1_temporal` | flux_titer | 57 | 180 | -4.393 | -0.802 | -0.874 | +0.167 | +0.647 | +0.647 | -0.480 | under ridge |
| `dbtl_r1_temporal` | flux_titer | 57 | 180 | -6.292 | -0.802 | -0.874 | -0.501 | +0.647 | +0.647 | -1.148 | under ridge |
| `dbtl_r1_temporal` | genslm-greg | 57 | 180 | -1.146 | -0.802 | -0.874 | +0.161 | +0.647 | +0.647 | -0.486 | under ridge |
| `dbtl_r1_temporal` | genslm-greg | 57 | 180 | -0.835 | -0.802 | -0.874 | -0.051 | +0.647 | +0.647 | -0.698 | under ridge |
| `dbtl_r1_temporal` | genslm-nogreg | 57 | 180 | -0.999 | -0.802 | -0.874 | -0.103 | +0.647 | +0.647 | -0.750 | under ridge |
| `dbtl_r1_temporal` | genslm-nogreg | 57 | 180 | -1.034 | -0.802 | -0.874 | -0.371 | +0.647 | +0.647 | -1.018 | under ridge |
| `dbtl_r1_temporal` | genslm_id64-greg | 57 | 180 | +0.078 | -0.802 | -0.874 | +0.699 | +0.647 | +0.647 | +0.052 | inside measured scatter |
| `dbtl_r1_temporal` | genslm_id64-greg | 57 | 180 | -0.318 | -0.802 | -0.874 | +0.589 | +0.647 | +0.647 | -0.057 | inside measured scatter |
| `dbtl_r1_temporal` | genslm_id64-nogreg | 57 | 180 | -0.972 | -0.802 | -0.874 | +0.001 | +0.647 | +0.647 | -0.646 | under ridge |
| `dbtl_r1_temporal` | genslm_id64-nogreg | 57 | 180 | -0.973 | -0.802 | -0.874 | +0.438 | +0.647 | +0.647 | -0.209 | under ridge |
| `dbtl_r1_temporal` | label_cohead | 57 | 180 | -0.571 | -0.802 | -0.874 | +0.530 | +0.647 | +0.647 | -0.117 | under ridge |
| `dbtl_r1_temporal` | label_cohead | 57 | 180 | -0.266 | -0.802 | -0.874 | +0.240 | +0.647 | +0.647 | -0.406 | under ridge |
| `dbtl_r1_temporal` | label_protinput | 57 | 180 | -0.462 | -0.802 | -0.874 | +0.235 | +0.647 | +0.647 | -0.412 | under ridge |
| `dbtl_r1_temporal` | label_protinput | 57 | 180 | -0.263 | -0.802 | -0.874 | +0.511 | +0.647 | +0.647 | -0.136 | under ridge |
| `dbtl_r1_temporal` | label_titer | 57 | 180 | -1.065 | -0.802 | -0.874 | -0.266 | +0.647 | +0.647 | -0.913 | under ridge |
| `dbtl_r1_temporal` | label_titer | 57 | 180 | -0.602 | -0.802 | -0.874 | +0.588 | +0.647 | +0.647 | -0.059 | inside measured scatter |
| `dbtl_r1_temporal` | onehot-greg | 57 | 180 | -1.065 | -0.802 | -0.874 | -0.266 | +0.647 | +0.647 | -0.913 | under ridge |
| `dbtl_r1_temporal` | onehot-greg | 57 | 180 | -0.602 | -0.802 | -0.874 | +0.588 | +0.647 | +0.647 | -0.059 | inside measured scatter |
| `dbtl_r1_temporal` | onehot-nogreg | 57 | 180 | -0.811 | -0.802 | -0.874 | +0.395 | +0.647 | +0.647 | -0.252 | under ridge |
| `dbtl_r1_temporal` | onehot-nogreg | 57 | 180 | -0.767 | -0.802 | -0.874 | +0.451 | +0.647 | +0.647 | -0.196 | under ridge |
| `dbtl_r1_temporal` | pooled | 57 | 180 | +0.067 | -0.802 | -0.874 | +0.634 | +0.647 | +0.647 | -0.013 | inside measured scatter |
| `dbtl_r1_temporal` | readout_flux_l | 57 | 180 | -0.020 | -0.802 | -0.874 | -0.005 | +0.647 | +0.647 | -0.652 | under ridge |
| `dbtl_r1_temporal` | readout_flux_m | 57 | 180 | +0.283 | -0.802 | -0.874 | +0.623 | +0.647 | +0.647 | -0.024 | inside measured scatter |
| `dbtl_r1_temporal` | readout_flux_s | 57 | 180 | +0.233 | -0.802 | -0.874 | +0.673 | +0.647 | +0.647 | +0.027 | inside measured scatter |
| `dbtl_r1_temporal` | readout_pooled | 57 | 180 | -1.065 | -0.802 | -0.874 | -0.266 | +0.647 | +0.647 | -0.913 | under ridge |
| `dbtl_r1_temporal` | readout_pooled_l | 57 | 180 | -0.330 | -0.802 | -0.874 | +0.223 | +0.647 | +0.647 | -0.424 | under ridge |
| `dbtl_r2_grouped` | pooled | 59 | 177 | +0.011 | -1.403 | -2.409 | +0.102 | +0.205 | +0.213 | -0.102 | under ridge |
| `dbtl_r2_temporal` | cohead | 59 | 177 | -0.556 | -2.413 | -2.409 | -0.080 | +0.177 | +0.213 | -0.257 | under ridge |
| `dbtl_r2_temporal` | flux_cohead | 59 | 177 | -0.323 | -2.413 | -2.409 | +0.136 | +0.177 | +0.213 | -0.041 | inside measured scatter |
| `dbtl_r2_temporal` | flux_titer | 59 | 177 | -0.199 | -2.413 | -2.409 | +0.199 | +0.177 | +0.213 | +0.022 | inside measured scatter |
| `dbtl_r2_temporal` | flux_titer | 59 | 177 | -0.066 | -2.413 | -2.409 | -0.040 | +0.177 | +0.213 | -0.217 | under ridge |
| `dbtl_r2_temporal` | genslm-greg | 59 | 177 | -2.634 | -2.413 | -2.409 | -0.005 | +0.177 | +0.213 | -0.182 | under ridge |
| `dbtl_r2_temporal` | genslm-greg | 59 | 177 | -0.999 | -2.413 | -2.409 | -0.052 | +0.177 | +0.213 | -0.229 | under ridge |
| `dbtl_r2_temporal` | genslm-nogreg | 59 | 177 | -2.800 | -2.413 | -2.409 | +0.010 | +0.177 | +0.213 | -0.167 | under ridge |
| `dbtl_r2_temporal` | genslm-nogreg | 59 | 177 | -0.917 | -2.413 | -2.409 | -0.103 | +0.177 | +0.213 | -0.280 | under ridge |
| `dbtl_r2_temporal` | genslm_id64-greg | 59 | 177 | -2.536 | -2.413 | -2.409 | +0.197 | +0.177 | +0.213 | +0.020 | inside measured scatter |
| `dbtl_r2_temporal` | genslm_id64-greg | 59 | 177 | -1.268 | -2.413 | -2.409 | -0.343 | +0.177 | +0.213 | -0.520 | under ridge |
| `dbtl_r2_temporal` | genslm_id64-nogreg | 59 | 177 | -1.124 | -2.413 | -2.409 | +0.262 | +0.177 | +0.213 | +0.085 | over ridge |
| `dbtl_r2_temporal` | genslm_id64-nogreg | 59 | 177 | -2.531 | -2.413 | -2.409 | -0.055 | +0.177 | +0.213 | -0.232 | under ridge |
| `dbtl_r2_temporal` | label_cohead | 59 | 177 | +0.037 | -2.413 | -2.409 | +0.196 | +0.177 | +0.213 | +0.019 | inside measured scatter |
| `dbtl_r2_temporal` | label_cohead | 59 | 177 | -0.003 | -2.413 | -2.409 | +0.143 | +0.177 | +0.213 | -0.034 | inside measured scatter |
| `dbtl_r2_temporal` | label_protinput | 59 | 177 | -0.105 | -2.413 | -2.409 | +0.277 | +0.177 | +0.213 | +0.100 | over ridge |
| `dbtl_r2_temporal` | label_protinput | 59 | 177 | -0.119 | -2.413 | -2.409 | +0.275 | +0.177 | +0.213 | +0.097 | over ridge |
| `dbtl_r2_temporal` | label_titer | 59 | 177 | -0.078 | -2.413 | -2.409 | +0.173 | +0.177 | +0.213 | -0.004 | inside measured scatter |
| `dbtl_r2_temporal` | label_titer | 59 | 177 | +0.006 | -2.413 | -2.409 | +0.169 | +0.177 | +0.213 | -0.008 | inside measured scatter |
| `dbtl_r2_temporal` | onehot-greg | 59 | 177 | -0.033 | -2.413 | -2.409 | +0.213 | +0.177 | +0.213 | +0.036 | inside measured scatter |
| `dbtl_r2_temporal` | onehot-greg | 59 | 177 | +0.030 | -2.413 | -2.409 | +0.210 | +0.177 | +0.213 | +0.033 | inside measured scatter |
| `dbtl_r2_temporal` | onehot-nogreg | 59 | 177 | -2.766 | -2.413 | -2.409 | -0.114 | +0.177 | +0.213 | -0.291 | under ridge |
| `dbtl_r2_temporal` | onehot-nogreg | 59 | 177 | +0.005 | -2.413 | -2.409 | +0.223 | +0.177 | +0.213 | +0.046 | inside measured scatter |
| `dbtl_r2_temporal` | pooled | 59 | 177 | -0.037 | -2.413 | -2.409 | +0.267 | +0.177 | +0.213 | +0.089 | over ridge |
| `dbtl_r2_temporal` | readout_flux_l | 59 | 177 | -0.038 | -2.413 | -2.409 | +0.144 | +0.177 | +0.213 | -0.033 | inside measured scatter |
| `dbtl_r2_temporal` | readout_flux_m | 59 | 177 | -0.043 | -2.413 | -2.409 | +0.217 | +0.177 | +0.213 | +0.040 | inside measured scatter |
| `dbtl_r2_temporal` | readout_flux_s | 59 | 177 | -0.230 | -2.413 | -2.409 | +0.136 | +0.177 | +0.213 | -0.041 | inside measured scatter |
| `dbtl_r2_temporal` | readout_pooled | 59 | 177 | -0.058 | -2.413 | -2.409 | +0.192 | +0.177 | +0.213 | +0.015 | inside measured scatter |
| `dbtl_r2_temporal` | readout_pooled_l | 59 | 177 | -2.259 | -2.413 | -2.409 | -0.053 | +0.177 | +0.213 | -0.230 | under ridge |
| `dbtl_r3_grouped` | pooled | 54 | 162 | +0.517 | +0.118 | +0.413 | +0.718 | +0.506 | +0.600 | +0.212 | over ridge |
| `dbtl_r3_temporal` | cohead | 54 | 162 | +0.195 | +0.410 | +0.413 | +0.380 | +0.595 | +0.600 | -0.215 | under ridge |
| `dbtl_r3_temporal` | cohead | 54 | 162 | +0.210 | +0.410 | +0.413 | +0.390 | +0.595 | +0.600 | -0.205 | under ridge |
| `dbtl_r3_temporal` | flux_cohead | 54 | 162 | +0.143 | +0.410 | +0.413 | +0.663 | +0.595 | +0.600 | +0.068 | inside measured scatter |
| `dbtl_r3_temporal` | flux_titer | 54 | 162 | +0.420 | +0.410 | +0.413 | +0.779 | +0.595 | +0.600 | +0.184 | over ridge |
| `dbtl_r3_temporal` | flux_titer | 54 | 162 | +0.266 | +0.410 | +0.413 | +0.802 | +0.595 | +0.600 | +0.207 | over ridge |
| `dbtl_r3_temporal` | genslm-greg | 54 | 162 | -2.320 | +0.410 | +0.413 | -0.085 | +0.595 | +0.600 | -0.680 | under ridge |
| `dbtl_r3_temporal` | genslm-greg | 54 | 162 | -2.309 | +0.410 | +0.413 | -0.392 | +0.595 | +0.600 | -0.987 | under ridge |
| `dbtl_r3_temporal` | genslm-nogreg | 54 | 162 | -2.402 | +0.410 | +0.413 | -0.018 | +0.595 | +0.600 | -0.613 | under ridge |
| `dbtl_r3_temporal` | genslm-nogreg | 54 | 162 | -1.478 | +0.410 | +0.413 | +0.209 | +0.595 | +0.600 | -0.387 | under ridge |
| `dbtl_r3_temporal` | genslm_id64-greg | 54 | 162 | -2.380 | +0.410 | +0.413 | +0.283 | +0.595 | +0.600 | -0.312 | under ridge |
| `dbtl_r3_temporal` | genslm_id64-greg | 54 | 162 | -2.158 | +0.410 | +0.413 | +0.175 | +0.595 | +0.600 | -0.421 | under ridge |
| `dbtl_r3_temporal` | genslm_id64-nogreg | 54 | 162 | -2.370 | +0.410 | +0.413 | -0.057 | +0.595 | +0.600 | -0.653 | under ridge |
| `dbtl_r3_temporal` | genslm_id64-nogreg | 54 | 162 | -2.398 | +0.410 | +0.413 | +0.138 | +0.595 | +0.600 | -0.457 | under ridge |
| `dbtl_r3_temporal` | label_cohead | 54 | 162 | -0.109 | +0.410 | +0.413 | +0.273 | +0.595 | +0.600 | -0.323 | under ridge |
| `dbtl_r3_temporal` | label_cohead | 54 | 162 | +0.189 | +0.410 | +0.413 | +0.424 | +0.595 | +0.600 | -0.171 | under ridge |
| `dbtl_r3_temporal` | label_protinput | 54 | 162 | +0.164 | +0.410 | +0.413 | +0.327 | +0.595 | +0.600 | -0.269 | under ridge |
| `dbtl_r3_temporal` | label_protinput | 54 | 162 | +0.143 | +0.410 | +0.413 | +0.264 | +0.595 | +0.600 | -0.331 | under ridge |
| `dbtl_r3_temporal` | label_titer | 54 | 162 | -0.011 | +0.410 | +0.413 | +0.538 | +0.595 | +0.600 | -0.058 | inside measured scatter |
| `dbtl_r3_temporal` | label_titer | 54 | 162 | +0.040 | +0.410 | +0.413 | +0.386 | +0.595 | +0.600 | -0.209 | under ridge |
| `dbtl_r3_temporal` | onehot-greg | 54 | 162 | +0.091 | +0.410 | +0.413 | +0.534 | +0.595 | +0.600 | -0.061 | inside measured scatter |
| `dbtl_r3_temporal` | onehot-greg | 54 | 162 | +0.148 | +0.410 | +0.413 | +0.472 | +0.595 | +0.600 | -0.124 | under ridge |
| `dbtl_r3_temporal` | onehot-nogreg | 54 | 162 | -0.031 | +0.410 | +0.413 | +0.373 | +0.595 | +0.600 | -0.222 | under ridge |
| `dbtl_r3_temporal` | onehot-nogreg | 54 | 162 | -0.451 | +0.410 | +0.413 | +0.229 | +0.595 | +0.600 | -0.366 | under ridge |
| `dbtl_r3_temporal` | pooled | 54 | 162 | +0.475 | +0.410 | +0.413 | +0.746 | +0.595 | +0.600 | +0.150 | over ridge |
| `dbtl_r3_temporal` | pooled | 54 | 162 | +0.272 | +0.410 | +0.413 | +0.554 | +0.595 | +0.600 | -0.041 | inside measured scatter |
| `dbtl_r3_temporal` | readout_flux_l | 54 | 162 | -0.701 | +0.410 | +0.413 | -0.049 | +0.595 | +0.600 | -0.644 | under ridge |
| `dbtl_r3_temporal` | readout_flux_m | 54 | 162 | +0.454 | +0.410 | +0.413 | +0.675 | +0.595 | +0.600 | +0.080 | over ridge |
| `dbtl_r3_temporal` | readout_flux_s | 54 | 162 | -0.744 | +0.410 | +0.413 | +0.789 | +0.595 | +0.600 | +0.193 | over ridge |
| `dbtl_r3_temporal` | readout_pooled | 54 | 162 | +0.182 | +0.410 | +0.413 | +0.523 | +0.595 | +0.600 | -0.072 | inside measured scatter |
| `dbtl_r3_temporal` | readout_pooled_l | 54 | 162 | -2.247 | +0.410 | +0.413 | +0.208 | +0.595 | +0.600 | -0.388 | under ridge |
| `dbtl_r4_grouped` | pooled | 57 | 171 | -0.092 | -0.155 | +0.165 | +0.252 | +0.271 | +0.423 | -0.018 | inside measured scatter |
| `dbtl_r4_temporal` | cohead | 57 | 171 | +0.014 | +0.165 | +0.165 | +0.318 | +0.423 | +0.423 | -0.105 | under ridge |
| `dbtl_r4_temporal` | cohead | 57 | 171 | +0.147 | +0.165 | +0.165 | +0.524 | +0.423 | +0.423 | +0.101 | over ridge |
| `dbtl_r4_temporal` | flux_titer | 57 | 171 | -0.201 | +0.165 | +0.165 | +0.293 | +0.423 | +0.423 | -0.131 | under ridge |
| `dbtl_r4_temporal` | flux_titer | 57 | 171 | -0.064 | +0.165 | +0.165 | +0.466 | +0.423 | +0.423 | +0.043 | inside measured scatter |
| `dbtl_r4_temporal` | genslm-greg | 57 | 171 | -0.754 | +0.165 | +0.165 | -0.276 | +0.423 | +0.423 | -0.699 | under ridge |
| `dbtl_r4_temporal` | genslm-greg | 57 | 171 | -0.864 | +0.165 | +0.165 | +0.232 | +0.423 | +0.423 | -0.191 | under ridge |
| `dbtl_r4_temporal` | genslm-nogreg | 57 | 171 | -0.170 | +0.165 | +0.165 | +0.249 | +0.423 | +0.423 | -0.175 | under ridge |
| `dbtl_r4_temporal` | genslm-nogreg | 57 | 171 | -0.028 | +0.165 | +0.165 | -0.171 | +0.423 | +0.423 | -0.595 | under ridge |
| `dbtl_r4_temporal` | genslm_id64-greg | 57 | 171 | -0.583 | +0.165 | +0.165 | +0.481 | +0.423 | +0.423 | +0.057 | inside measured scatter |
| `dbtl_r4_temporal` | genslm_id64-greg | 57 | 171 | -0.886 | +0.165 | +0.165 | +0.540 | +0.423 | +0.423 | +0.117 | over ridge |
| `dbtl_r4_temporal` | genslm_id64-nogreg | 57 | 171 | -0.784 | +0.165 | +0.165 | +0.239 | +0.423 | +0.423 | -0.185 | under ridge |
| `dbtl_r4_temporal` | genslm_id64-nogreg | 57 | 171 | -0.799 | +0.165 | +0.165 | +0.196 | +0.423 | +0.423 | -0.227 | under ridge |
| `dbtl_r4_temporal` | label_cohead | 57 | 171 | -0.051 | +0.165 | +0.165 | +0.359 | +0.423 | +0.423 | -0.064 | inside measured scatter |
| `dbtl_r4_temporal` | label_cohead | 57 | 171 | +0.100 | +0.165 | +0.165 | +0.479 | +0.423 | +0.423 | +0.056 | inside measured scatter |
| `dbtl_r4_temporal` | label_protinput | 57 | 171 | -0.130 | +0.165 | +0.165 | +0.471 | +0.423 | +0.423 | +0.047 | inside measured scatter |
| `dbtl_r4_temporal` | label_protinput | 57 | 171 | -0.123 | +0.165 | +0.165 | +0.464 | +0.423 | +0.423 | +0.040 | inside measured scatter |
| `dbtl_r4_temporal` | label_titer | 57 | 171 | -0.089 | +0.165 | +0.165 | +0.353 | +0.423 | +0.423 | -0.071 | inside measured scatter |
| `dbtl_r4_temporal` | label_titer | 57 | 171 | +0.013 | +0.165 | +0.165 | +0.422 | +0.423 | +0.423 | -0.001 | inside measured scatter |
| `dbtl_r4_temporal` | onehot-greg | 57 | 171 | -0.039 | +0.165 | +0.165 | +0.324 | +0.423 | +0.423 | -0.099 | under ridge |
| `dbtl_r4_temporal` | onehot-greg | 57 | 171 | +0.036 | +0.165 | +0.165 | +0.454 | +0.423 | +0.423 | +0.031 | inside measured scatter |
| `dbtl_r4_temporal` | onehot-nogreg | 57 | 171 | +0.024 | +0.165 | +0.165 | +0.369 | +0.423 | +0.423 | -0.054 | inside measured scatter |
| `dbtl_r4_temporal` | onehot-nogreg | 57 | 171 | +0.082 | +0.165 | +0.165 | +0.397 | +0.423 | +0.423 | -0.026 | inside measured scatter |
| `dbtl_r4_temporal` | pooled | 57 | 171 | +0.133 | +0.165 | +0.165 | +0.444 | +0.423 | +0.423 | +0.020 | inside measured scatter |
| `dbtl_r4_temporal` | readout_flux_l | 57 | 171 | -0.116 | +0.165 | +0.165 | -0.211 | +0.423 | +0.423 | -0.634 | under ridge |
| `dbtl_r4_temporal` | readout_flux_m | 57 | 171 | -0.003 | +0.165 | +0.165 | +0.415 | +0.423 | +0.423 | -0.009 | inside measured scatter |
| `dbtl_r4_temporal` | readout_flux_s | 57 | 171 | -0.148 | +0.165 | +0.165 | +0.216 | +0.423 | +0.423 | -0.207 | under ridge |
| `dbtl_r4_temporal` | readout_pooled | 57 | 171 | -0.018 | +0.165 | +0.165 | +0.342 | +0.423 | +0.423 | -0.081 | under ridge |
| `dbtl_r4_temporal` | readout_pooled_l | 57 | 171 | -0.080 | +0.165 | +0.165 | -0.026 | +0.423 | +0.423 | -0.449 | under ridge |
| `dbtl_r5_grouped` | pooled | 58 | 174 | -0.034 | +0.334 | +0.269 | +0.753 | +0.631 | +0.626 | +0.122 | over ridge |
| `dbtl_r5_temporal` | cohead | 58 | 174 | -0.030 | +0.269 | +0.269 | +0.661 | +0.626 | +0.626 | +0.034 | inside measured scatter |
| `dbtl_r5_temporal` | cohead | 58 | 174 | +0.265 | +0.269 | +0.269 | +0.610 | +0.626 | +0.626 | -0.017 | inside measured scatter |
| `dbtl_r5_temporal` | flux_titer | 58 | 174 | +0.236 | +0.269 | +0.269 | +0.660 | +0.626 | +0.626 | +0.034 | inside measured scatter |
| `dbtl_r5_temporal` | flux_titer | 58 | 174 | +0.150 | +0.269 | +0.269 | +0.664 | +0.626 | +0.626 | +0.038 | inside measured scatter |
| `dbtl_r5_temporal` | genslm-greg | 58 | 174 | -1.148 | +0.269 | +0.269 | +0.431 | +0.626 | +0.626 | -0.195 | under ridge |
| `dbtl_r5_temporal` | genslm-greg | 58 | 174 | -1.123 | +0.269 | +0.269 | +0.514 | +0.626 | +0.626 | -0.113 | under ridge |
| `dbtl_r5_temporal` | genslm-nogreg | 58 | 174 | -0.799 | +0.269 | +0.269 | +0.052 | +0.626 | +0.626 | -0.575 | under ridge |
| `dbtl_r5_temporal` | genslm-nogreg | 58 | 174 | -1.126 | +0.269 | +0.269 | +0.017 | +0.626 | +0.626 | -0.609 | under ridge |
| `dbtl_r5_temporal` | genslm_id64-greg | 58 | 174 | -1.045 | +0.269 | +0.269 | -0.222 | +0.626 | +0.626 | -0.848 | under ridge |
| `dbtl_r5_temporal` | genslm_id64-greg | 58 | 174 | -0.917 | +0.269 | +0.269 | +0.165 | +0.626 | +0.626 | -0.461 | under ridge |
| `dbtl_r5_temporal` | genslm_id64-nogreg | 58 | 174 | -0.791 | +0.269 | +0.269 | +0.106 | +0.626 | +0.626 | -0.521 | under ridge |
| `dbtl_r5_temporal` | genslm_id64-nogreg | 58 | 174 | -1.128 | +0.269 | +0.269 | -0.353 | +0.626 | +0.626 | -0.980 | under ridge |
| `dbtl_r5_temporal` | label_cohead | 58 | 174 | +0.193 | +0.269 | +0.269 | +0.430 | +0.626 | +0.626 | -0.196 | under ridge |
| `dbtl_r5_temporal` | label_cohead | 58 | 174 | +0.301 | +0.269 | +0.269 | +0.581 | +0.626 | +0.626 | -0.045 | inside measured scatter |
| `dbtl_r5_temporal` | label_protinput | 58 | 174 | +0.134 | +0.269 | +0.269 | +0.202 | +0.626 | +0.626 | -0.424 | under ridge |
| `dbtl_r5_temporal` | label_protinput | 58 | 174 | +0.178 | +0.269 | +0.269 | +0.411 | +0.626 | +0.626 | -0.215 | under ridge |
| `dbtl_r5_temporal` | label_titer | 58 | 174 | +0.092 | +0.269 | +0.269 | +0.686 | +0.626 | +0.626 | +0.060 | inside measured scatter |
| `dbtl_r5_temporal` | label_titer | 58 | 174 | +0.239 | +0.269 | +0.269 | +0.412 | +0.626 | +0.626 | -0.214 | under ridge |
| `dbtl_r5_temporal` | onehot-greg | 58 | 174 | +0.183 | +0.269 | +0.269 | +0.499 | +0.626 | +0.626 | -0.128 | under ridge |
| `dbtl_r5_temporal` | onehot-greg | 58 | 174 | +0.313 | +0.269 | +0.269 | +0.560 | +0.626 | +0.626 | -0.066 | inside measured scatter |
| `dbtl_r5_temporal` | onehot-nogreg | 58 | 174 | +0.175 | +0.269 | +0.269 | +0.528 | +0.626 | +0.626 | -0.099 | under ridge |
| `dbtl_r5_temporal` | onehot-nogreg | 58 | 174 | +0.306 | +0.269 | +0.269 | +0.691 | +0.626 | +0.626 | +0.065 | inside measured scatter |
| `dbtl_r5_temporal` | pooled | 58 | 174 | +0.207 | +0.269 | +0.269 | +0.554 | +0.626 | +0.626 | -0.072 | inside measured scatter |
| `dbtl_r5_temporal` | pooled | 58 | 174 | -0.062 | +0.269 | +0.269 | +0.662 | +0.626 | +0.626 | +0.036 | inside measured scatter |
| `dbtl_r5_temporal` | readout_flux_l | 58 | 174 | -0.004 | +0.269 | +0.269 | +0.400 | +0.626 | +0.626 | -0.226 | under ridge |
| `dbtl_r5_temporal` | readout_flux_m | 58 | 174 | +0.323 | +0.269 | +0.269 | +0.631 | +0.626 | +0.626 | +0.005 | inside measured scatter |
| `dbtl_r5_temporal` | readout_flux_s | 58 | 174 | +0.121 | +0.269 | +0.269 | +0.567 | +0.626 | +0.626 | -0.059 | inside measured scatter |
| `dbtl_r5_temporal` | readout_pooled | 58 | 174 | +0.227 | +0.269 | +0.269 | +0.622 | +0.626 | +0.626 | -0.004 | inside measured scatter |
| `dbtl_r5_temporal` | readout_pooled_l | 58 | 174 | -0.292 | +0.269 | +0.269 | +0.081 | +0.626 | +0.626 | -0.545 | under ridge |
| `dbtl_r6_grouped` | pooled | 59 | 177 | -0.197 | +0.081 | +0.016 | +0.481 | +0.465 | +0.466 | +0.017 | inside measured scatter |
| `dbtl_r6_temporal` | cohead | 59 | 177 | +0.265 | +0.081 | +0.016 | +0.517 | +0.465 | +0.466 | +0.052 | inside measured scatter |
| `dbtl_r6_temporal` | cohead | 59 | 177 | +0.271 | +0.081 | +0.016 | +0.569 | +0.465 | +0.466 | +0.104 | over ridge |
| `dbtl_r6_temporal` | cohead_w01 | 59 | 177 | +0.074 | +0.081 | +0.016 | +0.416 | +0.465 | +0.466 | -0.049 | inside measured scatter |
| `dbtl_r6_temporal` | flux | 59 | 177 | +0.012 | +0.081 | +0.016 | +0.625 | +0.465 | +0.466 | +0.161 | over ridge |
| `dbtl_r6_temporal` | flux_titer | 59 | 177 | +0.273 | +0.081 | +0.016 | +0.560 | +0.465 | +0.466 | +0.096 | over ridge |
| `dbtl_r6_temporal` | flux_titer | 59 | 177 | +0.322 | +0.081 | +0.016 | +0.601 | +0.465 | +0.466 | +0.136 | over ridge |
| `dbtl_r6_temporal` | genslm-greg | 59 | 177 | -0.137 | +0.081 | +0.016 | -0.029 | +0.465 | +0.466 | -0.494 | under ridge |
| `dbtl_r6_temporal` | genslm-greg | 59 | 177 | -0.135 | +0.081 | +0.016 | +0.177 | +0.465 | +0.466 | -0.288 | under ridge |
| `dbtl_r6_temporal` | genslm-nogreg | 59 | 177 | -0.061 | +0.081 | +0.016 | -0.012 | +0.465 | +0.466 | -0.477 | under ridge |
| `dbtl_r6_temporal` | genslm-nogreg | 59 | 177 | -0.174 | +0.081 | +0.016 | -0.166 | +0.465 | +0.466 | -0.631 | under ridge |
| `dbtl_r6_temporal` | genslm_id64-greg | 59 | 177 | -0.118 | +0.081 | +0.016 | +0.030 | +0.465 | +0.466 | -0.435 | under ridge |
| `dbtl_r6_temporal` | genslm_id64-greg | 59 | 177 | -0.131 | +0.081 | +0.016 | +0.188 | +0.465 | +0.466 | -0.277 | under ridge |
| `dbtl_r6_temporal` | genslm_id64-nogreg | 59 | 177 | -0.136 | +0.081 | +0.016 | -0.287 | +0.465 | +0.466 | -0.752 | under ridge |
| `dbtl_r6_temporal` | genslm_id64-nogreg | 59 | 177 | -0.132 | +0.081 | +0.016 | +0.261 | +0.465 | +0.466 | -0.204 | under ridge |
| `dbtl_r6_temporal` | label_cohead | 59 | 177 | +0.328 | +0.081 | +0.016 | +0.622 | +0.465 | +0.466 | +0.157 | over ridge |
| `dbtl_r6_temporal` | label_cohead | 59 | 177 | +0.297 | +0.081 | +0.016 | +0.622 | +0.465 | +0.466 | +0.158 | over ridge |
| `dbtl_r6_temporal` | label_protinput | 59 | 177 | +0.437 | +0.081 | +0.016 | +0.648 | +0.465 | +0.466 | +0.183 | over ridge |
| `dbtl_r6_temporal` | label_protinput | 59 | 177 | +0.372 | +0.081 | +0.016 | +0.673 | +0.465 | +0.466 | +0.208 | over ridge |
| `dbtl_r6_temporal` | label_titer | 59 | 177 | +0.288 | +0.081 | +0.016 | +0.617 | +0.465 | +0.466 | +0.153 | over ridge |
| `dbtl_r6_temporal` | label_titer | 59 | 177 | +0.410 | +0.081 | +0.016 | +0.637 | +0.465 | +0.466 | +0.172 | over ridge |
| `dbtl_r6_temporal` | onehot-greg | 59 | 177 | +0.272 | +0.081 | +0.016 | +0.638 | +0.465 | +0.466 | +0.173 | over ridge |
| `dbtl_r6_temporal` | onehot-greg | 59 | 177 | +0.411 | +0.081 | +0.016 | +0.590 | +0.465 | +0.466 | +0.125 | over ridge |
| `dbtl_r6_temporal` | onehot-nogreg | 59 | 177 | +0.356 | +0.081 | +0.016 | +0.580 | +0.465 | +0.466 | +0.115 | over ridge |
| `dbtl_r6_temporal` | onehot-nogreg | 59 | 177 | -0.082 | +0.081 | +0.016 | +0.525 | +0.465 | +0.466 | +0.061 | inside measured scatter |
| `dbtl_r6_temporal` | pooled | 59 | 177 | +0.219 | +0.081 | +0.016 | +0.487 | +0.465 | +0.466 | +0.023 | inside measured scatter |
| `dbtl_r6_temporal` | pooled | 59 | 177 | +0.259 | +0.081 | +0.016 | +0.505 | +0.465 | +0.466 | +0.040 | inside measured scatter |
| `dbtl_r6_temporal` | pooled | 59 | 177 | +0.185 | +0.081 | +0.016 | +0.533 | +0.465 | +0.466 | +0.068 | inside measured scatter |
| `dbtl_r6_temporal` | readout_flux_l | 59 | 177 | +0.107 | +0.081 | +0.016 | +0.607 | +0.465 | +0.466 | +0.142 | over ridge |
| `dbtl_r6_temporal` | readout_flux_m | 59 | 177 | +0.250 | +0.081 | +0.016 | +0.546 | +0.465 | +0.466 | +0.081 | over ridge |
| `dbtl_r6_temporal` | readout_flux_s | 59 | 177 | -0.924 | +0.081 | +0.016 | +0.564 | +0.465 | +0.466 | +0.099 | over ridge |
| `dbtl_r6_temporal` | readout_pooled | 59 | 177 | +0.311 | +0.081 | +0.016 | +0.613 | +0.465 | +0.466 | +0.148 | over ridge |
| `dbtl_r6_temporal` | readout_pooled_l | 59 | 177 | -0.070 | +0.081 | +0.016 | -0.204 | +0.465 | +0.466 | -0.668 | under ridge |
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
| `dbtl_r1_temporal` | flux_cohead | +0.110 | -0.833 | -0.711 | +0.554 | +0.638 | +0.638 | 55.3 | 80.9 | 22 | 53 |
| `dbtl_r1_temporal` | flux_titer | -4.247 | -0.833 | -0.711 | +0.128 | +0.638 | +0.638 | 156.6 | 80.9 | 3 | 34 |
| `dbtl_r1_temporal` | flux_titer | -6.039 | -0.833 | -0.711 | -0.513 | +0.638 | +0.638 | 185.0 | 80.9 | 2 | 33 |
| `dbtl_r1_temporal` | genslm-greg | -1.168 | -0.833 | -0.711 | +0.182 | +0.638 | +0.638 | 89.9 | 80.9 | 1 | 32 |
| `dbtl_r1_temporal` | genslm-greg | -0.866 | -0.833 | -0.711 | -0.081 | +0.638 | +0.638 | 81.8 | 80.9 | 18 | 49 |
| `dbtl_r1_temporal` | genslm-nogreg | -1.025 | -0.833 | -0.711 | -0.117 | +0.638 | +0.638 | 86.2 | 80.9 | 4 | 35 |
| `dbtl_r1_temporal` | genslm-nogreg | -1.059 | -0.833 | -0.711 | -0.388 | +0.638 | +0.638 | 87.1 | 80.9 | 2 | 33 |
| `dbtl_r1_temporal` | genslm_id64-greg | +0.066 | -0.833 | -0.711 | +0.688 | +0.638 | +0.638 | 55.8 | 80.9 | 13 | 44 |
| `dbtl_r1_temporal` | genslm_id64-greg | -0.305 | -0.833 | -0.711 | +0.589 | +0.638 | +0.638 | 67.5 | 80.9 | 10 | 41 |
| `dbtl_r1_temporal` | genslm_id64-nogreg | -0.999 | -0.833 | -0.711 | +0.017 | +0.638 | +0.638 | 85.5 | 80.9 | 7 | 38 |
| `dbtl_r1_temporal` | genslm_id64-nogreg | -1.000 | -0.833 | -0.711 | +0.445 | +0.638 | +0.638 | 85.5 | 80.9 | 50 | 81 |
| `dbtl_r1_temporal` | label_cohead | -0.607 | -0.833 | -0.711 | +0.514 | +0.638 | +0.638 | 74.4 | 80.9 | 0 | 31 |
| `dbtl_r1_temporal` | label_cohead | -0.303 | -0.833 | -0.711 | +0.225 | +0.638 | +0.638 | 65.7 | 80.9 | 0 | 31 |
| `dbtl_r1_temporal` | label_protinput | -0.500 | -0.833 | -0.711 | +0.226 | +0.638 | +0.638 | 71.2 | 80.9 | 0 | 31 |
| `dbtl_r1_temporal` | label_protinput | -0.297 | -0.833 | -0.711 | +0.498 | +0.638 | +0.638 | 65.7 | 80.9 | 0 | 31 |
| `dbtl_r1_temporal` | label_titer | -1.090 | -0.833 | -0.711 | -0.311 | +0.638 | +0.638 | 87.9 | 80.9 | 1 | 32 |
| `dbtl_r1_temporal` | label_titer | -0.637 | -0.833 | -0.711 | +0.594 | +0.638 | +0.638 | 75.3 | 80.9 | 0 | 31 |
| `dbtl_r1_temporal` | onehot-greg | -1.090 | -0.833 | -0.711 | -0.311 | +0.638 | +0.638 | 87.9 | 80.9 | 1 | 32 |
| `dbtl_r1_temporal` | onehot-greg | -0.637 | -0.833 | -0.711 | +0.594 | +0.638 | +0.638 | 75.3 | 80.9 | 0 | 31 |
| `dbtl_r1_temporal` | onehot-nogreg | -0.834 | -0.833 | -0.711 | +0.382 | +0.638 | +0.638 | 81.4 | 80.9 | 2 | 33 |
| `dbtl_r1_temporal` | onehot-nogreg | -0.799 | -0.833 | -0.711 | +0.442 | +0.638 | +0.638 | 80.0 | 80.9 | 0 | 31 |
| `dbtl_r1_temporal` | pooled | +0.069 | -0.833 | -0.711 | +0.629 | +0.638 | +0.638 | 57.1 | 80.9 | 7 | 38 |
| `dbtl_r1_temporal` | readout_flux_l | -0.037 | -0.833 | -0.711 | -0.013 | +0.638 | +0.638 | 61.1 | 80.9 | 153 | 184 |
| `dbtl_r1_temporal` | readout_flux_m | +0.286 | -0.833 | -0.711 | +0.616 | +0.638 | +0.638 | 49.5 | 80.9 | 129 | 160 |
| `dbtl_r1_temporal` | readout_flux_s | +0.240 | -0.833 | -0.711 | +0.660 | +0.638 | +0.638 | 50.3 | 80.9 | 197 | 228 |
| `dbtl_r1_temporal` | readout_pooled | -1.090 | -0.833 | -0.711 | -0.311 | +0.638 | +0.638 | 87.9 | 80.9 | 1 | 32 |
| `dbtl_r1_temporal` | readout_pooled_l | -0.323 | -0.833 | -0.711 | +0.237 | +0.638 | +0.638 | 65.3 | 80.9 | 8 | 39 |
| `dbtl_r2_grouped` | pooled | +0.010 | -1.266 | -2.174 | +0.121 | +0.192 | +0.202 | 69.3 | 104.8 | 2 | 33 |
| `dbtl_r2_temporal` | cohead | -0.502 | -2.178 | -2.174 | -0.081 | +0.171 | +0.202 | 88.8 | 132.7 | 7 | 38 |
| `dbtl_r2_temporal` | flux_cohead | -0.291 | -2.178 | -2.174 | +0.123 | +0.171 | +0.202 | 76.9 | 132.7 | 151 | 182 |
| `dbtl_r2_temporal` | flux_titer | -0.180 | -2.178 | -2.174 | +0.171 | +0.171 | +0.202 | 75.3 | 132.7 | 112 | 143 |
| `dbtl_r2_temporal` | flux_titer | -0.059 | -2.178 | -2.174 | -0.057 | +0.171 | +0.202 | 74.9 | 132.7 | 2 | 33 |
| `dbtl_r2_temporal` | genslm-greg | -2.377 | -2.178 | -2.174 | +0.018 | +0.171 | +0.202 | 137.9 | 132.7 | 30 | 61 |
| `dbtl_r2_temporal` | genslm-greg | -0.901 | -2.178 | -2.174 | -0.045 | +0.171 | +0.202 | 99.6 | 132.7 | 49 | 80 |
| `dbtl_r2_temporal` | genslm-nogreg | -2.527 | -2.178 | -2.174 | +0.017 | +0.171 | +0.202 | 141.7 | 132.7 | 30 | 61 |
| `dbtl_r2_temporal` | genslm-nogreg | -0.827 | -2.178 | -2.174 | -0.079 | +0.171 | +0.202 | 97.6 | 132.7 | 2 | 33 |
| `dbtl_r2_temporal` | genslm_id64-greg | -2.289 | -2.178 | -2.174 | +0.169 | +0.171 | +0.202 | 135.6 | 132.7 | 30 | 61 |
| `dbtl_r2_temporal` | genslm_id64-greg | -1.144 | -2.178 | -2.174 | -0.317 | +0.171 | +0.202 | 105.9 | 132.7 | 23 | 54 |
| `dbtl_r2_temporal` | genslm_id64-nogreg | -1.015 | -2.178 | -2.174 | +0.230 | +0.171 | +0.202 | 102.5 | 132.7 | 7 | 38 |
| `dbtl_r2_temporal` | genslm_id64-nogreg | -2.284 | -2.178 | -2.174 | -0.036 | +0.171 | +0.202 | 135.5 | 132.7 | 29 | 60 |
| `dbtl_r2_temporal` | label_cohead | +0.034 | -2.178 | -2.174 | +0.204 | +0.171 | +0.202 | 68.5 | 132.7 | 8 | 39 |
| `dbtl_r2_temporal` | label_cohead | -0.003 | -2.178 | -2.174 | +0.159 | +0.171 | +0.202 | 70.0 | 132.7 | 4 | 35 |
| `dbtl_r2_temporal` | label_protinput | -0.095 | -2.178 | -2.174 | +0.278 | +0.171 | +0.202 | 72.4 | 132.7 | 2 | 33 |
| `dbtl_r2_temporal` | label_protinput | -0.107 | -2.178 | -2.174 | +0.288 | +0.171 | +0.202 | 70.4 | 132.7 | 6 | 37 |
| `dbtl_r2_temporal` | label_titer | -0.071 | -2.178 | -2.174 | +0.186 | +0.171 | +0.202 | 73.4 | 132.7 | 2 | 33 |
| `dbtl_r2_temporal` | label_titer | +0.006 | -2.178 | -2.174 | +0.186 | +0.171 | +0.202 | 70.1 | 132.7 | 6 | 37 |
| `dbtl_r2_temporal` | onehot-greg | -0.030 | -2.178 | -2.174 | +0.219 | +0.171 | +0.202 | 71.8 | 132.7 | 2 | 33 |
| `dbtl_r2_temporal` | onehot-greg | +0.027 | -2.178 | -2.174 | +0.219 | +0.171 | +0.202 | 69.6 | 132.7 | 6 | 37 |
| `dbtl_r2_temporal` | onehot-nogreg | -2.497 | -2.178 | -2.174 | -0.107 | +0.171 | +0.202 | 141.0 | 132.7 | 15 | 46 |
| `dbtl_r2_temporal` | onehot-nogreg | +0.004 | -2.178 | -2.174 | +0.192 | +0.171 | +0.202 | 71.6 | 132.7 | 10 | 41 |
| `dbtl_r2_temporal` | pooled | -0.034 | -2.178 | -2.174 | +0.268 | +0.171 | +0.202 | 70.9 | 132.7 | 4 | 35 |
| `dbtl_r2_temporal` | readout_flux_l | -0.035 | -2.178 | -2.174 | +0.127 | +0.171 | +0.202 | 70.9 | 132.7 | 72 | 103 |
| `dbtl_r2_temporal` | readout_flux_m | -0.039 | -2.178 | -2.174 | +0.211 | +0.171 | +0.202 | 73.8 | 132.7 | 62 | 93 |
| `dbtl_r2_temporal` | readout_flux_s | -0.208 | -2.178 | -2.174 | +0.130 | +0.171 | +0.202 | 76.4 | 132.7 | 133 | 164 |
| `dbtl_r2_temporal` | readout_pooled | -0.052 | -2.178 | -2.174 | +0.203 | +0.171 | +0.202 | 72.8 | 132.7 | 2 | 33 |
| `dbtl_r2_temporal` | readout_pooled_l | -2.039 | -2.178 | -2.174 | -0.045 | +0.171 | +0.202 | 129.0 | 132.7 | 6 | 37 |
| `dbtl_r3_grouped` | pooled | +0.497 | +0.113 | +0.397 | +0.702 | +0.489 | +0.590 | 40.1 | 57.4 | 21 | 52 |
| `dbtl_r3_temporal` | cohead | +0.187 | +0.394 | +0.397 | +0.362 | +0.584 | +0.590 | 52.9 | 45.5 | 4 | 35 |
| `dbtl_r3_temporal` | cohead | +0.202 | +0.394 | +0.397 | +0.393 | +0.584 | +0.590 | 52.0 | 45.5 | 3 | 34 |
| `dbtl_r3_temporal` | flux_cohead | +0.138 | +0.394 | +0.397 | +0.647 | +0.584 | +0.590 | 52.3 | 45.5 | 80 | 111 |
| `dbtl_r3_temporal` | flux_titer | +0.403 | +0.394 | +0.397 | +0.760 | +0.584 | +0.590 | 44.6 | 45.5 | 83 | 114 |
| `dbtl_r3_temporal` | flux_titer | +0.256 | +0.394 | +0.397 | +0.781 | +0.584 | +0.590 | 49.2 | 45.5 | 88 | 119 |
| `dbtl_r3_temporal` | genslm-greg | -2.230 | +0.394 | +0.397 | -0.052 | +0.584 | +0.590 | 113.7 | 45.5 | 71 | 102 |
| `dbtl_r3_temporal` | genslm-greg | -2.219 | +0.394 | +0.397 | -0.376 | +0.584 | +0.590 | 113.5 | 45.5 | 16 | 47 |
| `dbtl_r3_temporal` | genslm-nogreg | -2.309 | +0.394 | +0.397 | -0.017 | +0.584 | +0.590 | 115.3 | 45.5 | 11 | 42 |
| `dbtl_r3_temporal` | genslm-nogreg | -1.420 | +0.394 | +0.397 | +0.205 | +0.584 | +0.590 | 97.0 | 45.5 | 3 | 34 |
| `dbtl_r3_temporal` | genslm_id64-greg | -2.288 | +0.394 | +0.397 | +0.273 | +0.584 | +0.590 | 114.9 | 45.5 | 20 | 51 |
| `dbtl_r3_temporal` | genslm_id64-greg | -2.075 | +0.394 | +0.397 | +0.170 | +0.584 | +0.590 | 110.6 | 45.5 | 10 | 41 |
| `dbtl_r3_temporal` | genslm_id64-nogreg | -2.278 | +0.394 | +0.397 | -0.088 | +0.584 | +0.590 | 114.7 | 45.5 | 13 | 44 |
| `dbtl_r3_temporal` | genslm_id64-nogreg | -2.305 | +0.394 | +0.397 | +0.136 | +0.584 | +0.590 | 115.2 | 45.5 | 31 | 62 |
| `dbtl_r3_temporal` | label_cohead | -0.105 | +0.394 | +0.397 | +0.270 | +0.584 | +0.590 | 65.8 | 45.5 | 2 | 33 |
| `dbtl_r3_temporal` | label_cohead | +0.182 | +0.394 | +0.397 | +0.423 | +0.584 | +0.590 | 54.0 | 45.5 | 3 | 34 |
| `dbtl_r3_temporal` | label_protinput | +0.157 | +0.394 | +0.397 | +0.315 | +0.584 | +0.590 | 54.5 | 45.5 | 2 | 33 |
| `dbtl_r3_temporal` | label_protinput | +0.137 | +0.394 | +0.397 | +0.267 | +0.584 | +0.590 | 54.8 | 45.5 | 2 | 33 |
| `dbtl_r3_temporal` | label_titer | -0.010 | +0.394 | +0.397 | +0.535 | +0.584 | +0.590 | 57.5 | 45.5 | 3 | 34 |
| `dbtl_r3_temporal` | label_titer | +0.038 | +0.394 | +0.397 | +0.377 | +0.584 | +0.590 | 55.4 | 45.5 | 2 | 33 |
| `dbtl_r3_temporal` | onehot-greg | +0.088 | +0.394 | +0.397 | +0.531 | +0.584 | +0.590 | 55.2 | 45.5 | 3 | 34 |
| `dbtl_r3_temporal` | onehot-greg | +0.143 | +0.394 | +0.397 | +0.460 | +0.584 | +0.590 | 53.4 | 45.5 | 2 | 33 |
| `dbtl_r3_temporal` | onehot-nogreg | -0.030 | +0.394 | +0.397 | +0.362 | +0.584 | +0.590 | 57.5 | 45.5 | 5 | 36 |
| `dbtl_r3_temporal` | onehot-nogreg | -0.434 | +0.394 | +0.397 | +0.234 | +0.584 | +0.590 | 67.7 | 45.5 | 12 | 43 |
| `dbtl_r3_temporal` | pooled | +0.456 | +0.394 | +0.397 | +0.727 | +0.584 | +0.590 | 41.4 | 45.5 | 9 | 40 |
| `dbtl_r3_temporal` | pooled | +0.261 | +0.394 | +0.397 | +0.552 | +0.584 | +0.590 | 46.1 | 45.5 | 14 | 45 |
| `dbtl_r3_temporal` | readout_flux_l | -0.674 | +0.394 | +0.397 | -0.044 | +0.584 | +0.590 | 74.0 | 45.5 | 61 | 92 |
| `dbtl_r3_temporal` | readout_flux_m | +0.436 | +0.394 | +0.397 | +0.662 | +0.584 | +0.590 | 42.0 | 45.5 | 68 | 99 |
| `dbtl_r3_temporal` | readout_flux_s | -0.715 | +0.394 | +0.397 | +0.771 | +0.584 | +0.590 | 82.8 | 45.5 | 81 | 112 |
| `dbtl_r3_temporal` | readout_pooled | +0.175 | +0.394 | +0.397 | +0.522 | +0.584 | +0.590 | 52.6 | 45.5 | 3 | 34 |
| `dbtl_r3_temporal` | readout_pooled_l | -2.160 | +0.394 | +0.397 | +0.203 | +0.584 | +0.590 | 112.3 | 45.5 | 40 | 71 |
| `dbtl_r4_grouped` | pooled | -0.091 | -0.153 | +0.163 | +0.240 | +0.260 | +0.412 | 126.0 | 123.5 | 34 | 65 |
| `dbtl_r4_temporal` | cohead | +0.014 | +0.163 | +0.163 | +0.303 | +0.412 | +0.412 | 110.6 | 105.3 | 20 | 51 |
| `dbtl_r4_temporal` | cohead | +0.145 | +0.163 | +0.163 | +0.513 | +0.412 | +0.412 | 103.4 | 105.3 | 19 | 50 |
| `dbtl_r4_temporal` | flux_titer | -0.198 | +0.163 | +0.163 | +0.276 | +0.412 | +0.412 | 122.4 | 105.3 | 75 | 106 |
| `dbtl_r4_temporal` | flux_titer | -0.063 | +0.163 | +0.163 | +0.451 | +0.412 | +0.412 | 115.6 | 105.3 | 75 | 106 |
| `dbtl_r4_temporal` | genslm-greg | -0.744 | +0.163 | +0.163 | -0.270 | +0.412 | +0.412 | 154.1 | 105.3 | 32 | 63 |
| `dbtl_r4_temporal` | genslm-greg | -0.852 | +0.163 | +0.163 | +0.224 | +0.412 | +0.412 | 159.9 | 105.3 | 20 | 51 |
| `dbtl_r4_temporal` | genslm-nogreg | -0.168 | +0.163 | +0.163 | +0.229 | +0.412 | +0.412 | 122.7 | 105.3 | 1 | 32 |
| `dbtl_r4_temporal` | genslm-nogreg | -0.028 | +0.163 | +0.163 | -0.177 | +0.412 | +0.412 | 115.3 | 105.3 | 0 | 31 |
| `dbtl_r4_temporal` | genslm_id64-greg | -0.575 | +0.163 | +0.163 | +0.474 | +0.412 | +0.412 | 145.4 | 105.3 | 104 | 135 |
| `dbtl_r4_temporal` | genslm_id64-greg | -0.874 | +0.163 | +0.163 | +0.530 | +0.412 | +0.412 | 161.0 | 105.3 | 117 | 148 |
| `dbtl_r4_temporal` | genslm_id64-nogreg | -0.773 | +0.163 | +0.163 | +0.236 | +0.412 | +0.412 | 155.7 | 105.3 | 45 | 76 |
| `dbtl_r4_temporal` | genslm_id64-nogreg | -0.789 | +0.163 | +0.163 | +0.194 | +0.412 | +0.412 | 156.5 | 105.3 | 19 | 50 |
| `dbtl_r4_temporal` | label_cohead | -0.050 | +0.163 | +0.163 | +0.340 | +0.412 | +0.412 | 112.4 | 105.3 | 19 | 50 |
| `dbtl_r4_temporal` | label_cohead | +0.099 | +0.163 | +0.163 | +0.462 | +0.412 | +0.412 | 108.9 | 105.3 | 21 | 52 |
| `dbtl_r4_temporal` | label_protinput | -0.149 | +0.163 | +0.163 | +0.416 | +0.412 | +0.412 | 122.2 | 105.3 | 21 | 52 |
| `dbtl_r4_temporal` | label_protinput | -0.133 | +0.163 | +0.163 | +0.395 | +0.412 | +0.412 | 120.9 | 105.3 | 28 | 59 |
| `dbtl_r4_temporal` | label_titer | -0.088 | +0.163 | +0.163 | +0.337 | +0.412 | +0.412 | 114.2 | 105.3 | 30 | 61 |
| `dbtl_r4_temporal` | label_titer | +0.013 | +0.163 | +0.163 | +0.411 | +0.412 | +0.412 | 111.3 | 105.3 | 9 | 40 |
| `dbtl_r4_temporal` | onehot-greg | -0.039 | +0.163 | +0.163 | +0.308 | +0.412 | +0.412 | 111.6 | 105.3 | 33 | 64 |
| `dbtl_r4_temporal` | onehot-greg | +0.036 | +0.163 | +0.163 | +0.441 | +0.412 | +0.412 | 111.5 | 105.3 | 14 | 45 |
| `dbtl_r4_temporal` | onehot-nogreg | +0.024 | +0.163 | +0.163 | +0.357 | +0.412 | +0.412 | 113.0 | 105.3 | 64 | 95 |
| `dbtl_r4_temporal` | onehot-nogreg | +0.081 | +0.163 | +0.163 | +0.390 | +0.412 | +0.412 | 109.4 | 105.3 | 44 | 75 |
| `dbtl_r4_temporal` | pooled | +0.132 | +0.163 | +0.163 | +0.430 | +0.412 | +0.412 | 106.5 | 105.3 | 35 | 66 |
| `dbtl_r4_temporal` | readout_flux_l | -0.114 | +0.163 | +0.163 | -0.191 | +0.412 | +0.412 | 119.3 | 105.3 | 49 | 80 |
| `dbtl_r4_temporal` | readout_flux_m | -0.003 | +0.163 | +0.163 | +0.409 | +0.412 | +0.412 | 114.7 | 105.3 | 111 | 142 |
| `dbtl_r4_temporal` | readout_flux_s | -0.146 | +0.163 | +0.163 | +0.200 | +0.412 | +0.412 | 119.2 | 105.3 | 94 | 125 |
| `dbtl_r4_temporal` | readout_pooled | -0.018 | +0.163 | +0.163 | +0.323 | +0.412 | +0.412 | 110.0 | 105.3 | 27 | 58 |
| `dbtl_r4_temporal` | readout_pooled_l | -0.079 | +0.163 | +0.163 | -0.027 | +0.412 | +0.412 | 117.0 | 105.3 | 4 | 35 |
| `dbtl_r5_grouped` | pooled | -0.034 | +0.328 | +0.264 | +0.741 | +0.624 | +0.620 | 100.4 | 87.9 | 24 | 55 |
| `dbtl_r5_temporal` | cohead | -0.030 | +0.264 | +0.264 | +0.651 | +0.620 | +0.620 | 105.8 | 90.4 | 24 | 55 |
| `dbtl_r5_temporal` | cohead | +0.259 | +0.264 | +0.264 | +0.605 | +0.620 | +0.620 | 94.5 | 90.4 | 2 | 33 |
| `dbtl_r5_temporal` | flux_titer | +0.231 | +0.264 | +0.264 | +0.647 | +0.620 | +0.620 | 96.3 | 90.4 | 55 | 86 |
| `dbtl_r5_temporal` | flux_titer | +0.147 | +0.264 | +0.264 | +0.653 | +0.620 | +0.620 | 88.5 | 90.4 | 52 | 83 |
| `dbtl_r5_temporal` | genslm-greg | -1.125 | +0.264 | +0.264 | +0.416 | +0.620 | +0.620 | 174.1 | 90.4 | 10 | 41 |
| `dbtl_r5_temporal` | genslm-greg | -1.100 | +0.264 | +0.264 | +0.503 | +0.620 | +0.620 | 172.9 | 90.4 | 27 | 58 |
| `dbtl_r5_temporal` | genslm-nogreg | -0.782 | +0.264 | +0.264 | +0.058 | +0.620 | +0.620 | 157.8 | 90.4 | 2 | 33 |
| `dbtl_r5_temporal` | genslm-nogreg | -1.103 | +0.264 | +0.264 | +0.014 | +0.620 | +0.620 | 173.1 | 90.4 | 26 | 57 |
| `dbtl_r5_temporal` | genslm_id64-greg | -1.024 | +0.264 | +0.264 | -0.218 | +0.620 | +0.620 | 169.2 | 90.4 | 12 | 43 |
| `dbtl_r5_temporal` | genslm_id64-greg | -0.898 | +0.264 | +0.264 | +0.160 | +0.620 | +0.620 | 163.4 | 90.4 | 30 | 61 |
| `dbtl_r5_temporal` | genslm_id64-nogreg | -0.775 | +0.264 | +0.264 | +0.106 | +0.620 | +0.620 | 157.4 | 90.4 | 12 | 43 |
| `dbtl_r5_temporal` | genslm_id64-nogreg | -1.105 | +0.264 | +0.264 | -0.351 | +0.620 | +0.620 | 173.1 | 90.4 | 27 | 58 |
| `dbtl_r5_temporal` | label_cohead | +0.189 | +0.264 | +0.264 | +0.434 | +0.620 | +0.620 | 104.9 | 90.4 | 2 | 33 |
| `dbtl_r5_temporal` | label_cohead | +0.295 | +0.264 | +0.264 | +0.577 | +0.620 | +0.620 | 91.6 | 90.4 | 3 | 34 |
| `dbtl_r5_temporal` | label_protinput | +0.132 | +0.264 | +0.264 | +0.198 | +0.620 | +0.620 | 108.7 | 90.4 | 1 | 32 |
| `dbtl_r5_temporal` | label_protinput | +0.174 | +0.264 | +0.264 | +0.414 | +0.620 | +0.620 | 108.2 | 90.4 | 2 | 33 |
| `dbtl_r5_temporal` | label_titer | +0.090 | +0.264 | +0.264 | +0.681 | +0.620 | +0.620 | 96.9 | 90.4 | 17 | 48 |
| `dbtl_r5_temporal` | label_titer | +0.234 | +0.264 | +0.264 | +0.420 | +0.620 | +0.620 | 99.0 | 90.4 | 5 | 36 |
| `dbtl_r5_temporal` | onehot-greg | +0.179 | +0.264 | +0.264 | +0.495 | +0.620 | +0.620 | 102.0 | 90.4 | 4 | 35 |
| `dbtl_r5_temporal` | onehot-greg | +0.307 | +0.264 | +0.264 | +0.551 | +0.620 | +0.620 | 90.7 | 90.4 | 4 | 35 |
| `dbtl_r5_temporal` | onehot-nogreg | +0.171 | +0.264 | +0.264 | +0.524 | +0.620 | +0.620 | 103.9 | 90.4 | 23 | 54 |
| `dbtl_r5_temporal` | onehot-nogreg | +0.300 | +0.264 | +0.264 | +0.685 | +0.620 | +0.620 | 86.3 | 90.4 | 39 | 70 |
| `dbtl_r5_temporal` | pooled | +0.202 | +0.264 | +0.264 | +0.559 | +0.620 | +0.620 | 104.8 | 90.4 | 8 | 39 |
| `dbtl_r5_temporal` | pooled | -0.061 | +0.264 | +0.264 | +0.653 | +0.620 | +0.620 | 100.8 | 90.4 | 38 | 69 |
| `dbtl_r5_temporal` | readout_flux_l | -0.004 | +0.264 | +0.264 | +0.402 | +0.620 | +0.620 | 114.1 | 90.4 | 22 | 53 |
| `dbtl_r5_temporal` | readout_flux_m | +0.316 | +0.264 | +0.264 | +0.627 | +0.620 | +0.620 | 86.9 | 90.4 | 37 | 68 |
| `dbtl_r5_temporal` | readout_flux_s | +0.119 | +0.264 | +0.264 | +0.553 | +0.620 | +0.620 | 89.3 | 90.4 | 49 | 80 |
| `dbtl_r5_temporal` | readout_pooled | +0.223 | +0.264 | +0.264 | +0.607 | +0.620 | +0.620 | 90.4 | 90.4 | 14 | 45 |
| `dbtl_r5_temporal` | readout_pooled_l | -0.286 | +0.264 | +0.264 | +0.080 | +0.620 | +0.620 | 126.5 | 90.4 | 1 | 32 |
| `dbtl_r6_grouped` | pooled | -0.196 | +0.081 | +0.016 | +0.476 | +0.457 | +0.459 | 157.6 | 160.6 | 66 | 97 |
| `dbtl_r6_temporal` | cohead | +0.264 | +0.081 | +0.016 | +0.513 | +0.457 | +0.459 | 136.8 | 160.6 | 9 | 40 |
| `dbtl_r6_temporal` | cohead | +0.270 | +0.081 | +0.016 | +0.567 | +0.457 | +0.459 | 131.8 | 160.6 | 8 | 39 |
| `dbtl_r6_temporal` | cohead_w01 | +0.074 | +0.081 | +0.016 | +0.412 | +0.457 | +0.459 | 147.1 | 160.6 | 18 | 49 |
| `dbtl_r6_temporal` | flux | +0.012 | +0.081 | +0.016 | +0.619 | +0.457 | +0.459 | 149.9 | 160.6 | 21 | 52 |
| `dbtl_r6_temporal` | flux_titer | +0.272 | +0.081 | +0.016 | +0.553 | +0.457 | +0.459 | 125.1 | 160.6 | 85 | 116 |
| `dbtl_r6_temporal` | flux_titer | +0.321 | +0.081 | +0.016 | +0.595 | +0.457 | +0.459 | 122.6 | 160.6 | 52 | 83 |
| `dbtl_r6_temporal` | genslm-greg | -0.136 | +0.081 | +0.016 | -0.032 | +0.457 | +0.459 | 159.4 | 160.6 | 77 | 108 |
| `dbtl_r6_temporal` | genslm-greg | -0.134 | +0.081 | +0.016 | +0.170 | +0.457 | +0.459 | 159.4 | 160.6 | 43 | 74 |
| `dbtl_r6_temporal` | genslm-nogreg | -0.060 | +0.081 | +0.016 | -0.010 | +0.457 | +0.459 | 160.3 | 160.6 | 14 | 45 |
| `dbtl_r6_temporal` | genslm-nogreg | -0.173 | +0.081 | +0.016 | -0.158 | +0.457 | +0.459 | 159.7 | 160.6 | 23 | 54 |
| `dbtl_r6_temporal` | genslm_id64-greg | -0.117 | +0.081 | +0.016 | +0.029 | +0.457 | +0.459 | 159.0 | 160.6 | 66 | 97 |
| `dbtl_r6_temporal` | genslm_id64-greg | -0.131 | +0.081 | +0.016 | +0.186 | +0.457 | +0.459 | 159.4 | 160.6 | 57 | 88 |
| `dbtl_r6_temporal` | genslm_id64-nogreg | -0.135 | +0.081 | +0.016 | -0.286 | +0.457 | +0.459 | 159.4 | 160.6 | 21 | 52 |
| `dbtl_r6_temporal` | genslm_id64-nogreg | -0.131 | +0.081 | +0.016 | +0.268 | +0.457 | +0.459 | 159.4 | 160.6 | 36 | 67 |
| `dbtl_r6_temporal` | label_cohead | +0.326 | +0.081 | +0.016 | +0.617 | +0.457 | +0.459 | 125.2 | 160.6 | 12 | 43 |
| `dbtl_r6_temporal` | label_cohead | +0.295 | +0.081 | +0.016 | +0.620 | +0.457 | +0.459 | 128.9 | 160.6 | 9 | 40 |
| `dbtl_r6_temporal` | label_protinput | +0.434 | +0.081 | +0.016 | +0.640 | +0.457 | +0.459 | 112.0 | 160.6 | 14 | 45 |
| `dbtl_r6_temporal` | label_protinput | +0.370 | +0.081 | +0.016 | +0.663 | +0.457 | +0.459 | 121.5 | 160.6 | 4 | 35 |
| `dbtl_r6_temporal` | label_titer | +0.286 | +0.081 | +0.016 | +0.613 | +0.457 | +0.459 | 122.2 | 160.6 | 12 | 43 |
| `dbtl_r6_temporal` | label_titer | +0.408 | +0.081 | +0.016 | +0.632 | +0.457 | +0.459 | 117.4 | 160.6 | 7 | 38 |
| `dbtl_r6_temporal` | onehot-greg | +0.271 | +0.081 | +0.016 | +0.632 | +0.457 | +0.459 | 129.9 | 160.6 | 14 | 45 |
| `dbtl_r6_temporal` | onehot-greg | +0.409 | +0.081 | +0.016 | +0.586 | +0.457 | +0.459 | 123.6 | 160.6 | 5 | 36 |
| `dbtl_r6_temporal` | onehot-nogreg | +0.354 | +0.081 | +0.016 | +0.576 | +0.457 | +0.459 | 118.9 | 160.6 | 28 | 59 |
| `dbtl_r6_temporal` | onehot-nogreg | -0.082 | +0.081 | +0.016 | +0.519 | +0.457 | +0.459 | 150.5 | 160.6 | 38 | 69 |
| `dbtl_r6_temporal` | pooled | +0.218 | +0.081 | +0.016 | +0.486 | +0.457 | +0.459 | 134.0 | 160.6 | 19 | 50 |
| `dbtl_r6_temporal` | pooled | +0.258 | +0.081 | +0.016 | +0.501 | +0.457 | +0.459 | 138.5 | 160.6 | 9 | 40 |
| `dbtl_r6_temporal` | pooled | +0.185 | +0.081 | +0.016 | +0.526 | +0.457 | +0.459 | 140.8 | 160.6 | 16 | 47 |
| `dbtl_r6_temporal` | readout_flux_l | +0.106 | +0.081 | +0.016 | +0.601 | +0.457 | +0.459 | 156.7 | 160.6 | 28 | 59 |
| `dbtl_r6_temporal` | readout_flux_m | +0.249 | +0.081 | +0.016 | +0.542 | +0.457 | +0.459 | 135.0 | 160.6 | 83 | 114 |
| `dbtl_r6_temporal` | readout_flux_s | -0.920 | +0.081 | +0.016 | +0.561 | +0.457 | +0.459 | 156.7 | 160.6 | 87 | 118 |
| `dbtl_r6_temporal` | readout_pooled | +0.310 | +0.081 | +0.016 | +0.607 | +0.457 | +0.459 | 127.0 | 160.6 | 14 | 45 |
| `dbtl_r6_temporal` | readout_pooled_l | -0.070 | +0.081 | +0.016 | -0.199 | +0.457 | +0.459 | 171.7 | 160.6 | 1 | 32 |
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

**The two scatters.** Across the 5 `design_random` splits, measured HERE on this store: CGT design R-squared +0.523 with standard deviation 0.245, CGT design Spearman +0.717 with standard deviation 0.162, ridge design R-squared +0.414 with standard deviation 0.076. That is split-to-split spread, a different random partition of the designs each time, NOT the initialization scatter of one fit.

**The initialization scatter is now MEASURED on this store**, and no longer carried over from the KG 4.0 trial. One configuration run at three or more seeds gives the standard deviation of its design score; each gap is compared against the LARGEST such group OF ITS OWN METRIC, so it is judged against the worst configuration measured rather than an average, and never against a standard deviation on another scale. Spearman 0.076 from dbtl_r6_temporal (pooled, 3 seeds) sd 0.023; design_random_s0 (pooled, 3 seeds) sd 0.076. R-squared 0.038 from dbtl_r6_temporal (pooled, 3 seeds) sd 0.037; design_random_s0 (pooled, 3 seeds) sd 0.038. The carried number was 0.062 on the Spearman scale, so the measured Spearman scatter is the WIDER of the two and fewer gaps are distinguishable than the carried number implied.
