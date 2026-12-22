Arm minus `pooled`, same split and seed, design means. Initialization scatter measured on this store: R-squared 0.038, Spearman 0.076.

| arm | split | seeds | dR2 mean | dR2 min | dR2 max | drho mean | drho min | drho max |
|---|---|---|---|---|---|---|---|---|
| cohead | `dbtl_r1_temporal` | 1 | -0.120 | -0.120 | -0.120 | -0.192 | -0.192 | -0.192 |
| cohead | `dbtl_r2_temporal` | 1 | -0.519 | -0.519 | -0.519 | -0.346 | -0.346 | -0.346 |
| cohead | `dbtl_r3_temporal` | 1 | -0.280 | -0.280 | -0.280 | -0.366 | -0.366 | -0.366 |
| cohead | `dbtl_r4_temporal` | 1 | -0.119 | -0.119 | -0.119 | -0.126 | -0.126 | -0.126 |
| cohead | `dbtl_r5_temporal` | 1 | -0.237 | -0.237 | -0.237 | +0.106 | +0.106 | +0.106 |
| cohead | `dbtl_r6_temporal` | 1 | +0.046 | +0.046 | +0.046 | +0.029 | +0.029 | +0.029 |
| cohead | `design_random_s0` | 1 | +0.221 | +0.221 | +0.221 | +0.057 | +0.057 | +0.057 |
| cohead | `design_random_s1` | 1 | +0.194 | +0.194 | +0.194 | +0.100 | +0.100 | +0.100 |
| cohead | `design_random_s2` | 1 | -0.008 | -0.008 | -0.008 | -0.012 | -0.012 | -0.012 |
| cohead | `design_random_s3` | 1 | -0.000 | -0.000 | -0.000 | +0.019 | +0.019 | +0.019 |
| cohead | `design_random_s4` | 1 | -0.040 | -0.040 | -0.040 | +0.010 | +0.010 | +0.010 |
| cohead | `screen_gene_similarity_s0` | 1 | -0.186 | -0.186 | -0.186 | +0.146 | +0.146 | +0.146 |
| cohead_w01 | `dbtl_r6_temporal` | 1 | -0.145 | -0.145 | -0.145 | -0.071 | -0.071 | -0.071 |
| cohead_w01 | `design_random_s0` | 1 | +0.109 | +0.109 | +0.109 | -0.018 | -0.018 | -0.018 |
| flux | `dbtl_r6_temporal` | 1 | -0.207 | -0.207 | -0.207 | +0.138 | +0.138 | +0.138 |
| flux | `design_random_s0` | 1 | -0.014 | -0.014 | -0.014 | +0.043 | +0.043 | +0.043 |

`cohead`: 12 pairs. R-squared up beyond scatter 3, down 7, median -0.080. Spearman up beyond scatter 3, down 4, median +0.015.
`cohead_w01`: 2 pairs. R-squared up beyond scatter 1, down 1, median -0.018. Spearman up beyond scatter 0, down 0, median -0.045.
`flux`: 2 pairs. R-squared up beyond scatter 0, down 1, median -0.110. Spearman up beyond scatter 1, down 0, median +0.091.
