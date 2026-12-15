# CBM / CEM baselines and ECBM (keep-image) with wrong answers, CelebA, test split

Plan and criteria: results/baselines/PLAN.md (written before these runs). ρ: share of the verified concepts answered wrongly (same draws as results/noise/PLAN.md). Mean ± SD over the seeds (ddof = 1); harm / help: images turned correct → wrong / wrong → correct, in %, averaged over the levels > 0.

## Without intervention

| Model | n | Class acc | Concept acc | Concept Macro F1 | Overall concept acc |
|---|---|---|---|---|---|
| GA-ECBM | 3 | 0.371 ± 0.006 | 0.882 ± 0.003 | 0.881 ± 0.002 | 0.494 ± 0.006 |
| ECBM (official) | 3 | 0.353 ± 0.006 | 0.883 ± 0.002 | 0.883 ± 0.002 | 0.489 ± 0.008 |
| ECBM (keep-image) | 3 | 0.353 ± 0.006 | 0.883 ± 0.002 | 0.883 ± 0.002 | 0.489 ± 0.008 |
| CBM | 3 | 0.314 ± 0.007 | 0.878 ± 0.005 | 0.877 ± 0.005 | 0.478 ± 0.013 |
| CEM | 3 | 0.372 ± 0.002 | 0.881 ± 0.001 | 0.880 ± 0.001 | 0.486 ± 0.005 |

Against the ECBM paper (Table 1, ResNet-101, five seeds; comparable = ours at most 3 points below the published value, or above):

| Model | Metric | Ours | Published | Comparable |
|---|---|---|---|---|
| CBM | concept_accuracy | 0.878 | 0.837 | yes |
| CBM | overall_concept_accuracy | 0.478 | 0.381 | yes |
| CBM | class_accuracy | 0.314 | 0.246 | yes |
| CEM | concept_accuracy | 0.881 | 0.867 | yes |
| CEM | overall_concept_accuracy | 0.486 | 0.457 | yes |
| CEM | class_accuracy | 0.372 | 0.330 | yes |

## Interventions

| Model | ρ | n | Int. AUC | Harm % | Help % | Help − harm % | Class acc, all verified |
|---|---|---|---|---|---|---|---|
| GA-ECBM | 0.0 | 3 | 0.399 ± 0.004 | 0.187 ± 0.083 | 3.490 ± 0.386 | 3.303 ± 0.342 | 0.438 ± 0.001 |
| GA-ECBM | 0.1 | 3 | 0.392 ± 0.004 | 0.531 ± 0.030 | 2.989 ± 0.309 | 2.458 ± 0.279 | 0.420 ± 0.003 |
| GA-ECBM | 0.2 | 3 | 0.384 ± 0.006 | 1.057 ± 0.173 | 2.605 ± 0.240 | 1.548 ± 0.069 | 0.402 ± 0.007 |
| ECBM (official) | 0.0 | 3 | 0.302 ± 0.066 | 19.072 ± 4.580 | 14.288 ± 2.537 | -4.785 ± 6.886 | 0.388 ± 0.098 |
| ECBM (official) | 0.1 | 3 | 0.238 ± 0.039 | 22.655 ± 2.618 | 10.282 ± 1.293 | -12.374 ± 3.628 | 0.243 ± 0.042 |
| ECBM (official) | 0.2 | 3 | 0.188 ± 0.021 | 25.520 ± 1.294 | 7.332 ± 0.716 | -18.187 ± 1.711 | 0.145 ± 0.012 |
| ECBM (keep-image) | 0.0 | 3 | 0.403 ± 0.054 | 7.483 ± 3.866 | 13.732 ± 1.706 | 6.249 ± 5.442 | 0.502 ± 0.078 |
| ECBM (keep-image) | 0.1 | 3 | 0.351 ± 0.045 | 10.391 ± 3.676 | 10.415 ± 0.893 | 0.024 ± 4.390 | 0.380 ± 0.058 |
| ECBM (keep-image) | 0.2 | 3 | 0.311 ± 0.041 | 12.694 ± 3.564 | 8.067 ± 0.509 | -4.627 ± 3.910 | 0.296 ± 0.047 |
| CBM | 0.0 | 3 | 0.435 ± 0.006 | 0.186 ± 0.076 | 14.443 ± 0.143 | 14.256 ± 0.171 | 0.578 ± 0.003 |
| CBM | 0.1 | 3 | 0.340 ± 0.004 | 7.362 ± 0.349 | 10.346 ± 0.438 | 2.984 ± 0.394 | 0.366 ± 0.001 |
| CBM | 0.2 | 3 | 0.264 ± 0.003 | 13.098 ± 0.304 | 7.270 ± 0.440 | -5.828 ± 0.466 | 0.215 ± 0.001 |
| CEM | 0.0 | 3 | 0.490 ± 0.008 | 0.019 ± 0.016 | 13.930 ± 1.116 | 13.911 ± 1.105 | 0.635 ± 0.018 |
| CEM | 0.1 | 3 | 0.433 ± 0.005 | 4.028 ± 0.133 | 11.201 ± 0.764 | 7.173 ± 0.736 | 0.503 ± 0.011 |
| CEM | 0.2 | 3 | 0.381 ± 0.003 | 7.801 ± 0.299 | 8.775 ± 0.421 | 0.974 ± 0.571 | 0.384 ± 0.010 |

Per seed (Int. AUC / Harm %):

| Model | ρ | seed 42 | seed 123 | seed 2026 |
|---|---|---|---|---|
| GA-ECBM | 0.0 | 0.400 / 0.099 | 0.402 / 0.200 | 0.395 / 0.262 |
| GA-ECBM | 0.1 | 0.392 / 0.517 | 0.396 / 0.510 | 0.388 / 0.564 |
| GA-ECBM | 0.2 | 0.385 / 0.980 | 0.390 / 0.937 | 0.378 / 1.255 |
| ECBM (official) | 0.0 | 0.362 / 14.491 | 0.313 / 19.074 | 0.231 / 23.652 |
| ECBM (official) | 0.1 | 0.273 / 19.953 | 0.244 / 22.833 | 0.197 / 25.180 |
| ECBM (official) | 0.2 | 0.206 / 24.293 | 0.194 / 25.394 | 0.165 / 26.873 |
| ECBM (keep-image) | 0.0 | 0.456 / 3.468 | 0.404 / 7.801 | 0.348 / 11.179 |
| ECBM (keep-image) | 0.1 | 0.398 / 6.402 | 0.347 / 11.126 | 0.308 / 13.643 |
| ECBM (keep-image) | 0.2 | 0.354 / 8.898 | 0.308 / 13.217 | 0.271 / 15.968 |
| CBM | 0.0 | 0.432 / 0.098 | 0.430 / 0.230 | 0.442 / 0.230 |
| CBM | 0.1 | 0.337 / 7.687 | 0.337 / 6.993 | 0.344 / 7.407 |
| CBM | 0.2 | 0.263 / 13.308 | 0.262 / 12.749 | 0.268 / 13.238 |
| CEM | 0.0 | 0.482 / 0.020 | 0.498 / 0.035 | 0.489 / 0.003 |
| CEM | 0.1 | 0.430 / 3.884 | 0.439 / 4.052 | 0.431 / 4.146 |
| CEM | 0.2 | 0.382 / 7.507 | 0.384 / 7.792 | 0.378 / 8.105 |

## Verdicts

GA-ECBM vs CBM, ρ = 0.0: int. AUC GA-ECBM − CBM -0.036 ± 0.009 (per seed -0.032, -0.028, -0.047; criterion not met); harm CBM − GA-ECBM -0.001 ± 0.031 points (per seed -0.001, 0.030, -0.032; criterion not met) → **NOT BETTER**. CBM has the higher int. AUC by the same margin.

GA-ECBM vs CBM, ρ = 0.1: int. AUC GA-ECBM − CBM 0.052 ± 0.008 (per seed 0.055, 0.059, 0.043; criterion met); harm CBM − GA-ECBM 6.832 ± 0.344 points (per seed 7.170, 6.483, 6.842; criterion met) → **BETTER**.

GA-ECBM vs CBM, ρ = 0.2: int. AUC GA-ECBM − CBM 0.120 ± 0.009 (per seed 0.122, 0.128, 0.110; criterion met); harm CBM − GA-ECBM 12.041 ± 0.262 points (per seed 12.327, 11.812, 11.983; criterion met) → **BETTER**.

GA-ECBM vs CEM, ρ = 0.0: int. AUC GA-ECBM − CEM -0.091 ± 0.007 (per seed -0.082, -0.096, -0.094; criterion not met); harm CEM − GA-ECBM -0.168 ± 0.091 points (per seed -0.078, -0.165, -0.259; criterion not met) → **NOT BETTER**. CEM has the higher int. AUC by the same margin.

GA-ECBM vs CEM, ρ = 0.1: int. AUC GA-ECBM − CEM -0.041 ± 0.003 (per seed -0.038, -0.043, -0.043; criterion not met); harm CEM − GA-ECBM 3.497 ± 0.114 points (per seed 3.367, 3.542, 3.582; criterion met) → **PARTLY**. CEM has the higher int. AUC by the same margin.

GA-ECBM vs CEM, ρ = 0.2: int. AUC GA-ECBM − CEM 0.003 ± 0.003 (per seed 0.003, 0.006, 0.001; criterion not met); harm CEM − GA-ECBM 6.744 ± 0.188 points (per seed 6.526, 6.855, 6.850; criterion met) → **PARTLY**.

GA-ECBM vs ECBM (keep-image), ρ = 0.1: int. AUC GA-ECBM − ECBM (keep-image) 0.041 ± 0.044 (per seed -0.006, 0.050, 0.080; criterion not met); harm ECBM (keep-image) − GA-ECBM 9.860 ± 3.656 points (per seed 5.885, 10.616, 13.079; criterion met) → **PARTLY**. Drop of int. AUC from ρ = 0, ECBM (keep-image) minus GA-ECBM: 0.045 ± 0.010 → **GA-ECBM degrades less**.

GA-ECBM vs ECBM (keep-image), ρ = 0.2: int. AUC GA-ECBM − ECBM (keep-image) 0.073 ± 0.039 (per seed 0.031, 0.082, 0.107; criterion met); harm ECBM (keep-image) − GA-ECBM 11.637 ± 3.443 points (per seed 7.917, 12.280, 14.713; criterion met) → **KEPT**. Drop of int. AUC from ρ = 0, ECBM (keep-image) minus GA-ECBM: 0.077 ± 0.015 → **GA-ECBM degrades less**.

## Mean class accuracy per verified ratio

| Model | ρ | 0.000 | 0.167 | 0.333 | 0.500 | 0.667 | 0.833 | 1.000 |
|---|---|---|---|---|---|---|---|---|
| GA-ECBM | 0.0 | 0.371 | 0.379 | 0.386 | 0.396 | 0.407 | 0.421 | 0.438 |
| GA-ECBM | 0.1 | 0.371 | 0.377 | 0.383 | 0.390 | 0.398 | 0.408 | 0.420 |
| GA-ECBM | 0.2 | 0.371 | 0.375 | 0.379 | 0.383 | 0.388 | 0.394 | 0.402 |
| ECBM (official) | 0.0 | 0.353 | 0.233 | 0.257 | 0.285 | 0.316 | 0.351 | 0.388 |
| ECBM (official) | 0.1 | 0.353 | 0.216 | 0.221 | 0.227 | 0.231 | 0.236 | 0.243 |
| ECBM (official) | 0.2 | 0.353 | 0.199 | 0.188 | 0.175 | 0.165 | 0.154 | 0.145 |
| ECBM (keep-image) | 0.0 | 0.353 | 0.338 | 0.365 | 0.394 | 0.427 | 0.464 | 0.502 |
| ECBM (keep-image) | 0.1 | 0.353 | 0.326 | 0.337 | 0.348 | 0.358 | 0.368 | 0.380 |
| ECBM (keep-image) | 0.2 | 0.353 | 0.314 | 0.313 | 0.310 | 0.306 | 0.300 | 0.296 |
| CBM | 0.0 | 0.314 | 0.349 | 0.387 | 0.429 | 0.474 | 0.524 | 0.578 |
| CBM | 0.1 | 0.314 | 0.323 | 0.331 | 0.340 | 0.348 | 0.357 | 0.366 |
| CBM | 0.2 | 0.314 | 0.298 | 0.281 | 0.264 | 0.247 | 0.230 | 0.215 |
| CEM | 0.0 | 0.372 | 0.405 | 0.441 | 0.482 | 0.527 | 0.578 | 0.635 |
| CEM | 0.1 | 0.372 | 0.391 | 0.410 | 0.431 | 0.453 | 0.477 | 0.503 |
| CEM | 0.2 | 0.372 | 0.377 | 0.380 | 0.383 | 0.384 | 0.385 | 0.384 |

