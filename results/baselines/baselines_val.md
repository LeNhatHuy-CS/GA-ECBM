# CBM / CEM baselines and ECBM (keep-image) with wrong answers, CelebA, val split

Plan and criteria: results/baselines/PLAN.md (written before these runs). ρ: share of the verified concepts answered wrongly (same draws as results/noise/PLAN.md). Mean ± SD over the seeds (ddof = 1); harm / help: images turned correct → wrong / wrong → correct, in %, averaged over the levels > 0.

## Without intervention

| Model | n | Class acc | Concept acc | Concept Macro F1 | Overall concept acc |
|---|---|---|---|---|---|
| GA-ECBM | 3 | 0.394 ± 0.009 | 0.884 ± 0.002 | – | 0.507 ± 0.005 |
| ECBM (official) | 3 | 0.379 ± 0.009 | 0.885 ± 0.003 | – | 0.504 ± 0.009 |
| ECBM (keep-image) | 3 | 0.379 ± 0.009 | 0.885 ± 0.003 | – | 0.504 ± 0.009 |
| CBM | 3 | 0.327 ± 0.013 | 0.882 ± 0.003 | 0.881 ± 0.003 | 0.491 ± 0.009 |
| CEM | 3 | 0.380 ± 0.009 | 0.881 ± 0.002 | 0.881 ± 0.002 | 0.491 ± 0.004 |

Against the ECBM paper (Table 1, ResNet-101, five seeds; comparable = ours at most 3 points below the published value, or above):

| Model | Metric | Ours | Published | Comparable |
|---|---|---|---|---|
| CBM | concept_accuracy | 0.882 | 0.837 | yes |
| CBM | overall_concept_accuracy | 0.491 | 0.381 | yes |
| CBM | class_accuracy | 0.327 | 0.246 | yes |
| CEM | concept_accuracy | 0.881 | 0.867 | yes |
| CEM | overall_concept_accuracy | 0.491 | 0.457 | yes |
| CEM | class_accuracy | 0.380 | 0.330 | yes |

## Interventions

| Model | ρ | n | Int. AUC | Harm % | Help % | Help − harm % | Class acc, all verified |
|---|---|---|---|---|---|---|---|
| GA-ECBM | 0.0 | 3 | 0.423 ± 0.004 | 0.161 ± 0.115 | 3.696 ± 0.631 | 3.535 ± 0.704 | 0.466 ± 0.004 |
| GA-ECBM | 0.1 | 3 | 0.414 ± 0.006 | 0.732 ± 0.166 | 3.095 ± 0.567 | 2.364 ± 0.573 | 0.441 ± 0.004 |
| GA-ECBM | 0.2 | 3 | 0.405 ± 0.009 | 1.311 ± 0.293 | 2.682 ± 0.281 | 1.371 ± 0.271 | 0.421 ± 0.009 |
| ECBM (official) | 0.0 | 3 | 0.306 ± 0.065 | 20.744 ± 4.319 | 13.550 ± 2.879 | -7.194 ± 7.063 | 0.389 ± 0.094 |
| ECBM (official) | 0.1 | 3 | 0.242 ± 0.038 | 24.665 ± 2.239 | 9.841 ± 1.857 | -14.824 ± 3.941 | 0.245 ± 0.042 |
| ECBM (official) | 0.2 | 3 | 0.193 ± 0.021 | 27.573 ± 1.035 | 6.987 ± 1.072 | -20.587 ± 2.005 | 0.147 ± 0.014 |
| ECBM (keep-image) | 0.0 | 3 | 0.428 ± 0.050 | 7.326 ± 3.681 | 13.489 ± 1.863 | 6.164 ± 5.517 | 0.528 ± 0.080 |
| ECBM (keep-image) | 0.1 | 3 | 0.374 ± 0.041 | 10.758 ± 3.174 | 10.386 ± 1.327 | -0.372 ± 4.466 | 0.401 ± 0.057 |
| ECBM (keep-image) | 0.2 | 3 | 0.332 ± 0.033 | 13.309 ± 2.803 | 8.031 ± 0.727 | -5.278 ± 3.500 | 0.314 ± 0.045 |
| CBM | 0.0 | 3 | 0.445 ± 0.009 | 0.146 ± 0.123 | 14.181 ± 0.448 | 14.035 ± 0.485 | 0.587 ± 0.004 |
| CBM | 0.1 | 3 | 0.349 ± 0.008 | 7.506 ± 0.113 | 10.040 ± 0.687 | 2.535 ± 0.600 | 0.368 ± 0.002 |
| CBM | 0.2 | 3 | 0.271 ± 0.007 | 13.446 ± 0.205 | 6.950 ± 0.513 | -6.496 ± 0.697 | 0.216 ± 0.001 |
| CEM | 0.0 | 3 | 0.503 ± 0.016 | 0.023 ± 0.020 | 14.604 ± 1.120 | 14.581 ± 1.135 | 0.654 ± 0.028 |
| CEM | 0.1 | 3 | 0.444 ± 0.015 | 4.001 ± 0.183 | 11.586 ± 1.012 | 7.585 ± 1.074 | 0.516 ± 0.025 |
| CEM | 0.2 | 3 | 0.393 ± 0.012 | 7.340 ± 0.082 | 8.829 ± 0.478 | 1.489 ± 0.475 | 0.399 ± 0.015 |

Per seed (Int. AUC / Harm %):

| Model | ρ | seed 42 | seed 123 | seed 2026 |
|---|---|---|---|---|
| GA-ECBM | 0.0 | 0.426 / 0.058 | 0.424 / 0.285 | 0.419 / 0.141 |
| GA-ECBM | 0.1 | 0.419 / 0.547 | 0.415 / 0.779 | 0.407 / 0.868 |
| GA-ECBM | 0.2 | 0.410 / 1.070 | 0.411 / 1.225 | 0.395 / 1.638 |
| ECBM (official) | 0.0 | 0.376 / 16.067 | 0.295 / 21.584 | 0.248 / 24.581 |
| ECBM (official) | 0.1 | 0.283 / 22.258 | 0.236 / 25.051 | 0.208 / 26.686 |
| ECBM (official) | 0.2 | 0.217 / 26.438 | 0.185 / 27.817 | 0.176 / 28.465 |
| ECBM (keep-image) | 0.0 | 0.481 / 3.674 | 0.423 / 7.269 | 0.381 / 11.035 |
| ECBM (keep-image) | 0.1 | 0.415 / 7.768 | 0.371 / 10.418 | 0.334 / 14.089 |
| ECBM (keep-image) | 0.2 | 0.368 / 10.501 | 0.324 / 13.318 | 0.303 / 16.107 |
| CBM | 0.0 | 0.436 / 0.069 | 0.446 / 0.288 | 0.454 / 0.081 |
| CBM | 0.1 | 0.340 / 7.587 | 0.349 / 7.554 | 0.356 / 7.376 |
| CBM | 0.2 | 0.263 / 13.283 | 0.273 / 13.380 | 0.277 / 13.677 |
| CEM | 0.0 | 0.490 / 0.035 | 0.521 / 0.000 | 0.497 / 0.035 |
| CEM | 0.1 | 0.432 / 4.125 | 0.462 / 4.087 | 0.440 / 3.791 |
| CEM | 0.2 | 0.386 / 7.384 | 0.407 / 7.391 | 0.386 / 7.246 |

## Verdicts

GA-ECBM vs CBM, ρ = 0.0: int. AUC GA-ECBM − CBM -0.022 ± 0.013 (per seed -0.010, -0.022, -0.035; criterion not met); harm CBM − GA-ECBM -0.015 ± 0.039 points (per seed 0.012, 0.003, -0.060; criterion not met) → **NOT BETTER**. CBM has the higher int. AUC by the same margin.

GA-ECBM vs CBM, ρ = 0.1: int. AUC GA-ECBM − CBM 0.065 ± 0.014 (per seed 0.078, 0.066, 0.051; criterion met); harm CBM − GA-ECBM 6.774 ± 0.266 points (per seed 7.040, 6.775, 6.508; criterion met) → **BETTER**.

GA-ECBM vs CBM, ρ = 0.2: int. AUC GA-ECBM − CBM 0.135 ± 0.015 (per seed 0.147, 0.138, 0.118; criterion met); harm CBM − GA-ECBM 12.135 ± 0.088 points (per seed 12.213, 12.154, 12.039; criterion met) → **BETTER**.

GA-ECBM vs CEM, ρ = 0.0: int. AUC GA-ECBM − CEM -0.080 ± 0.017 (per seed -0.064, -0.097, -0.078; criterion not met); harm CEM − GA-ECBM -0.138 ± 0.134 points (per seed -0.023, -0.285, -0.106; criterion not met) → **NOT BETTER**. CEM has the higher int. AUC by the same margin.

GA-ECBM vs CEM, ρ = 0.1: int. AUC GA-ECBM − CEM -0.031 ± 0.016 (per seed -0.013, -0.046, -0.033; criterion not met); harm CEM − GA-ECBM 3.269 ± 0.329 points (per seed 3.578, 3.308, 2.923; criterion met) → **PARTLY**. CEM has the higher int. AUC by the same margin.

GA-ECBM vs CEM, ρ = 0.2: int. AUC GA-ECBM − CEM 0.012 ± 0.010 (per seed 0.024, 0.004, 0.009; criterion not met); harm CEM − GA-ECBM 6.029 ± 0.372 points (per seed 6.314, 6.166, 5.608; criterion met) → **PARTLY**.

GA-ECBM vs ECBM (keep-image), ρ = 0.1: int. AUC GA-ECBM − ECBM (keep-image) 0.040 ± 0.035 (per seed 0.003, 0.044, 0.073; criterion met); harm ECBM (keep-image) − GA-ECBM 10.027 ± 3.019 points (per seed 7.221, 9.639, 13.221; criterion met) → **KEPT**. Drop of int. AUC from ρ = 0, ECBM (keep-image) minus GA-ECBM: 0.045 ± 0.012 → **GA-ECBM degrades less**.

GA-ECBM vs ECBM (keep-image), ρ = 0.2: int. AUC GA-ECBM − ECBM (keep-image) 0.074 ± 0.028 (per seed 0.042, 0.087, 0.092; criterion met); harm ECBM (keep-image) − GA-ECBM 11.998 ± 2.521 points (per seed 9.430, 12.093, 14.469; criterion met) → **KEPT**. Drop of int. AUC from ρ = 0, ECBM (keep-image) minus GA-ECBM: 0.079 ± 0.022 → **GA-ECBM degrades less**.

## Mean class accuracy per verified ratio

| Model | ρ | 0.000 | 0.167 | 0.333 | 0.500 | 0.667 | 0.833 | 1.000 |
|---|---|---|---|---|---|---|---|---|
| GA-ECBM | 0.0 | 0.394 | 0.401 | 0.409 | 0.420 | 0.433 | 0.447 | 0.466 |
| GA-ECBM | 0.1 | 0.394 | 0.399 | 0.405 | 0.412 | 0.420 | 0.429 | 0.441 |
| GA-ECBM | 0.2 | 0.394 | 0.396 | 0.400 | 0.405 | 0.409 | 0.415 | 0.421 |
| ECBM (official) | 0.0 | 0.379 | 0.239 | 0.262 | 0.287 | 0.317 | 0.349 | 0.389 |
| ECBM (official) | 0.1 | 0.379 | 0.221 | 0.224 | 0.228 | 0.231 | 0.237 | 0.245 |
| ECBM (official) | 0.2 | 0.379 | 0.203 | 0.190 | 0.176 | 0.167 | 0.157 | 0.147 |
| ECBM (keep-image) | 0.0 | 0.379 | 0.366 | 0.391 | 0.420 | 0.452 | 0.488 | 0.528 |
| ECBM (keep-image) | 0.1 | 0.379 | 0.352 | 0.362 | 0.370 | 0.378 | 0.389 | 0.401 |
| ECBM (keep-image) | 0.2 | 0.379 | 0.338 | 0.333 | 0.328 | 0.325 | 0.319 | 0.314 |
| CBM | 0.0 | 0.327 | 0.360 | 0.398 | 0.439 | 0.484 | 0.533 | 0.587 |
| CBM | 0.1 | 0.327 | 0.334 | 0.342 | 0.349 | 0.356 | 0.362 | 0.368 |
| CBM | 0.2 | 0.327 | 0.308 | 0.289 | 0.271 | 0.252 | 0.234 | 0.216 |
| CEM | 0.0 | 0.380 | 0.414 | 0.453 | 0.495 | 0.543 | 0.595 | 0.654 |
| CEM | 0.1 | 0.380 | 0.400 | 0.420 | 0.443 | 0.466 | 0.490 | 0.516 |
| CEM | 0.2 | 0.380 | 0.386 | 0.392 | 0.395 | 0.398 | 0.399 | 0.399 |

