# NORI scorecard

**NORI score** is the headline number: arithmetic mean of the five axes, scaled to [0, 100]. Higher is more native. Per-axis scores are in [0, 1] where 1.0 matches the native distribution within tolerance.

`nori_min` = lowest axis × 100 (weakest-link indicator).  `nori_g` = geometric mean × 100 (penalizes weak axes).

| Model | NORI score | nori_min | nori_g | explicitation | normalization | simplification | levelling | interference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| borealis-12b | **36.7** | 16.7 | 33.4 | 0.283 | 0.167 | 0.418 | 0.324 | 0.642 |
| borealis-1b | **27.5** | 8.1 | 19.9 | 0.102 | 0.156 | 0.081 | 0.355 | 0.680 |
| borealis-27b | **41.2** | 19.4 | 36.5 | 0.194 | 0.204 | 0.451 | 0.560 | 0.649 |
| borealis-27b-q2_k | **33.3** | 0.4 | 13.8 | 0.757 | 0.163 | 0.004 | 0.213 | 0.528 |
| borealis-27b-q8_0 | **43.5** | 20.8 | 39.9 | 0.274 | 0.208 | 0.503 | 0.566 | 0.623 |
| borealis-4b | **41.8** | 17.6 | 35.9 | 0.192 | 0.176 | 0.436 | 0.570 | 0.716 |
| gemma-4-e4b-it | **50.0** | 24.9 | 45.0 | 0.446 | 0.292 | 0.249 | 0.700 | 0.811 |
| hugin-2-gemma4-norsk | **45.6** | 17.4 | 38.9 | 0.755 | 0.266 | 0.174 | 0.346 | 0.739 |
| hugin3-maa3 | **33.2** | 9.2 | 27.1 | 0.252 | 0.092 | 0.629 | 0.210 | 0.477 |
| normistral-7b-warm | **38.6** | 0.9 | 18.5 | 0.205 | 0.225 | 0.009 | 0.890 | 0.601 |
| qwen25-1_5b-instruct | **36.1** | 0.4 | 16.3 | 0.511 | 0.225 | 0.004 | 0.449 | 0.618 |
| qwen25-3b-instruct | **28.2** | 0.1 | 9.8 | 0.613 | 0.251 | 0.001 | 0.144 | 0.402 |
| qwen25-3b-norsk-lora | **41.3** | 0.2 | 8.1 | 0.999 | 0.006 | 0.002 | 0.440 | 0.617 |
| qwen35-4b-base | **32.4** | 5.3 | 24.7 | 0.320 | 0.054 | 0.562 | 0.198 | 0.486 |
| qwen35-4b-norsk-lora | **36.4** | 5.5 | 27.4 | 0.410 | 0.055 | 0.532 | 0.211 | 0.611 |