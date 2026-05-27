# NORI scorecard

**NORI score** is the headline number: arithmetic mean of the five axes, scaled to [0, 100]. Higher is more native. Per-axis scores are in [0, 1] where 1.0 matches the native distribution within tolerance.

`nori_min` = lowest axis × 100 (weakest-link indicator).  `nori_g` = geometric mean × 100 (penalizes weak axes).

| Model | NORI score | nori_min | nori_g | explicitation | normalization | simplification | levelling | interference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| borealis-12b | **39.1** | 23.1 | 35.6 | 0.273 | 0.231 | 0.526 | 0.259 | 0.665 |
| borealis-1b | **28.2** | 9.8 | 21.2 | 0.098 | 0.217 | 0.099 | 0.285 | 0.712 |
| borealis-27b | **43.8** | 18.6 | 39.4 | 0.186 | 0.280 | 0.593 | 0.461 | 0.668 |
| borealis-27b-q2_k | **34.0** | 2.3 | 20.3 | 0.737 | 0.226 | 0.023 | 0.169 | 0.543 |
| borealis-27b-q8_0 | **46.4** | 26.4 | 43.1 | 0.264 | 0.285 | 0.651 | 0.467 | 0.651 |
| borealis-4b | **43.6** | 18.4 | 38.4 | 0.184 | 0.243 | 0.532 | 0.470 | 0.749 |
| gemma-4-e4b-it | **50.8** | 35.4 | 48.6 | 0.431 | 0.394 | 0.354 | 0.586 | 0.775 |
| hugin-2-gemma4-norsk | **47.5** | 23.4 | 42.1 | 0.735 | 0.361 | 0.234 | 0.278 | 0.767 |
| hugin3-maa3 | **33.5** | 13.0 | 29.8 | 0.262 | 0.130 | 0.514 | 0.264 | 0.505 |
| normistral-7b-warm | **39.9** | 11.5 | 32.1 | 0.213 | 0.307 | 0.115 | 0.765 | 0.595 |
| qwen25-1_5b-instruct | **34.3** | 5.1 | 24.9 | 0.528 | 0.162 | 0.051 | 0.365 | 0.607 |
| qwen25-3b-instruct | **30.2** | 0.7 | 14.9 | 0.631 | 0.342 | 0.007 | 0.113 | 0.415 |
| qwen25-3b-norsk-lora | **39.8** | 0.4 | 12.3 | 0.980 | 0.004 | 0.033 | 0.357 | 0.616 |
| qwen35-4b-base | **33.0** | 7.6 | 27.4 | 0.332 | 0.076 | 0.480 | 0.249 | 0.514 |
| qwen35-4b-norsk-lora | **46.7** | 7.7 | 34.9 | 0.424 | 0.077 | 0.918 | 0.266 | 0.648 |