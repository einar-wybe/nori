# NORI-NN scorecard

**NORI score** is the headline number: arithmetic mean of the five axes, scaled to [0, 100]. Higher is more native. Per-axis scores are in [0, 1] where 1.0 matches the native distribution within tolerance.

`nori_min` = lowest axis × 100 (weakest-link indicator).  `nori_g` = geometric mean × 100 (penalizes weak axes).

| Model | NORI score | nori_min | nori_g | explicitation | normalization | simplification | levelling | interference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| borealis-12b | **40.0** | 21.7 | 37.3 | 0.487 | 0.435 | 0.267 | 0.217 | 0.591 |
| borealis-1b | **35.0** | 4.3 | 21.4 | 0.474 | 0.541 | 0.043 | 0.064 | 0.626 |
| borealis-27b | **48.7** | 19.3 | 42.0 | 0.539 | 0.749 | 0.230 | 0.193 | 0.723 |
| borealis-27b-q2_k | **22.3** | 0.3 | 7.2 | 0.284 | 0.042 | 0.003 | 0.088 | 0.699 |
| borealis-27b-q8_0 | **44.0** | 25.7 | 40.7 | 0.257 | 0.586 | 0.360 | 0.294 | 0.704 |
| borealis-4b | **35.3** | 14.5 | 28.9 | 0.157 | 0.530 | 0.145 | 0.243 | 0.691 |
| gemma-4-e4b-it | **48.0** | 16.3 | 40.5 | 0.419 | 0.845 | 0.271 | 0.163 | 0.700 |
| hugin-2-gemma4-norsk | **53.2** | 18.4 | 43.8 | 0.901 | 0.721 | 0.183 | 0.209 | 0.645 |
| hugin3-maa3 | **44.5** | 31.0 | 41.5 | 0.467 | 0.329 | 0.794 | 0.310 | 0.326 |
| normistral-7b-warm | **35.4** | 0.1 | 12.8 | 0.326 | 0.522 | 0.001 | 0.349 | 0.570 |
| qwen25-1_5b-instruct | **34.2** | 0.9 | 18.8 | 0.486 | 0.371 | 0.009 | 0.258 | 0.586 |
| qwen25-3b-instruct | **22.2** | 0.1 | 4.3 | 0.375 | 0.004 | 0.001 | 0.104 | 0.625 |
| qwen25-3b-norsk-lora | **45.6** | 0.1 | 14.6 | 0.769 | 0.600 | 0.001 | 0.145 | 0.763 |
| qwen35-4b-norsk-lora | **55.3** | 33.4 | 51.2 | 0.349 | 0.819 | 0.806 | 0.456 | 0.334 |