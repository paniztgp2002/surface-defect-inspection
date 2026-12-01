# Model comparison (held-out test tiles, grouped split)

| Model | Pretrained | Accuracy | Macro F1 | Defect recall | False alarm rate | CPU latency (ms) | Size (MB) | Train time (s) |
|---|---|---|---|---|---|---|---|---|
| hog_logistic_regression | no | 0.796 | 0.695 | 0.569 | 0.089 | 10.62 | 0.2 | 2.0 (cpu) |
| small_cnn | no | 0.682 | 0.136 | 0.015 | 0.014 | 32.68 | 1.6 | 134.3 (Tesla T4) |
| mobilenet_v3_small | yes | 0.867 | 0.787 | 0.723 | 0.034 | 7.9 | 6.2 | 53.2 (Tesla T4) |
| resnet18 (deployed) | yes | 0.853 | 0.765 | 0.615 | 0.034 | 34.93 | 44.8 | 53.5 (Tesla T4) |

## Recall by defect type

| Model | free | blowhole | break | crack | fray | uneven |
|---|---|---|---|---|---|---|
| hog_logistic_regression | 0.91 | 0.40 | 0.27 | 1.00 | 1.00 | 0.56 |
| small_cnn | 0.99 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| mobilenet_v3_small | 0.97 | 0.40 | 0.67 | 1.00 | 0.80 | 0.69 |
| resnet18 | 0.97 | 0.40 | 0.33 | 1.00 | 1.00 | 0.75 |

## Review policy (a tile passes only if the model is this sure it is defect-free)

**hog_logistic_regression**

| Threshold | Defects missed | Defect recall | Good tiles sent to review |
|---|---|---|---|
| 0.5 | 27 | 58.5% | 9.6% |
| 0.7 | 27 | 58.5% | 10.3% |
| 0.9 | 23 | 64.6% | 15.1% |
| 0.97 | 17 | 73.9% | 21.2% |

**small_cnn**

| Threshold | Defects missed | Defect recall | Good tiles sent to review |
|---|---|---|---|
| 0.5 | 2 | 96.9% | 94.5% |
| 0.7 | 0 | 100.0% | 100.0% |
| 0.9 | 0 | 100.0% | 100.0% |
| 0.97 | 0 | 100.0% | 100.0% |

**mobilenet_v3_small**

| Threshold | Defects missed | Defect recall | Good tiles sent to review |
|---|---|---|---|
| 0.5 | 17 | 73.9% | 3.4% |
| 0.7 | 16 | 75.4% | 6.9% |
| 0.9 | 8 | 87.7% | 19.2% |
| 0.97 | 4 | 93.8% | 34.2% |

**resnet18**

| Threshold | Defects missed | Defect recall | Good tiles sent to review |
|---|---|---|---|
| 0.5 | 25 | 61.5% | 4.1% |
| 0.7 | 23 | 64.6% | 8.9% |
| 0.9 | 9 | 86.2% | 24.0% |
| 0.97 | 4 | 93.8% | 39.7% |
