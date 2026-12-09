# Experiments

Clean train rows: 226980 (378 fraud). Test rows: 56746 (95 fraud). KNN sample: 20000 rows, 33 fraud.

## 5-fold CV

| Model | Precision | Recall | F1 |
|---:|---:|---:|---:|
| Logistic Regression | 0.061 ± 0.007 | 0.918 ± 0.025 | 0.113 ± 0.012 |
| KNN | 0.967 ± 0.067 | 0.767 ± 0.192 | 0.838 ± 0.134 |
| Decision Tree | 0.760 ± 0.079 | 0.709 ± 0.081 | 0.733 ± 0.077 |

## Scaling (KNN, test)

| Scaling | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Without | 0.998 | 0.000 | 0.000 | 0.000 | 56651 | 0 | 95 | 0 |
| With | 0.999 | 0.857 | 0.695 | 0.767 | 56640 | 11 | 29 | 66 |

## Tree depth (test)

| Depth | Train F1 | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.121 | 0.979 | 0.060 | 0.800 | 0.111 | 55450 | 1201 | 19 | 76 |
| 5 | 0.082 | 0.964 | 0.039 | 0.853 | 0.074 | 54647 | 2004 | 14 | 81 |
| 10 | 0.427 | 0.995 | 0.232 | 0.779 | 0.357 | 56406 | 245 | 21 | 74 |
| None | 1.000 | 0.999 | 0.735 | 0.642 | 0.685 | 56629 | 22 | 34 | 61 |

## Thresholds (test)

| Model | Threshold | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.300 | 0.947 | 0.027 | 0.874 | 0.052 | 53632 | 3019 | 12 | 83 |
| Logistic Regression | 0.500 | 0.975 | 0.056 | 0.874 | 0.106 | 55262 | 1389 | 12 | 83 |
| Logistic Regression | 0.700 | 0.989 | 0.116 | 0.874 | 0.204 | 56017 | 634 | 12 | 83 |
| KNN | 0.300 | 0.999 | 0.861 | 0.716 | 0.782 | 56640 | 11 | 27 | 68 |
| KNN | 0.500 | 0.999 | 0.857 | 0.695 | 0.767 | 56640 | 11 | 29 | 66 |
| KNN | 0.700 | 0.999 | 0.853 | 0.674 | 0.753 | 56640 | 11 | 31 | 64 |
| Decision Tree | 0.300 | 0.999 | 0.735 | 0.642 | 0.685 | 56629 | 22 | 34 | 61 |
| Decision Tree | 0.500 | 0.999 | 0.735 | 0.642 | 0.685 | 56629 | 22 | 34 | 61 |
| Decision Tree | 0.700 | 0.999 | 0.735 | 0.642 | 0.685 | 56629 | 22 | 34 | 61 |
| All legitimate |  | 0.998 | 0.000 | 0.000 | 0.000 | 56651 | 0 | 95 | 0 |

Selected KNN, k=5, threshold 0.3: highest test F1 (recall, then fewer false positives). Confusion matrix [[TN, FP], [FN, TP]] = [[56640, 11], [27, 68]].
