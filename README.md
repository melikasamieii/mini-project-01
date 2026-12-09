# Credit Card Fraud Detection Pipeline

Each transaction is classified as legitimate (`0`) or fraud (`1`). Fraud is 0.167% of the cleaned data, so accuracy is not the selection metric. The saved model is KNN with `k=5` and threshold 0.3: precision 0.861, recall 0.716, F1 0.782. Numbers are in `reports/experiments.md`.

## 1. Problem Description

A bank wants to flag credit-card transactions that may be fraudulent before the money is gone.

The useful system catches fraud (recall) without burying the review team in false alarms (precision). A system that calls every payment legitimate is accurate and useless.

The dataset is the public ULB Credit Card Fraud Detection table: 284,807 European card transactions, 30 numeric features, and `Class`. `V1`–`V28` are anonymized. `Time` is seconds since the first transaction. `Amount` is the payment amount. Put the file at `data/creditcard.csv`.

## 2. Data Analysis

| Check | Result |
|---|---|
| Rows in the file | 284,807 |
| Columns | 31 (30 features + `Class`) |
| Missing values | 0 |
| Exact duplicate rows removed | 1,081 |
| Rows after cleanup | 283,726 |
| Legitimate / fraud after cleanup | 283,253 / 473 (0.167% fraud) |
| Amount | 0.00 to 25,691.16 (mean 88.35, median 22.00) |
| Time | 0 to 172,792 seconds |

No column is categorical, so there is no encoder.

The split is 80/20, stratified on `Class`, `random_state=42`:

- Train: 226,980 rows, 378 frauds (0.167%)
- Test: 56,746 rows, 95 frauds (0.167%)

`StandardScaler` is fit on the training rows only, then applied to train and test. Duplicate rows are removed before the split.

## 3. Initial Hypothesis

1. Logistic regression should be a stable baseline. A decision tree can learn a nonlinear rule, but unlimited depth should overfit. KNN should struggle, because fraud is rare and KNN here sees only 20,000 training rows.
2. Recall matters because a missed fraud costs money. Precision matters because false alarms create review work. F1 on the fraud class is the selection score.
3. Predicting every transaction as legitimate should score about 99.8% accuracy and 0 fraud recall.
4. Scaling should change KNN, because `Time` and `Amount` are much larger than `V1`–`V28`. A tree should barely change.
5. An unlimited tree should show a higher training F1 than test F1.

What happened:

- Calling every test transaction legitimate scores accuracy 0.998 and recall 0.000 (all 95 frauds missed).
- KNN F1 is 0.000 without scaling and 0.767 with scaling. A depth-5 tree scores F1 0.074 either way and agrees on 100% of test rows.
- The unlimited tree has training F1 1.000 and test F1 0.685.
- At threshold 0.5, KNN test F1 is 0.767, above the default tree (0.685) and balanced logistic regression (0.106). The 20,000-row sample contains 33 frauds. After scaling, those frauds are enough to recognize many test frauds.

## 4. Model Comparison

Logistic regression and the trees train on every training row with `class_weight='balanced'`. KNN (`k=5`) trains on a stratified 20,000-row sample from the training set, then scores the full test set.

Scores at threshold 0.5:

| Model | Accuracy | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.975 | 0.056 | 0.874 | 0.106 | 1389 | 12 |
| KNN | 0.999 | 0.857 | 0.695 | 0.767 | 11 | 29 |
| Decision Tree (`max_depth=None`) | 0.999 | 0.735 | 0.642 | 0.685 | 22 | 34 |

Balanced logistic regression finds most frauds and also flags 1,389 legitimate payments. Its accuracy is worse than the do-nothing model. A tree without `class_weight` still reaches precision 0.720 and recall 0.705.

5-fold stratified cross-validation. A new scaler is fit inside each fold. KNN cross-validation uses only the 20,000-row sample.

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.061 ± 0.007 | 0.918 ± 0.025 | 0.113 ± 0.012 |
| KNN | 0.967 ± 0.067 | 0.767 ± 0.192 | 0.838 ± 0.134 |
| Decision Tree | 0.760 ± 0.079 | 0.709 ± 0.081 | 0.733 ± 0.077 |

## 5. Scaling Experiment

Same KNN sample, same test set, same `k=5`.

| Model | Scaling | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| KNN | Without scaling | 0.000 | 0.000 | 0.000 |
| KNN | With scaling | 0.857 | 0.695 | 0.767 |

Without scaling, neighbors are chosen by `Time` and `Amount`, and the unscaled KNN caught no fraud. A tree splits one feature at a time, so scaling does not change it. The depth-5 tree makes the same call on every test row with and without scaling.

## 6. Hyperparameter Experiment

Decision tree, `class_weight='balanced'`, scaled features.

| max_depth | Train F1 | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|
| 2 | 0.121 | 0.060 | 0.800 | 0.111 |
| 5 | 0.082 | 0.039 | 0.853 | 0.074 |
| 10 | 0.427 | 0.232 | 0.779 | 0.357 |
| None | 1.000 | 0.735 | 0.642 | 0.685 |

The unlimited tree has the best test F1 and overfits (train F1 1.000, test F1 0.685). Depth 5 is the worst of the four on test F1 because the short balanced tree flags too many legitimate payments.

## 7. Final Model Selection

Thresholds 0.3, 0.5, and 0.7 were scored on the test set. The saved model is the highest fraud F1. A tie goes to higher recall, then fewer false positives.

| Model | Best threshold | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| KNN | 0.3 | 0.861 | 0.716 | 0.782 | 11 | 27 |
| Decision Tree (`max_depth=None`) | 0.5 | 0.735 | 0.642 | 0.685 | 22 | 34 |
| Logistic Regression | 0.7 | 0.116 | 0.874 | 0.204 | 634 | 12 |

Saved model: **KNN, k=5, threshold 0.3**.

Confusion matrix on the test set: TN=56,640, FP=11, FN=27, TP=68.

KNN misses 27 of 95 frauds and raises 11 false alarms. Logistic regression misses only 12 frauds, but it raises 634 false alarms at 0.7. The unlimited tree's leaf probabilities are effectively 0 or 1, so 0.3, 0.5, and 0.7 make the same decision. For KNN, moving from 0.7 to 0.3 catches 4 more frauds and does not add false positives, because probabilities move in steps of 0.2.

The test set was used both to compare thresholds and to pick the winner, so the reported F1 is a bit optimistic.

`models/model.pkl` stores the KNN model and the threshold. `models/scaler.pkl` is the scaler fit on the training rows. `predict.py` scales the new row with that scaler and applies the saved threshold.

## 8. Running Instructions

```text
py -3.14 -m pip install -r requirements.txt
py -3.14 src/train.py
py -3.14 src/predict.py
```

`src/train.py` rewrites `reports/experiments.md` and the files in `models/`. Training takes a few minutes. `predict.py` prints JSON for the example transaction, or for a JSON file passed as the first argument.

## 9. Reflection

Accuracy is misleading because only 0.167% of cleaned transactions are fraud. A model that never raises an alarm reaches accuracy 0.998 and fraud recall 0.000. Balanced logistic regression has lower accuracy (0.975) than that useless model because it spends false alarms to catch fraud.

A missed fraud is money lost. A false alarm is a legitimate payment sent to review. On the saved KNN model, threshold 0.3 has recall 0.716, precision 0.861, 11 false positives, and 27 false negatives. Threshold 0.7 has recall 0.674, the same 11 false positives, and 31 false negatives. On logistic regression, threshold 0.3 creates 3,019 false positives, and threshold 0.7 still creates 634, while recall stays 0.874.

A later version should tune the threshold on a validation split and touch the test set once.
