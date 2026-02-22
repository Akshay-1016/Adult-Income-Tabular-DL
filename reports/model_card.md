# Adult Income — Deep Learning Model Card

A production-style tabular deep learning project with **threshold tuning**, **fairness audit**, and **explainability**.

## 1) Task

- Predict whether a person earns **>50K** per year using UCI Adult attributes.

## 2) Data & Preprocessing

- Source: UCI Adult (`adult.data`, `adult.test`).

- Missing values: `?` rows dropped.

- Numeric: StandardScaler (fit on train).

- Categorical: integer encoding (UNK=0), learned embeddings.

## 3) Model

- Tabular NN: embeddings for categorical columns + MLP.

- Hidden sizes: `[128, 64]`, dropout: `0.2`.

## 4) Test Performance

- **ROC-AUC:** `0.9094`

| Threshold | Accuracy | Precision (>50K) | Recall (>50K) | F1 (>50K) | TN FP FN TP |
|---|---|---|---|---|---|
| 0.50 (default) | 0.8568 | 0.7597 | 0.5762 | 0.6553 | 11734 701 1630 2216 |
| 0.300 (tuned max-F1) | 0.8310 | 0.6083 | 0.7990 | 0.6907 | 10456 1979 773 3073 |

## 5) Fairness Audit (using tuned threshold)

### By Sex

| Group | n | Base rate (>50K) | Accuracy | TPR | FPR |
|---|---|---|---|---|---|
| Female | 5421 | 0.1088 | 0.9139 | 0.7000 | 0.0600 |
| Male | 10860 | 0.2998 | 0.7896 | 0.8170 | 0.2221 |

- **TPR gap:** `0.117`  |  **FPR gap:** `0.162`

### By Race

| Group | n | Base rate (>50K) | Accuracy | TPR | FPR |
|---|---|---|---|---|---|
| Amer-Indian-Eskimo | 159 | 0.1195 | 0.9119 | 0.6842 | 0.0571 |
| Asian-Pac-Islander | 480 | 0.2771 | 0.8271 | 0.7895 | 0.1585 |
| Black | 1561 | 0.1147 | 0.9135 | 0.6816 | 0.0564 |
| Other | 135 | 0.1852 | 0.9185 | 0.7200 | 0.0364 |
| White | 13946 | 0.2503 | 0.8201 | 0.8066 | 0.1754 |

- **TPR gap:** `0.125`  |  **FPR gap:** `0.139`

## 6) Feature Importance (Permutation, AUC drop)

- Baseline AUC used for permutation importance: `0.9094`

| Feature | AUC drop when shuffled |
|---|---|
| marital_status | 0.0883 |
| capital_gain | 0.0340 |
| age | 0.0263 |
| education_num | 0.0237 |
| hours_per_week | 0.0162 |
| occupation | 0.0127 |
| capital_loss | 0.0043 |
| relationship | 0.0035 |
| workclass | 0.0026 |
| education | 0.0021 |
| sex | 0.0016 |
| native_country | 0.0006 |

## 7) Explainability (SHAP)

### Global SHAP Summary

![SHAP Summary](shap_summary.png)

### Local SHAP Explanation (one sample)

![SHAP Local](shap_local.png)

## 8) Notes & Limitations

- Adult dataset has known historical bias concerns; fairness gaps are reported above.

- Threshold tuning trades accuracy for higher recall on the positive class.

- Kernel SHAP is approximate and uses a small sample for speed.

## 9) How to Reproduce

```bash

pip install -r requirements.txt

python -m src.train

python -m src.evaluate

python -m src.fairness

python -m src.feature_importance

python -m src.shap_explain

python -m src.model_card

```
