# 2025ac05332_ML_Assignment2

**Student ID:** 2025AC05332

---

## a. Problem Statement

Given 30 numeric measurements of cell nuclei taken from a fine-needle aspirate (FNA) biopsy image of a breast mass, predict whether the tumour is **malignant (1)** or **benign (0)**. This is a supervised binary classification problem.

The objective is to implement five classification models on this dataset, evaluate each using six metrics (Accuracy, AUC, Precision, Recall, F1, MCC), compare them, and identify the best performing model.

Malignant is treated as the positive class, because a false negative (a missed cancer) is far costlier than a false positive (an unnecessary follow-up biopsy).

---

## b. Dataset Description

| Item | Detail |
|---|---|
| Dataset name | Breast Cancer Wisconsin (Diagnostic) |
| Source | [UCI Machine Learning Repository, ID 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) |
| Problem type | Binary classification |
| Instances | **569** (requirement: >= 500) |
| Features | **30** numeric (requirement: >= 12) |
| Missing values | 0 |
| Class distribution | 357 benign (62.74 %) / 212 malignant (37.26 %) |

**Features:** ten measurements of the cell nuclei — radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension — each reported as *mean*, *standard error* and *worst*, giving 10 × 3 = 30 features.

**Preprocessing:** 70 : 30 stratified train/test split (`random_state=42`), then `StandardScaler` fitted on the training set only. All metrics below are computed on the 171-row test set in `test_data.csv`.

---

## c. GitHub Repository Link

`https://github.com/<your-username>/2025ac05332_ML_Assignment2`

### Repository structure

```
2025ac05332_ML_Assignment2/
│-- app.py                 <- to be added
│-- requirements.txt
│-- README.md
│-- test_data.csv          <- 171 test rows used for all reported metrics
│-- model/
    │-- ml_assignment.py   <- all 5 models, metrics and plots
```

**To run:**

```bash
pip install -r requirements.txt
python model/ml_assignment.py
```

---

## d. Models Used

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9708 | 0.9975 | 0.9836 | 0.9375 | 0.9600 | 0.9376 |
| Decision Tree | 0.9064 | 0.9095 | 0.9615 | 0.7812 | 0.8621 | 0.8022 |
| kNN | 0.9649 | 0.9882 | 1.0000 | 0.9062 | 0.9508 | 0.9264 |
| Naive Bayes | 0.9357 | 0.9933 | 0.9492 | 0.8750 | 0.9106 | 0.8622 |
| Random Forest (Ensemble) | 0.9649 | 0.9968 | 1.0000 | 0.9062 | 0.9508 | 0.9264 |

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Best model — first on 5 of the 6 metrics and missed only 4 of the 64 cancers, the fewest of any model. It works this well because after scaling the two classes are almost linearly separable, so a linear boundary is close to optimal. |
| Decision Tree | Weakest model, last on every metric. Its recall of 0.7812 means it missed 14 cancers, which is unacceptable for a medical problem. Its low AUC is caused by `max_depth=4` — a shallow tree outputs only a few distinct probability values, giving a coarse step-shaped ROC curve. |
| kNN | Joint second with Random Forest, with identical scores on all six metrics. Perfect precision (1.0000) means zero false alarms, but recall of 0.9062 means 6 cancers were still missed. Its AUC is second lowest because `k=5` is small for this dataset. |
| Naive Bayes | Second weakest on accuracy and MCC. It assumes features are independent, but radius, perimeter and area are correlated above 0.98, so it counts the same evidence repeatedly and becomes over-confident. Its AUC (0.9933) is still third best, showing it ranks cases well even when its probabilities are poorly calibrated. |
| Random Forest (Ensemble) | Joint second with kNN, and the clearest example of the ensemble effect. Averaging 100 decision trees raised accuracy from 0.9064 to 0.9649 and MCC from 0.8022 to 0.9264, cutting missed cancers from 14 to 6 — the individual trees are unstable, but their errors cancel out when averaged. |
| **Overall Winner for the dataset** | **Logistic Regression** — mean rank 1.33 across the six metrics, ahead of Random Forest (2.25), kNN (2.58), Naive Bayes (4.00) and Decision Tree (4.83). It wins 5 of 6 metrics and misses the fewest cancers, while also being the simplest and most interpretable model. |
