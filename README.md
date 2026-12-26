# oibsip-dataanalytics-l2-task3-frauddetection-snehaR
Credit card fraud detection on a highly imbalanced dataset using Logistic Regression and Random Forest with SMOTE and class weighting, evaluated with precision, recall, F1 and AUC-ROC. Oasis Infobyte Data Analytics Internship, Level 2 Task 3.
# Credit Card Fraud Detection

**Internship:** Oasis Infobyte (OIBSIP) | **Track:** Data Analytics | **Level 2, Task 3**
**Author:** Sneha R

## Objective
Build a machine learning pipeline that detects fraudulent credit card transactions
in a heavily imbalanced dataset, with class imbalance handling as the core challenge.

## Dataset
- **Name:** Credit Card Fraud Detection (ULB Machine Learning Group)
- **Link:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Content:** 284,807 transactions made by European cardholders over two days,
  of which 492 are fraudulent (0.172%)
- **Features:** V1 to V28 (anonymised PCA components), Time (seconds since the first
  transaction), Amount, and Class (1 = fraud, 0 = legitimate)
- **License:** [check the license on the Kaggle page]
- **Citation:** Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015).
  Calibrating Probability with Undersampling for Unbalanced Classification.
  IEEE Symposium on Computational Intelligence and Data Mining (CIDM).
- The dataset is not stored in this repo (the file is about 150 MB). The notebook
  downloads it automatically from OpenML.

## Tech Stack
Python, pandas, scikit-learn, imbalanced-learn (SMOTE), matplotlib, seaborn,
Jupyter Notebook (Google Colab)

## Approach
1. **Class imbalance:** [N] frauds in [N] transactions ([x]%), about 1 fraud per
   [N] legitimate transactions.
2. **EDA:** amount distribution for fraud vs. legitimate transactions, and fraud rate
   by (relative) hour of day. [One finding, e.g. median fraud amount vs. median
   legitimate amount.]
3. **Why accuracy is misleading:** a model that always predicts "legitimate" scores
   [99.8]% accuracy but catches 0 of the [N] frauds.
4. **Features:** V1 to V28, log-scaled Amount and hour of day.
5. **Split:** stratified 80/20 so fraud appears in both sets
   ([N] frauds in train, [N] in test).
6. **Imbalance handling:** compared no handling, `class_weight="balanced"` and
   SMOTE. SMOTE is applied to the training data only, inside a pipeline, so no
   synthetic data leaks into the test set.
7. **Models:** Logistic Regression (3 variants) and Random Forest.
8. **Evaluation:** precision, recall, F1, ROC-AUC and PR-AUC on the fraud class,
   confusion matrices, ROC and Precision-Recall curves.
9. **Threshold analysis:** how precision and recall change with the decision threshold.
10. **Feature importance** (Random Forest) and **coefficients** (Logistic Regression).
11. **Scalability:** measured prediction speed against the 1 million per hour target.

## Results (fraud class, test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| LogReg (no imbalance handling) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| LogReg + class_weight | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| LogReg + SMOTE | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Random Forest + class_weight | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

**Best model:** [name], with recall [x] and precision [y] at the default threshold.

## Key Findings
- [How imbalance handling changed recall and precision compared with no handling]
- [Which model has the best PR-AUC, and by how much]
- [What changes when the threshold moves, e.g. at 0.3 the model catches [x] of
  [N] frauds with [n] false alarms]
- Top Random Forest features: [V__, V__, V__]. These are anonymised PCA components,
  so they cannot be interpreted by name.

## Which Metric Matters Most
Recall matters most, because a missed fraud costs the full transaction and the
customer's trust. Precision still matters because false alarms block genuine
customers and overload reviewers, so the decision threshold is tuned to balance
the two. PR-AUC and F1 are more informative than accuracy or ROC-AUC on data this
imbalanced.

## Scalability
1,000,000 transactions per hour is about 278 per second. The models scored
[x] to [y] transactions per second in this notebook, so scoring speed is not the
bottleneck. In production the main challenges are real-time feature computation,
low-latency serving behind a message queue, horizontal scaling, regular retraining
because fraud patterns drift, and monitoring precision and recall over time.

## Limitations
- Features are anonymised PCA components, so model decisions cannot be explained
  to customers.
- The data covers only two days, so seasonal patterns and drift are not captured.
- "Hour of day" is relative to the first transaction, not clock time.
- [Any limitation you observed, e.g. SMOTE did not improve precision]

## Files
- `DataAnalytics_L2_Task3_FraudDetection.ipynb`: full notebook

## How to Run
1. Open the notebook in Google Colab or Jupyter
2. Run all cells in order (the data downloads automatically; internet required)
