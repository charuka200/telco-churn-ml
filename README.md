# Telco Customer Churn Prediction – CM2604 Machine Learning Coursework

Binary classification to predict whether a telecom customer will churn, using the
[Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 21 attributes).

## Contents
| Path | Description |
|---|---|
| `Telco_Churn_Coursework.ipynb` | Full pipeline: EDA → preprocessing & feature engineering → KNN / Logistic Regression / Random Forest → tuning → evaluation → fairness check |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset (downloaded from Kaggle) |

## Method
- **EDA:** class distribution, attribute statistics, churn rates by attribute, correlation analysis
- **Preprocessing:** TotalCharges fix (11 hidden missing values), category merging, engineered features (`NumServices`, `AvgMonthlySpend`), one-hot encoding, standard scaling (KNN/LR), stratified 80/20 split, leakage-free pipelines
- **Imbalance handling:** SMOTE (KNN), class weights (LR, RF)
- **Tuning:** GridSearchCV (KNN, LR), RandomizedSearchCV (RF), 5-fold stratified CV optimised for F1

## Results (held-out test set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN (tuned) | 0.723 | 0.487 | 0.829 | 0.613 | 0.827 |
| Logistic Regression (tuned) | 0.736 | 0.502 | 0.783 | 0.612 | 0.842 |
| **Random Forest (tuned)** | **0.762** | **0.536** | 0.762 | **0.629** | **0.845** |

## How to run
Open the notebook in Google Colab (or VS Code with a Colab/Python kernel) and run all cells. The dataset loads from this repository automatically.

## Author
Charuka Jayasena – Informatics Institute of Technology (IIT) / Robert Gordon University