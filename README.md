# Customer Churn Prediction — Comparative Study

A comparative analysis of machine learning algorithms for predicting customer churn in the telecommunications industry.

## Overview
Trained and evaluated three classification models on the Telco Customer Churn dataset (7,043 records) to identify which algorithm best predicts customer churn.

## Models Compared
- Logistic Regression
- Random Forest  
- XGBoost

## Results

| Model | Accuracy | F1 Score | AUC |
|-------|----------|----------|-----|
| Logistic Regression | 0.7868 | 0.5627 | 0.832 |
| Random Forest | 0.7854 | 0.5479 | 0.819 |
| XGBoost | 0.7655 | 0.5217 | 0.810 |

**Winner: Logistic Regression** — outperformed ensemble methods across all metrics, suggesting churn patterns in this dataset are largely linear.

## Key Findings
- TotalCharges, MonthlyCharges and tenure are the strongest predictors of churn
- Month-to-month contract customers are highest churn risk
- Simpler models can outperform complex ensembles on well-structured tabular data

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn

## Visualizations
- Confusion matrices for all 3 models
- Model comparison bar chart
- Feature importance (Random Forest)
- ROC curve comparison

## Dataset
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — IBM Sample Dataset
