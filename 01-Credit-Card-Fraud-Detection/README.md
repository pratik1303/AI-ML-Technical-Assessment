# Credit Card Fraud Detection

Machine learning model that flags fraudulent card transactions while keeping false alarms low for genuine customers.

**The notebook `fraud_detection.ipynb` is self-contained.** It holds the full workflow with explanations and saved outputs: EDA, feature engineering, model comparison, imbalance handling, evaluation, SHAP and the prediction function. This README is only a short overview.

## Overview
- **Data:** Sparkov simulated card transactions ([Kaggle: kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)), about 1.85M rows with fraud well under 1%.
- **Split:** by time (train, validation, test), never random, with the official test file used once at the end.
- **Features:** time of day, amount compared with the card's usual spend, and per-card transaction velocity, all built from past transactions only to avoid leakage.
- **Models:** logistic regression (baseline), XGBoost and LightGBM, compared on validation average precision.
- **Class imbalance:** normal training, class weights, threshold tuning (cost-based and target-recall) and SMOTE, compared in one table.
- **Threshold:** chosen on validation with a cost rule (a missed fraud costs its amount, a false alert costs a fixed review cost).

## Results (test set)
XGBoost with the cost-based threshold: average precision 0.920, fraud recall 92.4%, fraud precision 62.5%. Resampling barely changed ranking quality; moving the threshold gave the best precision/recall trade-off.

## Run it
Open `fraud_detection.ipynb` in Google Colab and run all cells top to bottom (CPU is enough). The first cell downloads the dataset with `kagglehub`; if that asks for credentials, the cell comments explain the manual alternative.

## Limitations
Synthetic data, so scores will not transfer directly to real fraud. The thresholds depend on assumed costs, and the velocity features need each card's recent history at prediction time.
