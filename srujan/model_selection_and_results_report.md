# Supervised Classification Model Selection & Results Report

**Target Problem**: Customer Churn Prediction (Binary Classification)  
**Dataset Size**: 1,200 Customer Profiles (80% Train / 20% Holdout Test Split)  
**Notebook Deliverable**: [supervised_classification_churn.ipynb](file:///c:/srujan/supervised_classification_churn.ipynb)

---

## 1. Problem Formulation & Dataset Overview

Customer churn prediction is a pivotal binary classification objective in modern customer relationship management. The goal is to accurately predict whether a customer will churn (`Churn = 1`) or remain active (`Churn = 0`) based on customer demographic attributes, contract details, usage habits, and customer service interaction history.

![Class Distribution](file:///C:/Users/bhatg/.gemini/antigravity-ide/brain/a023ef9c-07c8-47b4-903b-709522cb2d53/churn_distribution.png)

### Features & Data Types
- **Numerical Features** (5): `Age`, `Tenure` (months), `MonthlyCharges` ($), `TotalCharges` ($), `SupportCalls` (count).
- **Categorical Features** (5): `Contract` (Month-to-month, One year, Two year), `InternetService` (DSL, Fiber optic, No), `PaymentMethod` (Electronic check, Mailed check, Bank transfer, Credit card), `OnlineSecurity` (No, Yes, No internet), `TechSupport` (No, Yes, No internet).
- **Target Variable**: `Churn` (0 = Retained: ~60%, 1 = Churned: ~40%).

---

## 2. Preprocessing & Validation Setup

To ensure strict prevention of data leakage, all feature transformations were encapsulated inside `sklearn.pipeline.Pipeline` objects and evaluated using **5-Fold Stratified Cross-Validation**.

1. **Numerical Pipeline**:
   - Median Imputation (`SimpleImputer(strategy='median')`) for missing total charges.
   - Standardization (`StandardScaler()`) to zero-mean and unit-variance.
2. **Categorical Pipeline**:
   - Mode Imputation (`SimpleImputer(strategy='most_frequent')`).
   - One-Hot Encoding (`OneHotEncoder(drop='first', sparse_output=False)`).
3. **Data Splitting**:
   - Stratified Train/Test split: **960 Training samples** / **240 Holdout Test samples**.
   - Stratified 5-Fold Cross-Validation on the training split to estimate model variance.

---

## 3. Algorithm Selection & Performance Metrics

We evaluated four diverse classification paradigms across 5 metrics: **Accuracy, Precision, Recall, F1-Score, and ROC-AUC**.

### 5-Fold Stratified Cross-Validation Results

| Algorithm | CV Accuracy | CV Precision | CV Recall | CV F1-Score | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.7083 ± 0.0226** | **0.6657 ± 0.0224** | 0.6000 ± 0.0500 | **0.6307 ± 0.0372** | **0.7969 ± 0.0212** |
| **Random Forest** | 0.6844 ± 0.0281 | 0.6341 ± 0.0323 | 0.5725 ± 0.0668 | 0.6002 ± 0.0464 | 0.7624 ± 0.0266 |
| **Gradient Boosting** | 0.6750 ± 0.0259 | 0.6184 ± 0.0339 | **0.5750 ± 0.0426** | 0.5955 ± 0.0356 | 0.7524 ± 0.0230 |
| **Support Vector Machine (SVC)** | 0.6854 ± 0.0234 | 0.6412 ± 0.0244 | 0.5550 ± 0.0678 | 0.5933 ± 0.0432 | 0.7686 ± 0.0182 |

### Holdout Test Set Evaluation (240 unseen samples)

| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.7417** | **0.6939** | **0.6800** | **0.6869** | **0.7951** |
| **Support Vector Machine (SVC)** | 0.7250 | 0.6932 | 0.6100 | 0.6489 | 0.7565 |
| **Gradient Boosting** | 0.7000 | 0.6458 | 0.6200 | 0.6327 | 0.7691 |
| **Random Forest** | 0.6708 | 0.6154 | 0.5600 | 0.5864 | 0.7358 |

---

## 4. Visual Diagnostics

### Confusion Matrices Comparison
![Confusion Matrices](file:///C:/Users/bhatg/.gemini/antigravity-ide/brain/a023ef9c-07c8-47b4-903b-709522cb2d53/confusion_matrices.png)

### ROC-AUC Curves
![ROC Curves](file:///C:/Users/bhatg/.gemini/antigravity-ide/brain/a023ef9c-07c8-47b4-903b-709522cb2d53/roc_curves.png)

### Feature Importance Analysis
![Feature Importance](file:///C:/Users/bhatg/.gemini/antigravity-ide/brain/a023ef9c-07c8-47b4-903b-709522cb2d53/feature_importance.png)

---

## 5. Model Selection Summary & Insights

1. **Top Performing Model**: **Logistic Regression** demonstrated the highest overall performance on the test set, reaching an **ROC-AUC of 0.7951**, an **F1-Score of 0.6869**, and a **Recall of 0.6800**.
2. **Linear vs. Ensemble Dynamics**: The smooth linear decision boundary of Logistic Regression provided optimal calibration for continuous attributes like `Tenure` and `MonthlyCharges` while avoiding overfitting on smaller sample splits.
3. **Key Churn Drivers**:
   - **Contract Type**: Month-to-month contracts strongly elevate churn probability compared to 1- or 2-year commitments.
   - **Support Calls**: Frequent customer support inquiries serve as an immediate early indicator of customer dissatisfaction.
   - **Tenure & Pricing**: Lower tenure combined with higher monthly charges increases churn susceptibility.

### Deliverables Check
- [x] Preprocessing (Imputation, One-Hot Encoding, StandardScaler)
- [x] Train/Test Split (80/20 Stratified) & 5-Fold Stratified Cross-Validation
- [x] Algorithm Comparison (Logistic Regression, Random Forest, Gradient Boosting, SVC)
- [x] Complete Metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- [x] Executable Notebook: [supervised_classification_churn.ipynb](file:///c:/srujan/supervised_classification_churn.ipynb)
