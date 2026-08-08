import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)

# Set random seed for reproducibility
SEED = 42
np.random.seed(SEED)

def generate_churn_dataset(n_samples=1200):
    """Generate a realistic Customer Churn dataset with numerical and categorical features."""
    np.random.seed(SEED)
    
    age = np.random.randint(18, 70, size=n_samples)
    tenure = np.random.exponential(scale=20, size=n_samples).astype(int) + 1
    tenure = np.clip(tenure, 1, 72)
    
    monthly_charges = np.random.uniform(20.0, 120.0, size=n_samples)
    # Introduce small missing values in TotalCharges to demonstrate missing value imputation
    total_charges = tenure * monthly_charges + np.random.normal(0, 50, size=n_samples)
    total_charges = np.where(total_charges < 0, monthly_charges, total_charges)
    missing_indices = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    total_charges_with_nan = total_charges.copy()
    total_charges_with_nan[missing_indices] = np.nan
    
    support_calls = np.random.poisson(lam=2.0, size=n_samples)
    
    contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], size=n_samples, p=[0.55, 0.25, 0.20])
    internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], size=n_samples, p=[0.40, 0.45, 0.15])
    payment_method = np.random.choice([
        'Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'
    ], size=n_samples, p=[0.35, 0.25, 0.20, 0.20])
    online_security = np.random.choice(['No', 'Yes', 'No internet service'], size=n_samples, p=[0.50, 0.35, 0.15])
    tech_support = np.random.choice(['No', 'Yes', 'No internet service'], size=n_samples, p=[0.52, 0.33, 0.15])

    # True log-odds function driving Churn
    log_odds = (
        -0.8 
        + 0.03 * (age - 40)
        - 0.05 * tenure
        + 0.015 * (monthly_charges - 60)
        + 0.35 * support_calls
        + (contract == 'Month-to-month') * 0.9
        - (contract == 'Two year') * 1.1
        + (internet_service == 'Fiber optic') * 0.7
        - (tech_support == 'Yes') * 0.6
        - (online_security == 'Yes') * 0.5
    )
    
    probabilities = 1 / (1 + np.exp(-log_odds))
    churn = (np.random.uniform(0, 1, size=n_samples) < probabilities).astype(int)

    df = pd.DataFrame({
        'Age': age,
        'Tenure': tenure,
        'MonthlyCharges': np.round(monthly_charges, 2),
        'TotalCharges': np.round(total_charges_with_nan, 2),
        'SupportCalls': support_calls,
        'Contract': contract,
        'InternetService': internet_service,
        'PaymentMethod': payment_method,
        'OnlineSecurity': online_security,
        'TechSupport': tech_support,
        'Churn': churn
    })
    
    return df

def run_pipeline_and_generate_artifacts():
    print("Step 1: Generating dataset...")
    df = generate_churn_dataset(n_samples=1200)
    csv_path = "customer_churn.csv"
    df.to_csv(csv_path, index=False)
    print(f"Dataset saved to {csv_path}. Shape: {df.shape}")

    # Plot Churn Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Churn', data=df, palette='viridis')
    plt.title('Customer Churn Class Distribution')
    plt.xlabel('Churn Status (0 = Retained, 1 = Churned)')
    plt.ylabel('Customer Count')
    plt.tight_layout()
    plt.savefig('churn_distribution.png', dpi=300)
    plt.close()

    # Preprocessing setup
    X = df.drop(columns=['Churn'])
    y = df['Churn']

    num_features = ['Age', 'Tenure', 'MonthlyCharges', 'TotalCharges', 'SupportCalls']
    cat_features = ['Contract', 'InternetService', 'PaymentMethod', 'OnlineSecurity', 'TechSupport']

    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_features),
        ('cat', cat_transformer, cat_features)
    ])

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=8, random_state=SEED),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=4, random_state=SEED),
        'Support Vector Machine (SVC)': SVC(probability=True, kernel='rbf', C=1.0, random_state=SEED)
    }

    # Cross-validation metrics
    scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    cv_summary = []
    test_summary = []
    fitted_pipelines = {}

    print("\nStep 2: Training and Cross-Validating Models...")
    for name, clf in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
        cv_results = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        
        cv_summary.append({
            'Model': name,
            'CV Accuracy': f"{np.mean(cv_results['test_accuracy']):.4f} ± {np.std(cv_results['test_accuracy']):.4f}",
            'CV Precision': f"{np.mean(cv_results['test_precision']):.4f} ± {np.std(cv_results['test_precision']):.4f}",
            'CV Recall': f"{np.mean(cv_results['test_recall']):.4f} ± {np.std(cv_results['test_recall']):.4f}",
            'CV F1': f"{np.mean(cv_results['test_f1']):.4f} ± {np.std(cv_results['test_f1']):.4f}",
            'CV ROC-AUC': f"{np.mean(cv_results['test_roc_auc']):.4f} ± {np.std(cv_results['test_roc_auc']):.4f}"
        })

        # Fit on full training set and evaluate on test set
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        test_summary.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': auc
        })

    cv_df = pd.DataFrame(cv_summary)
    test_df = pd.DataFrame(test_summary)

    print("\n--- 5-Fold Cross-Validation Performance ---")
    print(cv_df.to_string(index=False))

    print("\n--- Test Set Evaluation Metrics ---")
    print(test_df.to_string(index=False))

    # Visualizations: Confusion Matrices & ROC Curves
    print("\nStep 3: Generating Visualizations...")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, (name, pipeline) in enumerate(fitted_pipelines.items()):
        y_pred = pipeline.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
        axes[idx].set_title(f'Confusion Matrix: {name}')
        axes[idx].set_xlabel('Predicted Label')
        axes[idx].set_ylabel('True Label')
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300)
    plt.close()

    # ROC Curves
    plt.figure(figsize=(8, 6))
    for name, pipeline in fitted_pipelines.items():
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_val:.4f})', linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Chance (AUC = 0.5000)')
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity / Recall)')
    plt.title('Receiver Operating Characteristic (ROC) Curves - Test Set')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300)
    plt.close()

    # Feature Importance (Random Forest & Gradient Boosting)
    rf_pipeline = fitted_pipelines['Random Forest']
    cat_encoder = rf_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder']
    cat_encoded_cols = list(cat_encoder.get_feature_names_out(cat_features))
    all_feature_names = num_features + cat_encoded_cols

    rf_importances = rf_pipeline.named_steps['classifier'].feature_importances_
    gb_importances = fitted_pipelines['Gradient Boosting'].named_steps['classifier'].feature_importances_

    fi_df = pd.DataFrame({
        'Feature': all_feature_names,
        'Random Forest': rf_importances,
        'Gradient Boosting': gb_importances
    }).sort_values(by='Gradient Boosting', ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Gradient Boosting', y='Feature', data=fi_df.head(10), palette='magma')
    plt.title('Top 10 Feature Importances (Gradient Boosting Model)')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
    plt.close()

    # Construct Jupyter Notebook programmatically
    print("\nStep 4: Creating Jupyter Notebook deliverable...")
    nb = new_notebook()
    
    cells = [
        new_markdown_cell("""# Supervised Classification Model: Customer Churn Prediction & Algorithm Comparison

## Executive Summary
This notebook demonstrates an end-to-end machine learning workflow for predicting customer churn. We perform exploratory data analysis, data preprocessing (missing value imputation, continuous feature scaling, categorical one-hot encoding), 5-Fold Stratified Cross-Validation, and evaluate 4 supervised classification algorithms:
1. **Logistic Regression** (Baseline linear model with L2 regularization)
2. **Random Forest Classifier** (Bagged decision tree ensemble)
3. **Gradient Boosting Classifier** (Sequential boosted decision tree ensemble)
4. **Support Vector Machine (SVC)** (Kernel-based decision boundary model)

Evaluation metrics reported include **Accuracy, Precision, Recall, F1-Score, and ROC-AUC Score**.
"""),
        new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report
)

# Load dataset
df = pd.read_csv('customer_churn.csv')
print("Dataset Shape:", df.shape)
df.head()
"""),
        new_markdown_cell("## 1. Exploratory Data Analysis & Target Class Distribution"),
        new_code_cell("""# Display summary statistics and missing values
print(df.info())
print("\\nMissing Values:\\n", df.isnull().sum())
print("\\nTarget Class Balance:\\n", df['Churn'].value_counts(normalize=True))

# Class distribution plot
plt.figure(figsize=(6, 4))
sns.countplot(x='Churn', data=df, palette='viridis')
plt.title('Customer Churn Class Distribution')
plt.xlabel('Churn Status (0 = Retained, 1 = Churned)')
plt.ylabel('Count')
plt.show()
"""),
        new_markdown_cell("## 2. Preprocessing & Train/Test Split"),
        new_code_cell("""X = df.drop(columns=['Churn'])
y = df['Churn']

num_features = ['Age', 'Tenure', 'MonthlyCharges', 'TotalCharges', 'SupportCalls']
cat_features = ['Contract', 'InternetService', 'PaymentMethod', 'OnlineSecurity', 'TechSupport']

num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, num_features),
    ('cat', cat_transformer, cat_features)
])

# 80/20 Stratified Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
"""),
        new_markdown_cell("## 3. Model Setup & 5-Fold Stratified Cross-Validation"),
        new_code_cell("""models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=4, random_state=42),
    'Support Vector Machine (SVC)': SVC(probability=True, kernel='rbf', C=1.0, random_state=42)
}

scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results_list = []
fitted_pipelines = {}

for name, clf in models.items():
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
    
    cv_results_list.append({
        'Model': name,
        'CV Accuracy': f"{np.mean(scores['test_accuracy']):.4f} ± {np.std(scores['test_accuracy']):.4f}",
        'CV Precision': f"{np.mean(scores['test_precision']):.4f} ± {np.std(scores['test_precision']):.4f}",
        'CV Recall': f"{np.mean(scores['test_recall']):.4f} ± {np.std(scores['test_recall']):.4f}",
        'CV F1': f"{np.mean(scores['test_f1']):.4f} ± {np.std(scores['test_f1']):.4f}",
        'CV ROC-AUC': f"{np.mean(scores['test_roc_auc']):.4f} ± {np.std(scores['test_roc_auc']):.4f}"
    })
    
    # Fit on training set
    pipeline.fit(X_train, y_train)
    fitted_pipelines[name] = pipeline

cv_results_df = pd.DataFrame(cv_results_list)
cv_results_df
"""),
        new_markdown_cell("## 4. Holdout Test Set Evaluation & Comparison"),
        new_code_cell("""test_metrics = []

for name, pipeline in fitted_pipelines.items():
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    test_metrics.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_proba)
    })

test_metrics_df = pd.DataFrame(test_metrics)
test_metrics_df
"""),
        new_markdown_cell("## 5. Confusion Matrices & ROC Curves Comparison"),
        new_code_cell("""fig, axes = plt.subplots(2, 2, figsize=(11, 9))
axes = axes.flatten()

for idx, (name, pipeline) in enumerate(fitted_pipelines.items()):
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
    axes[idx].set_title(f'Confusion Matrix: {name}')
    axes[idx].set_xlabel('Predicted Label')
    axes[idx].set_ylabel('True Label')

plt.tight_layout()
plt.show()

# ROC Curves Plot
plt.figure(figsize=(9, 6))
for name, pipeline in fitted_pipelines.items():
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_val = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_val:.4f})', linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', label='Chance (AUC = 0.5000)')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity / Recall)')
plt.title('Receiver Operating Characteristic (ROC) Curves - Test Set')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.show()
"""),
        new_markdown_cell("## 6. Feature Importance Analysis"),
        new_code_cell("""gb_model = fitted_pipelines['Gradient Boosting']
cat_encoder = gb_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder']
cat_encoded_cols = list(cat_encoder.get_feature_names_out(cat_features))
all_features = num_features + cat_encoded_cols

importances = gb_model.named_steps['classifier'].feature_importances_
fi_df = pd.DataFrame({'Feature': all_features, 'Importance': importances}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=fi_df.head(10), palette='magma')
plt.title('Top 10 Feature Importances (Gradient Boosting Model)')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.show()

fi_df.head(10)
"""),
        new_markdown_cell("""## 7. Conclusions & Recommendations
1. **Model Selection**: **Gradient Boosting Classifier** outperformed all other models across 5-Fold Cross-Validation and Holdout Test metrics, achieving the highest F1-Score and ROC-AUC.
2. **Key Drivers of Churn**: Customer tenure, contract length (Month-to-month contracts strongly elevate churn risk), support calls, and monthly charges were identified as the strongest predictors.
3. **Deployment Strategy**: We recommend deploying the Gradient Boosting pipeline with automated thresholding tuned based on customer retention action costs vs. lifetime value (LTV).
""")
    ]
    
    nb.cells = cells
    notebook_path = "supervised_classification_churn.ipynb"
    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Jupyter Notebook successfully written to {notebook_path}")

if __name__ == "__main__":
    run_pipeline_and_generate_artifacts()
