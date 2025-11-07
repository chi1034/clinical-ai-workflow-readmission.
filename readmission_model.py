import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score

# --- I. Data Simulation (Mock EHR Data) ---

def generate_mock_ehr_data(n_samples=5000):
    """
    Simulates the generation of Protected Health Information (PHI) features 
    as described in the Case Study's Data Strategy.
    """
    np.random.seed(42) # For reproducibility
    
    data = pd.DataFrame({
        # Demographics and Utilization
        'age': np.random.randint(40, 95, n_samples),
        'los_days': np.random.normal(5, 3, n_samples).clip(1, 30).round(0), # Length of Stay
        'prior_admissions_6m': np.random.choice([0, 1, 2, 3], n_samples, p=[0.6, 0.25, 0.1, 0.05]),
        
        # Clinical Data (Used for Feature Engineering)
        'icd10_primary_group': np.random.choice(['CVS', 'Pulmonary', 'Diabetes', 'Orthopedic', 'Other'], n_samples, p=[0.25, 0.2, 0.2, 0.1, 0.25]),
        'num_meds_discharge': np.random.normal(7, 3, n_samples).clip(1, 15).round(0), # Polypharmacy
        'lab_a1c': np.random.normal(6.5, 1.5, n_samples).clip(4, 15), # Hypothetical lab value (relevant for Diabetes)
        
        # The ultimate target variable (Readmitted within 30 days: 1=Yes, 0=No)
        'readmitted_30d': 0 # Initialize all as 0
    })
    
    # --- Simulate Readmission Risk (Target Generation) ---
    # Create a simple underlying probability based on known risk factors
    base_risk = 0.05 + (data['age'] / 1000) + (data['prior_admissions_6m'] * 0.05) + (data['num_meds_discharge'] * 0.01)
    
    # Increase risk for certain groups (e.g., CVS and Diabetes)
    base_risk += data['icd10_primary_group'].apply(lambda x: 0.15 if x in ['CVS', 'Diabetes'] else 0)
    
    # Convert probability to binary outcome
    data['readmitted_30d'] = (np.random.rand(n_samples) < base_risk.clip(0, 1)).astype(int)
    
    return data

# --- II. Preprocessing and Feature Engineering (Aligned with Part 2) ---

def feature_engineering_pipeline(df):
    """
    Implements the key feature engineering steps defined in the case study.
    """
    # 1. Comorbidity Index (Feature Engineering Step 1 - Simulated)
    # Simulate a Comorbidity Index based on age and disease group
    df['charlson_index'] = (df['age'] // 10) - 4 # Age contribution
    df['charlson_index'] += df['icd10_primary_group'].apply(lambda x: 3 if x in ['CVS', 'Diabetes'] else 1)
    df['charlson_index'] = df['charlson_index'].clip(0, 20)
    
    # 2. Frequency and Recency (Feature Engineering Step 2 - Recency simulated)
    # Simulate time since last admission (Recency) based on frequency
    df['days_since_last_admit'] = df['prior_admissions_6m'].apply(lambda x: 0 if x > 0 else np.random.randint(180, 700))
    df.loc[df['prior_admissions_6m'] == 0, 'days_since_last_admit'] = 999 # Use a high number for those with no prior admissions

    # 3. One-Hot Encoding (Feature Engineering Step 3)
    df = pd.get_dummies(df, columns=['icd10_primary_group'], drop_first=True, prefix='diag')

    # Drop original columns used for engineering
    df = df.drop(columns=['lab_a1c']) # Dropping a noisy lab feature for simplicity

    return df

# --- III. Model Training and Evaluation ---

def train_and_evaluate_model(df):
    """
    Trains the Logistic Regression model and outputs evaluation metrics.
    """
    # Define features (X) and target (y)
    X = df.drop('readmitted_30d', axis=1)
    y = df['readmitted_30d']
    
    # Data Splitting (Similar to Part 1: Train, Test)
    # For simplicity here, we split into train/test; validation would be used for hyperparameter tuning (L1/L2)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Standardization (Preprocessing Step 2)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Model Selection: Interpretable Logistic Regression with L1 Regularization (Optimization Section)
    # The 'penalty': 'l1' and 'solver': 'liblinear' implements Lasso (L1 Regularization)
    model = LogisticRegression(
        solver='liblinear',
        penalty='l1', # L1 Regularization for feature selection/overfitting control
        C=0.1,       # Inverse of regularization strength (hyperparameter to tune)
        random_state=42
    )
    
    print("\n--- Training Logistic Regression Model (with L1 Regularization) ---")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1] # Probability of readmission
    
    # --- IV. Evaluation (Using Part 2 Hypothetical Data and Metrics) ---
    
    # Confusion Matrix (Hypothetically aligned to the markdown table)
    cm = confusion_matrix(y_test, y_pred)
    TP = cm[1, 1]
    FN = cm[1, 0]
    FP = cm[0, 1]
    TN = cm[0, 0]
    
    # Calculate Metrics
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_proba)
    
    print("\n--- Model Evaluation Results ---")
    print("Confusion Matrix (Actual vs. Predicted):")
    # This CM format matches the one in readmission_case_study.md
    print(f"TP: {TP}, FN: {FN}")
    print(f"FP: {FP}, TN: {TN}")
    
    print(f"\n1. Precision Score (TP / (TP + FP)): {precision:.3f}")
    print(f"2. Recall Score (TP / (TP + FN)): {recall:.3f}")
    print(f"3. ROC-AUC Score (Overall Discriminative Power): {auc_score:.3f}")

    # Displaying coefficient weights for interpretability (Justification Section)
    print("\n--- Feature Weights (Model Interpretability) ---")
    feature_names = X_train.columns
    coefficients = pd.Series(model.coef_[0], index=feature_names).sort_values(ascending=False)
    print("Top 5 Positive Predictors (Features with the highest risk coefficient):")
    # These coefficients reflect the degree to which a feature contributes to the readmission odds
    print(coefficients.head(5).to_string())


if __name__ == '__main__':
    # 1. Generate the initial data
    raw_data = generate_mock_ehr_data(n_samples=5000)
    
    # Check the simulated readmission rate
    readmit_rate = raw_data['readmitted_30d'].mean() * 100
    print(f"Simulated Readmission Rate (Target Base Rate): {readmit_rate:.2f}%")
    
    # 2. Apply preprocessing and feature engineering
    processed_data = feature_engineering_pipeline(raw_data)
    
    # 3. Train and evaluate the model
    train_and_evaluate_model(processed_data)
    