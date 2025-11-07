import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, accuracy_score
import joblib # Used for saving/loading the scaler and model (best practice)

# --- CONFIGURATION & SETUP ---
st.set_page_config(layout="wide", page_title="Hospital Readmission Risk Predictor")

# Mock data generation and feature engineering functions from readmission_model.py
# --- START: MODEL PIPELINE FUNCTIONS (COPIED FROM readmission_model.py) ---
def generate_mock_ehr_data(n_samples=5000):
    np.random.seed(42)
    data = pd.DataFrame({
        'age': np.random.randint(40, 95, n_samples),
        'los_days': np.random.normal(5, 3, n_samples).clip(1, 30).round(0),
        'prior_admissions_6m': np.random.choice([0, 1, 2, 3], n_samples, p=[0.6, 0.25, 0.1, 0.05]),
        'icd10_primary_group': np.random.choice(['CVS', 'Pulmonary', 'Diabetes', 'Orthopedic', 'Other'], n_samples, p=[0.25, 0.2, 0.2, 0.1, 0.25]),
        'num_meds_discharge': np.random.normal(7, 3, n_samples).clip(1, 15).round(0),
        'readmitted_30d': 0
    })
    base_risk = 0.05 + (data['age'] / 1000) + (data['prior_admissions_6m'] * 0.05) + (data['num_meds_discharge'] * 0.01)
    base_risk += data['icd10_primary_group'].apply(lambda x: 0.15 if x in ['CVS', 'Diabetes'] else 0)
    data['readmitted_30d'] = (np.random.rand(n_samples) < base_risk.clip(0, 1)).astype(int)
    return data

def feature_engineering_pipeline(df):
    df['charlson_index'] = (df['age'] // 10) - 4
    df['charlson_index'] += df['icd10_primary_group'].apply(lambda x: 3 if x in ['CVS', 'Diabetes'] else 1)
    df['charlson_index'] = df['charlson_index'].clip(0, 20)
    
    df['days_since_last_admit'] = df['prior_admissions_6m'].apply(lambda x: 0 if x > 0 else np.random.randint(180, 700))
    df.loc[df['prior_admissions_6m'] == 0, 'days_since_last_admit'] = 999 

    df = pd.get_dummies(df, columns=['icd10_primary_group'], drop_first=True, prefix='diag')
    df = df.drop(columns=['num_meds_discharge']) # Drop original polypharmacy, keep it simple

    return df

# --- END: MODEL PIPELINE FUNCTIONS ---

# Use Streamlit's cache decorator to run heavy functions only once
@st.cache_data
def train_model():
    """Trains the L1 Logistic Regression model and returns assets."""
    raw_data = generate_mock_ehr_data(n_samples=5000)
    processed_data = feature_engineering_pipeline(raw_data)
    
    X = processed_data.drop('readmitted_30d', axis=1)
    y = processed_data['readmitted_30d']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Standardize data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # L1 Logistic Regression (for interpretability and anti-overfitting)
    model = LogisticRegression(solver='liblinear', penalty='l1', C=0.1, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Evaluate for metrics display
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    metrics = {
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'AUC': roc_auc_score(y_test, y_proba),
        'Accuracy': accuracy_score(y_test, y_pred)
    }

    # Store necessary components for prediction
    feature_names = X.columns
    model_assets = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names,
        'metrics': metrics
    }
    return model_assets

# --- PREDICTION FUNCTION ---

def predict_readmission(model_assets, patient_data):
    """Takes user input, engineers features, scales, and predicts risk."""
    
    # 1. Feature Engineering (must match training pipeline)
    
    # Create a DataFrame template matching the structure of X_train
    input_df = pd.DataFrame(columns=model_assets['feature_names'])
    input_df.loc[0] = 0 # Initialize with zeros to handle one-hot encoding
    
    # Insert user-provided features
    input_df.loc[0, 'age'] = patient_data['age']
    input_df.loc[0, 'los_days'] = patient_data['los_days']
    input_df.loc[0, 'prior_admissions_6m'] = patient_data['prior_admissions_6m']

    # Simulate derived features
    input_df.loc[0, 'charlson_index'] = (patient_data['age'] // 10) - 4
    input_df.loc[0, 'charlson_index'] += patient_data['icd10_primary_group_val'].get(patient_data['icd10_primary_group'], 1)
    input_df.loc[0, 'charlson_index'] = input_df.loc[0, 'charlson_index'].clip(0, 20)

    input_df.loc[0, 'days_since_last_admit'] = 999 if patient_data['prior_admissions_6m'] == 0 else 0

    # One-Hot Encoding for Primary Diagnosis Group
    diag_group = patient_data['icd10_primary_group']
    if diag_group != 'Other':
        # The column name must match the name created by pd.get_dummies (e.g., diag_Pulmonary)
        col_name = f'diag_{diag_group}'
        if col_name in input_df.columns:
            input_df.loc[0, col_name] = 1

    # 2. Scaling (must use the same scaler used during training)
    X_scaled = model_assets['scaler'].transform(input_df)

    # 3. Prediction
    risk_proba = model_assets['model'].predict_proba(X_scaled)[0][1]
    
    return risk_proba, input_df


# --- STREAMLIT UI ---

st.title("🏥 Hospital 30-Day Readmission Risk Triage")
st.markdown("**:blue[L1 Logistic Regression Model]** for quick, interpretable risk assessment based on key clinical and utilization factors.")

# Load the trained model assets
with st.spinner('Training model and loading assets...'):
    model_assets = train_model()

model = model_assets['model']
feature_names = model_assets['feature_names']
coefficients = pd.Series(model.coef_[0], index=feature_names).sort_values(ascending=False)

# --- SIDEBAR FOR METRICS & CONTEXT ---
st.sidebar.header("Model Performance (Test Set)")
metrics_df = pd.DataFrame(model_assets['metrics'], index=['Score']).T
st.sidebar.dataframe(metrics_df.style.format("{:.3f}"), use_container_width=True)
st.sidebar.caption(
    "**Note:** **Recall** is prioritized here to minimize False Negatives (missing high-risk patients), as specified in the assignment's clinical requirements."
)

st.sidebar.markdown("---")
st.sidebar.header("Feature Importance (L1 Coefficients)")
st.sidebar.dataframe(
    coefficients.head(7).to_frame(name='Coefficient').style.format("{:.3f}"), 
    use_container_width=True
)
st.sidebar.caption("Features with high positive coefficients increase the risk score.")


# --- MAIN INPUT FORM ---
st.header("Patient Data Input")

with st.form("patient_form"):
    col1, col2, col3 = st.columns(3)
    
    # Age
    age = col1.slider("Age (Years)", min_value=18, max_value=100, value=65)
    
    # Length of Stay (LOS)
    los_days = col2.number_input("Length of Stay (Days)", min_value=1, max_value=30, value=5)
    
    # Prior Admissions (Frequency)
    prior_admissions_6m = col3.number_input("Prior Admissions (Last 6 Months)", min_value=0, max_value=5, value=1)
    
    # Primary Diagnosis Group (Used for One-Hot Encoding and Comorbidity)
    diag_options = ['CVS', 'Diabetes', 'Pulmonary', 'Orthopedic', 'Other']
    icd10_primary_group = st.selectbox("Primary Diagnosis Group", options=diag_options, index=0)

    # Dictionary used to simulate the comorbidity score component
    icd10_primary_group_val = {'CVS': 3, 'Diabetes': 3, 'Pulmonary': 1, 'Orthopedic': 1, 'Other': 1}
    
    # Submission button
    submitted = st.form_submit_button("Predict Readmission Risk")

if submitted:
    # Package data for prediction
    patient_data = {
        'age': age,
        'los_days': los_days,
        'prior_admissions_6m': prior_admissions_6m,
        'icd10_primary_group': icd10_primary_group,
        'icd10_primary_group_val': icd10_primary_group_val
    }
    
    # Run prediction
    risk_proba, input_df = predict_readmission(model_assets, patient_data)
    
    # --- RESULT DISPLAY ---
    st.subheader("Prediction Result")
    
    # Determine risk tier based on a threshold (e.g., 20% for high risk)
    RISK_THRESHOLD = 0.20 
    
    # Calculate difference from the threshold for display
    if risk_proba >= RISK_THRESHOLD:
        st.error(f"Predicted High Risk: {risk_proba*100:.1f}%")
        st.markdown("**Action Required:** Patient should be enrolled in the **Intensive Post-Discharge Monitoring Program**.")
    else:
        st.success(f"Predicted Low/Moderate Risk: {risk_proba*100:.1f}%")
        st.markdown("**Action:** Standard follow-up protocol is sufficient.")

    st.markdown("---")
    
    # Optional: Show the raw input and engineered features (for auditability)
    with st.expander("Show Engineered Features & Raw Input"):
        st.markdown("##### Model Input Features (Used for Prediction):")
        
        # Display the engineered features for transparency
        display_df = input_df[['age', 'los_days', 'prior_admissions_6m', 'charlson_index', 'days_since_last_admit']].copy()
        
        # Add the one-hot encoded diagnosis column if it was present
        diag_col = f'diag_{icd10_primary_group}'
        if diag_col in input_df.columns and icd10_primary_group != 'Other':
             display_df[diag_col] = input_df[diag_col]
        
        st.dataframe(display_df, use_container_width=True)

# --- HOW TO RUN INSTRUCTIONS ---
st.markdown("---")
st.caption("To run this app locally, save this file as `streamlit_app.py`, ensure you have your `requirements.txt` installed, and run: `python -m streamlit run streamlit_app.py`")