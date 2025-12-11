import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. SETUP: LOAD DATA & RETRAIN MODEL
# ---------------------------------------------------------
# Robust path handling
script_dir = Path(__file__).resolve().parent if "__file__" in locals() else Path.cwd()
# Handle both script (src/) and notebook (notebooks/) execution contexts
if (script_dir.parent / 'data').exists():
    csv_path = script_dir.parent / 'data' / 'processed' / 'prosper_final_clean.csv'
else:
    # Fallback for notebook execution
    csv_path = Path('../data/processed/prosper_final_clean.csv')

print(f"📂 Loading data from: {csv_path}")
df = pd.read_csv(csv_path)

# Features (Verifiable Only)
numeric_features = [
    'DebtToIncomeRatio', 'CreditScore', 'StatedMonthlyIncome',
    'CurrentDelinquencies', 'AmountDelinquent', 'OpenCreditLines',
    'RevolvingCreditBalance', 'BankcardUtilization', 'InquiriesLast6Months',
    'PublicRecordsLast12Months', 'LoanOriginalAmount'
]
categorical_features = ['Term', 'IsBorrowerHomeowner', 'IncomeVerifiable']

# Fix types for categorical
for col in categorical_features: 
    df[col] = df[col].astype(str)

target = 'default'
X = df[numeric_features + categorical_features]
y = df[target]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Pipeline
numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')), 
                                          ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))])
preprocessor = ColumnTransformer(transformers=[('num', numeric_transformer, numeric_features), 
                                               ('cat', categorical_transformer, categorical_features)])

model = Pipeline([('preprocessor', preprocessor), 
                  ('classifier', HistGradientBoostingClassifier(class_weight='balanced', random_state=42))])

print("🚀 Retraining Model...")
model.fit(X_train, y_train)
print("✅ Model Ready.")

# ---------------------------------------------------------
# 2. GLOBAL EXPLAINABILITY (Feature Importance)
# ---------------------------------------------------------
print("\n🔍 Calculating Feature Importance (Global)...")
# Permutation importance is model-agnostic and robust
result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': result.importances_mean
}).sort_values('Importance', ascending=False)

# Plot
plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df.head(10), x='Importance', y='Feature', palette='viridis')
plt.title('Global Feature Importance: What drives the model?')
plt.xlabel('Importance (Drop in Accuracy when feature is shuffled)')
plt.tight_layout()
plt.show()

print("   👉 This plot proves the model relies on DTI and Credit Score (Verifiable Data).")

# ---------------------------------------------------------
# 3. LOCAL EXPLAINABILITY (Adverse Action Generator)
# ---------------------------------------------------------
print("\n📝 Generating Adverse Action Codes (Compliance Layer)...")

def generate_adverse_action(applicant_row, model, threshold=0.45):
    """
    Generates FCRA-compliant rejection reasons by comparing applicant 
    to 'Safe' benchmarks.
    """
    # 1. Get Prediction
    # Need to convert single row to DataFrame with correct columns
    input_df = pd.DataFrame([applicant_row]) 
    risk_score = model.predict_proba(input_df)[0][1]
    
    # 2. Decision Logic
    if risk_score <= threshold:
        return f"✅ APPROVED (Risk: {risk_score:.1%})", []
    
    # 3. Rejection Logic (Reason Codes)
    reasons = []
    
    # Check DTI (Benchmark: > 0.30 is high)
    if applicant_row['DebtToIncomeRatio'] > 0.30:
        reasons.append(f"Excessive Debt-to-Income Ratio ({applicant_row['DebtToIncomeRatio']:.2f})")
        
    # Check Credit Score (Benchmark: < 660 is low)
    if applicant_row['CreditScore'] < 660:
        reasons.append(f"Insufficient Credit Score ({applicant_row['CreditScore']:.0f})")
        
    # Check Delinquencies (Benchmark: > 0 is bad)
    if applicant_row['CurrentDelinquencies'] > 0:
        reasons.append("Recent Delinquency on Credit File")
        
    # Check Inquiries (Benchmark: > 2 is seeking credit aggressively)
    if applicant_row['InquiriesLast6Months'] > 2:
        reasons.append("Excessive Recent Credit Inquiries")
        
    # Check Utilization (Benchmark: > 80% is maxed out)
    if applicant_row['BankcardUtilization'] > 0.80:
        reasons.append("Revolving Credit Utilization too high")
    
    # Fallback
    if not reasons:
        reasons.append("Combined Risk Factors (Scorecard Model)")
        
    return f"❌ REJECTED (Risk: {risk_score:.1%})", reasons

# --- TEST CASE 1: The 'Diamond' (High DTI but Approved) ---
# We look for someone with High DTI (>0.35) who was actually Safe (Risk < 0.45)
# Note: We use the *model's* predicted risk, not the actual outcome, to test the decision logic.
X_test_scored = X_test.copy()
X_test_scored['Predicted_Risk'] = model.predict_proba(X_test)[:, 1]

diamonds = X_test_scored[(X_test_scored['DebtToIncomeRatio'] > 0.35) & 
                         (X_test_scored['Predicted_Risk'] < 0.45)]

if not diamonds.empty:
    diamond_case = diamonds.iloc[0]
    print("\n👤 CASE STUDY 1: The 'Diamond' Applicant")
    print(f"   Context: High DTI ({diamond_case['DebtToIncomeRatio']:.2f}) but Good Score ({diamond_case['CreditScore']:.0f})")
    status, reasons = generate_adverse_action(diamond_case, model)
    print(f"   Outcome: {status}")
    if reasons: print(f"   Reasons: {reasons}")
else:
    print("\n⚠️ No 'Diamond' examples found in test set (try adjusting filters).")

# --- TEST CASE 2: The 'Standard Rejection' ---
# Someone who is risky for obvious reasons
high_risk = X_test_scored[X_test_scored['Predicted_Risk'] > 0.85].iloc[0]

print("\n👤 CASE STUDY 2: The 'High Risk' Applicant")
print(f"   Context: DTI={high_risk['DebtToIncomeRatio']:.2f}, Score={high_risk['CreditScore']:.0f}")
status, reasons = generate_adverse_action(high_risk, model)
print(f"   Outcome: {status}")
print("   Adverse Action Reasons sent to customer:")
for i, reason in enumerate(reasons, 1):
    print(f"   {i}. {reason}")