import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path  # <--- Added for robust paths

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. SETUP & DATA LOADING (ROBUST PATH FIX)
# ---------------------------------------------------------
script_dir = Path(__file__).resolve().parent

csv_path = script_dir.parent / 'data' / 'processed' / 'prosper_final_clean.csv'

print(f"📂 Loading data from: {csv_path}")

try:
    df = pd.read_csv(csv_path)
    print(f"✅ Loaded Data. Rows: {len(df):,}")
except FileNotFoundError:
    print("\n❌ Error: File not found!")
    print(f"   Looked in: {csv_path}")
    print("   Please check that your 'data' folder is next to your 'src' folder.")
    raise

# We EXCLUDE 'ListingCategory', 'Occupation', etc. to prevent fraud.
numeric_features = [
    'DebtToIncomeRatio',        
    'CreditScore',               
    'StatedMonthlyIncome',       
    'CurrentDelinquencies',      
    'AmountDelinquent',          
    'OpenCreditLines',           
    'RevolvingCreditBalance',    
    'BankcardUtilization',       
    'InquiriesLast6Months',      
    'PublicRecordsLast12Months', 
    'LoanOriginalAmount'         
]

categorical_features = [
    'Term',                 
    'IsBorrowerHomeowner',  
    'IncomeVerifiable'      
]

target = 'default'

print(f"✅ Using {len(numeric_features) + len(categorical_features)} verifiable features.")

# ---------------------------------------------------------
# 2. PREPROCESSING PIPELINE
# ---------------------------------------------------------
for col in categorical_features:
    df[col] = df[col].astype(str)

X = df[numeric_features + categorical_features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# ---------------------------------------------------------
# 3. MODEL TRAINING (Scikit-Learn Native Booster)
# ---------------------------------------------------------
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', HistGradientBoostingClassifier(class_weight='balanced', random_state=42))
])

print("\n🚀 Training Model (this may take a moment)...")
model.fit(X_train, y_train)
print("✅ Training Complete.")

# ---------------------------------------------------------
# 4. THE EXPERIMENT: HARD RULE vs. MODEL (DTI EDITION)
# ---------------------------------------------------------
print("\n🧪 Running Experiment: Finding 'Good' Borrowers with High DTI...")

X_test_scored = X_test.copy()
X_test_scored['Predicted_Risk'] = model.predict_proba(X_test)[:, 1]

# Rule: Your A/B Test said "Reject if DTI > 25%" (0.25)
X_test_scored['Hard_Rule_Decision'] = X_test_scored['DebtToIncomeRatio'].apply(lambda x: 'Reject' if x > 0.25 else 'Approve')

# Model: Reject if Risk > 45% (Adjustable Risk Tolerance)
X_test_scored['Model_Decision'] = X_test_scored['Predicted_Risk'].apply(lambda x: 'Reject' if x > 0.45 else 'Approve')

# "Diamonds": People the Rule Rejected (High DTI) but the Model Approved (Low Risk)
diamonds = X_test_scored[
    (X_test_scored['Hard_Rule_Decision'] == 'Reject') & 
    (X_test_scored['Model_Decision'] == 'Approve')
]

print(f"   Total Test Cases: {len(X_test_scored):,}")
print(f"   🛑 Hard Rule Rejections: {len(X_test_scored[X_test_scored['Hard_Rule_Decision'] == 'Reject']):,}")
print(f"   💎 Diamonds (Recovered Customers): {len(diamonds):,}")

# ---------------------------------------------------------
# 5. VISUALIZATION
# ---------------------------------------------------------
plt.figure(figsize=(12, 7))

sns.scatterplot(
    data=X_test_scored, 
    x='DebtToIncomeRatio', 
    y='Predicted_Risk', 
    hue='Model_Decision',
    palette={'Approve': 'green', 'Reject': 'red'},
    alpha=0.6,
    edgecolor=None
)

plt.axvline(x=0.25, color='black', linestyle='--', linewidth=3, label='Hard Rule Cutoff (DTI > 0.25)')
plt.axhline(y=0.45, color='blue', linestyle='--', linewidth=2, label='Model Risk Threshold (45%)')

plt.text(0.35, 0.1, f"DIAMONDS ZONE\n(High DTI, Low Risk)\nRecovered Revenue!", 
         color='green', fontweight='bold', bbox=dict(facecolor='white', alpha=0.9))

plt.text(0.05, 0.8, f"SAFE ZONE\n(Low DTI, Low Risk)", color='green', fontweight='bold', alpha=0.7)

plt.xlim(0, 1.0) 
plt.ylim(0, 1.0)

plt.title('Why ML beats Hard Rules: Recovering Good Borrowers with High DTI', fontsize=14)
plt.ylabel('Predicted Probability of Default', fontsize=12)
plt.xlabel('Debt-To-Income Ratio (DTI)', fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

if len(diamonds) > 0:
    print("\n🔍 Who are these 'Diamonds'? (Sample):")
    # Show they have High DTI but maybe High Income or Credit Score to compensate
    print(diamonds[['DebtToIncomeRatio', 'CreditScore', 'StatedMonthlyIncome', 'Predicted_Risk']].head(5))