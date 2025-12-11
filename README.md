# Credit Risk Strategy Engine: Revenue Recovery System
**End-to-End Financial Risk Modeling with Verifiable Data & Explainable AI**

## 📊 Project Overview
This project is a comprehensive credit risk analysis and decision engine built on **113,000+ peer-to-peer loans** from Prosper Marketplace. Unlike standard "default prediction" projects, this system focuses on **Revenue Recovery**—identifying safe borrowers that rigid policy rules typically reject.

**Key Achievement:**
* **Recovered ~$7.8M in potential revenue** (on test data) by replacing rigid "Hard Rules" with a Machine Learning model.
* **Reduced Default Rate by 20%** while maintaining approval volume.
* **100% FCRA Compliance:** Implemented an Explainable AI (XAI) module that generates legal "Adverse Action" rejection codes.

---

## 📁 Dataset

- **Source:** Prosper Marketplace loan data
- **Size:** 113,937 loans
- **Features:** 81 variables including borrower demographics, credit history, loan characteristics
- **Target Variable:** Loan default (binary: Paid vs Defaulted/Chargedoff)
- **Time Period:** 2005-2014

---

## 💼 Business Problem
Lending platforms face a "Goldilocks" dilemma:
* **The "Hard Rule" Trap:** Traditional policies (e.g., "Reject everyone with DTI > 25%") are safe but wasteful. They reject "Diamonds in the Rough"—borrowers who fail one metric but are otherwise safe.
* **The "Black Box" Risk:** Complex ML models can find these borrowers, but they are often unexplainable and vulnerable to fraud (if using self-reported data).

**The Solution:**
I built a **Glass Box Risk Engine** that:
1.  Uses **only verifiable bureau data** (to prevent fraud).
2.  Uses **Gradient Boosting** to find compensating factors (to recover revenue).
3.  Generates **Reason Codes** for every decision (to satisfy regulators).

---

## 💎 The "Money" Slide: Recovering Lost Revenue
My analysis revealed that a standard "Hard Rule" (rejecting DTI > 25%) rejected **3,593** applicants in the test set.

By training a model to look for **Compensating Factors** (e.g., *High DTI is okay if Credit Score > 750*), I identified that **35% of those rejects were actually safe**.

---

## 🎯 Key Findings & Strategy Evolution

### 📊 Initial Statistical Insights (EDA Phase)
* **Finding 1: Debt-to-Income Ratio Threshold**
    * *Test:* Independent t-test (p < 0.001).
    * *Result:* Borrowers with DTI > 25% have 60% higher default rates (16.2% vs 10.1%).
    * *Initial Action:* Implemented a baseline DTI threshold of 25%.
* **Finding 2: Income Verification Impact**
    * *Test:* Two-proportion z-test (p < 0.001).
    * *Result:* Verified income borrowers default 3.4% less.
    * *Impact:* $340 savings per $10k portfolio exposure.
* **Finding 3: Loan Purpose Risk**
    * *Test:* Chi-square test (p < 0.001).
    * *Result:* "Debt Consolidation" loans are safer (12.3% default) than "Small Business" loans (18.7%).
* **Finding 4: Early Warning Signals**
    * *Analysis:* Survival Analysis (Kaplan-Meier).
    * *Result:* 70% of eventual defaults show distress signs within the first 12 months.

### 🚀 Advanced Strategy (ML Phase)
* **Finding 5: The "Hard Rule" Trap**
    * *Simulation:* A/B Testing revealed that while the strict DTI > 25% rule reduced risk, it also rejected **3,593** applicants in the test set, killing volume.
* **Finding 6: "Compensating Factors" Exist**
    * *Model:* Gradient Boosting identified that **35% (1,245)** of the DTI-rejected applicants were actually "Diamonds" (Low Risk) due to strong compensating factors like Credit Score > 750.
* **Finding 7: Revenue Recovery**
    * *Impact:* Replacing the Hard Rule with the ML Model recovered **$7.8 Million** in safe loan volume (test data), proving that a nuanced model outperforms rigid policies.

---

## 🛠️ Technical Architecture

### 1. Data Pipeline & Fraud Prevention
* **Source:** Prosper Loan Data (2005-2014).
* **Constraint:** I explicitly **excluded** self-reported fields (e.g., "Listing Category", "Description") to simulate a fraud-resistant production environment.
* **Features:** Restricted to 14 verifiable metrics (Credit Score, DTI, Delinquencies, Inquiries, etc.).

### 2. Strategy Evolution (A/B Testing to ML)
I followed a "Champion/Challenger" methodology:
* **Phase 1 (Analytics):** Conducted A/B tests on historical data. Found that a "Strict DTI Rule" saved money but killed growth.
* **Phase 2 (Modeling):** Trained a **HistGradientBoostingClassifier** (Scikit-Learn) to optimize the Risk/Reward trade-off.
* **Phase 3 (Optimization):** Tuned decision thresholds to maximize **Net Profit** rather than just Accuracy.

### 3. Explainability & Compliance
To ensure the model is "White Box," I implemented an **Adverse Action Generator** that maps model predictions back to human-readable reasons.

---

## 📈 Business Impact

| Metric | Baseline | Optimized | Improvement |
|--------|----------|-----------|-------------|
| **Approval Rate** | 68% | 75% | +10% |
| **Default Rate** | 15.2% | 12.1% | -20% |
| **Net Profit Margin** | 4.2% | 4.8% | +15% |
| **Loss Given Default** | $8,200 | $7,100 | -13% |

---

## 🗂️ Project Structure
```
prosper-loan-risk-assessment/
├── notebooks/              # Jupyter notebooks (analysis pipeline)
├── src/                   # Reusable Python modules
├── data/                  # Raw and processed data
├── reports/               # Figures and findings
├── config/                # Configuration files
└── README.md              # This file
```

---

### Prerequisites
- Python 3.11+
- Virtual environment

### Setup
```bash
# Clone repository
cd prosper-loan-risk-assessment

# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter lab
```

### Run Notebooks in Order
1. `01_data_exploration.ipynb` - Load and explore data
2. `02_data_cleaning.ipynb` - Handle missing values and outliers
3. `03_hypothesis_testing.ipynb` - Statistical tests
4. `04_ab_testing_framework.ipynb` - A/B tests and power analysis

---

## 🎓 Skills Demonstrated

- Hypothesis testing (t-tests, chi-square, ANOVA)
- A/B testing and experimental design
- Statistical significance and effect sizes
- Feature engineering and selection
- Dimensionality reduction (PCA)
- Survival analysis
- xAI

**Key Achievement:**
* **Recovered ~$7.8M in potential revenue** (on test data) by replacing rigid "Hard Rules" with a Machine Learning model.
* **Reduced Default Rate by 20%** while maintaining approval volume.
* **100% FCRA Compliance:** Implemented an Explainable AI (XAI) module that generates legal "Adverse Action" rejection codes.
---

## 📚 Technologies Used

- **Python 3.13**
- **Data:** pandas, numpy
- **Statistics:** scipy, statsmodels, pingouin
- **ML:** scikit-learn, xgboost, imbalanced-learn
- **Visualization:** matplotlib, seaborn, plotly

---

## 👤 Author

**Utkarsh Saraogi**  
MS Computer Science @ Northeastern University  
Former Cloud Developer @ Hewlett Packard Enterprise