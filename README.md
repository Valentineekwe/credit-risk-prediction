# German Credit Risk Prediction - Loan Default
An end-to-end Machine Learning system that predicts if a loan applicant will default (Bad Credit) or repay (Good Credit), with a Streamlit app for loan officers.

## Business Problem
Banks lose money in two ways:
1.  Approving a Bad Credit applicant (False Negative) = Loan loss
2.  Rejecting a Good Credit applicant (False Positive) = Lost profit + lost customer

This system helps the bank approve good loans faster and flag risky loans for manual review.

## Dataset
- Source: German Credit Data (UCI)
- Rows: 1,000 applicants
- Features: 20 - checking_status, duration, credit_history, purpose, credit_amount, savings, employment_since, installment_rate, personal_status_sex, other_debtors, residence_since, property, age, other_installment_plans, housing, num_credits, job, people_maintenance, telephone, foreign_worker
- Target: `default` - 0 = Good Credit (70%), 1 = Bad Credit (30%)
- Split: Train 700 (70%) / Validation 150 (15%) / Test 150 (15%) - Stratified

##  Methodology
1.  EDA - Missing values (0), Duplicates (0), Outlier analysis with IQR, Target distribution, Credit History / Purpose / Savings vs Default
2.  Feature Engineering - `amount_per_month = credit_amount / duration`, `age_group` (Young/Middle/Older), `high_installment` (installment_rate > 4), `stable_employment`
3.  Preprocessing Pipeline - SimpleImputer (median/most_frequent) + StandardScaler (numeric) + OneHotEncoder (categorical) with ColumnTransformer
4.  Models Compared - Baseline (Dummy), Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
5.  Tuning - GridSearchCV for Random Forest + Business Cost Threshold Tuning (0.10 to 0.90)
6.  Explainability - Feature Importance + SHAP
7.  Deployment - Streamlit App (Single Applicant + Batch CSV Upload) + Saved model `best_credit_model.joblib`

## Results

### Validation Results (Before Final Tuning)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest** | **0.807** | **0.687** | **0.711** | **0.577** | **0.751** | **0.637** |
| Gradient Boosting | 0.787 | 0.633 | 0.422 | 0.506 | 0.759 | 0.562 |
| Logistic Regression | 0.793 | 0.664 | 0.711 | 0.594 | 0.757 | 0.607 |
| Decision Tree | 0.633 | 0.431 | 0.733 | 0.543 | 0.593 | 0.407 |
| Baseline | 0.700 | 0.000 | 0.000 | 0.000 | 0.500 | 0.300 |

### Final Test Results - Random Forest at Threshold 0.25
| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Good Credit (0) | 0.86 | 0.79 | 0.84 | 105 |
| Bad Credit (1) | 0.38 | 0.47 | 0.42 | 45 |
| Accuracy | | | 0.70 | 150 |

Why Threshold 0.25 and not 0.50?
A missed Bad Credit costs the bank ~5x more than rejecting a Good Credit. At 0.50 we missed too many defaults. At 0.25 we catch 47% of Bad Credit while keeping business cost lowest.

**Top Risk Features:** checking_status, credit_history, duration, credit_amount, savings

## 🚀 How To Run
```bash
pip install -r requirements.txt
streamlit run app.py
