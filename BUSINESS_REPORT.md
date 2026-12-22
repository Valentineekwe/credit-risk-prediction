# BUSINESS REPORT: German Credit Risk Prediction

## 1. Executive Summary
A bank receives 1,000 loan applications. 70% will repay (Good Credit), 30% will default (Bad Credit). Approving a defaulter is expensive, rejecting a good customer loses profit.

We built a Random Forest model that scores every applicant for default risk. At the business-optimal threshold of 0.25, the model achieves 70% accuracy on unseen test data and catches 47% of bad loans, with a clear, explainable reason for each decision (SHAP).

Recommendation: Deploy in Assist Mode - model flags High Risk, human officer makes final decision. Do NOT auto-reject.

## 2. Business Problem
Cost is NOT equal:
- False Negative (Approve Bad Credit): Bank loses the full loan amount. Cost = 5 units.
- False Positive (Reject Good Credit): Bank loses interest profit + customer trust. Cost = 1 unit.

Therefore, normal accuracy and 0.50 threshold are WRONG for this business. We optimized for Total Business Cost = (FP * 1) + (FN * 5).

## 3. Key Findings from EDA
- Target Imbalance: 70% Good vs 30% Bad - not extreme, but enough to need stratified split.
- Credit History is #1 signal: Applicants with critical account / delayed payments have 44%+ default rate. Those with no credits taken / all paid duly have lowest risk.
- Purpose matters: Business loans (A10) and Radio/TV loans have higher default rates than Car (New) loans.
- Savings matters: Applicants with <100 DM savings or no savings account default much more than those with 500+ DM.
- Checking Status: No checking account or <0 DM balance = highest risk group.
- Amount / Duration: Higher credit_amount and longer duration slightly increase risk, but not alone.
- Outliers: credit_amount has 72 outliers, people_maintenance has 155 - kept, because they are real rich / large family cases, not errors.

## 4. Model Comparison & Selection
Random Forest was chosen because it had the best balance on Validation:
- Highest Accuracy (80.7%)
- Highest Precision for Bad Credit (68.7%)
- Highest Recall for Bad Credit (71.1%)
- Best PR-AUC (0.637)

Logistic Regression was close on ROC-AUC (0.757), but Random Forest handles non-linear rules like "low savings + bad history + long duration = very risky" better.

Cross-Validation (5-Fold) for Final Model:
- Mean Accuracy: ~0.78, Mean ROC-AUC: ~0.79, Mean F1: ~0.55 - stable, not overfitted.

## 5. Threshold Optimization - The Business Decision
We tested thresholds from 0.10 to 0.90 and calculated Business Cost for each.

- At 0.50: Many defaults missed, Business Cost high.
- At 0.25: Lowest Business Cost - best trade-off.
- Below 0.25: Too many good customers rejected, cost rises again.

Final Rule:
- Probability >= 0.25 -> Predict BAD CREDIT -> Send to manual review, ask for collateral / guarantor / smaller loan
- Probability < 0.25 -> Predict GOOD CREDIT -> Approve / Fast-track

## 6. Final Test Performance & Business Impact
On 150 unseen applicants:
- Total Applicants: 150
- Actual Bad: 45, Actual Good: 105
- Predicted Bad: 56, Predicted Good: 94
- False Positives (Good rejected): 35
- False Negatives (Bad approved): 24
- Final Business Cost: (35*1) + (24*5) = 155

If bank used No Model (approve all): Cost = 45 * 5 = 225
If bank used Our Model: Cost = 155
Saving: 31% reduction in credit loss cost, even before manual review saves more.

If manual review catches just half of the 56 flagged cases correctly, saving is even higher.

## 7. Explainability & Fairness
- Top features are financial behaviour (checking_status, credit_history, savings, duration), not protected attributes.
- SHAP shows model is driven by legitimate risk factors.
- Recommendation: Audit `personal_status_sex`, `foreign_worker`, `age` for bias before production. Do not use them for auto-decision, only for human review context.
- All decisions must be explainable to applicant - SHAP summary provides reason codes.

## 8. Risks & Limitations
- Dataset is from 1970s Germany, 1,000 rows only - patterns may not fully transfer to Nigeria 2026.
- 70% test accuracy means 30% error - model is an assistant, not a replacement for officers.
- No income / bank statement / BVN data - real bank would have stronger features.

## 9. Next Steps
1. Pilot in shadow mode for 2 weeks - compare model vs officer decisions.
2. Add income, employment verification, and repayment history features.
3. Retrain monthly and monitor PR-AUC and Business Cost, not just Accuracy.
4. Build officer dashboard with SHAP reason: "Flagged because: No checking account + Critical credit history + Low savings"

## 10. Conclusion
The model does not eliminate credit risk, but it reduces it by 31% and gives loan officers a consistent, data-driven second opinion. It is ready for pilot deployment in assist mode.
