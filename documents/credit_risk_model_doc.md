# Personal Loan Credit Risk Model Document

## Model Purpose, Overview, and Intended Use

This section describes what the model is used for. The Personal Loan Credit Risk Model estimates the probability of default within 12 months after loan origination. The intended use of the model is to support credit decisioning, risk-based pricing, and portfolio monitoring. The model is used for credit risk assessment in the personal loan business.

## Target Definition

The model target is a binary default indicator. A customer is labeled as default if they become 90 or more days past due within 12 months after loan origination. Customers without sufficient performance window are excluded from training.

## Training Population

The training population includes approved personal loan applicants from January 2021 to December 2023. Fraud-confirmed accounts, test accounts, and accounts with missing critical bureau attributes are excluded.

## Feature Categories

The model uses application attributes, credit bureau variables, internal customer relationship variables, and loan affordability features. Examples include income, debt-to-income ratio, credit utilization, delinquency history, and prior relationship tenure.

## Model Algorithm

The production model is based on gradient boosted decision trees. The algorithm was selected because it provides strong predictive performance, handles nonlinear interactions, and works well with mixed numerical and categorical features.

## Performance Metrics

Model performance is evaluated using AUC, KS statistic, precision, recall, and calibration. The primary ranking metric is AUC, while calibration is monitored to ensure predicted default probabilities are aligned with observed default rates.

## Validation Results

On the out-of-time validation sample, the model achieved an AUC of 0.78 and a KS statistic of 0.42. Calibration was acceptable overall, although slight overprediction was observed in the highest-risk decile.

## Model Drivers, Feature Importance, and Explainability

This section describes the most important model drivers. Global model explainability is assessed using feature importance and SHAP values. The most important model drivers include recent delinquency count, revolving utilization, debt-to-income ratio, income stability, and prior loan repayment behavior.

## Fair Lending Review

Fair lending analysis is performed across protected class proxies and demographic segments. The review includes adverse impact ratio, marginal effect analysis, and manual review of top model drivers to identify potential compliance concerns.

## Monitoring Framework

The model is monitored monthly. Monitoring includes population stability index, feature drift, score distribution shift, approval rate, bad rate, and calibration by risk decile.

## PSI Thresholds and Model Risk Escalation

Population Stability Index below 0.10 is considered stable. PSI between 0.10 and 0.25 requires review. PSI above 0.25 requires escalation to the model risk management team. The model risk management team should be escalated when PSI exceeds 0.25.

## Model Limitations

The model may be less reliable during macroeconomic shocks, major underwriting policy changes, or when applicant behavior differs significantly from the historical training data.

## Human Override Policy

Manual overrides are allowed only under documented exception policies. All overrides must include reason codes and are reviewed periodically to ensure they do not introduce uncontrolled risk.

## Retraining Policy

The model is reviewed annually for potential retraining. Retraining may occur earlier if monitoring shows material performance degradation, significant feature drift, or business policy changes.

## Deployment Controls

Before deployment, the model package must pass code review, data lineage review, reproducibility checks, and approval from model risk governance. Production scoring outputs are logged for auditability.
