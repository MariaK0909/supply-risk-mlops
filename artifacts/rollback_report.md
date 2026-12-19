# Model Rollback and Restore Report

**Project:** Supply Risk Predictor  
**Date:** 2026-12-19  
**Registered Model:** SupplyRiskClassifier  
**Service Version:** 1.0.0  
**Model Source:** MLflow Registry

## 1. Objective

Demonstrate the ability to switch to a validated fallback model and restore the selected candidate without retraining or modifying application source code.

## 2. Initial State

- Champion: Version 4 — Candidate, Decision Tree.
- Previous: Version 3 — Baseline, Logistic Regression.
- Both models passed the predefined Quality Gate.

## 3. Test Case

Evaluation case: E03.

| Input | Value |
|---|---:|
| stock | 1800 |
| daily_demand | 100 |
| inbound_qty | 0 |
| lead_time_days | 20 |
| safety_stock | 300 |

Expected classification according to the evaluation dataset: 0.

## 4. Rollback Results

The champion alias was reassigned from version 4 to version 3. The FastAPI service was restarted in Registry Mode.

- Health status: healthy.
- Model loaded: True.
- Model version: 3.
- Prediction: 1.
- Risk: STOCKOUT_RISK.
- Run ID: f0be8d84cef8433f964368737a0c7606.
- Request ID: 8058ad3a-7543-4179-ad9a-0895c8c18938.
- Smoke Test: PASS.

The prediction matches the previously observed baseline behavior for E03, although it is a known false positive against the evaluation label.

## 5. Restore Results

The champion alias was reassigned to version 4. The FastAPI service was restarted and tested using the same input.

- Health status: healthy.
- Model loaded: True.
- Model version: 4.
- Prediction: 0.
- Risk: NO_STOCKOUT_RISK.
- Run ID: 3b59893acdde443ba773d3f56ed376d8.
- Request ID: 47b1baa0-2212-4871-972d-f827100d80e6.
- Smoke Test: PASS.

## 6. Final State

- Champion: Version 4.
- Previous: Version 3.
- Selected candidate successfully restored.

## 7. Conclusion

Rollback and restoration were successfully demonstrated through MLflow Model Registry and verified through actual API requests.

No model retraining or application source code changes were required.

## 8. Limitations

The experiment demonstrates a controlled rollback to a validated fallback baseline, rather than a response to an actual production incident.

The service requires a restart to load the newly selected model version.

The standalone Docker image is not automatically updated when a Registry alias changes.

Zero-downtime deployment and automated rollback are outside the current project scope.

**Final Result: PASS.**