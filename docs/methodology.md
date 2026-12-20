# Methodology and modelling decisions

## Objective
Classify policies as payment-default / not paid by the operational deadline using the supplied W25823 student spreadsheet.

## Target (explicit assumption)
The workbook has no ready-made target variable. We derive:
- `Default = 1` if `Settlement_Date` is missing (99999) or settlement is after the applicable deadline.
- `Default = 0` if settlement is on or before the deadline.
- Deadline = `Due_Date + 5 calendar days` for `ECS_Status = 1`; otherwise `Due_Date`.

The workbook alone does not prove that this exact ECS exception or boundary convention is the instructor's intended convention. It is therefore documented as an assumption. If the class convention differs, the labels and every model result must be regenerated. No business-day adjustment is applied.

## Split
Use `Sample = 1` as development (17,145 records) and `Sample = 0` as validation (7,254 records), as defined in the Variable Definitions sheet. The split is not reshuffled.

## Leakage and predictor design
Exclude `Unique_Id`, `Settlement_Date`, and `Sample`. `Settlement_Date` directly defines the target. The primary models also exclude `ECS_Status`, because ECS determines the target's deadline. A secondary sensitivity analysis includes ECS_Status to show the performance effect of this structural relationship; it is not the primary model result.

`Mean_NDPD` is retained, but the workbook does not specify its measurement window. Confirm it is available before the prediction date; otherwise it may be temporal leakage.

## Cleaning
- Convert `99999` to missing for `Cibil_Score` and `Mean_NDPD`, as stated in Variable Definitions.
- Treat `Premium_Amt = 99999` as missing (89 records). This is a conservative assumption because the definition sheet does not explicitly identify this sentinel.
- Convert literal `missing` values in `City_Tier` and `Fund_Type` to missing.
- Median-impute numeric values; most-frequent-impute categorical values.
- One-hot encode categorical variables. Standardise numeric inputs for Logistic Regression only.
- Extract year, month and day from login and due dates, plus `Login_to_Due_Days`.

## Models
- Logistic Regression: max_iter=3000.
- Decision Tree: random_state=42, min_samples_leaf=30.
- Random Forest: 400 estimators, min_samples_leaf=5, max_features=sqrt, random_state=42.
- Default probability threshold: 0.50.
- No class weights, oversampling, hyperparameter tuning or threshold optimisation.

## Evaluation
Report accuracy, precision, recall, F1, ROC-AUC, average precision (PR-AUC), and TN/FP/FN/TP on the untouched validation set. Permutation importance uses validation ROC-AUC decrease, 5 repeats, random_state=42. Random Forest risk deciles are included as a prioritisation diagnostic.

## Interpretation limits
Permutation importance measures predictive contribution in this fitted model/sample, not causality. Date importance may reflect cohort, seasonality or operational effects. Low importance does not prove a feature is universally irrelevant. Results depend on the assumed target definition. Validate timing, target convention, calibration, fairness and operating thresholds before deployment.
