"""
Concentrix insurance payment-default case study.
Run:
  pip install -r requirements.txt
  python src/train_models.py --input data/raw/W25823-XLS-ENG.xlsx

Primary models exclude ECS_Status because ECS_Status is used to determine the
assumed target deadline. A secondary sensitivity run includes ECS_Status.
Target rule used: missing settlement or settlement after Due_Date + 5 days
for ECS records / after Due_Date for non-ECS records = default (1).
This is an explicit operational assumption based on the available workbook
and must be checked against any instructor-provided target convention.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
)

MODEL_SPECS = {
    "Logistic Regression": ("logistic", LogisticRegression(max_iter=3000)),
    "Decision Tree": ("tree", DecisionTreeClassifier(random_state=42, min_samples_leaf=30)),
    "Random Forest": ("tree", RandomForestClassifier(
        n_estimators=400, min_samples_leaf=5, max_features="sqrt",
        n_jobs=-1, random_state=42))
}

def load_and_prepare(path):
    raw = pd.read_excel(path, sheet_name="Raw Data")
    due = pd.to_datetime(raw["Due_Date"], errors="coerce")
    settlement_raw = raw["Settlement_Date"].mask(raw["Settlement_Date"].eq(99999))
    settlement = pd.to_datetime(settlement_raw, errors="coerce")
    if due.isna().any():
        raise ValueError("Due_Date contains missing or invalid values; resolve these before training.")
    if not raw["Sample"].isin([0, 1]).all():
        raise ValueError("Sample must contain only 0 (validation) and 1 (development).")
    grace = np.where(raw["ECS_Status"].eq(1), 5, 0)
    deadline = due + pd.to_timedelta(grace, unit="D")
    target = ((settlement.isna()) | (settlement > deadline)).astype(int)

    X = raw.drop(columns=["Unique_Id", "Settlement_Date", "Sample"]).copy()
    login = pd.to_datetime(X["Login_Date"], errors="coerce")
    X["Login_Year"] = login.dt.year
    X["Login_Month"] = login.dt.month
    X["Login_Day"] = login.dt.day
    X["Due_Year"] = due.dt.year
    X["Due_Month"] = due.dt.month
    X["Due_Day"] = due.dt.day
    X["Login_to_Due_Days"] = (due - login).dt.days
    X = X.drop(columns=["Login_Date", "Due_Date"])

    # Explicit sentinels in variable definitions; Premium_Amt=99999 is
    # treated as a suspected sentinel because it is implausibly high.
    for col in ["Cibil_Score", "Mean_NDPD", "Premium_Amt"]:
        X[col] = X[col].replace(99999, np.nan)
    for col in ["City_Tier", "Fund_Type"]:
        X[col] = X[col].replace("missing", np.nan)
    for col in ["Agent_Cat", "Agent_Channel", "Mode_of_Pay", "ECS_Status"]:
        X[col] = X[col].astype(str)

    development = raw["Sample"].eq(1)
    return raw, X, target.to_numpy(dtype=int), development.to_numpy(), due

def make_pipeline(X, kind, estimator):
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = X.select_dtypes(exclude="object").columns.tolist()
    numeric_pipe = (Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())])
                    if kind == "logistic"
                    else SimpleImputer(strategy="median"))
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])
    return Pipeline([("preprocess", prep), ("model", clone(estimator))])

def fit_evaluate(X, y, dev, scenario, out, model_dir, save_models=False):
    X_train, X_val = X.loc[dev], X.loc[~dev]
    y_train, y_val = y[dev], y[~dev]
    rows, fitted = [], {}
    for name, (kind, estimator) in MODEL_SPECS.items():
        model = make_pipeline(X, kind, estimator)
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        prob = model.predict_proba(X_val)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        rows.append({
            "Model": name, "Scenario": scenario,
            "Accuracy": accuracy_score(y_val, pred),
            "Precision": precision_score(y_val, pred, zero_division=0),
            "Recall": recall_score(y_val, pred, zero_division=0),
            "F1": f1_score(y_val, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_val, prob),
            "PR_AUC": average_precision_score(y_val, prob),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp
        })
        fitted[name] = model
        slug = name.lower().replace(" ", "_")
        if save_models:
            joblib.dump(model, model_dir / f"{slug}.joblib")
            pi = permutation_importance(model, X_val, y_val, n_repeats=5,
                random_state=42, scoring="roc_auc", n_jobs=-1)
            pd.DataFrame({
                "feature": X.columns,
                "importance_mean": pi.importances_mean,
                "importance_std": pi.importances_std
            }).sort_values("importance_mean", ascending=False).to_csv(
                out / f"{slug}_feature_importance.csv", index=False)
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(y_val, pred,
                display_labels=["On time", "Default"], ax=ax, colorbar=False)
            ax.set_title(f"{name} – validation (ECS excluded)")
            fig.tight_layout()
            fig.savefig(out / "figures" / f"{slug}_confusion_matrix.png", dpi=180)
            plt.close(fig)
    return pd.DataFrame(rows), fitted

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to W25823-XLS-ENG.xlsx")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--models", default="models")
    args = parser.parse_args()
    out, model_dir = Path(args.output), Path(args.models)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    raw, X, y, dev, due = load_and_prepare(args.input)
    X_primary = X.drop(columns=["ECS_Status"])
    primary, primary_models = fit_evaluate(
        X_primary, y, dev, "Primary_no_ECS", out, model_dir, save_models=True)
    sensitivity, _ = fit_evaluate(
        X, y, dev, "Sensitivity_with_ECS", out, model_dir, save_models=False)
    all_metrics = pd.concat([primary, sensitivity], ignore_index=True)
    primary.to_csv(out / "model_comparison.csv", index=False)
    all_metrics.to_csv(out / "model_comparison_all_scenarios.csv", index=False)

    validation = raw.loc[~dev, ["Unique_Id", "Due_Date", "Sample"]].copy()
    validation["Actual_Default"] = y[~dev]
    X_val = X_primary.loc[~dev]
    for name, model in primary_models.items():
        slug = name.lower().replace(" ", "_")
        validation[slug + "_probability"] = model.predict_proba(X_val)[:, 1]
        validation[slug + "_prediction"] = model.predict(X_val)
    validation.to_csv(out / "validation_predictions.csv", index=False)

    summary = pd.DataFrame([
        {"Sample":"Development","Records":int(dev.sum()),"Defaulters":int(y[dev].sum()),"Default_Rate":float(y[dev].mean())},
        {"Sample":"Validation","Records":int((~dev).sum()),"Defaulters":int(y[~dev].sum()),"Default_Rate":float(y[~dev].mean())},
        {"Sample":"Overall","Records":len(y),"Defaulters":int(y.sum()),"Default_Rate":float(y.mean())}
    ])
    summary.to_csv(out / "target_distribution.csv", index=False)
    pd.DataFrame({"Variable":raw.columns,"Non_Missing":raw.notna().sum().values,
        "Unique_Values":raw.nunique(dropna=False).values,
        "Data_Type":raw.dtypes.astype(str).values}).to_csv(out / "data_dictionary.csv", index=False)

    # Risk-decile diagnostic for the primary Random Forest.
    risk = pd.DataFrame({"Actual_Default":validation["Actual_Default"],
        "Predicted_Risk":validation["random_forest_probability"]})
    risk["Risk_Decile"] = pd.qcut(risk["Predicted_Risk"].rank(method="first"),
        10, labels=[f"D{i}" for i in range(10, 0, -1)])
    risk_summary = risk.groupby("Risk_Decile", observed=False).agg(
        Policies=("Actual_Default","size"), Defaults=("Actual_Default","sum"),
        Observed_Default_Rate=("Actual_Default","mean"),
        Mean_Predicted_Risk=("Predicted_Risk","mean")).reset_index()
    risk_summary["Risk_Decile"] = pd.Categorical(
        risk_summary["Risk_Decile"],
        categories=[f"D{i}" for i in range(1, 11)], ordered=True)
    risk_summary.sort_values("Risk_Decile").to_csv(
        out / "random_forest_risk_deciles.csv", index=False)

    pd.DataFrame({"ECS_Status":raw["ECS_Status"],"Default":y}).groupby(
        "ECS_Status").agg(Policies=("Default","size"),Defaults=("Default","sum"),
        Default_Rate=("Default","mean")).reset_index().to_csv(
            out / "ecs_target_audit.csv", index=False)

    # Curves and primary comparison chart.
    fig, ax = plt.subplots(figsize=(7,5))
    for name, model in primary_models.items():
        RocCurveDisplay.from_estimator(model, X_val, y[~dev], name=name, ax=ax)
    ax.set_title("ROC curves – validation (ECS excluded)")
    fig.tight_layout(); fig.savefig(out/"figures"/"roc_curves.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,5))
    for name, model in primary_models.items():
        PrecisionRecallDisplay.from_estimator(model, X_val, y[~dev], name=name, ax=ax)
    ax.set_title("Precision-recall curves – validation (ECS excluded)")
    fig.tight_layout(); fig.savefig(out/"figures"/"precision_recall_curves.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,5))
    primary.set_index("Model")[["Accuracy","Precision","Recall","F1","ROC_AUC","PR_AUC"]].plot(kind="bar", ax=ax)
    ax.set_ylim(0,1); ax.set_ylabel("Score"); ax.set_title("Primary model comparison – ECS excluded")
    ax.tick_params(axis="x", rotation=0); fig.tight_layout()
    fig.savefig(out/"figures"/"model_comparison.png", dpi=180); plt.close(fig)

    importance = {}
    for name in MODEL_SPECS:
        slug = name.lower().replace(" ", "_")
        importance[name] = pd.read_csv(out / f"{slug}_feature_importance.csv")
    fig, axes = plt.subplots(1,3,figsize=(14,5))
    for ax, (name, table) in zip(axes, importance.items()):
        top = table.head(7).sort_values("importance_mean")
        ax.barh(top["feature"], top["importance_mean"])
        ax.set_title(name); ax.set_xlabel("ROC-AUC decrease")
    fig.suptitle("Permutation importance – primary models (ECS excluded)")
    fig.tight_layout(); fig.savefig(out/"figures"/"feature_importance.png", dpi=180); plt.close(fig)

    print(primary.to_string(index=False))
    print("\nSensitivity run (ECS included):\n", sensitivity.to_string(index=False))

if __name__ == "__main__":
    main()
