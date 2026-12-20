from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
import gc
import io
import os
import warnings
import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# -----------------------------------------------------------------------------
# Page and design system
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Concentrix | Payment Default Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAPER = "#F3F4F0"
CARD = "#FFFFFF"
INK = "#10211F"
INK_2 = "#42534F"
MUTED = "#7B8985"
LINE = "#DDE4DF"
FOREST = "#102A27"
FOREST_2 = "#183B36"
MAROON = "#A52A43"
TEAL = "#267C70"
BRASS = "#B58B4A"
BLUE = "#3C638A"
RED = "#C24D5D"
GREEN = "#188466"
PALETTE = [MAROON, TEAL, BLUE, BRASS, "#8064A2", "#6D8580"]

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@500;600;700&display=swap');
:root{--paper:#F3F4F0;--card:#fff;--ink:#10211F;--ink2:#42534F;--muted:#7B8985;--line:#DDE4DF;--forest:#102A27;--forest2:#183B36;--maroon:#A52A43;--teal:#267C70;--brass:#B58B4A;--radius:16px}
html,body,[class*="css"],.stApp{font-family:'DM Sans',sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
.stApp{background:var(--paper)}
[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1580px;padding:1.25rem 2.25rem 4rem}
h1,h2,h3,h4{color:var(--ink);font-family:'DM Sans',sans-serif;letter-spacing:-.035em}
p{color:var(--ink2)}
[data-testid="stSidebar"]{background:var(--forest);border-right:1px solid #244943}
[data-testid="stSidebar"] > div:first-child{padding:1.2rem 1rem 2rem}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span,[data-testid="stSidebar"] small{color:#D8E5E0}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:#9CB5AC}
[data-testid="stSidebar"] hr{border-color:#31534C}
[data-testid="stSidebar"] hr{margin:1.15rem 0}
[data-testid="stSidebar"] .side-title{display:flex;align-items:center;gap:.55rem;color:#9CC9B9;font-size:11px;font-weight:800;letter-spacing:.16em;text-transform:uppercase;margin:.2rem 0 .85rem}
[data-testid="stSidebar"] .side-title:after{content:'';flex:1;height:1px;background:#31534C}
[data-testid="stSidebar"] label p,[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{color:#E6F0EC;font-size:13px;font-weight:600;letter-spacing:0}
[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg,[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg{color:#9CB5AC;stroke:#9CB5AC}
[data-testid="stSidebar"] [data-testid="stExpander"]{background:#193A34;border:1px solid #31534C;border-radius:12px}
[data-testid="stSidebar"] [data-testid="stExpander"] details,[data-testid="stSidebar"] [data-testid="stExpander"] summary{background:transparent;border-radius:12px}
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover{background:#1F4740}
[data-testid="stSidebar"] [data-testid="stExpander"] summary,[data-testid="stSidebar"] [data-testid="stExpander"] summary *{color:#E6F0EC!important;font-size:13.5px;font-weight:600}
[data-testid="stSidebar"] [data-testid="stExpander"] svg{color:#9CC9B9;fill:#9CC9B9}
[data-testid="stSidebar"] [data-testid="stAlert"],[data-testid="stSidebar"] [data-testid="stAlertContainer"]{background:rgba(38,124,112,.22);border:1px solid rgba(156,201,185,.35);border-radius:12px}
[data-testid="stSidebar"] [data-testid="stAlert"] *{color:#E3F5EE!important;font-size:13px;font-weight:600}
[data-testid="stSidebar"] [data-testid="stAlert"] svg{fill:#7FD1B9!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div,[data-testid="stSidebar"] [data-baseweb="input"]>div,[data-testid="stSidebar"] [data-testid="stNumberInputContainer"]{background:#F6F7F4;border:1px solid #D3DCD7}
[data-testid="stSidebar"] [data-baseweb="select"] span,[data-testid="stSidebar"] [data-baseweb="select"] div,[data-testid="stSidebar"] input{color:#10211F!important;font-size:13.5px}
[data-testid="stSidebar"] [data-baseweb="select"] [data-baseweb="tag"],[data-testid="stSidebar"] [data-baseweb="select"] div[value]{white-space:normal}
[data-testid="stSidebar"] .stButton>button{min-height:2.8rem;font-size:14px;letter-spacing:.01em;box-shadow:0 8px 20px -12px rgba(0,0,0,.6)}
[data-testid="stSidebar"] .stButton>button:disabled{background:#3A5A53;border-color:#4C6F66;color:#9CB5AC}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#9CB5AC;font-size:12px;line-height:1.55}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section{background:#193A34;border:1px dashed #55776D}
[data-testid="stSidebar"] .stButton>button{background:var(--maroon);color:white;border:1px solid #C04A60;border-radius:10px;font-weight:700}
[data-testid="stSidebar"] .stButton>button:hover{background:#BD3A55;color:white}
.hero{display:grid;grid-template-columns:1.5fr .8fr;gap:0;border-radius:22px;overflow:hidden;margin:.2rem 0 1.3rem;box-shadow:0 18px 45px -30px rgba(16,42,39,.55)}
.hero-main{background:var(--forest);padding:2.1rem 2.3rem 1.9rem;position:relative;overflow:hidden}
.hero-main:after{content:'';position:absolute;right:-55px;top:-90px;width:300px;height:300px;border:1px solid rgba(255,255,255,.1);border-radius:50%;box-shadow:0 0 0 35px rgba(255,255,255,.025),0 0 0 75px rgba(255,255,255,.018)}
.kicker{color:#9CC9B9;text-transform:uppercase;letter-spacing:.16em;font-size:11px;font-weight:800;position:relative;z-index:1}
.hero h1{font-family:'Playfair Display',serif;color:#F7FAF8;font-size:clamp(2.15rem,3.5vw,3.55rem);line-height:1.04;font-weight:500;margin:.7rem 0 .8rem;position:relative;z-index:1}
.hero p{color:#B9CCC5;line-height:1.65;max-width:690px;margin:0;position:relative;z-index:1}
.hero-side{background:#fff;padding:1.8rem 2rem;display:flex;flex-direction:column;justify-content:center;border-left:4px solid var(--maroon)}
.hero-side .eyebrow{font-size:12px;color:var(--muted);font-weight:700;text-transform:uppercase;letter-spacing:.09em}
.hero-side .big{font-family:'Playfair Display',serif;font-size:3.1rem;line-height:1.05;color:var(--ink);margin:.4rem 0}
.hero-side .small{color:var(--muted);font-size:13px;line-height:1.55}
@media(max-width:850px){.hero{grid-template-columns:1fr}.hero-side{border-left:0;border-top:4px solid var(--maroon)}}
.section-head{display:flex;justify-content:space-between;align-items:end;gap:1rem;margin:1.8rem 0 .8rem;padding-top:1.05rem;border-top:1px solid var(--line)}
.section-head b{font-size:1.05rem;font-weight:800;letter-spacing:-.02em}.section-head span{font-size:12px;color:var(--muted)}
.kpi{height:100%;background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:1rem 1.1rem;position:relative;overflow:hidden}
.kpi:before{content:'';position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--teal)}
.kpi.accent:before{background:var(--maroon)}.kpi.gold:before{background:var(--brass)}
.kpi-label{font-size:12px;color:var(--muted);font-weight:700;text-transform:uppercase;letter-spacing:.06em}
.kpi-value{font-family:'Playfair Display',serif;font-size:2rem;line-height:1.15;color:var(--ink);margin:.35rem 0 .15rem}
.kpi-note{font-size:12px;color:var(--muted)}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],[data-testid="stTable"]{background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stDataFrame"]{padding:3px}
[data-testid="stExpander"]{background:#fff;border:1px solid var(--line);border-radius:13px}
[data-testid="stExpander"] summary{font-weight:700;color:var(--ink)}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:700;border:1px solid var(--line);min-height:2.55rem}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--maroon);color:var(--maroon)}
[data-baseweb="select"]>div,[data-baseweb="input"]>div{border-radius:10px!important}
.stTabs [data-baseweb="tab-list"]{gap:5px;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{font-weight:700;height:43px}
.stTabs [aria-selected="true"]{color:var(--maroon)!important}
.stTabs [data-baseweb="tab-highlight"]{background:var(--maroon)!important}
div[data-testid="stAlert"]{border-radius:12px}
.footer{border-top:1px solid var(--line);margin-top:2.5rem;padding-top:1rem;color:var(--muted);font-size:12px;display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap}
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Helpers and model pipeline
# -----------------------------------------------------------------------------
# Streamlit Cloud containers report the host machine's CPU count but only get
# ~1 GB of RAM. Unbounded worker pools copy the fitted forest into every worker
# and are a classic cause of "Oh no. Error running app" (out of memory).
N_JOBS = max(1, min(2, os.cpu_count() or 1))


@contextmanager
def guard(label: str):
    """Show a contained error instead of letting one failing section break the app."""
    try:
        yield
    except Exception as exc:  # StopException/RerunException are BaseException and pass through
        st.error(f"The **{label}** section could not be displayed: {exc}")


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    html(f'<div class="section-head"><b>{title}</b><span>{note}</span></div>')


def kpi(label: str, value: str, note: str = "", tone: str = "") -> None:
    html(
        f'<div class="kpi {tone}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>'
    )


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans", color=INK_2, size=12),
        title=dict(font=dict(size=15, color=INK, family="DM Sans"), x=.02, xanchor="left"),
        colorway=PALETTE, hoverlabel=dict(bgcolor=FOREST, font_color="white"),
        margin=dict(l=24, r=22, t=58, b=28), height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="#EBEFEC", zeroline=False, automargin=True)
    return fig


def build_target(raw: pd.DataFrame, ecs_grace_days: int, boundary: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    due = pd.to_datetime(raw["Due_Date"], errors="coerce")
    settlement_raw = raw["Settlement_Date"].replace(99999, np.nan)
    settlement = pd.to_datetime(settlement_raw, errors="coerce")
    ecs = pd.to_numeric(raw["ECS_Status"], errors="coerce").fillna(0).eq(1)
    grace = np.where(ecs, ecs_grace_days, 0)
    deadline = due + pd.to_timedelta(grace, unit="D")
    if boundary == "On or before deadline = on time":
        default = settlement.isna() | (settlement > deadline)
    else:
        default = settlement.isna() | (settlement >= deadline)
    valid = due.notna()
    target = default.loc[valid].astype(int)
    return target, valid, deadline


def prepare_features(raw: pd.DataFrame, valid: pd.Series) -> pd.DataFrame:
    x = raw.loc[valid].drop(columns=["Unique_Id", "Settlement_Date", "Sample"], errors="ignore").copy()
    login = pd.to_datetime(x["Login_Date"], errors="coerce")
    due = pd.to_datetime(x["Due_Date"], errors="coerce")
    x["Login_Year"] = login.dt.year
    x["Login_Month"] = login.dt.month
    x["Login_Day"] = login.dt.day
    x["Due_Year"] = due.dt.year
    x["Due_Month"] = due.dt.month
    x["Due_Day"] = due.dt.day
    x["Login_to_Due_Days"] = (due - login).dt.days
    x = x.drop(columns=["Login_Date", "Due_Date"], errors="ignore")

    # Explicit sentinels from the workbook definitions; Premium_Amt=99999 is
    # treated as a suspected sentinel and is exposed in the assumptions panel.
    for col in ["Cibil_Score", "Mean_NDPD", "Premium_Amt"]:
        if col in x.columns:
            x[col] = pd.to_numeric(x[col], errors="coerce").replace(99999, np.nan)
    for col in ["City_Tier", "Fund_Type"]:
        if col in x.columns:
            x[col] = x[col].replace("missing", np.nan)
    for col in ["Agent_Cat", "Agent_Channel", "Mode_of_Pay", "ECS_Status"]:
        if col in x.columns:
            x[col] = x[col].astype("string").fillna("Unknown").astype(str)
    return x


def make_pipeline(x: pd.DataFrame, model_name: str) -> Pipeline:
    categorical = x.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [c for c in x.columns if c not in categorical]
    if model_name == "Logistic Regression":
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        estimator = LogisticRegression(max_iter=3000, random_state=42)
    elif model_name == "Decision Tree":
        numeric_pipe = SimpleImputer(strategy="median")
        estimator = DecisionTreeClassifier(random_state=42, min_samples_leaf=30)
    else:
        numeric_pipe = SimpleImputer(strategy="median")
        estimator = RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, max_features="sqrt",
            n_jobs=N_JOBS, random_state=42,
        )
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
    return Pipeline([("preprocess", prep), ("model", estimator)])


def score_models(x: pd.DataFrame, y: pd.Series, dev: pd.Series, threshold: float, keep_models: bool = True):
    x_train, x_val = x.loc[dev], x.loc[~dev]
    y_train, y_val = y.loc[dev], y.loc[~dev]
    if y_train.nunique() < 2 or y_val.nunique() < 2:
        raise ValueError("Both development and validation samples must contain both target classes.")

    rows, fitted, probabilities, predictions = [], {}, {}, {}
    for name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        pipe = make_pipeline(x, name)
        pipe.fit(x_train, y_train)
        prob = pipe.predict_proba(x_val)[:, 1]
        pred = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_val, pred),
            "Precision": precision_score(y_val, pred, zero_division=0),
            "Recall": recall_score(y_val, pred, zero_division=0),
            "F1": f1_score(y_val, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_val, prob),
            "PR-AUC": average_precision_score(y_val, prob),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
        probabilities[name], predictions[name] = prob, pred
        if keep_models:
            fitted[name] = pipe
        del pipe
    return {
        "metrics": pd.DataFrame(rows), "models": fitted,
        "probabilities": probabilities, "predictions": predictions,
        "importances": {}, "x_validation": x_val, "y_validation": y_val,
    }


@st.cache_resource(show_spinner=False, max_entries=1)
def cached_importance(_primary: dict, key: tuple):
    """Permutation importance, computed only when the user asks for it.
    `key` (file hash + settings) is the cache key; `_primary` is not hashed."""
    x_val, y_val = _primary["x_validation"], _primary["y_validation"]
    out = {}
    for name, pipe in _primary["models"].items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pi = permutation_importance(
                pipe, x_val, y_val, n_repeats=5, random_state=42,
                scoring="roc_auc", n_jobs=1,
            )
        out[name] = pd.DataFrame({
            "Indicator": x_val.columns,
            "Importance": pi.importances_mean,
            "Std. deviation": pi.importances_std,
        }).sort_values("Importance", ascending=False)
    return out


def calculate_metrics(y_true, probability, threshold):
    pred = (np.asarray(probability) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }, pred


@st.cache_resource(show_spinner=False, max_entries=1)
def cached_analysis(file_key: str, file_bytes: bytes, ecs_grace_days: int, boundary: str):
    raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name="Raw Data")
    required = {"Unique_Id", "Settlement_Date", "Due_Date", "Login_Date", "ECS_Status", "Sample"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError("Required workbook columns are missing: " + ", ".join(sorted(missing)))
    target, valid, deadline = build_target(raw, ecs_grace_days, boundary)
    features = prepare_features(raw, valid)
    # Keep target, feature rows and supplied split on exactly the same index.
    sample = pd.to_numeric(raw.loc[valid, "Sample"], errors="coerce")
    dev = sample.eq(1)
    primary_x = features.drop(columns=["ECS_Status"], errors="ignore")
    primary = score_models(primary_x, target, dev, 0.5)
    sensitivity_x = features.copy()
    sensitivity = score_models(sensitivity_x, target, dev, 0.5, keep_models=False)
    # Only the sensitivity metrics are shown; free the second set of fitted forests.
    sensitivity = {"metrics": sensitivity["metrics"]}

    primary_metrics = primary["metrics"].copy()
    sensitivity_metrics = sensitivity["metrics"].copy()
    sensitivity_metrics = sensitivity_metrics.rename(columns={
        "Accuracy": "Accuracy (with ECS)", "Precision": "Precision (with ECS)",
        "Recall": "Recall (with ECS)", "F1": "F1 (with ECS)",
        "ROC-AUC": "ROC-AUC (with ECS)", "PR-AUC": "PR-AUC (with ECS)",
    })
    comparison = primary_metrics.merge(
        sensitivity_metrics[["Model", "Accuracy (with ECS)", "Recall (with ECS)", "ROC-AUC (with ECS)"]],
        on="Model", how="left",
    )
    validation = pd.DataFrame({
        "Actual_Default": primary["y_validation"].to_numpy(),
        "Random_Forest_Probability": primary["probabilities"]["Random Forest"],
    }, index=primary["y_validation"].index)
    validation["Risk_Decile"] = pd.qcut(
        validation["Random_Forest_Probability"].rank(method="first"),
        10, labels=[f"D{i}" for i in range(10, 0, -1)],
    )
    deciles = validation.groupby("Risk_Decile", observed=False).agg(
        Policies=("Actual_Default", "size"), Defaults=("Actual_Default", "sum"),
        Observed_Default_Rate=("Actual_Default", "mean"),
        Mean_Predicted_Risk=("Random_Forest_Probability", "mean"),
    ).reset_index()
    # Present D1 (highest risk) first, followed by D10 (lowest risk).
    deciles["Risk_Decile"] = pd.Categorical(
        deciles["Risk_Decile"], categories=[f"D{i}" for i in range(1, 11)], ordered=True
    )
    deciles = deciles.sort_values("Risk_Decile").reset_index(drop=True)
    ecs_audit = pd.DataFrame({
        "ECS_Status": raw.loc[valid, "ECS_Status"].to_numpy(),
        "Default": target.to_numpy(),
    }).groupby("ECS_Status", dropna=False).agg(
        Policies=("Default", "size"), Defaults=("Default", "sum"),
        Default_Rate=("Default", "mean"),
    ).reset_index()
    summary = {
        "records": int(len(raw)), "usable_records": int(valid.sum()),
        "development": int(dev.sum()), "validation": int((~dev).sum()),
        "defaults": int(target.sum()), "default_rate": float(target.mean()),
        "target": target, "valid": valid, "deadline": deadline,
        "raw": raw,
        "primary": primary, "sensitivity": sensitivity,
        "comparison": comparison, "deciles": deciles, "ecs_audit": ecs_audit,
    }
    del features, primary_x, sensitivity_x
    gc.collect()
    return summary


# -----------------------------------------------------------------------------
# Sidebar: data and target controls
# -----------------------------------------------------------------------------
with st.sidebar:
    html('<div style="display:flex;align-items:center;gap:11px;padding:.1rem 0 1.1rem"><div style="width:42px;height:42px;border-radius:12px;background:#A52A43;color:white;display:grid;place-items:center;font:600 25px Playfair Display">C</div><div><div style="font:600 20px Playfair Display;color:#F6FAF7">Concentrix</div><div style="font-size:11px;color:#9CB5AC;letter-spacing:.08em;text-transform:uppercase">Payment intelligence</div></div></div>')
    html('<div class="side-title">Data source</div>')
    # Prefer the workbook bundled in the repository. The uploader is an optional
    # override, not a requirement for the standard deployed dashboard.
    local_candidates = [
        Path(__file__).resolve().parent / "W25823-XLS-ENG.xlsx",
        Path(__file__).resolve().parent / "data" / "W25823-XLS-ENG.xlsx",
        Path.cwd() / "W25823-XLS-ENG.xlsx",
    ]
    local_default = next((p for p in local_candidates if p.is_file()), None)
    local_bytes = local_default.read_bytes() if local_default else None
    with st.expander("Use a different workbook", expanded=False):
        uploaded = st.file_uploader(
            "Upload .xlsx to replace the bundled file", type=["xlsx"],
            help="Normally you do not need to upload anything: the supplied workbook is bundled with this app."
        )
    file_bytes = uploaded.getvalue() if uploaded is not None else local_bytes
    if uploaded is not None:
        st.success("Using your uploaded workbook")
    elif local_bytes is not None:
        st.success("Bundled workbook loaded")
    else:
        st.error("The bundled workbook W25823-XLS-ENG.xlsx is missing. Add it beside app.py in the GitHub repository, or use the optional uploader above.")
    st.divider()
    html('<div class="side-title">Target definition</div>')
    grace_days = st.number_input("ECS grace period (days)", min_value=0, max_value=30, value=5, step=1,
                                 help="The five-day ECS exception is an explicit assumption based on the available workbook.")
    boundary = st.selectbox("Deadline boundary", [
        "On or before deadline = on time", "Strictly before deadline = on time"
    ], index=0, format_func=lambda v: "On or before deadline" if v.startswith("On") else "Strictly before deadline", help="Changing this setting changes target labels and every model result.")
    st.divider()
    st.caption("ECS Status is excluded from the primary models because it sets the target deadline. A second run includes it as a sensitivity check.")
    run_btn = st.button("Run analysis", type="primary", use_container_width=True, disabled=file_bytes is None)

# -----------------------------------------------------------------------------
# Main shell
# -----------------------------------------------------------------------------
html(
    '<div class="hero"><div class="hero-main"><div class="kicker">CASE STUDY · MACHINE LEARNING</div>'
    '<h1>Payment Default<br/>Intelligence</h1>'
    '<p>A decision-support workspace for analysing insurance premium payment behaviour, comparing three classification models, and identifying the indicators that carry the strongest predictive signal.</p>'
    '</div><div class="hero-side"><div class="eyebrow">Analytical framework</div><div class="big">03 models</div>'
    '<div class="small">Logistic Regression<br/>Decision Tree<br/>Random Forest<br/><br/>One validation sample · Consistent evaluation · Transparent assumptions</div></div></div>'
)

if file_bytes is None:
    st.markdown("### Supplied workbook not found")
    st.write("The app expected **W25823-XLS-ENG.xlsx** beside `app.py`. Check that the workbook is present in the GitHub repository root alongside the app entry point.")
    st.stop()

@st.cache_data(show_spinner=False)
def file_digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

file_key = file_digest(file_bytes)
signature = (file_key, int(grace_days), boundary)

if run_btn or "concentrix_analysis" not in st.session_state:
    try:
        with st.spinner("Preparing the dataset and fitting the three classifiers…"):
            st.session_state["concentrix_analysis"] = cached_analysis(
                file_key, file_bytes, int(grace_days), boundary
            )
            st.session_state["concentrix_signature"] = signature
    except Exception as exc:
        st.error(f"Analysis could not be completed: {exc}")
        st.stop()

if st.session_state.get("concentrix_signature") != signature:
    st.warning("Your target or analysis settings have changed. Select **Run analysis** in the sidebar to regenerate the results.")
    st.stop()

res = st.session_state["concentrix_analysis"]
metrics = res["primary"]["metrics"].copy()
best_auc = metrics.loc[metrics["ROC-AUC"].idxmax()]
best_f1 = metrics.loc[metrics["F1"].idxmax()]

# Overview strip
kcols = st.columns(5, gap="medium")
with kcols[0]: kpi("Total records", f'{res["records"]:,}', "Raw workbook rows", "accent")
with kcols[1]: kpi("Development", f'{res["development"]:,}', "Supplied Sample = 1")
with kcols[2]: kpi("Validation", f'{res["validation"]:,}', "Supplied Sample = 0")
with kcols[3]: kpi("Derived defaults", f'{res["defaults"]:,}', f'{res["default_rate"]:.1%} of usable records', "gold")
with kcols[4]: kpi("Top ROC-AUC", f'{best_auc["ROC-AUC"]:.3f}', str(best_auc["Model"]), "accent")

st.caption("Primary results exclude ECS Status. The target is derived from settlement timing; it is not a pre-labelled column in the workbook.")

tabs = st.tabs(["Overview", "Model performance", "Indicator intelligence", "Risk segmentation", "Data & methodology"])

# -----------------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------------
with tabs[0], guard("Overview"):
    section("Executive readout", "Validation sample · primary specification")
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        st.markdown("#### Model comparison")
        display = metrics[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].copy()
        for col in display.columns[1:]: display[col] = display[col].map(lambda v: f"{v:.1%}" if col != "ROC-AUC" else f"{v:.3f}")
        st.dataframe(display, hide_index=True, use_container_width=True)
        st.markdown("#### Interpretation")
        st.write(f"**{best_f1['Model']}** has the strongest F1 score at the selected classification threshold. **{best_auc['Model']}** has the strongest ROC-AUC, indicating the best overall ranking of validation records by estimated risk.")
        st.info("The best model depends on the operating objective. Higher recall catches more defaults; higher precision reduces unnecessary contact. The dashboard exposes both rather than treating accuracy as the only criterion.")
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Accuracy", x=metrics["Model"], y=metrics["Accuracy"], marker_color=TEAL))
        fig.add_trace(go.Bar(name="Recall", x=metrics["Model"], y=metrics["Recall"], marker_color=MAROON))
        fig.add_trace(go.Bar(name="F1", x=metrics["Model"], y=metrics["F1"], marker_color=BRASS))
        fig.update_layout(title="Validation scorecard", barmode="group", yaxis_title="Score", yaxis_range=[0, 1])
        st.plotly_chart(style_fig(fig, 350), use_container_width=True)

    section("Target distribution", "Derived label · not supplied as a workbook column")
    y = res["target"]
    split = pd.DataFrame({
        "Sample": np.where(pd.to_numeric(res["raw"].loc[res["valid"], "Sample"], errors="coerce").eq(1), "Development", "Validation"),
        "Outcome": np.where(y.to_numpy() == 1, "Default", "On time"),
    })
    dist = split.groupby(["Sample", "Outcome"]).size().reset_index(name="Policies")
    fig = px.bar(dist, x="Sample", y="Policies", color="Outcome", barmode="stack",
                 color_discrete_map={"On time": TEAL, "Default": MAROON}, title="Development and validation outcomes")
    st.plotly_chart(style_fig(fig, 330), use_container_width=True)

# -----------------------------------------------------------------------------
# Model performance
# -----------------------------------------------------------------------------
with tabs[1], guard("Model performance"):
    section("Performance at the selected threshold", "Default threshold = 0.50")
    threshold = st.slider("Classification probability threshold", 0.10, 0.90, 0.50, 0.01,
                          help="Adjusts class predictions and confusion-matrix metrics. ROC-AUC and PR-AUC do not depend on this threshold.")
    perf_rows = []
    pred_by_model = {}
    for name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        p = res["primary"]["probabilities"][name]
        met, pred = calculate_metrics(res["primary"]["y_validation"], p, threshold)
        met.update({"Model": name, "ROC-AUC": roc_auc_score(res["primary"]["y_validation"], p),
                    "PR-AUC": average_precision_score(res["primary"]["y_validation"], p)})
        perf_rows.append(met); pred_by_model[name] = pred
    perf = pd.DataFrame(perf_rows)
    p1, p2 = st.columns([1.25, 1], gap="large")
    with p1:
        st.dataframe(perf[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]],
                     hide_index=True, use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]})
    with p2:
        fig = go.Figure()
        for i, name in enumerate(["Logistic Regression", "Decision Tree", "Random Forest"]):
            fpr, tpr, _ = roc_curve(res["primary"]["y_validation"], res["primary"]["probabilities"][name])
            auc = roc_auc_score(res["primary"]["y_validation"], res["primary"]["probabilities"][name])
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} · {auc:.3f}", line=dict(width=2.5, color=PALETTE[i])))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline", line=dict(color=MUTED, dash="dash")))
        fig.update_layout(title="Receiver operating characteristic", xaxis_title="False positive rate", yaxis_title="True positive rate", yaxis_range=[0, 1], xaxis_range=[0, 1])
        st.plotly_chart(style_fig(fig, 390), use_container_width=True)

    section("Confusion matrices", "Actual outcome × predicted outcome")
    cm_cols = st.columns(3, gap="medium")
    for i, name in enumerate(["Logistic Regression", "Decision Tree", "Random Forest"]):
        cm = confusion_matrix(res["primary"]["y_validation"], pred_by_model[name], labels=[0, 1])
        fig = px.imshow(cm, text_auto=True, x=["Predicted on time", "Predicted default"],
                        y=["Actual on time", "Actual default"], color_continuous_scale=[[0, "#F3F6F4"], [1, MAROON]],
                        title=name, aspect="auto")
        fig.update_layout(coloraxis_showscale=False)
        with cm_cols[i]: st.plotly_chart(style_fig(fig, 320), use_container_width=True)

    section("Precision–recall trade-off", "Useful when default and non-default counts are imbalanced")
    fig = go.Figure()
    for i, name in enumerate(["Logistic Regression", "Decision Tree", "Random Forest"]):
        precision, recall, _ = precision_recall_curve(res["primary"]["y_validation"], res["primary"]["probabilities"][name])
        fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=name, line=dict(width=2.5, color=PALETTE[i])))
    fig.update_layout(title="Precision versus recall", xaxis_title="Recall", yaxis_title="Precision", xaxis_range=[0, 1], yaxis_range=[0, 1])
    st.plotly_chart(style_fig(fig, 370), use_container_width=True)

    section("ECS sensitivity check", "Same validation sample · same target · ECS Status added as a predictor")
    sens = res["sensitivity"]["metrics"]
    sens_display = res["comparison"].copy()
    st.dataframe(sens_display, hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in sens_display.columns if c not in ["Model", "TN", "FP", "FN", "TP"]})
    st.warning("ECS Status is part of the rule used to construct the target deadline. The ECS-inclusive model is a sensitivity check, not the primary independent performance estimate.")

# -----------------------------------------------------------------------------
# Indicator intelligence
# -----------------------------------------------------------------------------
with tabs[2], guard("Indicator intelligence"):
    section("Which indicators carry predictive signal?", "Validation permutation importance · ROC-AUC decrease")
    importances = st.session_state.get("concentrix_importances") if st.session_state.get("concentrix_importances_sig") == signature else None
    if importances is None:
        st.info("Permutation importance is the slowest step, so it only runs when you ask for it (about 20–30 seconds the first time, instant afterwards).")
        if st.button("Calculate indicator importance", type="primary"):
            with st.spinner("Permuting indicators on the validation sample…"):
                st.session_state["concentrix_importances"] = cached_importance(res["primary"], signature)
                st.session_state["concentrix_importances_sig"] = signature
            st.rerun()
    else:
        all_imp = []
        for model_name, table in importances.items():
            temp = table.copy(); temp["Model"] = model_name; all_imp.append(temp)
        imp_long = pd.concat(all_imp, ignore_index=True)
        imp_long["Importance"] = imp_long["Importance"].clip(lower=0)
        consensus = imp_long.groupby("Indicator", as_index=False)["Importance"].mean().sort_values("Importance", ascending=False)
        max_val = consensus["Importance"].max() or 1
        consensus["Relative importance"] = consensus["Importance"] / max_val
        consensus["Prominence"] = np.select(
            [consensus["Relative importance"] >= .50, consensus["Relative importance"] >= .15],
            ["Prominent", "Moderate"], default="Lower incremental signal",
        )
        fig = px.bar(consensus.sort_values("Importance"), x="Importance", y="Indicator", orientation="h",
                     color="Prominence", color_discrete_map={"Prominent": MAROON, "Moderate": BRASS, "Lower incremental signal": "#BFC9C4"},
                     title="Average permutation importance across the three primary models")
        fig.update_layout(height=max(420, 28 * len(consensus)), xaxis_title="Mean ROC-AUC decrease", yaxis_title=None)
        st.plotly_chart(style_fig(fig, max(420, 28 * len(consensus))), use_container_width=True)
        st.dataframe(consensus, hide_index=True, use_container_width=True)
        st.markdown("#### Model-by-model importance")
        for model_name, table in importances.items():
            with st.expander(model_name):
                st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption("Permutation importance is a measure of incremental predictive contribution in this validation sample. It is not a causal effect. Low importance does not prove that an indicator has no business relevance.")

# -----------------------------------------------------------------------------
# Risk segmentation
# -----------------------------------------------------------------------------
with tabs[3], guard("Risk segmentation"):
    section("Random Forest risk deciles", "D1 = highest predicted risk · D10 = lowest predicted risk")
    dec = res["deciles"].copy()
    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        fig = px.bar(dec, x="Risk_Decile", y="Observed_Default_Rate", text=dec["Observed_Default_Rate"].map(lambda v: f"{v:.1%}"),
                     color="Observed_Default_Rate", color_continuous_scale=[[0, "#D7E6DF"], [1, MAROON]],
                     title="Observed default rate by predicted-risk decile")
        fig.update_layout(yaxis_tickformat=".0%", coloraxis_showscale=False, yaxis_title="Observed default rate", xaxis_title="Risk decile")
        st.plotly_chart(style_fig(fig, 380), use_container_width=True)
    with c2:
        st.markdown("#### Decile summary")
        show = dec.copy()
        show["Observed_Default_Rate"] = show["Observed_Default_Rate"].map(lambda x: f"{x:.1%}")
        show["Mean_Predicted_Risk"] = show["Mean_Predicted_Risk"].map(lambda x: f"{x:.1%}")
        st.dataframe(show, hide_index=True, use_container_width=True)
        top = dec.iloc[0]; bottom = dec.iloc[-1]
        st.info(f"Highest-risk decile: {top['Observed_Default_Rate']:.1%} observed defaults. Lowest-risk decile: {bottom['Observed_Default_Rate']:.1%}.")

    section("Validation-level prediction export", "Includes actual label and probability/prediction from all three models")
    validation_index = res["primary"]["y_validation"].index
    export = pd.DataFrame({
        "Unique_Id": res["raw"].loc[validation_index, "Unique_Id"].to_numpy(),
        "Actual_Default": res["primary"]["y_validation"].to_numpy(),
    }, index=validation_index)
    for name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        slug = name.lower().replace(" ", "_")
        export[slug + "_probability"] = res["primary"]["probabilities"][name]
        export[slug + "_prediction"] = res["primary"]["predictions"][name]
    st.download_button("Download validation predictions · CSV", export.to_csv(index=True).encode("utf-8"),
                       file_name="concentrix_validation_predictions.csv", mime="text/csv")

# -----------------------------------------------------------------------------
# Data and methodology
# -----------------------------------------------------------------------------
with tabs[4], guard("Data & methodology"):
    section("Dataset profile", "Raw Data worksheet")
    raw = res["raw"]
    c1, c2, c3 = st.columns(3)
    with c1: kpi("Columns", str(raw.shape[1]), "Original workbook fields")
    with c2: kpi("Unique IDs", f'{raw["Unique_Id"].nunique():,}', "Policy identifiers")
    with c3: kpi("Usable rows", f'{res["usable_records"]:,}', "Rows with a valid due date")
    st.markdown("#### Variable dictionary and completeness")
    dictionary = pd.DataFrame({
        "Variable": raw.columns,
        "Data type": raw.dtypes.astype(str).values,
        "Non-missing": raw.notna().sum().values,
        "Unique values": raw.nunique(dropna=False).values,
    })
    st.dataframe(dictionary, hide_index=True, use_container_width=True)
    st.markdown("#### Raw data preview")
    st.dataframe(raw.head(30), hide_index=True, use_container_width=True)

    section("Target construction and assumptions", "Review these before interpreting the results")
    st.markdown(
        f"""
- **Default = 1:** settlement is missing or {"occurs after" if boundary == "On or before deadline = on time" else "occurs on or after"} the applicable deadline.
- **Default = 0:** settlement is {"on or before" if boundary == "On or before deadline = on time" else "strictly before"} the applicable deadline.
- **ECS exception:** {int(grace_days)} calendar days are added to the due date for records with `ECS_Status = 1`.
- **Boundary convention:** {boundary}.
- **Split:** the workbook's `Sample = 1` development records and `Sample = 0` validation records are preserved; no random re-splitting is performed.
- **Leakage controls:** `Unique_Id`, `Settlement_Date` and `Sample` are excluded from predictors. ECS Status is excluded from the primary predictors because it helps determine the target deadline.
- **Missing values:** numeric values are median-imputed; categorical values are most-frequent-imputed. `99999` is treated as missing for CIBIL score and Mean NDPD; it is also treated as a suspected missing sentinel for Premium Amount.
- **Feature engineering:** login and due dates are converted to year/month/day components and a login-to-due interval.
        """
    )
    st.warning("The workbook does not contain a pre-labelled default field or the full case narrative. The ECS grace period and boundary convention are operational assumptions. Premium_Amt = 99999 is also a documented cleaning assumption, not a confirmed sentinel in the variable definition.")
    st.markdown("#### ECS / target audit")
    st.dataframe(res["ecs_audit"], hide_index=True, use_container_width=True,
                 column_config={"Default_Rate": st.column_config.NumberColumn(format="percent")})
    st.markdown("#### Model specifications")
    st.dataframe(pd.DataFrame([
        {"Model": "Logistic Regression", "Configuration": "max_iter=3000; standardised numeric features; one-hot categorical features"},
        {"Model": "Decision Tree", "Configuration": "min_samples_leaf=30; random_state=42"},
        {"Model": "Random Forest", "Configuration": "400 trees; min_samples_leaf=5; max_features=sqrt; random_state=42"},
    ]), hide_index=True, use_container_width=True)

    section("Download analysis outputs", "CSV exports for report and supporting documents")
    exports = {
        "Model comparison": res["comparison"],
        "Primary model metrics": res["primary"]["metrics"],
        "ECS sensitivity metrics": res["sensitivity"]["metrics"],
        "Risk deciles": res["deciles"],
        "ECS target audit": res["ecs_audit"],
    }
    dcols = st.columns(len(exports))
    for col, (label, frame) in zip(dcols, exports.items()):
        with col:
            st.download_button(label, frame.to_csv(index=False).encode("utf-8"),
                               file_name=label.lower().replace(" ", "_") + ".csv", mime="text/csv")

html('<div class="footer"><span>CONCENTRIX · PAYMENT DEFAULT INTELLIGENCE</span><span>Built for transparent academic analysis · Logistic Regression / Decision Tree / Random Forest</span></div>')
