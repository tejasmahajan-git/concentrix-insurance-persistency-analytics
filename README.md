# Concentrix Insurance Persistency — Payment Default Analysis

A reproducible machine-learning case study for analysing Indian insurance policy payment behaviour. The project compares Logistic Regression, Decision Tree and Random Forest models, and includes an interactive Streamlit dashboard.

> **Important:** the supplied workbook does not contain a pre-labelled payment-default target. This project derives a target using the explicit operational assumption documented below and in [`docs/methodology.md`](docs/methodology.md). Confirm the intended rule with the instructor before treating the results as definitive.

## Project contents

```text
concentrix_final/
├── app.py                         # Interactive Streamlit dashboard
├── requirements.txt               # Dashboard + training dependencies
├── src/
│   └── train_models.py            # Reproducible model training/evaluation
├── docs/
│   └── methodology.md             # Target, cleaning, modelling and limitations
├── outputs/                       # Aggregate metrics, diagnostics and figures
├── models/                        # Fitted models are generated here when training runs
└── report.pdf                     # Case-study report
```

The original teaching workbook and row-level validation predictions are intentionally excluded. The workbook contains policy identifiers and may be subject to teaching-data restrictions. Use an authorised copy of `W25823-XLS-ENG.xlsx`; do not commit it to GitHub.

## 1. Run the interactive dashboard locally

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Upload the authorised `W25823-XLS-ENG.xlsx` workbook using the dashboard's sidebar uploader. The dashboard reads the `Raw Data` worksheet and trains the three models when the analysis is run. The workbook does not need to be committed to GitHub.

## 2. Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Select **Create app**, then choose the repository and branch.
4. Set the main file path to `app.py` (it is in the repository root).
5. Deploy the app.
6. Upload the authorised Excel workbook through the deployed app's sidebar.

Streamlit Cloud installs packages from `requirements.txt`. Do not commit the original workbook, credentials, policy identifiers, row-level predictions, or other private data. The repository `.gitignore` excludes Excel workbooks and row-level prediction CSVs. If the repository is public, first confirm that the report and aggregate derived outputs are permitted for public redistribution; otherwise keep the repository private or remove those materials before publishing. If an excluded workbook or prediction file was already committed in an earlier Git commit, `.gitignore` alone does not remove it from Git history; remove it from tracking and consider whether history cleanup is required.

## 3. Re-run the command-line analysis

Place the authorised workbook at `data/raw/W25823-XLS-ENG.xlsx` (create the folders if necessary), then run:

```bash
python src/train_models.py --input data/raw/W25823-XLS-ENG.xlsx
```

The script writes aggregate evaluation tables and figures to `outputs/` and fitted model pipelines to `models/`. Fitted model files and row-level prediction exports are intentionally ignored by Git because they are reproducible and may contain sensitive identifiers. These model files are generated locally and are not required by the Streamlit dashboard. Re-running the analysis overwrites the corresponding aggregate output files.

## Target definition used in this project

- `Default = 1` when settlement is missing or occurs after the applicable deadline.
- `Default = 0` when settlement occurs on or before the applicable deadline.
- The applicable deadline is `Due_Date + 5 calendar days` for `ECS_Status = 1`, and `Due_Date` otherwise.
- No business-day adjustment is applied.

This five-day ECS grace period is a modelling assumption based on the available project material, not a verified rule from a complete case narrative. The dashboard allows the grace period and deadline boundary convention to be changed; changing either changes the labels and model results.

## Modelling design

The supplied split is preserved: `Sample = 1` for development and `Sample = 0` for validation. `Unique_Id`, `Settlement_Date` and `Sample` are excluded from predictors. The primary models exclude `ECS_Status` because it is used to construct the target deadline; a separate ECS-inclusive sensitivity analysis is reported. The project compares Logistic Regression, Decision Tree and Random Forest using accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion-matrix counts.

See [`docs/methodology.md`](docs/methodology.md) for data preparation, assumptions, model settings and interpretation limits. The submitted PDF report includes an appendix describing the original analysis workspace; this GitHub bundle intentionally omits fitted model binaries and row-level validation predictions for repository-size and data-minimisation reasons. They can be regenerated locally from the authorised workbook.

## Existing primary validation results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7090 | 0.7668 | 0.3509 | 0.4815 | 0.7197 | 0.6645 |
| Decision Tree | 0.8883 | 0.8729 | 0.8310 | 0.8514 | 0.9390 | 0.9105 |
| Random Forest | 0.8882 | 0.8835 | 0.8174 | 0.8492 | 0.9422 | 0.9076 |

These values describe the aggregate analysis outputs included with this project and depend on the target assumption above. The Streamlit dashboard recalculates results from the workbook and its selected settings. Small differences may occur if dependency versions or analysis settings differ.

## Responsible use

This is an academic analytical project, not a production underwriting or customer-decision system. Predictive importance is not causation. Validate target timing, data permissions, fairness, calibration and operational thresholds before any real-world use.


## Streamlit deployment

The supplied `W25823-XLS-ENG.xlsx` workbook is included beside `app.py`. The dashboard loads it automatically at startup; the sidebar's alternative-workbook uploader is optional. In Streamlit Community Cloud, set the repository root as the app's working directory and select `app.py` as the main file. Keep the repository private because the workbook contains policy-level records and identifiers.
