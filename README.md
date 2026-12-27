# One-Year-Ahead Financial Distress Prediction on the Indonesia Stock Exchange

Reproducibility repository for a study that compares the **Altman Z″-Score**
with three machine learning models (**Logistic Regression, Random Forest, and
XGBoost**) and with **simple persistence-based benchmarks** for one-year-ahead
financial-distress prediction among non-financial companies listed on the
Indonesia Stock Exchange (IDX), FY2021–FY2025.

The repository contains the analysis code, the derived analytical dataset, and
the scripts that document how the raw financial statements were retrieved and
parsed.

**Version note.** Scripts `06` and `07` produce the main results and the figures
of the current manuscript. Script `04` provides the shared functions and the
sensitivity checks (SMOTE, X₃ as parsed, FY2021 excluded, lagged income).
Scripts `02` and `05`, the files directly under `results/`, and the image files
directly under `figures/` belong to earlier versions (v1.0.0 and v2.0.0) and
are kept for transparency.

---

## What the current analysis does

- Labels a firm distressed if it reports **negative net income or negative
  total equity in year *t*+1**.
- Asks how much ML adds **beyond outcome persistence**: the main reference is a
  logistic model with ROA, current distress status, and their interaction
  (`ROA × status`).
- Evaluates all models at **three forecast origins** (outcomes FY2023, FY2024,
  FY2025; 2,146 test observations), with a bootstrap that resamples firms.
- Reports **new distress** (firms not distressed in the predictor year)
  separately, including the share of new cases found under a review budget.
- Compares probability quality before and after recalibration, expected decision
  cost, review workload, and conformal prediction sets by transition group.
- Checks five outcome scenarios, the Altman coefficients and the X₃ definition
  separately, and the redundancy of related ratios.

Test results from earlier versions were known when later analyses were added,
so the analysis is exploratory.

## Headline results (mean of three outcome years)

| Predictor | ROC-AUC, all firms | ROC-AUC, firms not yet distressed | New cases found, top 10% reviewed |
|---|---|---|---|
| Altman Z″-Score | 0.706 | 0.534 | 15% |
| ROA only | 0.878 | 0.753 | 32% |
| ROA × status | 0.895 | 0.753 | 32% |
| Logistic Regression | 0.887 | 0.738 | 24% |
| Random Forest | 0.899 | 0.756 | 30% |
| XGBoost | 0.894 | 0.745 | 29% |

Random Forest minus `ROA × status`: +0.004 [−0.005, 0.013] for all firms and
+0.002 [−0.029, 0.035] for firms not yet distressed (95% CI).

---

## Repository structure

```
idx-distress-prediction/
├── README.md
├── requirements.txt
├── LICENSE                          MIT
├── data/                            derived panel and data documentation
├── scripts/
│   ├── 00_download.py, 01a_parse_xlsx.py, 01b_parse_xbrl.py   (optional)
│   ├── 02_run_analysis.py           v1.0.0
│   ├── 04_extended_analysis.py      shared functions; sensitivity checks
│   ├── 05_figures.py                v2.0.0 figures
│   ├── 06_persistence_analysis.py   current analysis → results/persistence/
│   └── 07_figures.py                current Figures 1–7 → figures/persistence/
├── results/
│   ├── persistence/                 current results
│   └── extended/                    v2.0.0 results; Appendix F and fold assignments
└── figures/
    └── persistence/                 current figures
```

### Files in `results/persistence/`

| File | Content |
|---|---|
| `transitions.csv` | Table 2 |
| `by_year.csv`, `levels.csv` | Table 3, yearly and mean values of all metrics |
| `differences.csv` | Table 4 and Table C.1 |
| `new_case_detection.csv` | Table 5 |
| `scenarios.csv`, `scenario_differences.csv` | Table 6 |
| `calibration.csv` | Table 7 |
| `workload.csv` | Table 8 |
| `conformal.csv`, `conformal_quantiles.csv`, `distribution_shift.csv` | Tables 9 and D.1–D.3 |
| `altman_2x2.csv`, `interest_missing.csv` | Table 10 |
| `ablation.csv`, `shap_stability.csv`, `shap_primary.csv`, `ratio_identities.csv` | Section 3.9 and Appendix E |
| `roa_status_model.csv` | Coefficients of the `ROA × status` model |

## How to reproduce

The analysis runs entirely from the two derived files already in `data/`.

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
cd scripts
python 04_extended_analysis.py      # sensitivity checks, about 10 minutes on two CPU cores
python 06_persistence_analysis.py   # main results, about 11 minutes
python 07_figures.py                # run after 06; writes PNG, TIFF (600 dpi) and PDF
```

Scripts 04 and 06 also write intermediate `.pkl` files that are not stored in
the repository. All stochastic steps use random seed 42. The stored results were
produced with Python 3.13, scikit-learn 1.8.0, XGBoost 3.3.0, imbalanced-learn
0.14.2, and SHAP 0.54.1.

### Optional: rebuilding the data from source

The raw statements are public IDX property and are **not** redistributed here
(see `data/README_data.md`). To rebuild the derived files from scratch:

1. `00_download.py` retrieves the `FinancialStatement-<year>-Tahunan-<code>.xlsx`
   workbooks (and, as a fallback, the `instance.zip` XBRL archives) from the
   IDX disclosure portal. The per-year report listings are first saved from a
   browser; the script then downloads the linked files. See the header of the
   script for the manual step and the exact endpoints.
2. `01a_parse_xlsx.py` and `01b_parse_xbrl.py` parse those files into
   `panel_xlsx.csv` and `panel_xbrl.csv`.

## Data and methodology notes

- **Interest expense in FY2021.** This field is missing for 638 of the 644
  eligible FY2021 records, compared with 7–8% in later years, so EBIT for
  FY2021 omits interest. The current analysis therefore uses earnings before
  taxes / total assets as X₃ in the ML models and the re-estimated benchmark.
  The published Z″-Score keeps EBIT. The data files themselves are unchanged
  from v1.0.0.
- **Ratios only.** All predictors are ratios, so differences in reporting
  currency and rounding require no conversion.
- **Balance-sheet items are end-of-fiscal-year values**, with no averaging
  across years.
- **Leverage** is total liabilities / total assets (book leverage).
- **Outcome** is an accounting-based proxy for financial distress, not a legal
  or regulatory classification.

## Citation

If you use this repository, please cite the associated paper (details to be
added on acceptance) and this repository.

## License

Code: MIT (see `LICENSE`). The derived data are released for research
reproducibility; the underlying raw financial statements remain the property
of the Indonesia Stock Exchange (www.idx.co.id).
