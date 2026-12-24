# One-Year-Ahead Financial Distress Prediction on the Indonesia Stock Exchange

Reproducibility repository for a study that compares the **Altman Z″-Score**
with three machine learning models (**Logistic Regression, Random Forest, and
XGBoost**) and with **simple persistence-based benchmarks** for one-year-ahead
financial-distress prediction among non-financial companies listed on the
Indonesia Stock Exchange (IDX), FY2021–FY2025.

The repository contains the analysis code, the derived analytical dataset, and
the scripts that document how the raw financial statements were retrieved and
parsed.

**Version note.** Scripts `04` and `05` produce the results of the current
manuscript. Script `02` and the files directly under `results/`, together with
`figures/fig_*.png`, belong to the earlier specification (v1.0.0) and are kept
for transparency.

---

## What the current analysis does

- Labels a firm distressed if it reports **negative net income or negative
  total equity in year *t*+1**, defined independently of the Z″-Score.
- Develops the models on predictor years FY2021–FY2023 (*n* = 2,028) and
  evaluates them on a **temporal hold-out** (FY2024 predictors → FY2025
  outcomes, *n* = 748).
- Compares ML with the published Z″-Score, a logistic model on the four
  Z″ ratios, ROA alone, and a rule that flags firms already in distress.
- Reports **new distress** (firms not distressed in the predictor year)
  separately from continuing distress.
- Assesses calibration (with and without SMOTE), expected decision cost, and
  conformal prediction sets by firm group.
- Repeats the evaluation at three rolling forecast origins and under
  alternative specifications.
- Interprets the Random Forest with **TreeExplainer SHAP**.

The hold-out year had already been used to evaluate the earlier specification,
so it is not a fully blind test of the current one.

## Headline results (hold-out, FY2024 → FY2025)

| Predictor | ROC-AUC, all 748 firms | ROC-AUC, 544 firms not yet distressed |
|---|---|---|
| Altman Z″-Score | 0.684 | 0.504 |
| Re-estimated Z″ ratios | 0.892 | 0.753 |
| ROA only | 0.883 | 0.765 |
| Current-status rule | 0.817 | 0.500 |
| Logistic Regression | 0.891 | 0.756 |
| Random Forest | 0.890 | 0.741 |
| XGBoost | 0.890 | 0.744 |

---

## Repository structure

```
idx-distress-prediction/
├── README.md
├── requirements.txt
├── LICENSE                        MIT
├── data/
│   ├── panel_xlsx.csv             firm-year records parsed from .xlsx statements
│   ├── panel_xbrl.csv             records recovered from XBRL (39 corrupt .xlsx)
│   └── README_data.md             data provenance and what is / isn't shared
├── scripts/
│   ├── 00_download.py             retrieve raw statements from IDX (optional)
│   ├── 01a_parse_xlsx.py          .xlsx → panel_xlsx.csv
│   ├── 01b_parse_xbrl.py          XBRL  → panel_xbrl.csv
│   ├── 02_run_analysis.py         earlier specification (v1.0.0)
│   ├── 04_extended_analysis.py    current analysis → results/extended/
│   └── 05_figures.py              Figures 1–7 → figures/
├── results/                       earlier results (v1.0.0)
│   └── extended/                  current results
└── figures/                       Figure_1–7 (current); fig_* (v1.0.0)
```

### Files in `results/extended/`

| File | Content |
|---|---|
| `table2_discrimination.csv`, `auc_differences.csv` | Table 2 and pairwise ROC-AUC differences |
| `table3_classification.csv` | Table 3 |
| `table4_calibration.csv`, `smote_effect.csv`, `brier_differences.csv` | Table 4 and related comparisons |
| `table5_cost.csv`, `cost_differences.csv`, `flags.csv` | Table 5, cost differences, and firms flagged (Figure 4) |
| `table6_conformal.csv` | Table 6, all models and nominal levels |
| `table7_rolling.csv` | Table 7 |
| `sensitivity.csv` | Appendix A (selected settings) and Appendix B |
| `shap_by_status.csv` | Appendix C |
| `fold_assignments.csv` | Cross-validation fold of each development observation |
| `text_numbers.csv` | Other numbers quoted in the text |

In the CSV files, `healthy` and `new` both refer to firms that were not
distressed in the predictor year, and `X3c` is earnings before taxes / total
assets.

## How to reproduce

The analysis runs entirely from the two derived files already in `data/`.

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
cd scripts
python 04_extended_analysis.py   # about 10 minutes on two CPU cores
python 05_figures.py             # run after 04; writes PNG, TIFF (600 dpi) and PDF
```

Script 04 also writes `results/extended/extended.pkl`, an intermediate file
that script 05 reads. It is not stored in the repository. All stochastic steps
use random seed 42. The stored results were produced with Python 3.13,
scikit-learn 1.8.0, XGBoost 3.3.0, imbalanced-learn 0.14.2, and SHAP 0.54.1.

To reproduce the earlier specification, run `python 02_run_analysis.py`.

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
