#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_extended_analysis.py
=======================
Extended analysis: corrected X3 definition, simple benchmarks, new-distress
evaluation, calibration, decision cost, conformal prediction, rolling origins,
sensitivity checks and SHAP values.

Run after placing this file in scripts/ of the replication package:
    python 04_extended_analysis.py
Outputs: ../results/extended/*.csv and ../results/extended/extended.pkl
(the pickle is read by 05_figures.py). Seed 42 throughout.
"""
import os, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (roc_auc_score as AUC, average_precision_score as AP, brier_score_loss as BS,
                             f1_score, recall_score, precision_score, balanced_accuracy_score)
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import shap

SEED = 42
HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / ".." / "data", HERE / ".." / "results" / "extended"
OUT.mkdir(parents=True, exist_ok=True)
FC = ["X1", "X2", "X3c", "X4", "ROA", "leverage", "current_ratio"]    # X3c = EBT / total assets
FO = ["X1", "X2", "X3", "X4", "ROA", "leverage", "current_ratio"]     # X3 as parsed (EBIT / total assets)
FIN = ["Keuangan", "Asuransi", "Pembiayaan", "Sekuritas"]
ML = ["Logistic Regression", "Random Forest", "XGBoost"]


# ---------------------------------------------------------------- data
def load_panel():
    main, xbrl = pd.read_csv(DATA / "panel_xlsx.csv"), pd.read_csv(DATA / "panel_xbrl.csv")
    keys = set(zip(main.kode, main.tahun))
    p = pd.concat([main, xbrl[[k not in keys for k in zip(xbrl.kode, xbrl.tahun)]]], ignore_index=True)
    for c in FO + ["Z2_score", "laba_bersih", "laba_bersih_prior", "laba_sebelum_pajak", "total_ekuitas",
                   "total_aset", "beban_bunga"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p["tahun"] = p.tahun.astype(int)
    fin = [any(k in str(i or "") for k in FIN) or str(s or "").startswith(("G. Financial", "8. Finance"))
           for i, s in zip(p.industri_utama, p.sektor)]
    p = p[~np.array(fin) & p.Z2_score.notna()].copy()
    p["X3c"] = p.laba_sebelum_pajak / p.total_aset
    p["NIlag"] = (p.laba_bersih_prior / p.total_aset).fillna(0)
    p["now"] = ((p.laba_bersih < 0) | (p.total_ekuitas < 0)).astype(int)
    return p


def pairs(p, persistent=False):
    a = p[["kode", "tahun", "laba_bersih", "total_ekuitas"]].assign(tahun=p.tahun - 1)
    d = p.merge(a.rename(columns={"laba_bersih": "ni1", "total_ekuitas": "eq1"}), on=["kode", "tahun"])
    if persistent:
        b = p[["kode", "tahun", "laba_bersih"]].assign(tahun=p.tahun - 2).rename(columns={"laba_bersih": "ni2"})
        d = d.merge(b, on=["kode", "tahun"])
        d["y"] = (((d.ni1 < 0) & (d.ni2 < 0)) | (d.eq1 < 0)).astype(int)
    else:
        d["y"] = ((d.ni1 < 0) | (d.eq1 < 0)).astype(int)
    return d.dropna(subset=FO + ["X3c", "y"]).reset_index(drop=True)


# ---------------------------------------------------------------- models
class Winsor(BaseEstimator, TransformerMixin):
    """Clip each column at the 1st/99th percentile of the data it is fitted on."""
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_, self.hi_ = np.quantile(X, .01, axis=0), np.quantile(X, .99, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


def grids(smote):
    s = [("sm", SMOTE(random_state=SEED))] if smote else []
    return {
        "Logistic Regression": (Pipeline([("w", Winsor()), ("sc", StandardScaler())] + s +
                                [("m", LogisticRegression(max_iter=5000, random_state=SEED))]),
                                {"m__C": [.01, .1, 1, 10]}),
        "Random Forest": (Pipeline([("w", Winsor())] + s + [("m", RandomForestClassifier(random_state=SEED, n_jobs=1))]),
                          {"m__n_estimators": [300, 500], "m__max_depth": [None, 10, 20], "m__min_samples_leaf": [1, 5]}),
        "XGBoost": (Pipeline([("w", Winsor())] + s +
                    [("m", XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=1))]),
                    {"m__n_estimators": [300, 500], "m__max_depth": [3, 5, 7], "m__learning_rate": [.05, .1]})}


def folds():
    return StratifiedGroupKFold(5, shuffle=True, random_state=SEED)


def fit_all(tr, te, feats, smote=False):
    X, y, g, out = tr[feats].values, tr.y.values, tr.kode.values, {}
    for n, (p, gr) in grids(smote).items():
        s = GridSearchCV(p, gr, cv=folds(), scoring="roc_auc", n_jobs=-1).fit(X, y, groups=g)
        oof = cross_val_predict(s.best_estimator_, X, y, groups=g, cv=folds(), method="predict_proba", n_jobs=-1)[:, 1]
        out[n] = dict(cv=s.best_score_, par=s.best_params_, oof=oof, p=s.predict_proba(te[feats].values)[:, 1],
                      est=s.best_estimator_)
    return out


def simple(tr, te, cols):
    m = Pipeline([("w", Winsor()), ("s", StandardScaler()), ("m", LogisticRegression(max_iter=5000))])
    return m.fit(tr[cols].values, tr.y).predict_proba(te[cols].values)[:, 1]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def platt(oof, y, p):
    return LogisticRegression(C=1e6, max_iter=2000).fit(logit(oof)[:, None], y).predict_proba(logit(p)[:, None])[:, 1]


def risk_scores(run, tr, te):
    S = {"Altman Z″-Score": -te.Z2_score.values, "Re-estimated Z″ ratios": simple(tr, te, ["X1", "X2", "X3c", "X4"]),
         "ROA only": -te.ROA.values, "Current status": te.now.values.astype(float)}
    S.update({n: run[n]["p"] for n in ML})
    return S


# ---------------------------------------------------------------- main
def main():
    panel = load_panel(); d = pairs(panel)
    print("eligible firm-years", len(panel), "| pairs", len(d), "| issuers", d.kode.nunique())
    print("missing interest expense by year", panel.groupby("tahun").beban_bunga.apply(lambda s: round(s.isna().mean(), 3)).to_dict())
    RUN = {}
    def go(tag, feats, smote, lo, hi, T):
        tr, te = d[d.tahun.between(lo, hi)], d[d.tahun == T]
        RUN[tag] = fit_all(tr, te, feats, smote)
        print(tag, {n: (round(r["cv"], 4), round(AUC(te.y, r["p"]), 4)) for n, r in RUN[tag].items()}, flush=True)
    go("main", FC, False, 2021, 2023, 2024)
    go("smote", FC, True, 2021, 2023, 2024)
    go("x3_as_parsed", FO, False, 2021, 2023, 2024)
    go("without_fy2021", FO, False, 2022, 2023, 2024)
    go("lagged_income", FC + ["NIlag"], False, 2021, 2023, 2024)
    go("origin2024", FC, False, 2021, 2022, 2023)
    go("origin2023", FC, False, 2021, 2021, 2022)

    tr, te = d[d.tahun <= 2023], d[d.tahun == 2024]
    y, now, ytr = te.y.values, te.now.values, tr.y.values
    S = risk_scores(RUN["main"], tr, te)
    rng = np.random.default_rng(SEED); IDX = [rng.integers(0, len(y), len(y)) for _ in range(2000)]

    def ci(f, sub=None):
        v = []
        for i in IDX:
            j = i if sub is None else i[sub[i]]
            if len(np.unique(y[j])) == 2:
                v.append(f(j))
        return np.percentile(v, [2.5, 97.5])

    # Table 2: discrimination
    rows = []
    for n, s in S.items():
        r = dict(model=n)
        for lab, sub in [("all", None), ("healthy", now == 0)]:
            j = np.arange(len(y)) if sub is None else np.where(sub)[0]
            if n == "Current status" and lab == "healthy":
                r[lab] = .5; continue
            r[lab], r[lab + "_ap"] = AUC(y[j], s[j]), AP(y[j], s[j])
            r[lab + "_lo"], r[lab + "_hi"] = ci(lambda k: AUC(y[k], s[k]), sub)
        rows.append(r)
    DISC = pd.DataFrame(rows).set_index("model"); DISC.to_csv(OUT / "table2_discrimination.csv")
    pdiff = []
    for a in ML + ["Re-estimated Z″ ratios"]:
        for b in S:
            if a == b:
                continue
            for lab, sub in [("all", None), ("healthy", now == 0)]:
                j = np.arange(len(y)) if sub is None else np.where(sub)[0]
                lo, hi = ci(lambda k: AUC(y[k], S[a][k]) - AUC(y[k], S[b][k]), sub)
                pdiff.append((a, b, lab, AUC(y[j], S[a][j]) - AUC(y[j], S[b][j]), lo, hi))
    pd.DataFrame(pdiff, columns=["model", "minus", "firms", "diff", "lo", "hi"]).to_csv(OUT / "auc_differences.csv", index=False)

    # Table 3: classification
    grid = np.arange(.05, .95, .01); cls = {}
    cls["Altman Z″ < 1.1"] = (np.nan, te.Z2_score.values < 1.1); cls["Current status"] = (np.nan, now == 1)
    for n in ML:
        o = RUN["main"][n]["oof"]; t = grid[np.argmax([f1_score(ytr, o >= g) for g in grid])]
        cls[n] = (t, S[n] >= t); cls[n + " (0.50)"] = (.5, S[n] >= .5)
    TAB3 = pd.DataFrame({k: dict(threshold=t, recall=recall_score(y, f), precision=precision_score(y, f), f1=f1_score(y, f),
                                 balanced=balanced_accuracy_score(y, f), flagged=f.sum(), correct=(f & (y == 1)).sum(),
                                 new_found=(f & (y == 1) & (now == 0)).sum()) for k, (t, f) in cls.items()}).T
    TAB3.to_csv(OUT / "table3_classification.csv")
    f1d = ci(lambda k: f1_score(y[k], cls["Random Forest"][1][k]) - f1_score(y[k], now[k]))
    print("F1 difference Random Forest - current status, 95% CI", f1d.round(3))

    # Table 4: probability quality
    rate = tr.groupby("now").y.mean()
    PC = {n: platt(RUN["main"][n]["oof"], ytr, RUN["main"][n]["p"]) for n in ML}
    PC.update({"Current status": te.now.map(rate).values, "ROA only": simple(tr, te, ["ROA"]),
               "Re-estimated Z″ ratios": S["Re-estimated Z″ ratios"], "Altman Z″ (recalibrated)": simple(tr, te, ["Z2_score"])})
    cal = []
    def add(n, spec, p):
        lo, hi = ci(lambda k: BS(y[k], p[k])); m = LogisticRegression(C=1e6, max_iter=2000).fit(logit(p)[:, None], y)
        cal.append(dict(model=n, spec=spec, brier=BS(y, p), lo=lo, hi=hi, slope=m.coef_[0, 0], mean_p=p.mean()))
    for n in ML:
        add(n, "original", RUN["main"][n]["p"]); add(n, "smote", RUN["smote"][n]["p"]); add(n, "original+platt", PC[n])
    for n in ["Altman Z″ (recalibrated)", "ROA only", "Current status", "Re-estimated Z″ ratios"]:
        add(n, "original", PC[n])
    CAL = pd.DataFrame(cal); CAL.to_csv(OUT / "table4_calibration.csv", index=False)
    sm = []
    for n in ML:
        a, b = RUN["smote"][n]["p"], RUN["main"][n]["p"]
        sm.append((n, AUC(y, a) - AUC(y, b), *ci(lambda k: AUC(y[k], a[k]) - AUC(y[k], b[k])),
                   BS(y, a) - BS(y, b), *ci(lambda k: BS(y[k], a[k]) - BS(y[k], b[k]))))
    pd.DataFrame(sm, columns=["model", "d_auc", "auc_lo", "auc_hi", "d_brier", "br_lo", "br_hi"]).to_csv(OUT / "smote_effect.csv", index=False)
    bd = [(b, BS(y, PC["Random Forest"]) - BS(y, PC[b]), *ci(lambda k: BS(y[k], PC["Random Forest"][k]) - BS(y[k], PC[b][k])))
          for b in ["ROA only", "Current status", "Re-estimated Z″ ratios"]]
    pd.DataFrame(bd, columns=["rf_minus", "d_brier", "lo", "hi"]).to_csv(OUT / "brier_differences.csv", index=False)

    # Table 5: expected cost per 100 firms at threshold 1 / (1 + r)
    def cost(f, r, k=slice(None)):
        return 100 * (r * ((y[k] == 1) & ~f[k]).mean() + ((y[k] == 0) & f[k]).mean())
    z = te.Z2_score.values < 1.1; RR = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
    COST = pd.DataFrame({r: {**{n: cost(p >= 1 / (1 + r), r) for n, p in PC.items()}, "Altman Z″ < 1.1": cost(z, r),
                             "Review every firm": cost(np.ones(len(y), bool), r)} for r in RR}); COST.to_csv(OUT / "table5_cost.csv")
    cd = []
    for r in (1, 3, 5, 10, 15):
        for b in ["Current status", "ROA only", "Re-estimated Z″ ratios", "Logistic Regression", "XGBoost"]:
            fa, fb = PC["Random Forest"] >= 1 / (1 + r), PC[b] >= 1 / (1 + r)
            cd.append((r, b, cost(fa, r) - cost(fb, r), *ci(lambda k: cost(fa, r, k) - cost(fb, r, k))))
    pd.DataFrame(cd, columns=["ratio", "rf_minus", "diff", "lo", "hi"]).to_csv(OUT / "cost_differences.csv", index=False)
    def split(f):
        return dict(flagged=int(f.sum()), continuing=int((f & (y == 1) & (now == 1)).sum()),
                    new=int((f & (y == 1) & (now == 0)).sum()), false_alarm=int((f & (y == 0)).sum()))
    FLAG = {"Altman Z″ < 1.1": split(z), "Current-status rule": split(now == 1)}
    FLAG.update({f"Random Forest, {r}:1": split(PC["Random Forest"] >= 1 / (1 + r)) for r in (1, 5, 10)})
    pd.DataFrame(FLAG).T.to_csv(OUT / "flags.csv")

    # Table 6: conformal prediction sets
    TAX = ["Marginal", "Class-conditional", "Class × current status"]; conf, PV = [], {}
    for T, tag in [(2024, "origin2024"), (2023, "origin2023")]:
        fit, ca, tt = d[d.tahun <= T - 2], d[d.tahun == T - 1], d[d.tahun == T]
        yc, nc, yt, nt = ca.y.values, ca.now.values, tt.y.values, tt.now.values
        for n in ML:
            est = clone(RUN[tag][n]["est"]).fit(fit[FC].values, fit.y)
            pc, pt = est.predict_proba(ca[FC].values), est.predict_proba(tt[FC].values)
            s = 1 - pc[np.arange(len(yc)), yc]
            for tax in TAX:
                P = np.zeros((len(yt), 2))
                for i in range(len(yt)):
                    for c in (0, 1):
                        m = np.ones(len(yc), bool) if tax == TAX[0] else (yc == c) if tax == TAX[1] else (yc == c) & (nc == nt[i])
                        P[i, c] = ((s[m] >= 1 - pt[i, c]).sum() + 1) / (m.sum() + 1)
                PV[T, n, tax] = P
                for a in (.05, .1, .2):
                    St = P > a; cov = St[np.arange(len(yt)), yt]; r = dict(outcome_year=T + 1, model=n, scheme=tax, alpha=a)
                    for lab, m in [("all", yt >= 0), ("nondistressed", yt == 0), ("distressed", yt == 1),
                                   ("continuing", (yt == 1) & (nt == 1)), ("new", (yt == 1) & (nt == 0))]:
                        r[lab], r[lab + "_k"], r[lab + "_n"] = cov[m].mean(), int(cov[m].sum()), int(m.sum())
                    r["undecided"] = (St.sum(1) == 2).mean(); conf.append(r)
    CONF = pd.DataFrame(conf); CONF.to_csv(OUT / "table6_conformal.csv", index=False)

    # Table 7: rolling origins
    roll = []
    for tag, hi, T in [("origin2023", 2021, 2022), ("origin2024", 2022, 2023), ("main", 2023, 2024)]:
        a, b = d[d.tahun <= hi], d[d.tahun == T]; yy, nn = b.y.values, b.now.values; Q = risk_scores(RUN[tag], a, b)
        prf = platt(RUN[tag]["Random Forest"]["oof"], a.y.values, Q["Random Forest"]); pst = b.now.map(a.groupby("now").y.mean()).values
        c5 = lambda f: 100 * (5 * ((yy == 1) & ~f).mean() + ((yy == 0) & f).mean())
        for n, s in Q.items():
            roll.append(dict(outcome_year=T + 1, n=len(yy), distressed=int(yy.sum()), new=int(yy[nn == 0].sum()), model=n,
                             auc_all=AUC(yy, s), auc_new=AUC(yy[nn == 0], s[nn == 0]), cost5_rf=c5(prf >= 1 / 6), cost5_status=c5(pst >= 1 / 6)))
    ROLL = pd.DataFrame(roll); ROLL.to_csv(OUT / "table7_rolling.csv", index=False)

    # Sensitivity: specifications, persistent label, model trained only on firms not yet distressed
    spec = [dict(spec=t, model=n, cv=r["cv"], auc=AUC(y, r["p"]), auc_new=AUC(y[now == 0], r["p"][now == 0]), brier=BS(y, r["p"]), params=str(r["par"]))
            for t in ["main", "smote", "x3_as_parsed", "without_fy2021", "lagged_income"] for n, r in RUN[t].items()]
    pp = pairs(panel, True); a, b = pp[pp.tahun <= 2022], pp[pp.tahun == 2023]; Q = fit_all(a, b, FC)
    spec += [dict(spec="persistent_label", model=n, cv=r["cv"], auc=AUC(b.y, r["p"])) for n, r in Q.items()]
    spec += [dict(spec="persistent_label", model="Altman Z″-Score", auc=AUC(b.y, -b.Z2_score)), dict(spec="persistent_label", model="ROA only", auc=AUC(b.y, -b.ROA))]
    e = fit_all(tr[tr.now == 0], te[te.now == 0], FC)
    spec += [dict(spec="trained_on_nondistressed", model=n, cv=r["cv"], auc_new=AUC(y[now == 0], r["p"])) for n, r in e.items()]
    pd.DataFrame(spec).to_csv(OUT / "sensitivity.csv", index=False)

    # Fold assignments of the development set (firm-grouped, stratified, seed 42)
    f = np.zeros(len(tr), int)
    for k, (_, v) in enumerate(folds().split(tr[FC].values, ytr, tr.kode.values), 1):
        f[v] = k
    tr[["kode", "tahun", "y"]].rename(columns={"kode": "issuer", "tahun": "predictor_year", "y": "distressed_next_year"}).assign(fold=f).to_csv(OUT / "fold_assignments.csv", index=False)

    # Numbers quoted in the text that are not in a table
    gz = te.Z2_score.values <= 2.6; e24 = panel[panel.tahun == 2024]; kept = e24.kode.isin(te.kode); mi = panel[panel.tahun == 2021].beban_bunga
    T = {"holdout_distressed_t_who_stayed": f"{((now == 1) & (y == 1)).sum()}/{(now == 1).sum()}",
         "holdout_not_distressed_t_who_became": f"{((now == 0) & (y == 1)).sum()}/{(now == 0).sum()}",
         "development_rate_if_distressed_t": round(rate[1], 4), "development_rate_if_not_distressed_t": round(rate[0], 4),
         **{f"out_of_fold_brier_{n}": round(BS(ytr, RUN["main"][n]["oof"]), 4) for n in ML},
         "z_grey_as_distressed_recall": round(recall_score(y, gz), 4), "z_grey_as_distressed_f1": round(f1_score(y, gz), 4),
         "rf_minus_status_f1_ci_low": round(f1d[0], 4), "rf_minus_status_f1_ci_high": round(f1d[1], 4),
         "fy2024_distressed_without_fy2025_label": f"{((e24.now == 1) & ~kept).sum()}/{(e24.now == 1).sum()}",
         "fy2024_not_distressed_without_fy2025_label": f"{((e24.now == 0) & ~kept).sum()}/{(e24.now == 0).sum()}",
         "fy2021_missing_interest_expense": f"{mi.isna().sum()}/{len(mi)}",
         "holdout_missing_interest_expense": f"{te.beban_bunga.isna().sum()}/{len(te)}",
         "holdout_spearman_roa_x3": round(te.ROA.corr(te.X3c, method="spearman"), 4)}
    pd.Series(T, name="value").rename_axis("quantity").to_csv(OUT / "text_numbers.csv")

    # SHAP for the Random Forest
    rf = RUN["main"]["Random Forest"]["est"]; Xw = rf.named_steps["w"].transform(te[FC].values)
    ex = shap.TreeExplainer(rf.named_steps["m"]); sv = ex.shap_values(Xw); sv = sv[:, :, 1] if getattr(sv, "ndim", 0) == 3 else sv[1]
    pd.DataFrame({"all": np.abs(sv).mean(0), "distressed_t": np.abs(sv[now == 1]).mean(0), "not_distressed_t": np.abs(sv[now == 0]).mean(0)},
                 index=FC).to_csv(OUT / "shap_by_status.csv")
    p = S["Random Forest"]; tp = np.where((y == 1) & cls["Random Forest"][1])[0]; loc = tp[np.argmin(abs(p[tp] - np.median(p[tp])))]
    pickle.dump(dict(y=y, now=now, S=S, PC=PC, DISC=DISC, CAL=CAL, FLAG=FLAG, CONF=CONF, PV={k: v for k, v in PV.items() if k[1] == "Random Forest"},
                     rf={t: RUN[t]["Random Forest"]["p"] for t in ("main", "smote")}, z=z, sv=sv, Xw=Xw, base=float(np.ravel(ex.expected_value)[-1]),
                     loc=int(loc), xloc=te[FC].values[loc]), open(OUT / "extended.pkl", "wb"))
    print("Done. Tables are in", OUT.resolve())


if __name__ == "__main__":
    main()
