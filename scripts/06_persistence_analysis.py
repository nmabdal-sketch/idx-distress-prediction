#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_persistence_analysis.py
==========================
Tests whether machine learning adds value beyond outcome persistence.

Adds to script 04: benchmarks that combine ROA with current status, evaluation at
three forecast origins with a firm-clustered bootstrap, detection of new distress
under a limited review budget, five outcome scenarios, calibration before and after
recalibration, conformal diagnostics, a 2 x 2 comparison of Altman coefficients and
the X3 definition, and feature-redundancy checks.

    python 06_persistence_analysis.py      # needs only ../data; about 10 minutes on 2 cores
Outputs: ../results/persistence/*.csv and persistence.pkl (read by 07_figures.py). Seed 42.
"""
import importlib.util, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import ks_2samp, spearmanr
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, GridSearchCV
from sklearn.metrics import roc_auc_score as AUC, average_precision_score as AP, f1_score
import shap

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("ext", HERE / "04_extended_analysis.py"); E = importlib.util.module_from_spec(_s); _s.loader.exec_module(E)
OUT = HERE / ".." / "results" / "persistence"; OUT.mkdir(parents=True, exist_ok=True)
FC, ML, B = E.FC, E.ML, 2000
ZN, RE, RO, ST, RS, RX = "Altman Z″-Score", "Re-estimated Z″ ratios", "ROA only", "Current status", "ROA + status", "ROA × status"
BENCH = [ZN, RE, RO, ST, RS, RX]; ALL = BENCH + ML; RATIOS = (1, 3, 5, 10, 15)


class RoaStatus(ClassifierMixin, BaseEstimator):
    """Logistic model of winsorized, standardized ROA and current status, with or without their interaction."""
    def __init__(self, interaction=True): self.interaction = interaction
    def _z(self, X):
        r = (np.clip(X[:, 0], self.lo_, self.hi_) - self.mu_) / self.sd_
        return np.column_stack([r, X[:, 1]] + ([r * X[:, 1]] if self.interaction else []))
    def fit(self, X, y):
        X = np.asarray(X, float); self.classes_ = np.array([0, 1]); self.lo_, self.hi_ = np.quantile(X[:, 0], [.01, .99])
        c = np.clip(X[:, 0], self.lo_, self.hi_); self.mu_, self.sd_ = c.mean(), c.std()
        self.m_ = LogisticRegression(C=1e6, max_iter=5000).fit(self._z(X), y); return self
    def predict_proba(self, X): return self.m_.predict_proba(self._z(np.asarray(X, float)))
    def predict(self, X): return self.m_.predict(self._z(np.asarray(X, float)))


def logistic():
    return E.Pipeline([("w", E.Winsor()), ("s", E.StandardScaler()), ("m", LogisticRegression(max_iter=5000))])


def benchmarks(tr, te, z3="X3c", status="now"):
    """Out-of-fold and test probabilities of every benchmark (same folds as the ML models)."""
    y, g, out = tr.y.values, tr.kode.values, {}
    for n, est, cols in [(ZN, logistic(), ["Z2_score"]), (RE, logistic(), ["X1", "X2", z3, "X4"]), (RO, logistic(), ["ROA"]),
                         (RS, RoaStatus(False), ["ROA", status]), (RX, RoaStatus(True), ["ROA", status])]:
        oof = cross_val_predict(est, tr[cols].values, y, groups=g, cv=E.folds(), method="predict_proba")[:, 1]
        m = clone(est).fit(tr[cols].values, y); out[n] = dict(oof=oof, p=m.predict_proba(te[cols].values)[:, 1], est=m)
    rate = tr.groupby(status).y.mean(); f = np.zeros(len(tr))
    for a, b in E.folds().split(tr[FC].values, y, g):
        f[b] = tr.iloc[b][status].map(tr.iloc[a].groupby(status).y.mean()).values
    out[ST] = dict(oof=f, p=te[status].map(rate).values, est=rate); return out


def brier(y, p): return np.mean((p - y) ** 2)
def logloss(y, p): p = np.clip(p, 1e-6, 1 - 1e-6); return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
def cost(y, p, r): f = p >= 1 / (1 + r); return 100 * (r * ((y == 1) & ~f).mean() + ((y == 0) & f).mean())


def newton(X, y, off=0., it=30):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        q = 1 / (1 + np.exp(-(X @ b + off))); w = q * (1 - q); s = np.linalg.solve((X * w[:, None]).T @ X + 1e-9 * np.eye(X.shape[1]), X.T @ (y - q)); b += s
        if abs(s).max() < 1e-8: break
    return b
def slope(y, p): x = E.logit(p); return newton(np.column_stack([np.ones(len(y)), x]), y)[1]
def citl(y, p): return newton(np.ones((len(y), 1)), y, E.logit(p))[0]


def main():
    panel = E.load_panel(); d = E.pairs(panel); d["neg_ni"] = (d.laba_bersih < 0).astype(int); d["neg_eq"] = (d.total_ekuitas < 0).astype(int)
    rng = np.random.default_rng(E.SEED)

    # ------------------------------------------------------------ three forecast origins
    ORI, rows = {}, []
    for T in (2022, 2023, 2024):
        tr, te = d[d.tahun < T], d[d.tahun == T]; R = {**benchmarks(tr, te), **E.fit_all(tr, te, FC)}
        for n in R: R[n]["pc"] = E.platt(R[n]["oof"], tr.y.values, R[n]["p"])
        ORI[T] = dict(R=R, y=te.y.values, now=te.now.values, kode=te.kode.values, tr=tr, te=te)
        k = pd.crosstab(te.now, te.y); rows.append(dict(outcome_year=T + 1, dev_n=len(tr), n=len(te), distressed=te.y.sum(), continuing=k.loc[1, 1], recovered=k.loc[1, 0], new=k.loc[0, 1], stayed_healthy=k.loc[0, 0]))
        print("origin", T + 1, {n: round(AUC(te.y, R[n]["p"]), 3) for n in ALL}, flush=True)
    TRANS = pd.DataFrame(rows); TRANS.to_csv(OUT / "transitions.csv", index=False)

    Y = np.concatenate([ORI[T]["y"] for T in ORI]); NOW = np.concatenate([ORI[T]["now"] for T in ORI]); YR = np.repeat(list(ORI), [len(ORI[T]["y"]) for T in ORI])
    KD = np.concatenate([ORI[T]["kode"] for T in ORI]); PV = {n: np.concatenate([ORI[T]["R"][n]["pc"] for T in ORI]) for n in ALL}
    PR = {n: np.concatenate([ORI[T]["R"][n]["p"] for T in ORI]) for n in ALL}     # raw scores for ranking
    u, inv = np.unique(KD, return_inverse=True); members = [np.where(inv == i)[0] for i in range(len(u))]
    CB = [np.concatenate([members[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(B)]     # resample firms
    hold = YR == 2024; hi = np.where(hold)[0]; rh = np.random.default_rng(E.SEED); HB = [hi[rh.integers(0, len(hi), len(hi))] for _ in range(B)]

    def yearly(f, k, new=False):          # mean over outcome years of a within-year statistic
        v = [f(j) for T in ORI for j in [k[(YR[k] == T) & ((NOW[k] == 0) | (not new))]] if len(np.unique(Y[j])) == 2]
        return np.mean(v)
    def topk(p, k, q):                    # share of new cases inside the q riskiest firms not yet distressed, by year
        hit = tot = 0
        for T in ORI:
            j = k[(YR[k] == T) & (NOW[k] == 0)]
            if len(j): o = j[np.argsort(-p[j], kind="stable")][:int(round(q * len(j)))]; hit += Y[o].sum(); tot += Y[j].sum()
        return hit / tot
    MET = {"auc_all": lambda n, k: yearly(lambda j: AUC(Y[j], PR[n][j]), k), "auc_new": lambda n, k: yearly(lambda j: AUC(Y[j], PR[n][j]), k, True),
           "ap_new": lambda n, k: yearly(lambda j: AP(Y[j], PR[n][j]), k, True), "brier": lambda n, k: brier(Y[k], PV[n][k]), "logloss": lambda n, k: logloss(Y[k], PV[n][k]),
           **{f"cost{r}": (lambda n, k, r=r: cost(Y[k], PV[n][k], r)) for r in RATIOS}, **{f"top{int(100 * q)}": (lambda n, k, q=q: topk(PR[n], k, q)) for q in (.05, .1, .2)}}
    allk = np.arange(len(Y)); draws, lev, dif = {}, [], []
    for sample, idx, base in [("pooled", CB, allk), ("FY2025", HB, hi)]:
        for m, f in MET.items():
            for n in ALL:
                if n == ST and m in ("auc_new", "ap_new") or n == ST and m.startswith("top"): continue
                draws[sample, m, n] = np.array([f(n, k) for k in idx]); lo, h_ = np.percentile(draws[sample, m, n], [2.5, 97.5]); lev.append((sample, m, n, f(n, base), lo, h_))
            for a in ML:
                for b in BENCH:
                    if (sample, m, b) in draws:
                        q = draws[sample, m, a] - draws[sample, m, b]; lo, h_ = np.percentile(q, [2.5, 97.5]); dif.append((sample, m, a, b, f(a, base) - f(b, base), lo, h_))
        print("bootstrap", sample, flush=True)
    LEV = pd.DataFrame(lev, columns=["sample", "metric", "model", "value", "lo", "hi"]); DIF = pd.DataFrame(dif, columns=["sample", "metric", "model", "benchmark", "diff", "lo", "hi"])
    LEV.to_csv(OUT / "levels.csv", index=False); DIF.to_csv(OUT / "differences.csv", index=False)
    by = [dict(outcome_year=T + 1, model=n, **{m: f(n, np.where(YR == T)[0]) for m, f in MET.items() if not (n == ST and (m in ("auc_new", "ap_new") or m.startswith("top")))}) for T in ORI for n in ALL]
    pd.DataFrame(by).to_csv(OUT / "by_year.csv", index=False)

    # ------------------------------------------------------------ detection of new distress at thresholds chosen on development data
    grid, det = np.arange(.03, .95, .01), []
    for T in ORI:
        o = ORI[T]; y, now, ytr, ntr = o["y"], o["now"], o["tr"].y.values, o["tr"].now.values; h = now == 0
        def rec(n, rule, t, f): det.append(dict(outcome_year=T + 1, model=n, rule=rule, threshold=t, flagged_all=f.sum(), f1_all=f1_score(y, f), recall_all=f[y == 1].mean(), precision_all=y[f].mean() if f.sum() else np.nan,
                                                flagged_new=f[h].sum(), found_new=(f & h & (y == 1)).sum(), n_new=(h & (y == 1)).sum(), n_healthy=h.sum()))
        rec(ZN, "Z″ < 1.1", 1.1, o["te"].Z2_score.values < 1.1); rec(ST, "rule", np.nan, now == 1)
        for n in [RE, RO, RS, RX] + ML:
            of, p = o["R"][n]["oof"], o["R"][n]["p"]
            t = grid[np.argmax([f1_score(ytr, of >= g) for g in grid])]; rec(n, "F1, all firms", t, p >= t)
            t = grid[np.argmax([f1_score(ytr[ntr == 0], of[ntr == 0] >= g) for g in grid])]; rec(n, "F1, firms not yet distressed", t, p >= t)
    DET = pd.DataFrame(det); DET["recall_new"] = DET.found_new / DET.n_new; DET["precision_new"] = DET.found_new / DET.flagged_new; DET["lift_new"] = DET.precision_new / (DET.n_new / DET.n_healthy); DET.to_csv(OUT / "new_case_detection.csv", index=False)

    # review workload by cost ratio
    wl = [dict(outcome_year=T + 1, model=n, ratio=r, flagged=f.sum(), continuing=(f & (y == 1) & (now == 1)).sum(), new=(f & (y == 1) & (now == 0)).sum(), false_alarm=(f & (y == 0)).sum())
          for T in ORI for y, now in [(ORI[T]["y"], ORI[T]["now"])] for n in ALL for r in RATIOS for f in [ORI[T]["R"][n]["pc"] >= 1 / (1 + r)]]
    WL = pd.DataFrame(wl); WL.to_csv(OUT / "workload.csv", index=False)

    # ------------------------------------------------------------ probability quality before and after recalibration (FY2025)
    o = ORI[2024]; y, now = o["y"], o["now"]; HB0 = [k - hi[0] for k in HB]; assert (np.diff(hi) == 1).all(); cal = []
    for n in ALL:
        for ver, p in [("before", o["R"][n]["p"]), ("after", o["R"][n]["pc"])]:
            r = dict(model=n, version=ver, mean_p=p.mean())
            for m, f in [("brier", brier), ("logloss", logloss), ("intercept", citl), ("slope", slope)]:
                v = [f(y[k], p[k]) for k in HB0]; r[m], (r[m + "_lo"], r[m + "_hi"]) = f(y, p), np.percentile(v, [2.5, 97.5])
            cal.append(r)
    CAL = pd.DataFrame(cal); CAL.to_csv(OUT / "calibration.csv", index=False); print("calibration", flush=True)

    # ------------------------------------------------------------ outcome scenarios
    sc, sdif = [], []
    def scenario(tag, tr, te, status, res=None):
        R = res or {**benchmarks(tr, te, status=status), **E.fit_all(tr, te, FC)}; y, s = te.y.values, te[status].values; r_ = np.random.default_rng(E.SEED); I = [r_.integers(0, len(y), len(y)) for _ in range(B)]
        for n in ALL:
            p = R[n]["p"]; v = [AUC(y[k], p[k]) for k in I if len(np.unique(y[k])) == 2]; w = s == 0
            sc.append(dict(scenario=tag, dev_n=len(tr), dev_events=int(tr.y.sum()), n=len(y), events=int(y.sum()), new_events=int(y[w].sum()), n_not_yet=int(w.sum()), model=n, auc=AUC(y, p), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), ap=AP(y, p),
                           auc_new=AUC(y[w], p[w]) if n != ST and y[w].sum() >= 10 else np.nan))
        for a in ML:
            pa, pb = R[a]["p"], R[RX]["p"]
            for lab, m in [("all", np.ones(len(y), bool)), ("new", s == 0)]:
                if y[m].sum() < 10: continue
                g = lambda k: AUC(y[k], pa[k]) - AUC(y[k], pb[k]); v = [g(k[m[k]]) for k in I if len(np.unique(y[k[m[k]]])) == 2]
                sdif.append(dict(scenario=tag, model=a, benchmark=RX, firms=lab, diff=g(np.where(m)[0]), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
        print("scenario", tag, flush=True); return R
    tr, te = d[d.tahun <= 2023], d[d.tahun == 2024]
    for tag, f, s in [("A", lambda q: (q.ni1 < 0), "neg_ni"), ("B", lambda q: (q.eq1 < 0), "neg_eq")]:
        scenario(tag, tr.assign(y=f(tr).astype(int)), te.assign(y=f(te).astype(int)), s)
    scenario("C", tr, te, "now", ORI[2024]["R"])
    pp = E.pairs(panel, True); scenario("D", pp[pp.tahun == 2021], pp[pp.tahun == 2023], "now")     # outcomes FY2022-23 versus FY2024-25
    SC = pd.DataFrame(sc); SC.to_csv(OUT / "scenarios.csv", index=False); pd.DataFrame(sdif).to_csv(OUT / "scenario_differences.csv", index=False)

    # ------------------------------------------------------------ Altman coefficients x definition of X3
    zz = lambda q, c: (6.56 * q.X1 + 3.26 * q.X2 + 6.72 * q[c] + 1.05 * q.X4).values
    def four(tr, te, tag):
        y, h = te.y.values, te.now.values == 0; r_ = np.random.default_rng(E.SEED); I = [r_.integers(0, len(y), len(y)) for _ in range(B)]
        S = {"A": -zz(te, "X3"), "B": -zz(te, "X3c"), "C": E.simple(tr, te, ["X1", "X2", "X3", "X4"]), "D": E.simple(tr, te, ["X1", "X2", "X3c", "X4"])}; out = []
        V = {k: np.array([AUC(y[i], s[i]) for i in I]) for k, s in S.items()}
        for k, s in S.items(): out.append(dict(sample=tag, dev_n=len(tr), n=len(y), item=k, auc=AUC(y, s), lo=np.percentile(V[k], 2.5), hi=np.percentile(V[k], 97.5), auc_new=AUC(y[h], s[h])))
        for a, b in [("B", "A"), ("C", "A"), ("D", "B"), ("D", "C")]: out.append(dict(sample=tag, dev_n=len(tr), n=len(y), item=f"{a}-{b}", auc=AUC(y, S[a]) - AUC(y, S[b]), lo=np.percentile(V[a] - V[b], 2.5), hi=np.percentile(V[a] - V[b], 97.5)))
        return out
    a_, b_ = tr[tr.beban_bunga.notna()], te[te.beban_bunga.notna()]
    Z22 = pd.DataFrame(four(tr, te, "all firms") + four(a_, b_, "interest expense reported")); Z22.to_csv(OUT / "altman_2x2.csv", index=False)
    d.groupby("tahun").beban_bunga.agg(missing=lambda s: s.isna().sum(), n="size").to_csv(OUT / "interest_missing.csv")

    # ------------------------------------------------------------ conformal diagnostics
    TAX = ["Marginal", "Class-conditional", "Class × current status"]; cf, qt, shift = [], [], []
    for T in (2024, 2023):
        fit, ca, tt = d[d.tahun <= T - 2], d[d.tahun == T - 1], d[d.tahun == T]; yc, nc, yt, nt = ca.y.values, ca.now.values, tt.y.values, tt.now.values
        for n in ["Random Forest", RX]:
            cols = FC if n == "Random Forest" else ["ROA", "now"]; est = clone(ORI[T - 1]["R"][n]["est"]).fit(fit[cols].values, fit.y.values)
            pc, pt = est.predict_proba(ca[cols].values), est.predict_proba(tt[cols].values); s = 1 - pc[np.arange(len(yc)), yc]
            for tax in TAX:
                for a in (.05, .10, .15, .20):
                    Q = np.zeros((2, 2)); 
                    for c in (0, 1):
                        for g in (0, 1):
                            m = np.ones(len(yc), bool) if tax == TAX[0] else (yc == c) if tax == TAX[1] else (yc == c) & (nc == g)
                            k = int(np.ceil((m.sum() + 1) * (1 - a) - 1e-9)); Q[c, g] = np.sort(s[m])[k - 1] if k <= m.sum() else np.inf
                            if (tax != TAX[0] or (c, g) == (0, 0)) and (tax == TAX[2] or g == 0): qt.append(dict(outcome_year=T + 1, model=n, scheme=tax, alpha=a, outcome=c if tax != TAX[0] else "any", status=g if tax == TAX[2] else "any", n_g=int(m.sum()), k_g=k, q_g=Q[c, g]))
                    SET = np.column_stack([1 - pt[:, c] <= Q[c, nt] for c in (0, 1)]); cov, size = SET[np.arange(len(yt)), yt], SET.sum(1); one = size == 1
                    r = dict(outcome_year=T + 1, model=n, scheme=tax, alpha=a, n=len(yt), coverage=cov.mean(), mean_size=size.mean(), empty=(size == 0).mean(), n_single=int(one.sum()), single=one.mean(), single_correct=int(cov[one].sum()), single_accuracy=cov[one].mean() if one.any() else np.nan, both=(size == 2).mean())
                    for l, m in [("stayed_healthy", (nt == 0) & (yt == 0)), ("recovered", (nt == 1) & (yt == 0)), ("continuing", (nt == 1) & (yt == 1)), ("new", (nt == 0) & (yt == 1))]: r[l], r[l + "_k"], r[l + "_n"] = cov[m].mean(), int(cov[m].sum()), int(m.sum())
                    cf.append(r)
            sct = 1 - pt[np.arange(len(yt)), yt]
            for c, g, l in [(0, 0, "stayed healthy"), (0, 1, "recovered"), (1, 1, "continuing"), (1, 0, "new")]:
                x1, x2 = s[(yc == c) & (nc == g)], sct[(yt == c) & (nt == g)]; k = ks_2samp(x1, x2); shift.append(dict(outcome_year=T + 1, item=f"score, {n}, {l}", n_cal=len(x1), n_test=len(x2), median_cal=np.median(x1), median_test=np.median(x2), ks=k.statistic, p=k.pvalue))
        for f in FC: k = ks_2samp(ca[f], tt[f]); shift.append(dict(outcome_year=T + 1, item=f, n_cal=len(ca), n_test=len(tt), median_cal=ca[f].median(), median_test=tt[f].median(), ks=k.statistic, p=k.pvalue))
        shift.append(dict(outcome_year=T + 1, item="test firms also in calibration set", n_cal=len(ca), n_test=len(tt), median_test=tt.kode.isin(ca.kode).mean()))
        shift.append(dict(outcome_year=T + 1, item="distress rate", n_cal=len(ca), n_test=len(tt), median_cal=yc.mean(), median_test=yt.mean()))
    CF = pd.DataFrame(cf); CF.to_csv(OUT / "conformal.csv", index=False); pd.DataFrame(qt).to_csv(OUT / "conformal_quantiles.csv", index=False); pd.DataFrame(shift).to_csv(OUT / "distribution_shift.csv", index=False)
    old = HERE / ".." / "results" / "extended" / "table6_conformal.csv"
    if old.exists():          # same sets as the p-value formulation in script 04
        q = pd.read_csv(old); q = q[q.model == "Random Forest"].merge(CF[CF.model == "Random Forest"], on=["outcome_year", "scheme", "alpha"]); assert np.allclose(q["all"], q.coverage) and np.allclose(q.undecided, q.both); print("conformal sets agree with script 04:", len(q))

    # ------------------------------------------------------------ redundancy of the ratios
    w = E.Winsor().fit(tr[FC].values); W = pd.DataFrame(w.transform(te[FC].values), columns=FC); L = te.leverage.values; idn = lambda x4, l: np.abs(x4 - (1 - l) / l) / np.maximum(np.abs(x4), 1e-6)
    red = [dict(item="X4 = (1 - L)/L before winsorizing, share within 0.1%", value=(idn(te.X4.values, L) < 1e-3).mean()), dict(item="same after winsorizing", value=(idn(W.X4.values, W.leverage.values) < 1e-3).mean()),
           dict(item="Spearman leverage-X4", value=spearmanr(te.leverage, te.X4)[0]), dict(item="Spearman ROA-X3", value=spearmanr(te.ROA, te.X3c)[0])]
    pd.DataFrame(red).to_csv(OUT / "ratio_identities.csv", index=False)
    GR = {"Profitability (ROA, X₃)": ["ROA", "X3c"], "Retained earnings (X₂)": ["X2"], "Capital structure (leverage, X₄)": ["leverage", "X4"], "Liquidity (X₁, current ratio)": ["X1", "current_ratio"]}
    def shapley(est, feats, q):
        X = est.named_steps["w"].transform(q[feats].values); v = shap.TreeExplainer(est.named_steps["m"]).shap_values(X); v = v[:, :, 1] if getattr(v, "ndim", 0) == 3 else v[1]
        return pd.DataFrame(v, columns=feats)
    abl, sh = [], []
    def addshap(tag, V):
        for f in V: sh.append(dict(spec=tag, kind="ratio", item=f, value=V[f].abs().mean()))
        for g, c in GR.items(): c = [x for x in c if x in V]; sh.append(dict(spec=tag, kind="group", item=g, value=V[c].sum(axis=1).abs().mean() if c else np.nan))
    for T in ORI: addshap(f"origin FY{T + 1}", shapley(ORI[T]["R"]["Random Forest"]["est"], FC, ORI[T]["te"]))
    y, h, base = te.y.values, te.now.values == 0, ORI[2024]["R"]["Random Forest"]; SV = shapley(base["est"], FC, te).values; XW = base["est"].named_steps["w"].transform(te[FC].values)
    share = pd.Series(np.abs(SV).mean(0), FC); pd.DataFrame({"all": share, "distressed_t": np.abs(SV[~h]).mean(0), "not_distressed_t": np.abs(SV[h]).mean(0)}).to_csv(OUT / "shap_primary.csv")
    for tag, drop in [("all seven ratios", []), ("without ROA", ["ROA"]), ("without X3", ["X3c"]), ("without leverage", ["leverage"]), ("without X4", ["X4"]), ("without X3 and X4", ["X3c", "X4"])]:
        feats = [f for f in FC if f not in drop]
        if drop:
            pipe, gr = E.grids(False)["Random Forest"]; s = GridSearchCV(pipe, gr, cv=E.folds(), scoring="roc_auc", n_jobs=-1).fit(tr[feats].values, tr.y.values, groups=tr.kode.values)
            oof = cross_val_predict(s.best_estimator_, tr[feats].values, tr.y.values, groups=tr.kode.values, cv=E.folds(), method="predict_proba", n_jobs=-1)[:, 1]; p = s.predict_proba(te[feats].values)[:, 1]; q = dict(p=p, pc=E.platt(oof, tr.y.values, p), est=s.best_estimator_)
            addshap(tag, shapley(q["est"], feats, te))
        else: q = base
        g = lambda f, A, C: (f(q[A]) - f(base[A]), *np.percentile([f(q[A], k) - f(base[A], k) for k in HB0], [2.5, 97.5])) if drop else (0, 0, 0)
        fa = lambda p, k=slice(None): AUC(y[k], p[k]); fb = lambda p, k=slice(None): brier(y[k], p[k]); da, db = g(fa, "p", 0), g(fb, "pc", 0)
        abl.append(dict(spec=tag, auc=fa(q["p"]), auc_new=AUC(y[h], q["p"][h]), brier=fb(q["pc"]), d_auc=da[0], d_auc_lo=da[1], d_auc_hi=da[2], d_brier=db[0], d_brier_lo=db[1], d_brier_hi=db[2]))
    pd.DataFrame(abl).to_csv(OUT / "ablation.csv", index=False); SHP = pd.DataFrame(sh); SHP.to_csv(OUT / "shap_stability.csv", index=False)

    c = ORI[2024]["R"][RX]["est"].m_; pd.DataFrame(dict(term=["intercept", "ROA (standardized)", "current status", "ROA x status"], coefficient=[c.intercept_[0], *c.coef_[0]])).to_csv(OUT / "roa_status_model.csv", index=False)
    pickle.dump(dict(Y=Y, NOW=NOW, YR=YR, PR=PR, PV=PV, LEV=LEV, DIF=DIF, TRANS=TRANS, DET=DET, WL=WL, CAL=CAL, CF=CF, SHP=SHP, SC=SC, SV=SV, XW=XW, draws={k: v for k, v in draws.items() if k[1].startswith('cost')}), open(OUT / "persistence.pkl", "wb")); print("Done")


if __name__ == "__main__":
    main()
