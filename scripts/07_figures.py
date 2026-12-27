#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_figures.py - draws Figures 1-7 of the manuscript from ../results/persistence/.
Each figure is saved as a 600-dpi PNG, a 600-dpi TIFF and a vector PDF in ../figures/persistence/.
Run 06_persistence_analysis.py first.
"""
import pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch
from scipy.stats import binomtest
from sklearn.metrics import precision_recall_curve
from PIL import Image

HERE = Path(__file__).resolve().parent; RES = HERE / ".." / "results" / "persistence"
D = pickle.load(open(RES / "persistence.pkl", "rb")); FIG = HERE / ".." / "figures" / "persistence"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 8.5, "axes.titlelocation": "left",
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.linewidth": .8,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .05})
Y, NOW, YR, PR, PV, LEV, DIF = [D[k] for k in ("Y", "NOW", "YR", "PR", "PV", "LEV", "DIF")]; YEARS = [2022, 2023, 2024]; H = NOW == 0
ZN, RE, RO, ST, RS, RX, LR, RF, XG = "Altman Z″-Score", "Re-estimated Z″ ratios", "ROA only", "Current status", "ROA + status", "ROA × status", "Logistic Regression", "Random Forest", "XGBoost"
G = {ZN: ("#6B6B6B", (0, (1, 1))), RE: ("#0F766E", (0, (1, 1))), RO: ("#B45309", "-."), ST: ("#111111", ":"), RS: ("#9A6700", "-"), RX: ("#D9480F", "--"), LR: ("#2563EB", "-."), RF: ("#7B2CBF", "-"), XG: ("#475569", "-")}
KEY = [Line2D([], [], marker="o", color="#333", lw=1.4, ms=5.5), Line2D([], [], marker="o", color="#333", mfc="white", lw=1.4, ms=5.5)]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=600); fig.savefig(FIG / f"{name}.pdf"); plt.close(fig)
    Image.open(FIG / f"{name}.png").convert("RGB").save(FIG / f"{name}.tif", dpi=(600, 600), compression="tiff_lzw")
def letter(ax, l, dx, dy=1.03): ax.text(dx, dy, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
def xgrid(ax): ax.grid(axis="x", color="#EDEDED", lw=.6); ax.set_axisbelow(True)
def wilson(k, n): return binomtest(int(k), int(n)).proportion_ci(method="wilson")
def lev(m, n, s="pooled"): return LEV[(LEV["sample"] == s) & (LEV.metric == m) & (LEV.model == n)].iloc[0]


def figure1():
    fig = plt.figure(figsize=(7.0, 7.28)); a = fig.add_axes([0, 0, 1, 1]); a.set(xlim=(0, 100), ylim=(-0.6, 104)); a.axis("off")
    S = dict(grey=("#EEF1F5", "#64748B"), pur=("#F3EEFB", "#7B5CBF"), teal=("#E9F5F3", "#2A9D8F"), org=("#FDF1E7", "#D97706"))
    def box(x, y0, w, hh, t, lines, st):
        a.add_patch(FancyBboxPatch((x, y0), w, hh, boxstyle="round,pad=0,rounding_size=1", fc=S[st][0], ec=S[st][1], lw=1.2)); a.text(x + w / 2, y0 + hh - 2.6, t, ha="center", va="center", fontsize=9, fontweight="bold", color="#1F2937")
        for i, l in enumerate(lines): a.text(x + w / 2, y0 + hh - 5.7 - 2.6 * i, l.strip("*"), ha="center", va="center", fontsize=7.7, color="#1F2937", fontweight="bold" if l[0] == "*" else "normal")
    def arr(x1, y1, x2, y2): a.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#444", shrinkA=0, shrinkB=0, mutation_scale=9))
    box(10, 93, 80, 10, "Data", ["Annual statements of non-financial firms listed on the IDX, FY2021–FY2025", "3,629 eligible firm-years; 2,776 pairs (year t → year t+1) from 802 issuers"], "grey"); arr(50, 93, 50, 90)
    box(10, 77, 80, 13, "Prediction panel", ["Seven financial ratios and current distress status in year t", "Outcome in year t+1: negative net income or negative total equity", "New distress: criterion met in year t+1 but not in year t"], "grey"); arr(50, 77, 50, 74)
    box(10, 58.5, 80, 15.5, "Three forecast origins (2,146 test observations, 166 new cases)", ["Outcome FY2023: develop on 630 pairs, test on 676 firms (56 new cases)", "Outcome FY2024: develop on 1,306 pairs, test on 722 firms (50 new cases)", "Outcome FY2025: develop on 2,028 pairs, test on 748 firms (60 new cases)", "Tuning, thresholds, and recalibration use earlier years only"], "teal")
    a.plot([50, 50], [58.5, 56.5], color="#444", lw=1.1); a.plot([25.5, 74.5], [56.5, 56.5], color="#444", lw=1.1); arr(25.5, 56.5, 25.5, 53.5); arr(74.5, 56.5, 74.5, 53.5)
    box(3, 37.5, 45, 16, "Benchmarks", ["Altman Z″-Score (published coefficients)", "Re-estimated Z″ ratios", "Current status only; ROA only; ROA + status", "*ROA × status (main reference)*"], "org")
    box(52, 37.5, 45, 16, "Machine learning models", ["Logistic Regression", "Random Forest", "XGBoost", "(seven ratios; grid search, five firm-grouped folds)"], "pur")
    a.plot([25.5, 25.5], [37.5, 35.5], color="#444", lw=1.1); a.plot([74.5, 74.5], [37.5, 35.5], color="#444", lw=1.1); a.plot([25.5, 74.5], [35.5, 35.5], color="#444", lw=1.1); arr(50, 35.5, 50, 32.5)
    box(3, 13.8, 94, 18.7, "Added value beyond persistence", ["RQ1  Risk ranking: ROC–AUC for all firms", "RQ2  New distress: ranking, precision, recall, lift, and cases found under a review budget", "RQ3  Probabilities before and after recalibration, decision cost, and conformal prediction sets", "Ranking, probabilities, and cost: paired differences, firm-clustered bootstrap", "Prediction sets: last development year held out for calibration"], "teal"); arr(50, 13.8, 50, 10.8)
    box(3, 0.3, 94, 10.5, "Checks on the interpretation", ["Five outcome scenarios; Altman coefficients × X₃ definition; redundancy of ratios and SHAP stability", "Exchangeability diagnostics; alternative specifications, including SMOTE"], "grey"); save(fig, "Figure_1_workflow")


def figure2():
    T = D["TRANS"]; fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.7), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.75])); a, b = ax
    for i, r in enumerate(T.itertuples()):
        a.bar(i, r.continuing, color="#334155", width=.62); a.bar(i, r.new, bottom=r.continuing, color="#F59E0B", hatch="////", edgecolor="white", width=.62)
        a.text(i, r.continuing / 2, f"{r.continuing}\n({100 * r.continuing / r.distressed:.0f}%)", ha="center", va="center", color="white", fontsize=8); a.text(i, r.continuing + r.new / 2, r.new, ha="center", va="center", fontsize=8, bbox=dict(fc="#F59E0B", ec="none", pad=.8))
    a.set(xticks=range(3), xticklabels=[f"FY{y}" for y in T.outcome_year], ylabel="Distressed firms", ylim=(0, 262), xlabel="Outcome year"); a.legend([Patch(color="#334155"), Patch(fc="#F59E0B", hatch="////", ec="white")], ["Continuing distress", "New distress"], loc="upper left", handlelength=1.4)
    o = [ZN, ST, RO, RE, RS, RX, LR, XG, RF][::-1]
    for i, n in enumerate(o):
        c = G[n][0]; r = lev("auc_all", n); b.plot([r.lo, r.hi], [i + .17] * 2, color=c, lw=1.6); b.plot(r.value, i + .17, "o", color=c, ms=5.5)
        if n != ST: r = lev("auc_new", n); b.plot([r.lo, r.hi], [i - .17] * 2, color=c, lw=1.6); b.plot(r.value, i - .17, "o", mfc="white", mec=c, mew=1.3, ms=5.5)
    b.axvline(.5, color="#333", lw=.9, zorder=1); b.axhline(2.5, color="#D4D4D4", lw=.8); b.set(yticks=range(9), yticklabels=o, xlim=(.46, .94), ylim=(-.6, 8.6), xlabel="ROC–AUC, mean of three outcome years (95% CI)"); xgrid(b)
    fig.legend(KEY, ["All firms", "Firms not yet distressed"], loc="outside lower right", ncols=2); letter(a, "a", -.3, 1.0); letter(b, "b", -.5, 1.0); save(fig, "Figure_2_ranking")


def figure3():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3), layout="constrained"); m = H & (YR == 2024); a, b = ax
    for n in [ZN, LR, RX, RF]:
        p, r, _ = precision_recall_curve(Y[m], PR[n][m]); k = r >= .05; a.plot(r[k], p[k], color=G[n][0], ls=G[n][1], lw=1.9 if n in (RF, RX) else 1.4, label=n if n != RX else "ROA (alone or × status)")
    a.axhline(Y[m].mean(), color="#9A9A9A", lw=.9, zorder=0); a.text(1, Y[m].mean() - .012, "prevalence 0.11", ha="right", va="top", fontsize=7.5, color="#555"); a.set(xlabel="Recall (share of 60 new cases found)", ylabel="Precision", ylim=(0, .5), xlim=(0, 1.02), title="FY2025, firms not yet distressed (n = 544)")
    q = np.arange(0, 1.001, .01)
    for n in [ZN, LR, RX, RF]:
        c = [sum(Y[j][np.argsort(-PR[n][j], kind="stable")][:int(round(x * len(j)))].sum() for T in YEARS for j in [np.where((YR == T) & H)[0]]) / Y[H].sum() for x in q]; b.plot(100 * q, 100 * np.array(c), color=G[n][0], ls=G[n][1], lw=1.9 if n in (RF, RX) else 1.4, label=n if n != RX else "ROA (alone or × status)")
    b.plot([0, 100], [0, 100], color="#B8B8B8", lw=.8, zorder=0); b.text(72, 66, "random order", ha="left", va="top", fontsize=7.5, color="#555")
    for x in (5, 10, 20): b.axvline(x, color="#D4D4D4", lw=.8, zorder=0)
    b.set(xlabel="Not-yet-distressed firms reviewed (%)", ylabel="New cases found (%)", xlim=(0, 100), ylim=(0, 102), xticks=[5, 10, 20, 40, 60, 80, 100], title="Three outcome years (166 new cases)")
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower center", ncols=4, handlelength=2.6); letter(a, "a", -.17); letter(b, "b", -.17); save(fig, "Figure_3_new_distress")


def figure4():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1.05])); m = YR == 2024; y = Y[m]; C = D["CAL"].set_index(["model", "version"])
    for a, n in zip(ax[:2], [RF, RX]):
        for P, l, mk, mf, ls, dx in [(PR, "Before recalibration", "s", "white", "--", -.006), (PV, "After recalibration", "o", G[n][0], "-", .006)]:
            p = P[n][m]; g = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).values; k = np.array([(p[g == i].mean(), y[g == i].mean(), *wilson(y[g == i].sum(), (g == i).sum())) for i in range(10)])
            a.vlines(k[:, 0] + dx, k[:, 2], k[:, 3], color=G[n][0], lw=.9, alpha=.5); a.plot(k[:, 0] + dx, k[:, 1], marker=mk, mfc=mf, mec=G[n][0], color=G[n][0], ls=ls, lw=1.2, ms=4.2, label=l)
        a.plot([0, 1], [0, 1], color="#9A9A9A", lw=.9, zorder=0); a.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xlabel="Mean predicted probability", title=n, xticks=[0, .25, .5, .75, 1], yticks=[0, .25, .5, .75, 1]); a.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"]); a.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax[0].set_ylabel("Observed distress frequency"); K = [Line2D([], [], marker="s", mfc="white", mec="#333", color="#333", ls="--", lw=1.2, ms=4.2), Line2D([], [], marker="o", color="#333", lw=1.2, ms=4.2)]
    o = [ZN, RO, RE, LR, ST, RS, RX, XG, RF]; c = ax[2]
    for i, n in enumerate(o): r = C.loc[(n, "after")]; c.plot([r.brier_lo, r.brier_hi], [i] * 2, color=G[n][0], lw=1.6); c.plot(r.brier, i, "o", color=G[n][0], ms=5)
    c.set(yticks=range(9), yticklabels=o, xlabel="Brier score (95% CI)", ylim=(-.6, 8.6), xlim=(.085, .21), title="After recalibration"); xgrid(c); fig.legend(K, ["Before recalibration", "After recalibration"], loc="outside lower left", ncols=2)
    letter(ax[0], "a", -.22); letter(ax[1], "b", -.17); letter(c, "c", -.95); save(fig, "Figure_4_calibration")


def figure5():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.4), layout="constrained", gridspec_kw=dict(width_ratios=[1.15, 1])); R = np.arange(1, 20.01, .25); a, b = ax
    cost = lambda p, r: 100 * (r * ((Y == 1) & (p < 1 / (1 + r))).mean() + ((Y == 0) & (p >= 1 / (1 + r))).mean())
    for n in [ST, RO, RX, RF]: a.plot(R, [cost(PV[n], r) for r in R], color=G[n][0], ls=G[n][1], lw=1.9 if n in (RF, RX) else 1.4, label=n)
    v = 100 * (1 - Y.mean()); a.axhline(v, color="#9A9A9A", lw=.9, zorder=0); a.text(13.5, v + 1.5, "review every firm", ha="center", fontsize=7.5, color="#555"); a.set(xlabel="Cost of a missed case relative to a false alarm", ylabel="Expected cost per 100 firms", ylim=(0, 82), xlim=(.5, 20.5), xticks=[1, 5, 10, 15, 20]); a.legend(loc="lower right")
    rr = [1, 3, 5, 10, 15]
    for s, off, mf, l in [("pooled", .16, G[RF][0], "Three outcome years"), ("FY2025", -.16, "white", "FY2025 only")]:
        for i, r in enumerate(rr[::-1]):
            q = DIF[(DIF["sample"] == s) & (DIF.metric == f"cost{r}") & (DIF.model == RF) & (DIF.benchmark == RX)].iloc[0]; b.plot([q.lo, q.hi], [i + off] * 2, color=G[RF][0], lw=1.6); b.plot(q["diff"], i + off, "o", mfc=mf, mec=G[RF][0], mew=1.3, ms=5.5, label=l if i == 0 else None)
    b.axvline(0, color="#333", lw=.9, zorder=1); b.set(yticks=range(5), yticklabels=[f"{r}:1" for r in rr[::-1]], ylabel="Cost ratio", ylim=(-.6, 5.6), xlim=(-14, 20), xlabel="Cost difference per 100 firms (95% CI)\n← Random Forest cheaper   |   ROA × status cheaper →"); xgrid(b); b.legend(loc="upper right")
    letter(a, "a", -.15); letter(b, "b", -.2); save(fig, "Figure_5_decision_cost")


def figure6():
    TX = {"Marginal": ("#6B6B6B", "s"), "Class-conditional": ("#2563EB", "^"), "Class × current status": ("#7B2CBF", "o")}; C = D["CF"].query("outcome_year==2025 and model=='Random Forest'"); F = C[C.alpha == .1].set_index("scheme")
    g = [("new", "New distress"), ("continuing", "Continuing distress"), ("recovered", "Recovered"), ("stayed_healthy", "Remained non-distressed")]; fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.5), layout="constrained", gridspec_kw=dict(width_ratios=[1.2, 1])); a, b = ax
    for i, (k, l) in enumerate(g):
        for j, (t, (c, mk)) in enumerate(TX.items()):
            r = F.loc[t]; lo, hi = wilson(r[k + "_k"], r[k + "_n"]); yy = i + (1 - j) * .23; a.plot([lo, hi], [yy] * 2, color=c, lw=1.6); a.plot(r[k], yy, mk, color=c, ms=5.2, label=t if i == 0 else None)
    a.axvline(.9, color="#333", lw=.9, zorder=1); a.set(yticks=range(4), yticklabels=[f"{l}\n(n = {int(F.iloc[0][k + '_n'])})" for k, l in g], xlim=(-.02, 1.03), ylim=(-.5, 3.5), xlabel="Coverage at a 90% target (95% CI)", xticks=[0, .25, .5, .75, .9, 1]); a.set_xticklabels(["0", "0.25", "0.5", "0.75", "0.9", "1"]); xgrid(a)
    for t, (c, mk) in TX.items():
        q = C[C.scheme == t].sort_values("alpha"); b.plot(q.both, q.new, color=c, lw=1.2, marker=mk, ms=5.2)
        for r in q.itertuples():
            if t == "Class × current status": b.annotate(f"{100 * (1 - r.alpha):.0f}%", (r.both, r.new), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5, color="#444")
    b.set(xlabel="Share of firms with both labels in the set", ylabel="Coverage of new distress", xlim=(-.03, .82), ylim=(-.03, 1.03)); b.text(.79, .03, "percentages: nominal coverage", ha="right", fontsize=7.5, color="#444")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3); letter(a, "a", -.42, 1.0); letter(b, "b", -.2, 1.0); save(fig, "Figure_6_conformal")


LB = ["X₁ (WC/TA)", "X₂ (RE/TA)", "X₃ (EBT/TA)", "X₄ (BVE/TL)", "ROA (NI/TA)", "Leverage (TL/TA)", "Current ratio (CA/CL)"]
def figure7():
    sv, Xw = D["SV"], D["XW"]; I = np.argsort(np.abs(sv).mean(0)); rng = np.random.default_rng(0); fig = plt.figure(figsize=(7.2, 3.4), layout="constrained"); gs = fig.add_gridspec(1, 3, width_ratios=[1.2, .03, .8]); a, cb, b = [fig.add_subplot(g) for g in gs]
    for i, f in enumerate(I):
        v = sv[:, f]; hh, ed = np.histogram(v, 40); w = hh[np.clip(np.digitize(v, ed) - 1, 0, 39)] / hh.max(); sc = a.scatter(v, i + rng.uniform(-.36, .36, len(v)) * np.sqrt(w), c=pd.Series(Xw[:, f]).rank(pct=True), cmap="viridis", vmin=0, vmax=1, s=3.5, lw=0, rasterized=False)
    a.axvline(0, color="#9A9A9A", lw=.9, zorder=0); a.set(yticks=range(7), yticklabels=[LB[f] for f in I], xlabel="SHAP value (change in predicted probability)", ylim=(-.6, 6.6)); a.margins(x=.04)
    c = fig.colorbar(sc, cax=cb, ticks=[.02, .98]); c.set_ticklabels(["low", "high"]); c.ax.tick_params(length=0); c.set_label("Ratio value (percentile)", labelpad=-12); c.outline.set_visible(False)
    Q = D["SHP"]; Q = Q[Q.kind == "group"].pivot(index="item", columns="spec", values="value"); O = ["Liquidity (X₁, current ratio)", "Capital structure (leverage, X₄)", "Retained earnings (X₂)", "Profitability (ROA, X₃)"]
    for k, (t, mk, cl) in enumerate([("origin FY2023", "s", "#94A3B8"), ("origin FY2024", "^", "#475569"), ("origin FY2025", "o", "#7B2CBF")]): b.plot([Q.loc[g, t] for g in O], [i + (1 - k) * .2 for i in range(4)], mk, color=cl, ms=5.5, label=t.replace("origin ", "Outcome "))
    b.set(yticks=range(4), yticklabels=[g.replace(" (", "\n(") for g in O], ylim=(-.5, 3.5), xlim=(0, .245), xlabel="Mean |sum of SHAP values|"); xgrid(b); b.legend(loc="center right", bbox_to_anchor=(1, .42)); letter(a, "a", -.3, 1.0); letter(b, "b", -.7, 1.0); save(fig, "Figure_7_shap")


for f in (figure1, figure2, figure3, figure4, figure5, figure6, figure7): f(); print(f.__name__, "saved")
