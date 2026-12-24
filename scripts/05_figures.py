#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_figures.py - draws Figures 1-7 from ../results/extended/extended.pkl
Each figure is saved as a 600-dpi TIFF, a 600-dpi PNG and a vector PDF in ../figures/.
Run 04_extended_analysis.py first.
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
from sklearn.metrics import roc_curve
from PIL import Image

HERE = Path(__file__).resolve().parent
D = pickle.load(open(HERE / ".." / "results" / "extended" / "extended.pkl", "rb"))
FIG = HERE / ".." / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9,
                     "axes.titlesize": 8, "axes.titlelocation": "left", "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.linewidth": .8, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": .05})
y, now, S, PC, DISC = D["y"], D["now"], D["S"], D["PC"], D["DISC"]; h = now == 0
G = {"Altman Z″-Score": ("#6B6B6B", (0, (5, 2))), "Re-estimated Z″ ratios": ("#0F766E", (0, (1, 1))), "ROA only": ("#B45309", "-."), "Current status": ("#111111", ":"),
     "Logistic Regression": ("#2563EB", "--"), "Random Forest": ("#7B2CBF", "-"), "XGBoost": ("#C2410C", (0, (3, 1, 1, 1)))}
KEY = [Line2D([], [], marker="o", color="#333", lw=1.4, ms=5.5), Line2D([], [], marker="o", color="#333", mfc="white", lw=1.4, ms=5.5)]
Q = [0, .25, .5, .75, 1]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=600); fig.savefig(FIG / f"{name}.pdf"); plt.close(fig)
    Image.open(FIG / f"{name}.png").convert("RGB").save(FIG / f"{name}.tif", dpi=(600, 600), compression="tiff_lzw")


def letter(ax, l, dx, dy=1.03):
    ax.text(dx, dy, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def xgrid(ax):
    ax.grid(axis="x", color="#EDEDED", lw=.6); ax.set_axisbelow(True)


def wilson(k, n):
    return binomtest(int(k), int(n)).proportion_ci(method="wilson")


def figure1():
    fig = plt.figure(figsize=(7.0, 7.6)); a = fig.add_axes([0, 0, 1, 1]); a.set(xlim=(0, 100), ylim=(0, 108)); a.axis("off")
    ST = dict(grey=("#EEF1F5", "#64748B"), pur=("#F3EEFB", "#7B5CBF"), teal=("#E9F5F3", "#2A9D8F"), org=("#FDF1E7", "#D97706"))
    def box(x, y0, w, hh, t, lines, st):
        a.add_patch(FancyBboxPatch((x, y0), w, hh, boxstyle="round,pad=0,rounding_size=1", fc=ST[st][0], ec=ST[st][1], lw=1.2))
        a.text(x + w / 2, y0 + hh - 2.6, t, ha="center", va="center", fontsize=9, fontweight="bold", color="#1F2937")
        for i, l in enumerate(lines):
            a.text(x + w / 2, y0 + hh - 5.7 - 2.6 * i, l, ha="center", va="center", fontsize=7.7, color="#1F2937")
    def arr(x1, y1, x2, y2, ls="-"):
        a.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#444", ls=ls, shrinkA=0, shrinkB=0, mutation_scale=9))
    box(12, 97, 76, 10, "Data source and sample", ["Audited annual financial statements of IDX-listed non-financial firms, FY2021–FY2025", "4,180 reports; 3,629 eligible firm-years; 2,776 pairs (t → t+1) from 802 issuers"], "grey")
    box(12, 81, 76, 12, "Prediction panel", ["Predictors in year t: X₁–X₄, ROA, leverage, current ratio (X₃ harmonized as EBT/TA)", "Outcome in year t+1: negative net income or negative total equity", "Current status in year t: the same criterion applied to year t"], "grey"); arr(50, 97, 50, 93)
    a.plot([50, 50], [81, 78], color="#444", lw=1.1); a.plot([26, 75], [78, 78], color="#444", lw=1.1); arr(26, 78, 26, 74); arr(75, 78, 75, 74); a.text(50, 76, "chronological split", ha="center", va="center", fontsize=7.7, style="italic", color="#555")
    box(3, 55.5, 46, 18.5, "Development set (n = 2,028)", ["Predictor years FY2021–FY2023", "Winsorizing and scaling inside each fold", "Five-fold CV grouped by firm, stratified", "Original classes (primary) or SMOTE", "Out-of-fold probabilities for calibration"], "pur")
    box(53, 55.5, 44, 18.5, "Temporal hold-out (n = 748)", ["FY2024 predictors → FY2025 outcomes", "544 firms not distressed in FY2024", "204 firms already distressed in FY2024", "No role in fitting, tuning or thresholds"], "teal")
    box(3, 38, 46, 13.5, "Machine learning models", ["Logistic Regression, Random Forest, XGBoost", "Refitted on the full development set", "Random Forest carried forward to SHAP"], "pur"); arr(26, 55.5, 26, 51.5)
    box(53, 38, 44, 13.5, "Benchmarks", ["Altman Z″-Score (published coefficients)", "Re-estimated Z″ ratios; ROA only", "Current-status rule"], "grey"); arr(75, 55.5, 75, 51.5)
    box(3, 20.5, 94, 13.5, "Evaluation on the same hold-out firms (RQ1 and RQ2)", ["Discrimination for all firms and for new distress; paired bootstrap (2,000 resamples)", "Calibration (Brier score, reliability); expected decision cost at thresholds fixed by the cost ratio", "Conformal prediction sets: marginal, class-conditional, class × current status"], "teal"); arr(26, 38, 26, 34); arr(75, 38, 75, 34)
    box(3, 3, 46, 13.5, "Interpretation (RQ3)", ["Global SHAP values by current status", "Local SHAP explanation of one flagged firm", "Potential relevance for investors and OJK"], "pur"); arr(26, 20.5, 26, 16.5)
    box(53, 3, 44, 13.5, "Sensitivity analyses", ["Rolling origins: outcomes FY2023, FY2024, FY2025", "Persistent-distress label", "X₃ definition; FY2021 excluded; lagged income"], "org"); arr(75, 20.5, 75, 16.5, "--")
    save(fig, "Figure_1_workflow")


def figure2():
    fig = plt.figure(figsize=(6.75, 5.7)); A, B, C = fig.add_axes([.08, .56, .31, .37]), fig.add_axes([.46, .56, .31, .37]), fig.add_axes([.2, .08, .72, .36])
    for a, m, t in [(A, np.ones(len(y), bool), "All firms\n(217 of 748 distressed in FY2025)"), (B, h, "Firms not distressed in FY2024\n(60 of 544 newly distressed in FY2025)")]:
        for n in ["Altman Z″-Score", "Re-estimated Z″ ratios", "ROA only", "Random Forest"]:
            f, tpr, _ = roc_curve(y[m], S[n][m]); a.plot(f, tpr, color=G[n][0], ls=G[n][1], lw=2 if n == "Random Forest" else 1.5, label=n.replace(" ratios", "\nratios"))
        a.plot([0, 1], [0, 1], color="#C8C8C8", lw=.8, zorder=0); a.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xlabel="False positive rate", xticks=Q, yticks=Q, title=t)
        a.set_xticklabels(["0", ".25", ".5", ".75", "1"]); a.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    A.set_ylabel("True positive rate"); fig.legend(*A.get_legend_handles_labels(), loc="center left", bbox_to_anchor=(.775, .75), handlelength=2.6)
    o = list(G)[::-1]
    for i, n in enumerate(o):
        r, c = DISC.loc[n], G[n][0]
        C.plot([r.all_lo, r.all_hi], [i + .17] * 2, color=c, lw=1.6); C.plot(r["all"], i + .17, "o", color=c, ms=5.5)
        if n != "Current status":
            C.plot([r.healthy_lo, r.healthy_hi], [i - .17] * 2, color=c, lw=1.6); C.plot(r.healthy, i - .17, "o", mfc="white", mec=c, mew=1.3, ms=5.5)
    C.axvline(.5, color="#9A9A9A", lw=.9, ls=(0, (3, 3)), zorder=0); C.set(yticks=range(7), yticklabels=o, xlim=(.38, .96), ylim=(-.6, 6.6), xlabel="ROC–AUC on the FY2025 hold-out (95% CI)", xticks=[.4, .5, .6, .7, .8, .9]); xgrid(C)
    C.legend(KEY, ["All firms", "Firms not distressed in FY2024"], loc="center left", bbox_to_anchor=(0, .3), frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    letter(A, "a", -.2, 1.12); letter(B, "b", -.16, 1.12); letter(C, "c", -.24); save(fig, "Figure_2_discrimination")


def figure3():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.2), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.15]))
    for tag, l, c, mk, ls in [("smote", "With SMOTE", "#BE185D", "s", "--"), ("main", "Original class distribution", "#7B2CBF", "o", "-")]:
        p = D["rf"][tag]; q = pd.qcut(p, 10, labels=False); k = [(p[q == i].mean(), y[q == i].mean(), *wilson(y[q == i].sum(), (q == i).sum())) for i in range(10)]; k = np.array(k)
        ax[0].vlines(k[:, 0], k[:, 2], k[:, 3], color=c, lw=.9, alpha=.55); ax[0].plot(k[:, 0], k[:, 1], marker=mk, color=c, ls=ls, lw=1.6, ms=4.5, label=l)
    ax[0].plot([0, 1], [0, 1], color="#9A9A9A", lw=.9, zorder=0); ax[0].set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xlabel="Mean predicted probability", ylabel="Observed distress frequency", xticks=Q, yticks=Q, title="Random Forest, ten equal-sized groups"); ax[0].legend(loc="upper left")
    names = ["Altman Z″ (recalibrated)", "ROA only", "Current status", "Re-estimated Z″ ratios", "Logistic Regression", "XGBoost", "Random Forest"]; C = D["CAL"].set_index(["model", "spec"])
    for i, n in enumerate(names):
        c = G.get(n, G["Altman Z″-Score"])[0]; two = i > 3
        for sp, off, mf in [("original", .16 * two, c)] + ([("smote", -.16, "white")] if two else []):
            r = C.loc[(n, sp)]; ax[1].plot([r.lo, r.hi], [i + off] * 2, color=c, lw=1.6); ax[1].plot(r.brier, i + off, "o", mfc=mf, mec=c, mew=1.3, ms=5.5)
    nv = y.mean() * (1 - y.mean()); ax[1].axvline(nv, color="#9A9A9A", lw=.9, ls=(0, (3, 3)), zorder=0); ax[1].text(nv - .002, 1, "base-rate\nforecast", ha="right", va="center", fontsize=7.5, color="#555")
    ax[1].set(yticks=range(7), yticklabels=names, xlabel="Brier score (95% CI); lower is better", ylim=(-.6, 6.6), xlim=(.085, .215)); xgrid(ax[1]); ax[1].legend(KEY, ["Original classes", "With SMOTE"], loc="center right", bbox_to_anchor=(.92, .5))
    letter(ax[0], "a", -.17); letter(ax[1], "b", -.5); save(fig, "Figure_3_calibration")


def figure4():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.5), layout="constrained", gridspec_kw=dict(width_ratios=[1.1, 1])); R = np.arange(1, 20.01, .25)
    cost = lambda f, r: 100 * (r * ((y == 1) & ~f).mean() + ((y == 0) & f).mean())
    for n, l in [("Altman Z″-Score", "Altman Z″ < 1.1"), ("Current status", "Current-status rule"), ("ROA only", "ROA only"), ("Random Forest", "Random Forest")]:
        v = [cost(D["z"], r) if n.startswith("Altman") else cost(PC[n] >= 1 / (1 + r), r) for r in R]; ax[0].plot(R, v, color=G[n][0], ls=G[n][1], lw=2 if n == "Random Forest" else 1.5, label=l)
    ax[0].axhline(100 * (1 - y.mean()), color="#9A9A9A", lw=.9, zorder=0); ax[0].text(20, 73, "review every firm", ha="right", fontsize=7.5, color="#555")
    ax[0].set(xlabel="Cost of a missed case relative to a false alarm", ylabel="Expected cost per 100 firms", ylim=(0, 125), xlim=(.5, 20.5), xticks=[1, 5, 10, 15, 20]); ax[0].legend(loc="lower right")
    F = list(D["FLAG"].items())[::-1]; ST = [("continuing", "#334155", None, "white"), ("new", "#F59E0B", "////", "#111"), ("false_alarm", "#D4D4D4", None, "#111")]
    for i, (l, q) in enumerate(F):
        x0 = 0
        for k, c, ht, tc in ST:
            ax[1].barh(i, q[k], left=x0, color=c, hatch=ht, edgecolor="white", height=.62, lw=.6)
            if q[k] >= 30:
                ax[1].text(x0 + q[k] / 2, i, str(q[k]), ha="center", va="center", fontsize=7.5, color=tc, bbox=dict(fc=c, ec="none", pad=.8) if ht else None)
            x0 += q[k]
    ax[1].set(yticks=range(5), yticklabels=[l for l, _ in F], xlabel="Firms flagged for review (of 748)", xlim=(0, 430))
    fig.legend([Patch(color="#334155"), Patch(fc="#F59E0B", hatch="////", ec="white"), Patch(color="#D4D4D4")], ["Continuing distress", "New distress", "False alarm"], loc="outside lower right", ncols=3, columnspacing=1, handlelength=1.4)
    letter(ax[0], "a", -.15); letter(ax[1], "b", -.42); save(fig, "Figure_4_decision_cost")


def figure5():
    TX = {"Marginal": ("#6B6B6B", "s"), "Class-conditional": ("#2563EB", "^"), "Class × current status": ("#7B2CBF", "o")}
    F = D["CONF"].query("outcome_year==2025 and model=='Random Forest' and alpha==.1").set_index("scheme"); g = [("new", "New distress"), ("continuing", "Continuing distress"), ("nondistressed", "Non-distressed firms")]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
    for i, (k, l) in enumerate(g):
        for j, (t, (c, mk)) in enumerate(TX.items()):
            r = F.loc[t]; lo, hi = wilson(r[k + "_k"], r[k + "_n"]); yy = i + (1 - j) * .22; ax[0].plot([lo, hi], [yy] * 2, color=c, lw=1.6); ax[0].plot(r[k], yy, mk, color=c, ms=5.5, label=t if i == 0 else None)
    ax[0].axvline(.9, color="#111", lw=.9, ls=(0, (3, 3)), zorder=0); ax[0].text(.885, 2.43, "90% target", ha="right", va="center", fontsize=7.5)
    ax[0].set(yticks=range(3), yticklabels=[f"{l}\n(n = {F.iloc[0][k + '_n']})" for k, l in g], xlim=(-.02, 1.03), ylim=(-.5, 2.6), xlabel="Share of true outcomes inside the prediction set (95% CI)", xticks=[0, .25, .5, .75, .9, 1]); ax[0].set_xticklabels(["0", ".25", ".50", ".75", ".90", "1"]); xgrid(ax[0])
    for i, t in enumerate(list(TX)[::-1]):
        P = D["PV"][2024, "Random Forest", t] > .1; x0 = 0
        for v, c, ht, tc in [((P == [True, False]).all(1).sum(), "#CBD5E1", None, "#111"), ((P.sum(1) == 2).sum(), "#F8FAFC", "////", "#111"), ((P == [False, True]).all(1).sum(), "#334155", None, "white")]:
            ax[1].barh(i, v, left=x0, color=c, hatch=ht, edgecolor="#94A3B8", lw=.6, height=.55)
            if v >= 40:
                ax[1].text(x0 + v / 2, i, str(v), ha="center", va="center", fontsize=7.5, color=tc, bbox=dict(fc="white", ec="none", pad=1) if ht else None)
            x0 += v
    ax[1].set(yticks=range(3), yticklabels=[t.replace(" × ", " ×\n") for t in list(TX)[::-1]], xlabel="Hold-out firms (n = 748)", xlim=(0, 760), ylim=(-.5, 2.6))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower left"); fig.legend([Patch(fc="#CBD5E1", ec="#94A3B8"), Patch(fc="#F8FAFC", hatch="////", ec="#94A3B8"), Patch(fc="#334155")], ["Non-distressed only", "Undecided (both outcomes)", "Distressed only"], loc="outside lower right")
    letter(ax[0], "a", -.3, 1.0); letter(ax[1], "b", -.38, 1.0); save(fig, "Figure_5_conformal")


LB = ["X₁ (WC/TA)", "X₂ (RE/TA)", "X₃ (EBT/TA)", "X₄ (BVE/TL)", "ROA (NI/TA)", "Leverage (TL/TA)", "Current ratio"]


def figure6():
    sv, Xw = D["sv"], D["Xw"]; I = np.argsort(np.abs(sv).mean(0)); rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(7.0, 3.3), layout="constrained"); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, .03, .85]); a, cb, b = [fig.add_subplot(g) for g in gs]
    for i, f in enumerate(I):
        v = sv[:, f]; hh, ed = np.histogram(v, 40); w = hh[np.clip(np.digitize(v, ed) - 1, 0, 39)] / hh.max()
        sc = a.scatter(v, i + rng.uniform(-.36, .36, len(v)) * np.sqrt(w), c=pd.Series(Xw[:, f]).rank(pct=True), cmap="viridis", vmin=0, vmax=1, s=3.5, lw=0)
    a.axvline(0, color="#9A9A9A", lw=.9, zorder=0); a.set(yticks=range(7), yticklabels=[LB[f] for f in I], xlabel="SHAP value (change in predicted probability)", ylim=(-.6, 6.6)); a.margins(x=.04)
    c = fig.colorbar(sc, cax=cb, ticks=[.02, .98]); c.set_ticklabels(["low", "high"]); c.ax.tick_params(length=0); c.set_label("Ratio value (percentile)", labelpad=-12); c.outline.set_visible(False)
    for i, f in enumerate(I):
        v0, v1 = np.abs(sv[h, f]).mean(), np.abs(sv[~h, f]).mean(); b.plot([v0, v1], [i, i], color="#D4D4D4", lw=1.5, zorder=1); b.plot(v0, i, "o", mfc="white", mec="#334155", mew=1.3, ms=5.5); b.plot(v1, i, "o", color="#334155", ms=5.5)
    b.set(yticks=range(7), yticklabels=[], xlabel="Mean |SHAP value|", ylim=(-.6, 6.6), xlim=(-.008, .235), xticks=[0, .05, .1, .15, .2]); xgrid(b)
    b.legend([Line2D([], [], marker="o", ls="", color="#334155", ms=5.5), Line2D([], [], marker="o", ls="", mfc="white", mec="#334155", mew=1.3, ms=5.5)], ["Distressed in FY2024", "Not distressed in FY2024"], loc="lower right", bbox_to_anchor=(1, .12))
    letter(a, "a", -.28, 1.0); letter(b, "b", -.08, 1.0); save(fig, "Figure_6_shap")


def figure7():
    v, x, base = D["sv"][D["loc"]], D["xloc"], D["base"]; pred = S["Random Forest"][D["loc"]]; O = np.argsort(np.abs(v)); fig, a = plt.subplots(figsize=(5.2, 2.9), layout="constrained"); x0 = base
    for i, f in enumerate(O):
        a.barh(i, v[f], left=x0, color="#7B2CBF" if v[f] > 0 else "#2563EB", height=.6); x0 += v[f]; a.text(x0 + .012, i, f"{v[f]:+.3f}".replace("-", "−"), va="center", fontsize=7.5); a.plot([x0] * 2, [i + .3, i + (.7 if i < 6 else .3)], color="#9A9A9A", lw=.8)
    a.axvline(base, color="#9A9A9A", lw=.9, ls=(0, (3, 3)), zorder=0); a.text(base - .008, 6, f"average\nprediction\n{base:.3f}", va="center", ha="right", fontsize=7.5, color="#555"); a.text(pred, 6.62, f"prediction {pred:.3f}", ha="center", fontsize=7.5)
    a.set(yticks=range(7), yticklabels=[f"{LB[f]} = {x[f]:.3f}".replace("-", "−") for f in O], xlabel="Predicted probability of distress in FY2025", xlim=(.12, .95), ylim=(-.6, 7), xticks=[.2, .4, .6, .8]); save(fig, "Figure_7_local_shap")


for f in (figure1, figure2, figure3, figure4, figure5, figure6, figure7):
    f(); print(f.__name__, "saved")
