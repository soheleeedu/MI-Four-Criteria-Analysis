"""Static figures drawn directly from the completed analysis numbers."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
TAB = ROOT / "tables"
plt.rcParams.update({"font.size": 9, "savefig.dpi": 220, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, VERM, SKY, GREEN, ORANGE = "#0072B2", "#D55E00", "#56B4E9", "#009E73", "#E69F00"

# ---------- Figure 2: cluster-robust forest plot ----------
t2 = pd.read_csv(TAB / "table2_panel16_cluster_robust.csv")
t2 = t2.iloc[::-1].reset_index(drop=True)  # top-ranked at top
fig, ax = plt.subplots(figsize=(6.8, 6.4))
y = np.arange(len(t2))
for i, r in t2.iterrows():
    c = VERM if r.OR > 1 else BLUE
    ax.plot([r.CI_low, r.CI_high], [i, i], color=c, lw=1.8)
    ax.plot(r.OR, i, "o", color=c, ms=5)
ax.axvline(1, color="0.4", ls="--", lw=1)
ax.set_xscale("log"); ax.set_xticks([0.3, 0.5, 1, 2, 3])
ax.set_xticklabels(["0.3", "0.5", "1", "2", "3"])
ax.set_yticks(y); ax.set_yticklabels(t2.Feature)
ax.set_xlabel("Odds ratio per 1 training SD (95% cluster-robust CI, log scale)")
ax.set_title("16-feature panel - patient-cluster-robust odds ratios", fontsize=10)
for spine in ("left",): ax.spines[spine].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout(); fig.savefig(FIG / "fig2_forest_cluster_robust.png"); plt.close(fig)

# ---------- Figure 4a: external AUC by panel size and subgroup ----------
perf = {
    "Panel 16": ([0.738, 0.760, 0.732], [0.722, 0.730, 0.713], [0.755, 0.789, 0.750]),
    "Panel 20": ([0.756, 0.784, 0.747], [0.739, 0.755, 0.729], [0.771, 0.810, 0.764]),
    "Panel 25": ([0.759, 0.783, 0.752], [0.742, 0.754, 0.734], [0.775, 0.810, 0.769]),
    "Panel 50": ([0.792, 0.820, 0.784], [0.776, 0.794, 0.767], [0.807, 0.844, 0.801]),
    "Full 276": ([0.813, 0.847, 0.803], [0.798, 0.822, 0.787], [0.828, 0.869, 0.819]),
}
cohorts = ["All MI codes", "Acute-pattern", "Old-MI"]
colors = [BLUE, SKY, GREEN, ORANGE, VERM]
fig, ax = plt.subplots(figsize=(7.4, 4.8))
x = np.arange(len(perf))
for j, c in enumerate(cohorts):
    m = [v[0][j] for v in perf.values()]
    lo = [v[0][j] - v[1][j] for v in perf.values()]
    hi = [v[2][j] - v[0][j] for v in perf.values()]
    ax.errorbar(x + (j - 1) * 0.13, m, yerr=[lo, hi], fmt="o-", capsize=3,
                lw=1.6, label=c)
ax.set_xticks(x, list(perf), fontsize=8.5)
ax.set_ylabel("AUC (95% bootstrap CI)"); ax.set_ylim(0.68, 0.89)
ax.set_title("External discrimination by panel size and MI-code subgroup (same-source CPSC-Extra)", fontsize=9.5)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig4a_external_auc_by_panel_subgroup.png"); plt.close(fig)

# ---------- Figure 4b: internal vs external AUC + cost ----------
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
ax = axes[0]
sets = ["16-feature\npanel", "Full\ncomparator"]
internal = [(0.792, 0.765, 0.819), (0.871, 0.851, 0.890)]
external = [(0.738, 0.722, 0.755), (0.813, 0.798, 0.828)]
xx = np.arange(2)
for i, (vals, col, lab) in enumerate([(internal, BLUE, "Internal (fold 10)"),
                                      (external, VERM, "External same-source")]):
    m = [v[0] for v in vals]; lo = [v[0] - v[1] for v in vals]; hi = [v[2] - v[0] for v in vals]
    ax.errorbar(xx + (i - 0.5) * 0.18, m, yerr=[lo, hi], fmt="o", capsize=4, ms=7,
                color=col, label=lab)
    for xi, v in zip(xx + (i - 0.5) * 0.18, m): ax.annotate(f"{v:.3f}", (xi, v), xytext=(6, 4),
                                                 textcoords="offset points", fontsize=8, color=col)
ax.set_xticks(xx, sets); ax.set_ylim(0.70, 0.92); ax.set_ylabel("AUC (95% CI)")
ax.set_title("Discrimination", fontsize=9.5); ax.legend(frameon=False, fontsize=8)
ax = axes[1]
costs = [("Internal\n(10k patient bootstrap)", 0.079, 0.057, 0.100, BLUE),
         ("External same-source\n(5k record bootstrap)", 0.075, 0.062, 0.089, VERM)]
for i, (lab, m, lo, hi, col) in enumerate(costs):
    ax.errorbar([i], [m], yerr=[[m - lo], [hi - m]], fmt="o", capsize=5, ms=8, color=col)
    ax.annotate(f"{m:.3f}\n({lo:.3f}-{hi:.3f})", (i, m), xytext=(10, -5),
                textcoords="offset points", fontsize=8, color=col)
ax.set_xticks(range(2), [c[0] for c in costs], fontsize=8)
ax.set_xlim(-0.5, 1.8); ax.set_ylim(0.04, 0.12)
ax.set_ylabel("Full-minus-panel AUC difference")
ax.set_title("Cost of the compact panel", fontsize=9.5)
fig.suptitle("Internal vs external: the compact-panel trade-off is comparable in both populations", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig4b_internal_vs_external_cost.png"); plt.close(fig)

# ---------- Figure S: external DCA (selected thresholds) ----------
d = pd.read_csv(TAB / "suppl_S9_external_dca_selected.csv")
fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.plot(d.Threshold, d.NB_treat_all, "--", color="0.45", label="Treat all")
ax.axhline(0, color="black", lw=1, label="Treat none")
ax.plot(d.Threshold, d.NB_panel16, "o-", color=BLUE, label="Panel 16 (frozen)")
ax.plot(d.Threshold, d.NB_full276, "o-", color=VERM, label="Full 276-input (frozen)")
ax.set_xlabel("Decision threshold"); ax.set_ylabel("Net benefit")
ax.set_title("External decision-curve analysis (same-source, prevalence 0.44 - enriched cohort)", fontsize=9)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "figS_external_dca_selected.png"); plt.close(fig)

print("static figures written:", [p.name for p in FIG.glob("*.png")])
