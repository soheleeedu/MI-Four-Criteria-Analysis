"""Regenerate the 3 external figures from the frozen per-record prediction CSVs.

Inputs (uploads from the session that ran the frozen external evaluation):
  cpsc_extra_exact_external_primary_predictions.csv
  cpsc_extra_exact_external_primary_feature_transport_audit.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
UPLOADS = Path("/home/user/uploads")
pred = pd.read_csv(UPLOADS / "cpsc_extra_exact_external_primary_predictions.csv")
audit = pd.read_csv(UPLOADS / "cpsc_extra_exact_external_primary_feature_transport_audit.csv")

plt.rcParams.update({"font.size": 9, "savefig.dpi": 220, "axes.spines.top": False,
                     "axes.spines.right": False})
C = {"panel_16": "#0072B2", "panel_20": "#56B4E9", "panel_25": "#009E73",
     "panel_50": "#E69F00", "full_276_input": "#D55E00"}
L = {"panel_16": "Panel 16 (exact)", "panel_20": "Panel 20 (reconstructed)",
     "panel_25": "Panel 25 (reconstructed)", "panel_50": "Panel 50 (reconstructed)",
     "full_276_input": "Full 276-input (exact)"}
# Verified AUC bootstrap CIs (5,000 record-level replicates)
CI = {"panel_16": (0.7217, 0.7549), "panel_20": (0.7389, 0.7713),
      "panel_25": (0.7421, 0.7746), "panel_50": (0.7760, 0.8069),
      "full_276_input": (0.7983, 0.8277)}

y = pred.mi_label.to_numpy()

# ---------- Figure 4: external ROC ----------
fig, ax = plt.subplots(figsize=(6.2, 5.3))
for m in ["full_276_input", "panel_50", "panel_25", "panel_20", "panel_16"]:
    p = pred[f"probability_{m}"].to_numpy()
    fpr, tpr, _ = roc_curve(y, p)
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(y, p)
    lo, hi = CI[m]
    ax.plot(fpr, tpr, color=C[m], lw=2,
            label=f"{L[m]}: {a:.3f} ({lo:.3f}\u2013{hi:.3f})")
ax.plot([0, 1], [0, 1], "--", color="0.55", lw=1)
ax.set(xlabel="1 \u2212 specificity", ylabel="Sensitivity",
       title="Same-source CPSC-Extra external discrimination\n"
             "(n=3,446; MI-code 1,511 vs same-source controls 1,935; frozen models)")
ax.legend(loc="lower right", fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig4_external_roc.png"); plt.close(fig)

# ---------- Calibration bins (panel + full) ----------
fig, ax = plt.subplots(figsize=(5.8, 5.2))
ax.plot([0, 1], [0, 1], "--", color="0.55", label="Ideal")
for m, slope in [("panel_16", 0.568), ("full_276_input", 0.516)]:
    p = pred[f"probability_{m}"].to_numpy()
    bins = pd.qcut(p, q=10, duplicates="drop")
    tab = pd.DataFrame({"y": y, "p": p, "bin": bins}).groupby("bin", observed=True).agg(
        n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
    ax.plot(tab.pred, tab.obs, "o-", color=C[m], lw=2, ms=5,
            label=f"{L[m]} (slope {slope:.2f})")
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean frozen predicted probability",
       ylabel="Observed MI-code fraction",
       title="External calibration (assessment only; no recalibration)\n"
             "case-enriched cohort: observed prevalence 0.44")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "figS_external_calibration_bins.png"); plt.close(fig)

# ---------- Transport shift (top 20) ----------
s = audit.head(20).sort_values("absolute_mean_shift_SD")
fig, ax = plt.subplots(figsize=(7.5, 6.2))
col = np.where(s.external_mean_frozen_z >= 0, "#D55E00", "#0072B2")
ax.barh(s.feature, s.external_mean_frozen_z, color=col)
ax.axvline(0, color="black", lw=0.8)
ax.set(xlabel="External mean in frozen PTB-XL training-SD units",
       title="Largest frozen-feature distribution shifts (top 20 of 531)\n"
             "orange = higher externally, blue = lower externally")
fig.tight_layout(); fig.savefig(FIG / "figS_external_transport_shift.png"); plt.close(fig)

print("written:", [p.name for p in FIG.glob("fig4_external*")] +
      [p.name for p in FIG.glob("figS_external*")])
