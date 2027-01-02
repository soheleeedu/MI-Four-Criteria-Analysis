"""Refit the frozen internal models from ECG_MODEL_ready_FINAL_with_StratFold.csv,
verify against the reported numbers, and regenerate the internal figures.

Pipeline (identical to the manuscript):
  quality filter on folds 1-8 (>50% missing or zero variance) -> 531 eligible
  median imputation + standardization fitted on folds 1-8
  lasso C=0.05 balanced (liblinear) -> screening
  elastic-net C=0.1, l1_ratio=0.5 balanced (saga) -> full comparator
  16-feature unpenalized logistic -> panel
  fold 9 Youden threshold; fold 10 held-out evaluation.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss
from scipy.special import expit, logit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = "/tmp/sources/model.csv"
ROOT = Path(__file__).resolve().parent.parent
FIG, OUT = ROOT / "figures", ROOT / "outputs_internal"
FIG.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
BLUE, VERM = "#0072B2", "#D55E00"

df = pd.read_csv(SRC, low_memory=False)
meta = [c for c in df.columns if c in ("ECG_ID", "strat_fold", "Disease_Name")
        or c.startswith("Disease")]
features = [c for c in df.columns if c not in meta]
print("features:", len(features), flush=True)

tr, va, te = df.strat_fold <= 8, df.strat_fold == 9, df.strat_fold == 10
Xtr_raw = df.loc[tr, features]
miss, uniq = Xtr_raw.isna().mean(), Xtr_raw.nunique(dropna=True)
elig = [c for c in features if miss[c] <= 0.5 and uniq[c] > 1]
print("eligible:", len(elig), flush=True)

imp = SimpleImputer(strategy="median").fit(df.loc[tr, elig])
sc = StandardScaler().fit(imp.transform(df.loc[tr, elig]))
Xtr = sc.transform(imp.transform(df.loc[tr, elig]))
ytr = df.loc[tr, "Disease_MI"].astype(int).to_numpy()

lasso = LogisticRegression(penalty="l1", C=0.05, class_weight="balanced",
                           solver="liblinear", max_iter=5000, random_state=42).fit(Xtr, ytr)
surv = np.flatnonzero(np.abs(lasso.coef_[0]) > 0)
print("lasso survivors:", len(surv), flush=True)

en = LogisticRegression(penalty="elasticnet", C=0.1, l1_ratio=0.5,
                        class_weight="balanced", solver="saga", max_iter=30000,
                        tol=1e-4, random_state=42).fit(Xtr[:, surv], ytr)
print("elastic-net nonzero:", int(np.sum(np.abs(en.coef_[0]) > 0)), flush=True)

PANEL = ["III_QRS_Net_Area", "Leads_With_T_Inversion", "aVF_R_Amplitude",
         "III_Q_Amplitude", "Corr_I_II", "Ratio_V5_V2", "V4_R_Amplitude",
         "Frontal_QRS_Axis_Degrees", "aVR_P_Amplitude", "II_QRS_Onset_Rel_R",
         "aVL_Q_Amplitude", "V4_Hjorth_Mobility", "V6_T_Wave_Slope",
         "aVL_QRS_Duration_Extended", "II_Hjorth_Mobility",
         "aVL_QRS_Offset_Rel_R_Extended"]
pidx = [elig.index(f) for f in PANEL]
panel = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000,
                           tol=1e-10).fit(Xtr[:, pidx], ytr)

Xv = sc.transform(imp.transform(df.loc[va, elig])); yv = df.loc[va, "Disease_MI"].astype(int).to_numpy()
Xt = sc.transform(imp.transform(df.loc[te, elig])); yt = df.loc[te, "Disease_MI"].astype(int).to_numpy()
pv = panel.predict_proba(Xv[:, pidx])[:, 1]
pt_panel = panel.predict_proba(Xt[:, pidx])[:, 1]
pt_full = en.predict_proba(Xt[:, surv])[:, 1]

fpr, tpr, thr = roc_curve(yv, pv)
t_youden = float(thr[np.argmax(tpr - fpr)])
auc_p, auc_f = roc_auc_score(yt, pt_panel), roc_auc_score(yt, pt_full)
print(f"Youden threshold (fold 9): {t_youden:.4f}  [ref 0.191]", flush=True)
print(f"fold-10 panel AUC: {auc_p:.5f}  [ref 0.79245]", flush=True)
print(f"fold-10 full  AUC: {auc_f:.5f}  [ref 0.87118]", flush=True)

pred = df.loc[te, ["ECG_ID"]].copy()
pred["Disease_MI"] = yt
pred["panel_probability"] = pt_panel
pred["full_probability"] = pt_full
pred.to_csv(OUT / "internal_fold10_predictions.csv", index=False)
joblib.dump({"elig": elig, "imp": imp, "sc": sc, "lasso": lasso, "surv": surv,
             "en": en, "panel": panel, "pidx": pidx,
             "panel_features": PANEL, "threshold": t_youden},
            "/tmp/frozen_internal.joblib")

# ---------- Figure 3: internal ROC ----------
fig, ax = plt.subplots(figsize=(5.6, 5.2))
for p, name, col, a in [(pt_full, "Full comparator (276 inputs)", VERM, auc_f),
                        (pt_panel, "16-feature panel", BLUE, auc_p)]:
    f, t_, _ = roc_curve(yt, p)
    ax.plot(f, t_, color=col, lw=2, label=f"{name}: {a:.3f}")
ax.plot([0, 1], [0, 1], "--", color="0.55", lw=1)
ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
ax.set_title("Held-out test set (fold 10) ROC curves")
ax.legend(loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig3_internal_roc.png"); plt.close(fig)

# ---------- Internal calibration plot (panel) ----------
eps = 1e-8
z = logit(np.clip(pt_panel, eps, 1 - eps))
Xc = np.column_stack([np.ones(len(z)), z])
b = np.array([0.0, 1.0])
for _ in range(200):
    mu = expit(Xc @ b); w = np.maximum(mu * (1 - mu), 1e-10)
    step = np.linalg.solve(Xc.T @ (Xc * w[:, None]), Xc.T @ (yt - mu)); b += step
    if np.max(np.abs(step)) < 1e-10: break
print(f"calibration slope {b[1]:.3f} intercept {b[0]:.3f} [ref 0.866 / -0.146]", flush=True)
bins = pd.qcut(pt_panel, q=10)
tab = pd.DataFrame({"y": yt, "p": pt_panel, "bin": bins}).groupby("bin", observed=True).agg(
    n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
fig, ax = plt.subplots(figsize=(5.2, 5.0))
ax.plot([0, 1], [0, 1], "--", color="0.55", label="Ideal")
ax.plot(tab.pred, tab.obs, "o-", color=BLUE, lw=2, ms=5,
        label=f"Panel 16 (slope {b[1]:.2f})")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed MI fraction")
ax.set_title("Held-out test calibration (no recalibration)")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "figS_internal_calibration.png"); plt.close(fig)

# ---------- Internal DCA ----------
def nb(y, p, t):
    h = p >= t
    return np.sum(h & (y == 1)) / len(y) - np.sum(h & (y == 0)) / len(y) * t / (1 - t)

ts = np.round(np.arange(0.05, 0.501, 0.01), 2)
prev = yt.mean()
fig, ax = plt.subplots(figsize=(6.2, 4.8))
ax.axhline(0, color="black", lw=1, label="Treat none")
ax.plot(ts, prev - (1 - prev) * ts / (1 - ts), "--", color="0.45", label="Treat all")
ax.plot(ts, [nb(yt, pt_panel, t) for t in ts], color=BLUE, lw=2, label="Panel 16")
ax.plot(ts, [nb(yt, pt_full, t) for t in ts], color=VERM, lw=2, label="Full 276-input")
ax.set_xlim(0.05, 0.50); ax.set_xlabel("Decision threshold"); ax.set_ylabel("Net benefit")
ax.set_title("Internal decision-curve analysis (held-out fold 10, prevalence 0.18)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "figS_internal_dca.png"); plt.close(fig)

ver = {"features": len(features), "eligible": len(elig), "lasso_survivors": len(surv),
       "elastic_net_nonzero": int(np.sum(np.abs(en.coef_[0]) > 0)),
       "youden_threshold": t_youden, "panel_auc": auc_p, "full_auc": auc_f,
       "calibration_slope": float(b[1]), "calibration_intercept": float(b[0]),
       "reference": {"panel_auc": 0.79245, "full_auc": 0.87118,
                     "threshold": 0.191, "slope": 0.866}}
(OUT / "verification.json").write_text(json.dumps(ver, indent=2))
print("DONE", json.dumps(ver, indent=None), flush=True)
