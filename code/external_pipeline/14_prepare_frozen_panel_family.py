"""Freeze the internally developed model family before external evaluation.

The exact reported 16-feature panel and 276-input comparator are loaded without
refitting from frozen_internal_models.joblib. The supplied artifacts do not
contain the reported 20/25/50 feature lists or coefficients, so transparent
secondary sensitivity panels are constructed *only from PTB-XL folds 1--8*:
the exact 16-feature core is extended to k features with the remaining
lasso-surviving variables in descending absolute frozen-lasso coefficient
order. Unpenalized logistic models are then fitted on folds 1--8. All operating
thresholds are chosen on PTB-XL fold 9. No external labels or features are read.
(Verbatim from the session that produced the external results.)
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, roc_curve)

MODEL_CSV = "/tmp/model.csv"
BASE_BUNDLE = "/home/user/ecg_reanalysis/outputs/frozen_internal_models.joblib"
OUT_BUNDLE = "/home/user/ecg_reanalysis/outputs/frozen_internal_panel_family.joblib"
OUT_MANIFEST = "/home/user/ecg_reanalysis/outputs/frozen_internal_panel_family_manifest.csv"
OUT_PERF = "/home/user/ecg_reanalysis/outputs/frozen_internal_panel_family_performance.csv"
OUT_JSON = "/home/user/ecg_reanalysis/outputs/frozen_internal_panel_family_audit.json"


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    finite = np.isfinite(thr)
    j = np.where(finite, tpr - fpr, -np.inf)
    return float(thr[int(np.argmax(j))])


def metric_row(name, part, y, p, threshold, origin, n_features):
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1))); fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0))); fp = int(np.sum(pred & (y == 0)))
    return {
        "model": name, "split": part, "origin": origin,
        "n_features": n_features, "n": len(y), "mi": int(y.sum()),
        "auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "locked_fold9_youden_threshold": threshold,
        "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
    }


def main():
    if not Path(MODEL_CSV).exists():
        raise FileNotFoundError(f"Run 00_download_sources.py first: {MODEL_CSV}")
    base = joblib.load(BASE_BUNDLE)
    df = pd.read_csv(MODEL_CSV, low_memory=False)
    tr = df.strat_fold <= 8
    va = df.strat_fold == 9
    te = df.strat_fold == 10
    ytr = df.loc[tr, "Disease_MI"].astype(int).to_numpy()
    yv = df.loc[va, "Disease_MI"].astype(int).to_numpy()
    yt = df.loc[te, "Disease_MI"].astype(int).to_numpy()

    # Reuse the already-frozen PTB-XL imputer/scaler; do not refit them.
    Xtr = base["sc"].transform(base["imp"].transform(df.loc[tr, base["elig"]]))
    Xv = base["sc"].transform(base["imp"].transform(df.loc[va, base["elig"]]))
    Xt = base["sc"].transform(base["imp"].transform(df.loc[te, base["elig"]]))

    exact16 = list(base["panel_features"])
    survivor_indices = np.asarray(base["idx"], dtype=int)
    survivor_features = [base["elig"][i] for i in survivor_indices]
    survivor_lasso_coef = np.asarray(base["lasso"].coef_[0])[survivor_indices]
    ranked_remaining = [
        f for _, f in sorted(zip(-np.abs(survivor_lasso_coef), survivor_features))
        if f not in exact16
    ]

    family = {}
    family["panel_16"] = {
        "model": base["panel"],
        "features": exact16,
        "indices": np.asarray(base["pidx"], dtype=int),
        "origin": "exact_reported_frozen_panel",
    }
    for k in (20, 25, 50):
        features = exact16 + ranked_remaining[:k-len(exact16)]
        indices = np.asarray([base["elig"].index(f) for f in features], dtype=int)
        model = LogisticRegression(
            penalty=None, solver="lbfgs", max_iter=5000, tol=1e-10
        ).fit(Xtr[:, indices], ytr)
        family[f"panel_{k}"] = {
            "model": model, "features": features, "indices": indices,
            "origin": "secondary_PTBXL_16core_plus_frozen_lasso_rank",
        }
    family["full_276_input"] = {
        "model": base["full"],
        "features": list(base["surv"]),
        "indices": survivor_indices,
        "origin": "exact_reported_frozen_comparator",
    }

    rows = []
    manifest = []
    for name, spec in family.items():
        pv = spec["model"].predict_proba(Xv[:, spec["indices"]])[:, 1]
        pt = spec["model"].predict_proba(Xt[:, spec["indices"]])[:, 1]
        threshold = youden_threshold(yv, pv)
        spec["threshold"] = threshold
        rows.append(metric_row(name, "fold9_threshold_selection", yv, pv,
                               threshold, spec["origin"], len(spec["features"])))
        rows.append(metric_row(name, "fold10_held_out", yt, pt,
                               threshold, spec["origin"], len(spec["features"])))
        for rank, feat in enumerate(spec["features"], 1):
            manifest.append({
                "model": name, "origin": spec["origin"],
                "n_features": len(spec["features"]), "rank": rank,
                "feature": feat, "coefficient_per_training_SD":
                    float(spec["model"].coef_[0][rank-1]),
                "intercept": float(spec["model"].intercept_[0]),
                "locked_fold9_youden_threshold": threshold,
            })

    frozen = {
        "eligible_features": list(base["elig"]),
        "imputer": base["imp"], "scaler": base["sc"],
        "models": family,
        "construction_rule": (
            "Exact reported frozen 16-feature panel and 276-input comparator; "
            "secondary k=20/25/50 panels extend the exact 16-feature core using "
            "descending absolute frozen PTB-XL lasso coefficient among survivors."
        ),
        "external_data_used_for_construction": False,
        "training_folds": "PTB-XL strat_fold 1-8",
        "threshold_selection_fold": "PTB-XL strat_fold 9",
    }
    joblib.dump(frozen, OUT_BUNDLE)
    pd.DataFrame(manifest).to_csv(OUT_MANIFEST, index=False)
    pd.DataFrame(rows).to_csv(OUT_PERF, index=False)
    audit = {
        "bundle": OUT_BUNDLE,
        "model_names": list(family),
        "external_data_used": False,
        "exact_reported_models": ["panel_16", "full_276_input"],
        "secondary_reconstructed_models": ["panel_20", "panel_25", "panel_50"],
        "important_limitation": (
            "The supplied artifacts did not contain the exact originally reported "
            "20/25/50 feature lists or fitted coefficients. Their results must be "
            "labelled reconstructed PTB-XL-only sensitivity analyses, not exact "
            "reproductions of the originally reported panels."
        ),
    }
    Path(OUT_JSON).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print("Saved", OUT_BUNDLE)


if __name__ == "__main__":
    main()
