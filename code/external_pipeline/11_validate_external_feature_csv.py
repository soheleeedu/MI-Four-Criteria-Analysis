"""Frozen external validation for an external extracted-feature CSV.

Required columns:
  record_id, source, mi_label, plus all 531 eligible feature columns.
Optional columns:
  mi_subtype (acute_pattern/old_mi)

The feature CSV must have been produced by the exact training feature extractor.
No model refitting, feature reselection, scaler refitting, or recalibration occurs here.
(Verbatim from the session that produced the external results.)
"""
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def bootstrap(y, panel, full, n_boot=10000, seed=20260824):
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, 3))
    n = len(y)
    for b in range(n_boot):
        ix = rng.integers(0, n, n)
        yy = y[ix]
        if np.unique(yy).size < 2:
            out[b] = np.nan
            continue
        ap = roc_auc_score(yy, panel[ix])
        af = roc_auc_score(yy, full[ix])
        out[b] = ap, af, af-ap
    return out


def evaluate(df, bundle, cohort_name, n_boot):
    y = df["mi_label"].astype(int).to_numpy()
    eligible = bundle["elig"]
    missing = [c for c in eligible if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} eligible features; first missing: {missing[:10]}")
    X = df[eligible]
    Xi = bundle["imp"].transform(X)
    Xs = bundle["sc"].transform(Xi)
    p_panel = bundle["panel"].predict_proba(Xs[:, bundle["pidx"]])[:, 1]
    p_full = bundle["full"].predict_proba(Xs[:, bundle["idx"]])[:, 1]
    boot = bootstrap(y, p_panel, p_full, n_boot=n_boot)
    rows = []
    for name, pred, col in [("panel_16", p_panel, 0), ("full_276_input", p_full, 1)]:
        lo, hi = np.nanpercentile(boot[:, col], [2.5, 97.5])
        rows.append({"cohort": cohort_name, "model": name, "n": len(y), "mi": int(y.sum()),
                     "auc": roc_auc_score(y, pred), "auc_ci_low": lo, "auc_ci_high": hi,
                     "average_precision": average_precision_score(y, pred),
                     "brier": brier_score_loss(y, pred)})
    d = boot[:, 2]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    p = 2 * min((np.sum(d <= 0)+1)/(n_boot+1), (np.sum(d >= 0)+1)/(n_boot+1))
    diff = {"cohort": cohort_name, "contrast": "full_minus_panel", "difference":
            roc_auc_score(y, p_full)-roc_auc_score(y, p_panel), "ci_low": lo,
            "ci_high": hi, "p": min(1, p), "bootstrap_replicates": n_boot}
    pred_df = df[["record_id", "source", "mi_label"]].copy()
    pred_df["panel_probability"] = p_panel
    pred_df["full_probability"] = p_full
    return rows, diff, pred_df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("feature_csv")
    p.add_argument("--model-bundle", default="/home/user/ecg_reanalysis/outputs/frozen_internal_models.joblib")
    p.add_argument("--output-prefix", default="/home/user/ecg_reanalysis/outputs/external_frozen")
    p.add_argument("--bootstrap", type=int, default=10000)
    args = p.parse_args()
    df = pd.read_csv(args.feature_csv)
    bundle = joblib.load(args.model_bundle)
    all_rows, all_diffs, all_preds = [], [], []

    # Primary: same-source CPSC-extra.
    primary = df[df["source"].eq("CPSC-extra")].copy()
    rows, diff, preds = evaluate(primary, bundle, "CPSC-extra_same_source", args.bootstrap)
    all_rows += rows; all_diffs.append(diff); all_preds.append(preds)

    # Secondary pooled and source-stratified analyses.
    if len(df) != len(primary):
        rows, diff, preds = evaluate(df, bundle, "all_external_sources", args.bootstrap)
        all_rows += rows; all_diffs.append(diff); all_preds.append(preds)
    for source, part in df.groupby("source"):
        if source == "CPSC-extra" or part["mi_label"].nunique() < 2:
            continue
        rows, diff, preds = evaluate(part, bundle, f"source_{source}", args.bootstrap)
        all_rows += rows; all_diffs.append(diff); all_preds.append(preds)

    pd.DataFrame(all_rows).to_csv(args.output_prefix + "_performance.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(args.output_prefix + "_contrasts.csv", index=False)
    pd.concat(all_preds, ignore_index=True).to_csv(args.output_prefix + "_predictions.csv", index=False)
    print(pd.DataFrame(all_rows).to_string(index=False))
    print(pd.DataFrame(all_diffs).to_string(index=False))


if __name__ == "__main__":
    main()
