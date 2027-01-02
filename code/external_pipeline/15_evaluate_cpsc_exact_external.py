"""Comprehensive frozen external validation on exact CPSC-Extra features.

No imputer, scaler, feature selection, coefficient, intercept, calibration map,
or operating threshold is fitted on CPSC-Extra. Calibration regressions are
assessment statistics only and are never used to alter predictions.
(Verbatim from the session that produced the external results.)
"""
from pathlib import Path
import argparse, json, math
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, roc_curve)

DEFAULT_FEATURES = "/home/user/ecg_reanalysis/outputs/cpsc_extra_exact_model_ready_features.csv"
DEFAULT_BUNDLE = "/home/user/ecg_reanalysis/outputs/frozen_internal_panel_family.joblib"
DEFAULT_PREFIX = "/home/user/ecg_reanalysis/outputs/cpsc_extra_exact_external"


def threshold_metrics(y, p, t):
    h = p >= t
    tp = int(np.sum(h & (y == 1))); fp = int(np.sum(h & (y == 0)))
    tn = int(np.sum(~h & (y == 0))); fn = int(np.sum(~h & (y == 1)))
    div = lambda a, b: float(a/b) if b else np.nan
    return {
        "sensitivity": div(tp, tp+fn), "specificity": div(tn, tn+fp),
        "ppv": div(tp, tp+fp), "npv": div(tn, tn+fn),
        "f1": div(2*tp, 2*tp+fp+fn), "accuracy": div(tp+tn, len(y)),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def net_benefit(y, p, t):
    h = p >= t
    n = len(y)
    return float(np.sum(h & (y == 1))/n - np.sum(h & (y == 0))/n * t/(1-t))


def calibration_assessment(y, p):
    """Joint logistic calibration intercept/slope and assessment diagnostics."""
    eps = 1e-8
    pp = np.clip(np.asarray(p, float), eps, 1-eps)
    z = logit(pp)
    X = np.column_stack([np.ones(len(y)), z])
    b = np.array([0.0, 1.0])
    for _ in range(100):
        mu = expit(X @ b)
        w = np.maximum(mu*(1-mu), 1e-10)
        info = X.T @ (X*w[:, None])
        score = X.T @ (y-mu)
        try: step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError: step = np.linalg.pinv(info) @ score
        b += step
        if np.max(np.abs(step)) < 1e-10: break
    mu = expit(X @ b); w = np.maximum(mu*(1-mu), 1e-10)
    cov = np.linalg.pinv(X.T @ (X*w[:, None]))
    se = np.sqrt(np.maximum(np.diag(cov), 0))

    # Calibration-in-the-large: slope fixed at one, intercept estimated as an
    # assessment statistic (not used to recalibrate predictions).
    a = 0.0
    for _ in range(100):
        mu0 = expit(z+a)
        score = np.sum(y-mu0)
        info0 = np.sum(np.maximum(mu0*(1-mu0), 1e-10))
        step = score/info0
        a += step
        if abs(step) < 1e-12: break
    se_a = 1/math.sqrt(max(info0, 1e-12))

    # Quantile-bin ECE and maximum calibration error.
    q = min(10, len(np.unique(pp)))
    try: bins = pd.qcut(pp, q=q, duplicates="drop")
    except Exception: bins = pd.cut(pp, bins=q, include_lowest=True)
    tab = pd.DataFrame({"y": y, "p": pp, "bin": bins}).groupby(
        "bin", observed=True).agg(n=("y", "size"), observed=("y", "mean"),
                                  predicted=("p", "mean")).reset_index(drop=True)
    gaps = np.abs(tab.observed-tab.predicted)
    ece = float(np.sum(tab.n/len(y)*gaps))
    mce = float(gaps.max())
    return {
        "calibration_intercept_joint": float(b[0]),
        "calibration_intercept_joint_ci_low": float(b[0]-1.96*se[0]),
        "calibration_intercept_joint_ci_high": float(b[0]+1.96*se[0]),
        "calibration_slope": float(b[1]),
        "calibration_slope_ci_low": float(b[1]-1.96*se[1]),
        "calibration_slope_ci_high": float(b[1]+1.96*se[1]),
        "calibration_in_large": float(a),
        "calibration_in_large_ci_low": float(a-1.96*se_a),
        "calibration_in_large_ci_high": float(a+1.96*se_a),
        "ece_10_quantile_bins": ece, "mce_10_quantile_bins": mce,
        "mean_predicted_probability": float(pp.mean()),
        "observed_prevalence": float(np.mean(y)),
        "calibration_note": "assessment_only_no_external_recalibration",
    }, tab


def bootstrap_cohort(y, predictions, thresholds, n_boot, seed):
    names = list(predictions)
    rng = np.random.default_rng(seed)
    discr = {n: {m: np.full(n_boot, np.nan) for m in
                    ["auc", "average_precision", "brier"]} for n in names}
    opm = ["sensitivity", "specificity", "ppv", "npv", "f1", "accuracy"]
    operating = {n: {m: np.full(n_boot, np.nan) for m in opm} for n in names}
    selected_nb = {n: {t: np.full(n_boot, np.nan) for t in (0.05,0.10,0.20,0.30,0.40)}
                   for n in names}
    n = len(y)
    for b in range(n_boot):
        ix = rng.integers(0, n, n)
        yy = y[ix]
        if np.unique(yy).size < 2: continue
        for name in names:
            pp = predictions[name][ix]
            discr[name]["auc"][b] = roc_auc_score(yy, pp)
            discr[name]["average_precision"][b] = average_precision_score(yy, pp)
            discr[name]["brier"][b] = brier_score_loss(yy, pp)
            tm = threshold_metrics(yy, pp, thresholds[name])
            for m in opm: operating[name][m][b] = tm[m]
            for t in selected_nb[name]: selected_nb[name][t][b] = net_benefit(yy, pp, t)
    return discr, operating, selected_nb


def ci(a):
    return tuple(float(x) for x in np.nanpercentile(a, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feature_csv", nargs="?", default=DEFAULT_FEATURES)
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE)
    ap.add_argument("--output-prefix", default=DEFAULT_PREFIX)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260824)
    args = ap.parse_args()

    df = pd.read_csv(args.feature_csv, low_memory=False)
    bundle = joblib.load(args.bundle)
    features = bundle["eligible_features"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} frozen eligible features: {missing[:20]}")
    if not df["source"].eq("CPSC-extra").all():
        raise ValueError("Primary file must contain CPSC-extra records only")

    # Frozen PTB-XL preprocessing and prediction only.
    Xi = bundle["imputer"].transform(df[features])
    Xs = bundle["scaler"].transform(Xi)
    predictions = {}
    thresholds = {}
    origins = {}
    n_features = {}
    for name, spec in bundle["models"].items():
        predictions[name] = spec["model"].predict_proba(Xs[:, spec["indices"]])[:, 1]
        thresholds[name] = float(spec["threshold"])
        origins[name] = spec["origin"]
        n_features[name] = len(spec["features"])

    pred_cols = ["record_id", "source", "mi_label", "mi_subtype", "dx_codes"]
    pred_df = df[[c for c in pred_cols if c in df.columns]].copy()
    for name, p in predictions.items(): pred_df[f"probability_{name}"] = p
    pred_df.to_csv(args.output_prefix+"_predictions.csv", index=False)

    # Subgroup comparisons exclude the other MI subtype rather than treating it
    # as a control. The 'acute-pattern' label is a database-code pattern, not a
    # clinically adjudicated acute infarction outcome.
    cohorts = {
        "all_MI_vs_same_source_controls": np.ones(len(df), dtype=bool),
        "generic_or_anterior_pattern_vs_controls": df.mi_subtype.isin(["acute_pattern", "control"]).to_numpy(),
        "old_MI_pattern_vs_controls": df.mi_subtype.isin(["old_MI", "control"]).to_numpy(),
    }

    perf_rows=[]; op_rows=[]; cal_rows=[]; cal_bins=[]; contrast_rows=[]; nb_rows=[]; nb_summary=[]
    for ci_cohort, (cohort, mask) in enumerate(cohorts.items()):
        part = df.loc[mask].reset_index(drop=True)
        y = part.mi_label.astype(int).to_numpy()
        pp = {name: p[mask] for name,p in predictions.items()}
        if len(np.unique(y)) < 2: continue
        discr_boot, op_boot, nb_boot = bootstrap_cohort(
            y, pp, thresholds, args.bootstrap, args.seed + 1000*ci_cohort)

        for name,p in pp.items():
            auc=roc_auc_score(y,p); aps=average_precision_score(y,p); br=brier_score_loss(y,p)
            estimates={"auc":auc,"average_precision":aps,"brier":br}
            row={"cohort":cohort,"model":name,"origin":origins[name],
                 "n_features":n_features[name],"n":len(y),"mi":int(y.sum()),
                 "controls":int(len(y)-y.sum())}
            for metric,value in estimates.items():
                lo,hi=ci(discr_boot[name][metric]);row[metric]=value
                row[metric+"_ci_low"]=lo;row[metric+"_ci_high"]=hi
            perf_rows.append(row)

            tm=threshold_metrics(y,p,thresholds[name])
            orow={"cohort":cohort,"model":name,"origin":origins[name],
                  "n_features":n_features[name],"n":len(y),"mi":int(y.sum()),
                  "threshold_source":"locked_PTBXL_fold9_Youden",
                  "threshold":thresholds[name],**tm}
            for metric in ["sensitivity","specificity","ppv","npv","f1","accuracy"]:
                lo,hi=ci(op_boot[name][metric]);orow[metric+"_ci_low"]=lo;orow[metric+"_ci_high"]=hi
            op_rows.append(orow)

            cal, bins=calibration_assessment(y,p)
            cal_rows.append({"cohort":cohort,"model":name,"origin":origins[name],
                             "n":len(y),"mi":int(y.sum()),"brier":br,
                             "brier_ci_low":row["brier_ci_low"],
                             "brier_ci_high":row["brier_ci_high"],**cal})
            bins.insert(0,"model",name);bins.insert(0,"cohort",cohort)
            bins.insert(2,"bin_number",np.arange(1,len(bins)+1));cal_bins.append(bins)

            # Decision-curve values. Primary same-source cohort gets full 0.01-
            # 0.50 curves; all cohorts get selected clinically interpretable points.
            if cohort == "all_MI_vs_same_source_controls":
                for t in np.round(np.arange(.01,.501,.01),2):
                    nb=net_benefit(y,p,float(t)); prev=float(y.mean())
                    nb_all=prev-(1-prev)*t/(1-t)
                    nb_rows.append({"cohort":cohort,"model":name,"threshold":t,
                                    "net_benefit_model":nb,"net_benefit_treat_all":nb_all,
                                    "net_benefit_treat_none":0.0,
                                    "increment_vs_treat_all":nb-nb_all,
                                    "increment_vs_treat_none":nb})
            for t in (0.05,0.10,0.20,0.30,0.40):
                nb=net_benefit(y,p,t);lo,hi=ci(nb_boot[name][t]);prev=float(y.mean())
                nb_all=prev-(1-prev)*t/(1-t)
                nb_summary.append({"cohort":cohort,"model":name,"threshold":t,
                                   "net_benefit_model":nb,"ci_low":lo,"ci_high":hi,
                                   "net_benefit_treat_all":nb_all,
                                   "increment_vs_treat_all":nb-nb_all,
                                   "increment_vs_treat_none":nb})

        # Paired AUC contrasts, always full comparator minus each compact panel.
        full=pp["full_276_input"];full_boot=discr_boot["full_276_input"]["auc"]
        for name,p in pp.items():
            if name=="full_276_input": continue
            d=full_boot-discr_boot[name]["auc"];lo,hi=ci(d)
            pval=2*min((np.sum(d<=0)+1)/(len(d)+1),(np.sum(d>=0)+1)/(len(d)+1))
            contrast_rows.append({"cohort":cohort,"contrast":f"full_276_input_minus_{name}",
                                  "panel_origin":origins[name],
                                  "auc_difference":roc_auc_score(y,full)-roc_auc_score(y,p),
                                  "ci_low":lo,"ci_high":hi,"bootstrap_p":min(1.0,pval),
                                  "bootstrap_replicates":args.bootstrap})

    pd.DataFrame(perf_rows).to_csv(args.output_prefix+"_performance.csv",index=False)
    pd.DataFrame(op_rows).to_csv(args.output_prefix+"_locked_threshold_performance.csv",index=False)
    pd.DataFrame(cal_rows).to_csv(args.output_prefix+"_calibration.csv",index=False)
    pd.concat(cal_bins,ignore_index=True).to_csv(args.output_prefix+"_calibration_bins.csv",index=False)
    pd.DataFrame(contrast_rows).to_csv(args.output_prefix+"_auc_contrasts.csv",index=False)
    pd.DataFrame(nb_rows).to_csv(args.output_prefix+"_decision_curve.csv",index=False)
    pd.DataFrame(nb_summary).to_csv(args.output_prefix+"_decision_curve_summary.csv",index=False)

    # External feature transport audit in frozen training-SD units, before
    # imputation and after frozen imputation/scaling.
    miss_rate=df[features].isna().mean().to_numpy()
    shift=pd.DataFrame({"feature":features,"external_missing_fraction":miss_rate,
                        "external_mean_frozen_z":np.mean(Xs,axis=0),
                        "external_sd_frozen_z":np.std(Xs,axis=0),
                        "external_median_frozen_z":np.median(Xs,axis=0)})
    shift["absolute_mean_shift_SD"]=shift.external_mean_frozen_z.abs()
    shift.sort_values("absolute_mean_shift_SD",ascending=False).to_csv(
        args.output_prefix+"_feature_transport_audit.csv",index=False)

    audit={"feature_csv":args.feature_csv,"frozen_bundle":args.bundle,
           "n_records":len(df),"mi":int(df.mi_label.sum()),
           "controls":int((df.mi_label==0).sum()),
           "subtype_counts":df.mi_subtype.value_counts(dropna=False).to_dict(),
           "models":{n:{"origin":origins[n],"n_features":n_features[n],
                        "locked_threshold":thresholds[n]} for n in predictions},
           "bootstrap_replicates":args.bootstrap,
           "external_refitting":False,"external_recalibration":False,
           "calibration_models_are_assessment_only":True,
           "primary_design":"CPSC-extra MI-code records versus CPSC-extra controls",
           "subgroup_caution":"acute_pattern means generic/anterior MI database-code pattern, not adjudicated acute MI",
           "panel_scope_limitation":(
               "panel_16 and full_276_input are exact reported frozen models. "
               "panel_20/25/50 are prespecified PTB-XL-only reconstructed "
               "16-core plus frozen-lasso-ranked sensitivity panels because exact "
               "original lists/coefficients were absent from supplied artifacts."
           )}
    Path(args.output_prefix+"_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(pd.DataFrame(perf_rows).to_string(index=False))
    print("\nLocked thresholds:\n",pd.DataFrame(op_rows).to_string(index=False))


if __name__=="__main__": main()
