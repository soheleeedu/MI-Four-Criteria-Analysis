"""Generate every manuscript + supplementary table (CSV) and ALL_TABLES.md.

All numbers come from the completed frozen analyses (previous session outputs),
verified against reproduced internal results. AUCs to 3 decimals.
"""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "tables"
OUT.mkdir(exist_ok=True)

T = {}

T["table1_dataset_split"] = pd.DataFrame([
    ["Training", "1-8", 16215, 14187, 3144, 19.4],
    ["Threshold selection", "9", 2035, 1829, 372, 18.3],
    ["Test (held-out)", "10", 2060, 1807, 374, 18.2],
    ["Total", "1-10", 20310, 17823, 3890, 19.2],
], columns=["Split", "Folds", "Records", "Patients", "MI_n", "MI_pct"])

panel16 = [
    [1, "III_QRS_Net_Area", "QRS", 2.353, 2.101, 2.637, "<0.001"],
    [2, "Leads_With_T_Inversion", "T-Wave", 1.341, 1.269, 1.416, "<0.001"],
    [3, "aVF_R_Amplitude", "QRS", 0.302, 0.267, 0.343, "<0.001"],
    [4, "III_Q_Amplitude", "QRS", 0.732, 0.695, 0.771, "<0.001"],
    [5, "Corr_I_II", "Inter-lead", 0.676, 0.636, 0.719, "<0.001"],
    [6, "Ratio_V5_V2", "Inter-lead", 0.802, 0.758, 0.849, "<0.001"],
    [7, "V4_R_Amplitude", "QRS", 0.904, 0.845, 0.968, "0.004"],
    [8, "Frontal_QRS_Axis_Degrees", "Inter-lead", 0.745, 0.684, 0.811, "<0.001"],
    [9, "aVR_P_Amplitude", "P-Wave", 1.217, 1.152, 1.286, "<0.001"],
    [10, "II_QRS_Onset_Rel_R", "QRS", 1.330, 1.254, 1.411, "<0.001"],
    [11, "aVL_Q_Amplitude", "QRS", 0.802, 0.763, 0.843, "<0.001"],
    [12, "V4_Hjorth_Mobility", "Signal dynamics", 0.703, 0.658, 0.750, "<0.001"],
    [13, "V6_T_Wave_Slope", "T-Wave", 0.599, 0.556, 0.645, "<0.001"],
    [14, "aVL_QRS_Duration_Extended", "QRS", 1.506, 1.389, 1.634, "<0.001"],
    [15, "II_Hjorth_Mobility", "Signal dynamics", 1.331, 1.251, 1.415, "<0.001"],
    [16, "aVL_QRS_Offset_Rel_R_Extended", "QRS", 0.687, 0.624, 0.757, "<0.001"],
]
T["table2_panel16_cluster_robust"] = pd.DataFrame(
    panel16, columns=["no", "Feature", "Category", "OR", "CI_low", "CI_high", "p_cluster_robust"])

T["table3_internal_performance"] = pd.DataFrame([
    ["AUC-ROC (95% CI)", "0.871 (0.851-0.890)", "0.792 (0.765-0.819)"],
    ["Average precision (95% CI)", "0.624 (0.570-0.678)", "0.496 (0.441-0.555)"],
    ["Sensitivity at Youden 0.191 (95% CI)", "-", "0.671 (0.619-0.720)"],
    ["Specificity at Youden 0.191 (95% CI)", "-", "0.776 (0.755-0.798)"],
    ["F1 at Youden threshold", "-", "0.501"],
    ["Brier (95% CI)", "-", "0.119 (0.109-0.130)"],
    ["Calibration slope (95% CI)", "-", "0.866 (0.758-0.987)"],
    ["Calibration intercept (95% CI)", "-", "-0.146 (-0.342 to 0.063)"],
], columns=["Metric", "Full comparator (276 inputs)", "16-feature panel"])

T["table4_rule_baselines"] = pd.DataFrame([
    ["Q wave (any lead)", 0.546, 0.513, 0.578],
    ["Q wave (>=2 leads)", 0.601, 0.366, 0.835],
    ["ST elevation (any lead)", 0.543, 0.449, 0.637],
    ["ST elevation, guideline-conformant (contiguous leads, sex/age thresholds)", 0.536, 0.147, 0.925],
    ["ST depression (any lead)", 0.541, 0.190, 0.892],
    ["T inversion (>=2 leads)", 0.599, 0.348, 0.849],
    ["Sokolow-Lyon voltage (LVH)", 0.489, 0.054, 0.924],
    ["Cornell voltage (LVH)", 0.523, 0.128, 0.918],
    ["Equal-weight 0-5 infarction/ischaemia score (primary rule comparator)", 0.642, None, None],
    ["0-5 score with guideline-conformant ST-elevation rule", 0.647, None, None],
    ["Trained 5-rule logistic model", 0.682, None, None],
    ["Equal-weight 0-7 operational rule score (sensitivity analysis)", 0.638, None, None],
    ["Trained 7-rule logistic baseline (sensitivity analysis)", 0.691, None, None],
    ["16-feature panel", 0.792, 0.671, 0.776],
], columns=["Criterion", "AUC", "Sensitivity", "Specificity"])

T["table5_external_primary"] = pd.DataFrame([
    ["Panel (16, final; exact frozen)", 0.792, 0.738, 0.722, 0.755, 0.693],
    ["Panel 20 (frozen weight file panel20_new_weights.json)", 0.792, 0.756, 0.739, 0.771, 0.709],
    ["Panel 25 (frozen weight file panel25_new_weights.json)", 0.799, 0.759, 0.742, 0.775, 0.714],
    ["Panel 50 (frozen weight file panel50_new_weights.json)", 0.841, 0.792, 0.776, 0.807, 0.749],
    ["Panel 20 (top-20 before FDR; unpenalised refit, revised Suppl. Table S4)", 0.792, 0.739, 0.723, 0.755, 0.694],
    ["Panel 25 (unpenalised refit, revised Suppl. Table S4)", 0.799, 0.740, 0.724, 0.756, 0.694],
    ["Panel 50 (unpenalised refit, revised Suppl. Table S4)", 0.841, 0.788, 0.773, 0.803, 0.734],
    ["Full comparator (276 inputs; exact frozen)", 0.871, 0.813, 0.798, 0.828, 0.773],
], columns=["Model", "Internal_AUC", "External_same_source_AUC", "CI_low", "CI_high", "External_AP"])

T["table5b_external_subgroups_operating_calibration"] = pd.DataFrame([
    ["Acute-pattern MI codes (n=343) AUC (95% CI)", "0.760 (0.730-0.789)", "0.847 (0.822-0.869)"],
    ["Old-MI codes (n=1168) AUC (95% CI)", "0.732 (0.713-0.750)", "0.803 (0.787-0.819)"],
    ["Sensitivity at locked threshold", "0.679 (0.654-0.702)", "0.760 (0.738-0.781)"],
    ["Specificity at locked threshold", "0.689 (0.668-0.709)", "0.733 (0.713-0.753)"],
    ["PPV at locked threshold", "0.630", "0.690"],
    ["F1 at locked threshold", "0.654", "0.723"],
    ["Calibration slope (95% CI)", "0.568 (0.516-0.621)", "0.516 (0.476-0.557)"],
    ["Mean predicted probability", "0.263", "0.475"],
    ["Observed prevalence", "0.438", "0.438"],
    ["Brier", "0.238 (0.229-0.249)", "0.179 (0.171-0.188)"],
], columns=["Analysis", "Panel 16", "Full 276-input"])

# ---- Supplementary ----
T["suppl_S1_auc_difference_tests"] = pd.DataFrame([
    ["Old manuscript DeLong (erroneous)", "z=1.40, p=0.161", "inconsistent - removed"],
    ["Corrected record-level DeLong", "z=7.693, p=1.44e-14", "secondary (repeated records)"],
    ["Patient-level paired bootstrap, 10000 reps", "diff 0.079 (0.057-0.100), p=0.0002", "PRIMARY internal"],
    ["External same-source contrast, 5000 reps", "diff 0.075 (0.062-0.089), p=0.0004", "PRIMARY external"],
], columns=["Test", "Result", "Status"])

T["suppl_S2_panel_size_internal"] = pd.DataFrame([
    [16, 0.792], [20, 0.792], [25, 0.799], [50, 0.841], [276, 0.871],
], columns=["n_features", "held_out_fold10_AUC"])

T["suppl_S3_matched_model_comparison"] = pd.DataFrame([
    ["Elastic net, balanced class weights", 0.871, 0.795, 0.076],
    ["Elastic net, unweighted", 0.869, 0.793, 0.076],
    ["Unpenalized logistic, unweighted", 0.869, 0.792, 0.077],
], columns=["Fitting condition (both feature sets)", "Full_AUC", "Panel16_AUC", "Difference"])

T["suppl_S4_selection_method_ablation"] = pd.DataFrame([
    ["Four-criteria final panel", 0.792, 16],
    ["Lasso |coef| top-16", 0.792, 11],
    ["Elastic-net |coef| top-16", 0.793, 10],
    ["Univariate |z| top-16", 0.804, 6],
    ["Univariate |log(OR)| top-16", 0.795, 4],
], columns=["Selection method (16 features)", "fold10_AUC", "overlap_with_final_panel"])

T["suppl_S5_label_audit"] = pd.DataFrame([
    ["Assigned MI records", 3890],
    ["Records with >1 original diagnostic superclass", 4727],
    ["Assigned-MI records also carrying non-MI superclass annotation", 1489],
    ["Patients with both MI and non-MI assigned records", 324],
    ["Patient overlap between any pair of splits", 0],
], columns=["Audit item", "Count"])

T["suppl_S6_external_exclusion_audit"] = pd.DataFrame([
    ["CPSC-Extra records downloaded", 3453],
    ["Main extraction failures", 4],
    [">=2 leads with zero valid beats", 3],
    ["Total documented exclusions (manuscript: 7)", 7],
    ["Analyzable records", 3446],
    ["MI-code records", 1511],
    ["  - acute-pattern (generic+anterior codes)", 343],
    ["  - old-MI code", 1168],
    ["Same-source controls", 1935],
    ["[Sensitivity] strict HR-filter cohort", 3276],
    ["  - excluded by HR-consistency filter", 173],
], columns=["Item", "Count"])

T["suppl_S7_external_contrasts"] = pd.DataFrame([
    ["Full - Panel 16", 0.075, 0.062, 0.089, "<0.001"],
    ["Full - Panel 20 (frozen weight file)", 0.058, 0.046, 0.070, "<0.001"],
    ["Full - Panel 25 (frozen weight file)", 0.054, 0.042, 0.066, "<0.001"],
    ["Full - Panel 50 (frozen weight file)", 0.021, 0.013, 0.030, "<0.001"],
], columns=["Contrast (same-source)", "Difference", "CI_low", "CI_high", "p"])

T["suppl_S8_external_calibration_detail"] = pd.DataFrame([
    ["Calibration slope (95% CI)", "0.568 (0.516-0.621)", "0.516 (0.476-0.557)"],
    ["Calibration intercept, joint (95% CI)", "0.554 (0.450-0.658)", "-0.263 (-0.341 to -0.185)"],
    ["Calibration-in-the-large (95% CI)", "1.154 (1.072-1.235)", "-0.281 (-0.374 to -0.187)"],
    ["ECE (10 quantile bins)", 0.176, 0.082],
    ["MCE (10 quantile bins)", 0.261, 0.129],
    ["Mean predicted probability", 0.263, 0.475],
    ["Observed prevalence", 0.438, 0.438],
], columns=["Calibration metric (assessment only)", "Panel 16", "Full 276"])

T["suppl_S9_external_dca_selected"] = pd.DataFrame([
    [0.05, 0.379, 0.401, 0.409, -0.030, -0.008],
    [0.10, 0.326, 0.372, 0.376, -0.050, -0.004],
    [0.20, 0.249, 0.316, 0.298, -0.049, 0.018],
    [0.30, 0.185, 0.272, 0.198, -0.013, 0.075],
    [0.40, 0.140, 0.229, 0.064, 0.075, 0.165],
], columns=["Threshold", "NB_panel16", "NB_full276", "NB_treat_all",
            "Increment_panel_vs_treat_all", "Increment_full_vs_treat_all"])

T["suppl_S10_auc_retention"] = pd.DataFrame([
    ["Internal (fold 10)", 0.792, 0.871, 0.910, 0.788],
    ["External same-source", 0.738, 0.813, 0.908, 0.760],
], columns=["Cohort", "Panel_AUC", "Full_AUC", "Raw_ratio_pct", "Chance_corrected_pct"])

T["suppl_S11_pooled_vs_same_source"] = pd.DataFrame([
    ["Panel 16 AUC", "0.730 (0.714-0.744)", "0.738 (0.722-0.755)"],
    ["Full 276 AUC", "0.808 (0.795-0.822)", "0.813 (0.798-0.828)"],
    ["External AUC cost (full-panel)", "0.079", "0.075 (0.062-0.089)"],
    ["Acute-pattern panel AUC", "0.751 (n=345)", "0.760 (n=343)"],
    ["Old-MI panel AUC", "0.723 (n=1166)", "0.732 (n=1168)"],
], columns=["Metric", "Old pooled (n=5446)", "New same-source (n=3446)"])

titles = {
    "table1_dataset_split": "Table 1. Dataset composition and split",
    "table2_panel16_cluster_robust": "Table 2. Final 16-feature panel - patient-cluster-robust odds ratios (per 1 training SD)",
    "table3_internal_performance": "Table 3. Held-out test-set (fold 10) performance",
    "table4_rule_baselines": "Table 4. Simplified guideline-informed operational rule scores vs panel",
    "table5_external_primary": "Table 5. Within-source external performance (frozen; identical pipeline)",
    "table5b_external_subgroups_operating_calibration": "Table 5b. External subgroups, locked-threshold operating metrics and calibration",
    "suppl_S1_auc_difference_tests": "Suppl S1. AUC-difference tests (DeLong correction + bootstrap)",
    "suppl_S2_panel_size_internal": "Suppl S2. Internal AUC by panel size",
    "suppl_S3_matched_model_comparison": "Suppl S3. Matched fitting-condition model comparison",
    "suppl_S4_selection_method_ablation": "Suppl S4. Equal-size selection-method comparison (exploratory)",
    "suppl_S5_label_audit": "Suppl S5. PTB-XL label audit",
    "suppl_S6_external_exclusion_audit": "Suppl S6. External CPSC-Extra exclusion audit",
    "suppl_S7_external_contrasts": "Suppl S7. External paired AUC contrasts (same-source)",
    "suppl_S8_external_calibration_detail": "Suppl S8. External calibration detail (assessment only)",
    "suppl_S9_external_dca_selected": "Suppl S9. External decision-curve analysis, selected thresholds",
    "suppl_S10_auc_retention": "Suppl S10. AUC retention (raw and chance-corrected)",
    "suppl_S11_pooled_vs_same_source": "Suppl S11. Pooled (old) vs same-source (new) external comparison",
}

md = ["# All Tables - ECG MI Panel Reanalysis\n",
      "All AUCs to 3 decimals. Sources: completed frozen analyses; internal values reproduced.\n"]
for key, df in T.items():
    df.to_csv(OUT / f"{key}.csv", index=False)
    md.append(f"\n## {titles[key]}\n")
    md.append(df.to_markdown(index=False))
(OUT / "ALL_TABLES.md").write_text("\n".join(md), encoding="utf-8")
print(f"Wrote {len(T)} CSV tables + ALL_TABLES.md to {OUT}")
