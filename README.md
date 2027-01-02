# PTB-XL ECG MI Panel — Complete Analysis & Model Deposit

Reproducible analysis pipeline, frozen model artifacts and per-record predictions for:

**"An Interpretable Multi-Lead ECG Feature Panel for Myocardial Infarction: Four-Criteria Selection, Held-Out Test Validation and Frozen Same-Source External Validation"**

All full-comparator and 16-feature panel values reported in the manuscript reproduce exactly from the artifacts in this repository.

---

## 1. Repository structure

```
├── code/
│   ├── 01_fit_internal_models_and_figures.py     # internal pipeline (filter → lasso → elastic net → panel → threshold → fold-10 eval)
│   ├── 00_make_all_tables.py                     # generates all manuscript/supplementary tables
│   ├── 00_make_static_figures.py
│   ├── 02_make_external_figures_from_predictions.py
│   ├── extraction_cells/                         # the fixed extractor (WFDB + NeuroKit2 v0.2.13) that produces the 20,310 × 545 feature file
│   ├── cell4x_*.py, run_external_on_colab.py     # notebook-style extractor variants (extraction lineage)
│   └── external_pipeline/                        # CPSC-Extra download → extraction → frozen evaluation (see its README; scripts 11–16 + code/README.md)
├── data/
│   ├── ECG_MODEL_ready_FINAL_with_StratFold_545features.csv.gz   # 20,310 records × 555 columns (545 features + 3 metadata + 7 label columns)
│   ├── ptbxl_database.csv                        # official PTB-XL metadata (21,799 × 28)
│   └── scp_statements.csv                        # official SCP statement table (71 × 13)
├── tables/                                       # Tables 1–7 + supplementary S1–S11 as CSV, incl. table7_model_specification.csv (= complete panel specification) and criterion_scores_276.csv
├── Supplement_Check_Report.md                    # verification report of the supplementary tables
├── figures/                                      # eleven final figures (main Figures 1-6 + Supplementary S1-S3a/b)
└── frozen_artifacts/
    ├── panel16_proper_weights.json               # deposited panel weight file (= manuscript Table 7)
    ├── panel20/25/50_new_weights.json            # nested prefix panels (external prefix family)
    ├── verification.json                         # canonical reproduction record (see below)
    ├── internal_fold10_predictions.csv           # per-record fold-10 predictions (panel & full comparator)
    ├── y_te_binary.npy, preds_te16_frozen.npy, preds_te_full_tierB.npy   # frozen fold-10 evaluation objects
    └── cpsc_extra_exact_external_primary_predictions.csv (+ feature transport audit)
```

## 2. Environment

```
python >= 3.10
pip install -r requirements.txt
```
Key packages: pandas, numpy, scikit-learn (logistic regression: liblinear lasso screening; saga elastic net), scipy, matplotlib, joblib, neurokit2 0.2.13, wfdb (extraction only).

## 3. Data files

Due to GitHub file size limits, the processed feature matrix (ECG_MODEL_ready_FINAL_with_StratFold_545features.csv.gz) is hosted externally on Google Drive:
• Download link: https://drive.google.com/file/d/1O3ksvKqUE8-Yjrk6GT43XZUWL0veRS3G/view?usp=sharing
(If you need access permissions or help with this link, contact soheleee02@gmail.com.)
Once downloaded into the data/ directory, decompress the archive before running the scripts:
bash
gunzip data/ECG_MODEL_ready_FINAL_with_StratFold_545features.csv.gz
Use code with caution.
Column groups: 545 feature columns + ECG_ID, patient_id, strat_fold + 7 Disease_* label columns (Disease_MI is the binary target; 3,890 positives = 19.2%).


Labels follow the official PTB-XL rule: the highest-likelihood *diagnostic* SCP statement mapped through `scp_statements.csv` (`diagnostic_class` ∈ NORM/CD/STTC/MI/HYP), restricted to age 18–89 (20,970 records; 660 removed by the beat-detection QC).

Splits: `strat_fold` 1–8 = development (16,215 records / 14,187 patients), 9 = threshold selection (2,035 / 1,829), 10 = held-out test (2,060 / 1,807). Patient overlap between splits: zero.

## 4. Reproduction (internal)

```
python code/01_fit_internal_models_and_figures.py
```
This reproduces exactly the canonical record in `frozen_artifacts/verification.json`:

| Quantity | Value |
|---|---|
| Features / eligible after quality filter | 545 / 531 |
| Lasso survivors (C = 0.05, balanced, liblinear) | 276 |
| Elastic-net non-zero coefficients (C = 0.1, α = 0.5, balanced, saga) | **273** |
| Fold-9 Youden threshold | **0.19085** (reported 0.191) |
| Fold-10 panel AUC | **0.79245** (reported 0.792) |
| Fold-10 full-comparator AUC | **0.87118** (reported 0.871) |
| Calibration slope / intercept | 0.866 / −0.146 |

The frozen `.npy` evaluation objects (`preds_te_full_tierB.npy`, `preds_te16_frozen.npy`) give fold-10 AUCs of 0.87130 and 0.79251 — these correspond to the deposited weight file applied to the raw features (cf. the Table 7 note in the manuscript). `internal_fold10_predictions.csv` contains the frozen-pipeline predictions — panel 0.79245, full 0.87118 — the values reported in the paper.

## 5. Applying the 16-feature panel (no other software needed)

`tables/table7_model_specification.csv` (= `panel16_proper_weights.json`) fully specifies the model:
`logit = intercept + Σ βⱼ·(xⱼ − meanⱼ)/SDⱼ` after median imputation; `p = 1/(1+e−logit)`; locked operating threshold **0.191**. Applied to raw feature values these weights give fold-10 AUC 0.79251 and external AUC 0.73850; the stored frozen pipeline predictions give 0.79245 / 0.73841 (the values reported in the paper).

## 6. External evaluation (CPSC-Extra)

Follow `code/external_pipeline/README.md` (download → identical extractor → frozen evaluation), or use the deposited frozen results in `frozen_artifacts/cpsc_extra_exact_external_primary_predictions.csv`: panel AUC **0.73841**, full comparator **0.81333** (1,511 MI-code / 1,935 controls).

## 7. Reproducibility notes

- **Solver-stream sensitivity.** Exact non-zero counts of the elastic-net fit can vary by ±1–3 across scikit-learn versions/threads/solver streams (e.g. 271–274 at common tolerances); fold-10 AUC is stable at ≈0.870–0.871 under any of these settings. The canonical record of record for the manuscript is `verification.json` + the frozen predictions, which were produced on the authors' original environment.
- **Prefix panels.** The external AUCs of the nested top-20/25/50 prefixes quoted in the manuscript supplement (0.739/0.740/0.788) refer to the unpenalised-refit prefix family of the four-criteria ranking; the `probability_panel_*` columns of the external predictions CSV correspond to the penalised-weight prefix family deposited here. Both families are deposited: the unpenalised-refit values in the manuscript supplement (Supplementary Table S4), and the penalised-weight values in the `probability_panel_*` columns of the external predictions CSV and in `tables/table5_external_primary.csv`.
- **Full-comparator weight export.** The full comparator is deposited as its frozen per-record predictions + verification record rather than as a coefficient vector; its specification (276-input feature list, C = 0.1, α = 0.5, class weighting) is in the manuscript Methods and `code/01_fit_internal_models_and_figures.py`.

## 8. Data source & license

PTB-XL v1.0.3 and CPSC-Extra (PhysioNet/CinC Challenge 2020) are publicly available from PhysioNet. This repository's code is released under the MIT license (see `LICENSE`).

## 9. Citation

Cite the accompanying manuscript (journal/citation details to be added upon publication). Contact: repository owner.
