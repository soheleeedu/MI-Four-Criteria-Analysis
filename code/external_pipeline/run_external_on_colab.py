"""One-shot external-validation re-run — Google Colab বা যেকোনো Linux machine।

ব্যবহার (Colab):
  1. এই ফাইল আর ecg_analysis_complete.zip একই ফোল্ডারে রাখুন
     (Colab-এ: Files প্যানেলে upload, বা Drive mount করে path নিচে দিন)
  2. Runtime -> Change runtime type -> CPU (default)
  3. একটি cell-এ লিখুন:
       !pip install -q gdown neurokit2 wfdb tqdm
       %run run_external_on_colab.py

ফলাফল:
  ecg_final_package/outputs_external/  -> সব CSV (predictions, performance, calibration...)
  ecg_final_package/figures/           -> ৩টি নতুন PNG
      fig4_external_roc.png, figS_external_calibration_bins.png, figS_external_transport_shift.png

Extraction ধাপ checkpoint-সহ: বিদ্যুৎ/সেশন কেটে গেলে আবার চালালে শুরু থেকে নয়,
বাদ পড়া জায়গা থেকে resume হবে। ২ core-এ মোট ~1.5-2 ঘণ্টা।
"""
import os, shutil, subprocess, sys
from pathlib import Path

# ------- configuration -------
WORK = Path("/content") if Path("/content").exists() else Path.cwd()
ZIP = WORK / "ecg_analysis_complete.zip"
PKG = WORK / "ecg_final_package"
DRIVE_MODEL_CSV_ID = "1i7CIfcAu6rptyqFXxLtLRjRmFENj6QIw"  # ECG_MODEL_ready_FINAL...
OLD = "/home/user/ecg_reanalysis/outputs"   # paths baked into the verbatim scripts
MODEL_SRC = "/tmp/sources/model.csv"
# -----------------------------

def sh(cmd):
    print(">>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

def main():
    EXT = PKG / "outputs_external"; EXT.mkdir(parents=True, exist_ok=True)
    EP = PKG / "code" / "external_pipeline"
    os.makedirs(OLD, exist_ok=True)

    if ZIP.exists() and not PKG.exists():
        sh(f"unzip -q '{ZIP}' -d '{WORK}'")

    # 1) internal refit -> /tmp/frozen_internal.joblib (+ verification.json)
    if not Path("/tmp/frozen_internal.joblib").exists():
        if not Path(MODEL_SRC).exists():
            os.makedirs("/tmp/sources", exist_ok=True)
            sh(f"gdown -q -O {MODEL_SRC} {DRIVE_MODEL_CSV_ID}")
        sh(f"cd '{PKG/'code'}' && python 01_fit_internal_models_and_figures.py")

    # 2) compatibility bundle for the verbatim script 14
    import joblib
    b = joblib.load("/tmp/frozen_internal.joblib")
    joblib.dump({"elig": b["elig"], "imp": b["imp"], "sc": b["sc"],
                 "lasso": b["lasso"], "idx": b["surv"], "full": b["en"],
                 "surv": [b["elig"][i] for i in b["surv"]],
                 "panel": b["panel"], "pidx": b["pidx"],
                 "panel_features": b["panel_features"]},
                f"{OLD}/frozen_internal_models.joblib")

    # 3) raw CPSC-Extra download (resume-safe)
    sh(f"cd '{EP}' && python 12_download_cpsc_extra.py")

    # 4) exact feature extraction (checkpointed; re-run to resume)
    sh(f"cd '{EP}' && python 13_extract_cpsc_extra_features.py")

    # 5) place features where the verbatim evaluator expects them
    feat = EXT / "cpsc_extra_exact_model_ready_features.csv"
    shutil.copy(feat, f"{OLD}/cpsc_extra_exact_model_ready_features.csv")

    # 6) frozen model family + full evaluation + figures
    sh(f"cd '{EP}' && python 14_prepare_frozen_panel_family.py")
    sh(f"cd '{EP}' && python 15_evaluate_cpsc_exact_external.py")
    sh(f"cd '{EP}' && python 16_plot_external_validation.py")

    # 7) copy the 3 missing figures into the package with clear names
    F = PKG / "figures"
    ren = {"_roc.png": "fig4_external_roc.png",
           "_calibration.png": "figS_external_calibration_bins.png",
           "_feature_transport_shift.png": "figS_external_transport_shift.png"}
    for suf, name in ren.items():
        src = Path(f"{OLD}/cpsc_extra_exact_external_primary{suf}")
        if src.exists():
            shutil.copy(src, F / name); print("figure:", name, flush=True)

    print("\nALL DONE — outputs:", EXT, "\nfigures:", F, flush=True)

if __name__ == "__main__":
    main()
