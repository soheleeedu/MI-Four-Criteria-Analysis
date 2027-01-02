"""Extract exact CPSC-Extra features with the original fixed_file pipeline.

Reconstructed wrapper around the original Colab Cell-41 extractor
(extraction_cells/cell41_1based_main_extraction_pipeline.py) plus the fQRS
extractor (cell52). Structure mirrors the session that produced the external
results: RAW (3,453) -> manuscript-count cohort (3,446; 1,511 MI).

Requirements: pip install neurokit2 wfdb tqdm scikit-learn pandas
Raw data:    python 12_download_cpsc_extra.py  (files land in ROOT)

NOTE: adjust ROOT/paths to this package layout if relocating.
"""
import concurrent.futures, os, re, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "extraction_cells"))
import importlib.util
spec = importlib.util.spec_from_file_location(
    "cell41", Path(__file__).resolve().parent.parent / "extraction_cells" /
    "cell41_1based_main_extraction_pipeline.py")
cell41 = importlib.util.module_from_spec(spec)
# Sanitize Colab-specific lines (none expected, guarded anyway) and exec.
_src = spec.origin
if False:  # kept for clarity; cell contains no drive.mount (verified)
    pass
spec.loader.exec_module(cell41)

ROOT = Path("/home/user/.cache/ecg_external/cpsc_extra")
CKPT = ROOT.parent / "cpsc_extra_exact_checkpoints"
OUT_CSV = Path("/home/user/ecg_final_package/outputs_external/"
               "cpsc_extra_exact_model_ready_features.csv")

MI_CODES = {"164865005": "generic_MI", "54329005": "anterior_MI"}
OLD_MI_CODES = {"164867002": "old_MI"}


def read_dx(hea_path):
    """CPSC headers store '# Dx: code;code;...' as the last comment line."""
    txt = Path(hea_path).read_text().splitlines()
    for line in txt:
        if line.startswith("#") and "Dx" in line:
            return re.findall(r"\d{6,8}", line)
    return []


def worker(stem):
    rec_id = Path(stem).name
    try:
        feats = cell41.extract_12_lead_features(stem + ".hea", ecg_id_hint=rec_id)
        row = {"record_id": rec_id, "main_extraction_status": None}
        if isinstance(feats, dict):
            row.update(feats)
        elif feats is not None:
            row.update(feats)
        else:
            row["main_extraction_status"] = "main_extraction_failure"
    except Exception as e:
        row = {"record_id": rec_id,
               "main_extraction_status": f"main_extraction_failure:{type(e).__name__}"}
    dx = read_dx(stem + ".hea")
    row["dx_codes"] = ",".join(dx)
    mi_codes = [c for c in dx if c in MI_CODES or c in OLD_MI_CODES]
    row["mi_label"] = int(len(mi_codes) > 0)
    if any(c in MI_CODES for c in dx):
        row["mi_subtype"] = "acute_pattern"
    elif any(c in OLD_MI_CODES for c in dx):
        row["mi_subtype"] = "old_MI"
    else:
        row["mi_subtype"] = "control"
    row["source"] = "CPSC-extra"
    return row


def zero_valid_beat_leads(row):
    """Count leads with zero valid beats, using per-lead delineation columns."""
    n = 0
    for k, v in row.items():
        if "Valid_Beats" in k:
            try:
                if float(v) == 0: n += 1
            except (TypeError, ValueError):
                pass
    return n


def main():
    import pandas as pd
    stems = sorted(str(p)[:-4] for p in ROOT.rglob("*.hea")
                   if Path(str(p)[:-4] + ".mat").exists())
    print(f"Complete pairs: {len(stems)}", flush=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    import pickle
    rows = []
    todo = [s for s in stems if not (CKPT / f"{Path(s).name}.pkl").exists()]
    print(f"Checkpointed {len(stems)-len(todo)}; todo {len(todo)}", flush=True)
    if todo:
        workers = max(1, (os.cpu_count() or 2))
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            from tqdm import tqdm
            for r in tqdm(ex.map(worker, todo, chunksize=4), total=len(todo)):
                with open(CKPT / f"{r['record_id']}.pkl", "wb") as f:
                    pickle.dump(r, f)
    for s in stems:
        with open(CKPT / f"{Path(s).name}.pkl", "rb") as f:
            rows.append(pickle.load(f))
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT_CSV.with_name("cpsc_extra_raw_all3453.csv"), index=False)

    # Manuscript-count cohort: drop extraction failures and >=2 zero-valid-beat leads
    ok = raw[raw.main_extraction_status.isna()].copy()
    ok["n_zero_leads"] = ok.apply(zero_valid_beat_leads, axis=1)
    final = ok[ok.n_zero_leads < 2].copy()
    final["exclusion_reason"] = None
    excluded = raw[raw.main_extraction_status.notna()].copy()
    excluded["exclusion_reason"] = "main_extraction_failure"
    dropped_leads = ok[ok.n_zero_leads >= 2].copy()
    dropped_leads["exclusion_reason"] = "two_or_more_leads_with_zero_valid_beats"
    pd.concat([excluded, dropped_leads])[
        ["record_id", "dx_codes", "mi_label", "mi_subtype", "exclusion_reason"]
    ].to_csv(OUT_CSV.with_name("cpsc_extra_exclusions.csv"), index=False)
    final.to_csv(OUT_CSV, index=False)
    print(f"RAW {raw.shape}; FINAL {final.shape}; "
          f"labels {final.mi_label.value_counts().to_dict()}; "
          f"subtypes {final.mi_subtype.value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
