# ============================================================
# Fragmented QRS (fQRS) ফিচার অ্যাড-অন — ডাস (Das) ক্লিনিক্যাল সংজ্ঞা-ভিত্তিক
#
# পূর্বশর্ত: একই Colab সেশনে fixed_file.py-এর পুরো কোড আগে রান করা
# (সব ফাংশন/কনস্ট্যান্ট মেমরিতে); প্রথমবার হলে →  !pip -q install wfdb
#
# পদ্ধতি (সাহিত্য-সংজ্ঞার গণনীয় রূপাত্ম):
#   • সিগন্যাল: 0.15–100 Hz ব্যান্ডপাস (ডাস পরীক্ষণ-সেটিং), শারীরিক একক mV।
#   • প্রতি লিডে R-কেন্দ্রিক median-beat টেমপ্লেট — নয়েজ গড়-প্রভাবে কমে,
#     বিচারের বস্তু হয় প্রতিনিধি QRS-আকৃতি (দৃশ্য-পাঠের সমসম্মান ধারণা)।
#   • প্রতি-বীট উইন্ডো-সূচনা prominence delineation থেকে (৬০ ms q/s-সীমা-ক্যাপসহ);
#     অফসেট-প্রান্তে অতিরিক্ত সুরক্ষা — delineation মাঝে মাঝে টার্মিনাল R′/slur
#     কেটে ফেলে, তাই টেমপ্লেটের ওপর ডেরিভেটিভ-ভিত্তিক প্রসারিত অফসেটের সাথে
#     তুলনা করে বড়টি নেওয়া হয় (পাইপলাইনের যাচাইকৃত একই যন্ত্রাণী)।
#   • ডিফ্লেকশন গণনা: তাৎপর্যপূর্ণ extremum = prominence ≥ max(0.04 mV,
#     5%×QRS-peak-to-peak); ১০ ms-এর কাছাকাছি জোড়া মিলিত হয় (slur-merge)।
#   • লিড-ফ্ল্যাগ (ডাস narrow-সংজ্ঞার গণনীয় সংগতি):
#       fQRSলিড = RSR′-প্যাটার্ন (≥২ তাৎপর্যপূর্ণ ধনাত্মক শিখর, মাঝখানে
#       তাৎপর্যপূর্ণ নিমজ্জন)  অথবা  মোট ≥৪ তাৎপর্যপূর্ণ extremum
#       (নর্মাল qRs = ৩ — তাই ৪ মানেই অতিরিক্ত ডিফ্লেকশন)।
#   • রেকর্ড-সংজ্ঞা: শুধু সরু-QRS রেকর্ডে (cross-lead মিডিয়ান প্রস্থ <120 ms;
#     প্রশস্ত-QRS-এ আলাদা f-wQRS মানদণ্ড প্রযোজ্য — বিস্তারিত limitation)।
#     ভূখণ্ড ≥২ লিডে ফ্ল্যাগ → fQRS_Territory_Flag=1 (ভূখণ্ড — ডাস-রেফারেন্স
#     অনুযায়ী: inferior II/III/aVF, lateral I/aVL/V5/V6, anterior V1–V4)।
#
# সৎ সীমাবদ্ধতা (পেপারে উল্লেখ্য):
#   ১) প্রশস্ত-QRS (BBB ক্লাস) রেকর্ডে রেকর্ড-লেভেল ফ্ল্যাগ দেওয়া হয় না
#      (NaN) — per-lead সংখ্যা তবু রিপোর্ট হয় (f-wQRS মানদণ্ড ভবিষ্যৎ কাজ)।
#   ২) নিম্ন-ভোল্টেজ লিড (QRS peak-to-peak <0.15 mV) "মূল্যায়ন অসম্ভব" →
#      honest NaN — নয়েজে ভরা সংখ্যা রিপোর্ট না করাই নীতি।
#   ৩) ভূখণ্ডে "≥২ contiguous" প্রয়োগে ভূখণ্ড-সদস্যতা-ভিত্তিক কনভেনশন
#      (পাইপলাইনের pathological-Q-র রেফারেন্স-কাঠামোর সাথে সামঞ্জস্য)।
#
# আউটপুট: আলাদা CSV (ECG_ID-কী) — মূল ফিচার-ফাইল অক্ষত থাকে; শেষে merge
# নির্দেশনা ছাপে। চেকপয়েন্ট প্রতি ৫০০ রেকর্ডে; ব্যাহত হলে রিজিউম হয়।
# পাইলট-মোড (FQRS_PILOT_N সেট থাকলে): CSV লেখে না — শুধু শ্রেণিভেদে
# ক্লিনিক্যাল গ্রেডিয়েন্ট ছাপে (ফুল রানের পূর্ব-যাচাই)।
#!pip -q install "numpy==2.0.2" "pandas==2.2.2" "neurokit2==0.2.13" wfdb
# ============================================================

import os
import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
from scipy.signal import butter, sosfiltfilt, find_peaks
FQRS_PILOT_N = 500

# ------------------------------------------------------------
# নির্ভরতা-গার্ড: fixed_file.py-এর সংজ্ঞা সেশনে আছে কিনা
# ------------------------------------------------------------
if "METADATA_CSV" not in globals():
    METADATA_CSV = "/content/drive/MyDrive/PTB-XL Dataset Analysis/ptbxl_primary_NORM_MI_STTC_HYP_CD_labeled_metadata.csv"
if "EXTRACT_DIR" not in globals():
    EXTRACT_DIR = "extracted_wfdb"

_need_consts = [n for n in ("LEAD_NAMES", "DELINEATE_METHOD", "DELINEATE_KWARGS",
                            "record_path_from_id", "MAX_QS_EXTENSION_MS")
                if n not in globals()]
# হেল্পার ফাংশনের নাম আন্ডারস্কোর-সহ/ছাড়া — দুই রীতিতেই খোঁজা হয়,
# যে-কপি দিয়েই মূল এক্সট্রাকশন করা হোক এই অ্যাড-অন কাজ করবে
_fn_detect = globals().get("_detect_reference_peaks") or globals().get("detect_reference_peaks")
_fn_template = globals().get("_build_beat_template") or globals().get("build_beat_template")
_fn_extoff = globals().get("_extended_qrs_offset") or globals().get("extended_qrs_offset")
_missing_fns = [n for n, f in (("detect_reference_peaks", _fn_detect),
                               ("build_beat_template", _fn_template),
                               ("extended_qrs_offset", _fn_extoff)) if f is None]
if _need_consts or _missing_fns:
    raise SystemExit(
        f"❌ মূল পাইপলাইনের সংজ্ঞা এই সেশনে নেই (অনুপস্থিত: {_need_consts + _missing_fns})।\n"
        "   সঠিক ক্রম:\n"
        "   (১) আগে মূল এক্সট্রাকশন-কোড (যে-কপি দিয়েই ফিচার ফাইল তৈরি হয়েছে)\n"
        "       পুরোটা এক সেলে রান করো; এক্সট্রাকশন শুরু/শেষ হলে একবার Stop চাপো\n"
        "       — সংজ্ঞা মেমরিতে থাকে।\n"
        "   (২) তারপর এই সেল রান করো।\n"
        "   দ্রষ্টব্য: Colab রানটাইম রিস্টার্ট হলে সব সংজ্ঞা হারায় — তখন (১) আবার করতে হবে।")

_ver = globals().get("PIPELINE_ID", "অজানা")
print(f"✓ পাইপলাইন-সংজ্ঞা পাওয়া গেছে (PIPELINE_ID = {_ver}) — fQRS অ্যাড-অন প্রস্তুত।")

# ------------------------------------------------------------
# কনফিগারেশন
# ------------------------------------------------------------
FQRS_OUTPUT_CSV = "/content/drive/MyDrive/PTB-XL Dataset Analysis/ECG_fQRS_Features.csv"
FQRS_BANDPASS_HZ = (0.15, 100.0)     # ডাস পরীক্ষণ-সেটিং
FQRS_PROM_ABS_MV = 0.04              # তাৎপর্যপূর্ণতার ন্যূনতম প্রাবল্য-ফ্লোর
FQRS_PROM_FRAC = 0.05                # × QRS peak-to-peak
FQRS_REFRACT_MS = 10.0               # slur-merge রিফ্র্যাক্টরি
FQRS_MIN_P2P_MV = 0.15               # এর নিচে QRS "মূল্যায়ন অসম্ভব"
FQRS_NARROW_MAX_S = 0.120            # রেকর্ড-লেভেল সংজ্ঞা শুধু সরু-QRS-এ
FQRS_TERRITORIES = {                 # ডাস-ভূখণ্ড রেফারেন্স
    "inferior": ["II", "III", "aVF"],
    "lateral": ["I", "aVL", "V5", "V6"],
    "anterior": ["V1", "V2", "V3", "V4"],
}
_SAVE_EVERY = 500

# ------------------------------------------------------------
# কোর ফাংশন
# ------------------------------------------------------------

def _fqrs_bandpass(sig_mv, fs):
    nyq = fs / 2.0
    lo, hi = FQRS_BANDPASS_HZ[0] / nyq, min(FQRS_BANDPASS_HZ[1] / nyq, 0.99)
    sos = butter(2, [lo, hi], btype="bandpass", output="sos")
    return sosfiltfilt(sos, np.asarray(sig_mv, dtype=float))


def _qrs_deflections(seg, fs):
    """টেমপ্লেট QRS-সেগমেন্টে ডাস-ক্যালিবার ডিফ্লেকশন গণনা।
    রিটার্ন: (n_extrema, rsr_pattern) — বা (None, None) মূল্যায়ন অসম্ভব হলে।"""
    seg = np.asarray(seg, dtype=float)
    if seg.size < int(round(0.030 * fs)):
        return None, None
    p2p = float(np.ptp(seg))
    if p2p < FQRS_MIN_P2P_MV:
        return None, None
    thr = max(FQRS_PROM_ABS_MV, FQRS_PROM_FRAC * p2p)
    pos_pk, pos_pr = find_peaks(seg, prominence=thr)
    neg_pk, neg_pr = find_peaks(-seg, prominence=thr)
    ents = [(int(i), 1, float(p)) for i, p in zip(pos_pk, pos_pr["prominences"])]
    ents += [(int(i), -1, float(p)) for i, p in zip(neg_pk, neg_pr["prominences"])]
    ents.sort()
    # refractory collapse: কাছাকাছি জোড়া extremum → বড় prominence-এটিই রাখো
    refr = max(1, int(round(FQRS_REFRACT_MS / 1000.0 * fs)))
    merged = []
    for e in ents:
        if merged and e[0] - merged[-1][0] < refr:
            if e[2] > merged[-1][2]:
                merged[-1] = e
        else:
            merged.append(list(e) if isinstance(e, tuple) else e)
    merged = [tuple(m) for m in merged]
    n_ext = len(merged)
    pos_idx = [i for i, s, _ in merged if s > 0]
    neg_idx = [i for i, s, _ in merged if s < 0]
    rsr = False
    if len(pos_idx) >= 2 and neg_idx:
        for a, b in zip(pos_idx[:-1], pos_idx[1:]):
            if any(a < n < b for n in neg_idx):
                rsr = True
                break
    return n_ext, rsr


def _per_beat_vals(waves, key, n_beats):
    vals = np.asarray(waves.get(key, []), dtype=float)
    if len(vals) < n_beats:
        vals = np.concatenate([vals, np.full(n_beats - len(vals), np.nan)])
    return vals[:n_beats]


def compute_fqrs_record(file_path, ecg_id_hint=None):
    """একটি রেকর্ডের সম্পূর্ণ fQRS পরিমাপ। রিটার্ন: ফিচার-dict (বা Status-সহ error)।"""
    leads = LEAD_NAMES
    try:
        rec = wfdb.rdrecord(file_path)
        sig_names = getattr(rec, "sig_name", None) or getattr(rec, "sig_names", None)
        signals = np.asarray(rec.p_signal, dtype=float).T
        fs = float(rec.fs)
        lead_to_idx = {n.strip().upper(): i for i, n in enumerate(sig_names)}
        lead_to_idx = {L: lead_to_idx[L.upper()] for L in leads if L.upper() in lead_to_idx}
        for _i, _u in enumerate(rec.units):
            if str(_u).strip().lower() in ("uv", "µv", "microvolt"):
                signals[_i] = signals[_i] * 0.001
        if np.isnan(signals).any() or np.isinf(signals).any():
            return {"ECG_ID": ecg_id_hint, "Status": "Invalid Signal (NaN/Inf)"}

        ref_lead, _, r_peaks = _fn_detect(signals, lead_to_idx, fs)
        if r_peaks is None:
            return {"ECG_ID": ecg_id_hint, "Status": "R-Peak Detection Failed"}
        n_beats = len(r_peaks)

        feats = {"ECG_ID": ecg_id_hint}
        max_ext = int(round(MAX_QS_EXTENSION_MS / 1000.0 * fs))   # 60 ms ক্যাপ (পাইপলাইন-সংগত)
        widths = []
        for lead in leads:
            c_ext, c_flag = f"{lead}_fQRS_Extrema_Count", f"{lead}_fQRS_Flag"
            feats[c_ext], feats[c_flag] = np.nan, np.nan
            if lead not in lead_to_idx:
                continue
            raw = signals[lead_to_idx[lead]]
            try:
                filt = _fqrs_bandpass(raw, fs)
                tpl, r_idx, _rr = _fn_template(filt, r_peaks, fs)
                if tpl is None:
                    continue
                cleaned = nk.ecg_clean(raw, sampling_rate=fs)
                _, waves = nk.ecg_delineate(cleaned, r_peaks, sampling_rate=fs,
                                            method=DELINEATE_METHOD, **DELINEATE_KWARGS)
                r_on = _per_beat_vals(waves, "ECG_R_Onsets", n_beats)
                r_off = _per_beat_vals(waves, "ECG_R_Offsets", n_beats)
                q_pk = _per_beat_vals(waves, "ECG_Q_Peaks", n_beats)
                s_pk = _per_beat_vals(waves, "ECG_S_Peaks", n_beats)
                with np.errstate(invalid="ignore"):
                    onsets = np.where((~np.isnan(r_on)) & (~np.isnan(q_pk))
                                      & (r_on - q_pk >= 0) & (r_on - q_pk <= max_ext), q_pk, r_on)
                    offsets = np.where((~np.isnan(r_off)) & (~np.isnan(s_pk))
                                       & (s_pk - r_off >= 0) & (s_pk - r_off <= max_ext), s_pk, r_off)
                rel_on = (onsets - r_peaks) / fs
                rel_off = (offsets - r_peaks) / fs
                rel_on = rel_on[~np.isnan(rel_on)]
                rel_off = rel_off[~np.isnan(rel_off)]
                if len(rel_on) < 3 or len(rel_off) < 3:
                    continue
                on_med, off_med = float(np.median(rel_on)), float(np.median(rel_off))
                # অফসেট-সুরক্ষা: টার্মিনাল R′/slur delineation-উইন্ডোর বাইরে পড়ে
                # গেলে টেমপ্লেট-ভিত্তিক প্রসারিত অফসেট পূর্ণ QRS ধরে — বড়টি নেই
                _ext_end = min(int(r_idx + round(0.200 * fs)), len(tpl) - 2)
                _ext_off = _fn_extoff(tpl, r_idx, _ext_end, fs)
                if _ext_off is not None:
                    off_med = max(off_med, (_ext_off - r_idx) / fs)
                widths.append(off_med - on_med)
                pad = int(round(0.006 * fs))
                lo = int(r_idx + round(on_med * fs)) - pad
                hi = int(r_idx + round(off_med * fs)) + pad
                lo, hi = max(3, lo), min(len(tpl) - 3, hi)
                if hi - lo < int(round(0.030 * fs)):
                    continue
                n_ext, rsr = _qrs_deflections(tpl[lo:hi], fs)
                if n_ext is None:
                    continue
                feats[c_ext] = int(n_ext)
                feats[c_flag] = float((n_ext >= 4) or bool(rsr))
            except Exception:
                continue

        flags = [feats.get(f"{L}_fQRS_Flag", np.nan) for L in leads]
        valid_flags = [f for f in flags if not pd.isna(f)]
        feats["fQRS_Lead_Count"] = int(sum(int(f) for f in valid_flags)) if valid_flags else np.nan
        narrow = (float(np.median(widths)) < FQRS_NARROW_MAX_S) if widths else np.nan
        feats["fQRS_Narrow_QRS"] = (float(narrow) if not pd.isna(narrow) else np.nan)
        # রেকর্ড-লেভেল ভূখণ্ড-সংজ্ঞা: শুধু সরু-QRS রেকর্ডে
        if narrow is True:
            terr_hit = False
            for terr_leads in FQRS_TERRITORIES.values():
                hits = sum(1 for L in terr_leads if feats.get(f"{L}_fQRS_Flag", 0) == 1.0)
                if hits >= 2:
                    terr_hit = True
                    break
            feats["fQRS_Territory_Flag"] = float(terr_hit)
        else:
            feats["fQRS_Territory_Flag"] = np.nan
        return feats
    except Exception as e:
        return {"ECG_ID": ecg_id_hint, "Status": f"Error: {str(e)[:120]}"}


def _fqrs_path_from_id(id_or_filename, extract_dir):
    return record_path_from_id(id_or_filename, extract_dir)


def _fqrs_process_row(row_dict, extract_dir):
    hint = row_dict.get("ecg_id") or row_dict.get("edf_filename")
    rec_file = _fqrs_path_from_id(hint, extract_dir)
    if os.path.exists(rec_file + ".dat"):
        return compute_fqrs_record(rec_file, ecg_id_hint=row_dict.get("ecg_id"))
    return {"ECG_ID": row_dict.get("ecg_id"), "Status": "File Not Found"}


# ------------------------------------------------------------
# রানার (Colab সেলে পেস্ট করলে চলে; FQRS_RUN=False দিলে শুধু সংজ্ঞা লোড হয়)
# ------------------------------------------------------------
if globals().get("FQRS_RUN", True):
    import concurrent.futures
    from tqdm import tqdm as _tqdm_fq

    df_meta_fq = pd.read_csv(METADATA_CSV)
    _pilot_n = globals().get("FQRS_PILOT_N", None)
    if _pilot_n:
        df_meta_fq = df_meta_fq.head(int(_pilot_n))
        print(f"➡️ পাইলট-মোড: {len(df_meta_fq)} টি রেকর্ডে ক্লিনিক্যাল গ্রেডিয়েন্ট যাচাই (CSV লেখা হবে না)\n")
    else:
        ensure_fn = globals().get("ensure_extracted")
        if ensure_fn and not ensure_fn(globals().get("RAR_FILE_PATH", ""), EXTRACT_DIR):
            raise SystemExit("❌ WFDB এক্সট্রাকশন পাওয়া যাচ্ছে না।")
        done_ids = set()
        if os.path.exists(FQRS_OUTPUT_CSV):
            try:
                _prev = pd.read_csv(FQRS_OUTPUT_CSV, usecols=["ECG_ID"])
                done_ids = set(_prev["ECG_ID"].dropna().astype(str).str.replace(r"\D", "", regex=True).astype(int))
            except Exception:
                done_ids = set()
        if done_ids:
            df_meta_fq["match_id"] = df_meta_fq["ecg_id"].astype(str).str.replace(r"\D", "", regex=True).astype(int)
            df_meta_fq = df_meta_fq[~df_meta_fq["match_id"].isin(done_ids)].drop(columns=["match_id"])
            print(f"➡️ রিজিউম: {len(done_ids)} টি আগে হয়েছে; বাকি {len(df_meta_fq)} টি।")
        else:
            print(f"➡️ ফুল-রান: মোট {len(df_meta_fq)} টি রেকর্ড।")

    if len(df_meta_fq) > 0:
        _rows_fq = [r.to_dict() for _, r in df_meta_fq.iterrows()]
        _results_fq = []
        _wq = globals().get("max_workers") or os.cpu_count()
        import concurrent.futures as _cf
        with _cf.ProcessPoolExecutor(max_workers=_wq) as _ex:
            _futs = {_ex.submit(_fqrs_process_row, r, EXTRACT_DIR): r for r in _rows_fq}
            for _f in _tqdm_fq(_cf.as_completed(_futs), total=len(_futs), desc="fQRS"):
                try:
                    _r = _f.result()
                except Exception as _e:
                    _r = {"ECG_ID": _futs[_f].get("ecg_id"), "Status": f"Worker Error: {str(_e)[:100]}"}
                if _r:
                    _results_fq.append(_r)
                if not _pilot_n and len(_results_fq) >= _SAVE_EVERY:
                    pd.DataFrame(_results_fq).to_csv(FQRS_OUTPUT_CSV, mode="a",
                                                     header=not os.path.exists(FQRS_OUTPUT_CSV), index=False)
                    _results_fq = []
        if not _pilot_n and _results_fq:
            pd.DataFrame(_results_fq).to_csv(FQRS_OUTPUT_CSV, mode="a",
                                             header=not os.path.exists(FQRS_OUTPUT_CSV), index=False)
        df_f = pd.DataFrame(_results_fq) if _pilot_n else pd.read_csv(FQRS_OUTPUT_CSV)

        # ---- রিপোর্ট ----
        _n_err = int(df_f["Status"].notna().sum()) if "Status" in df_f.columns else 0
        print(f"\n✅ সম্পন্ন। Status-error: {_n_err}/{len(df_f)}")
        try:
            _m = df_meta_fq.copy()
            _m["ecg_id"] = _m["ecg_id"].astype(str).str.replace(r"\D", "", regex=True).astype(int)
            df_f["_label"] = df_f["ECG_ID"].astype(str).str.replace(r"\D", "", regex=True).astype(int).map(
                _m.set_index("ecg_id")["primary_label"])
        except Exception:
            df_f["_label"] = np.nan

        if "fQRS_Territory_Flag" in df_f.columns:
            _v = df_f["fQRS_Territory_Flag"]
            print(f"\n=== fQRS ভূখণ্ড-ফ্ল্যাগ (সরু-QRS রেকর্ডে) ===")
            print(f"মূল্যায়নযোগ্য (সরু-QRS): {_v.notna().mean()*100:.1f}% | "
                  f"flag=1: {_v.mean()*100:.1f}%")
            print(f"per-lead flag গড় (মূল্যায়নযোগ্যতা সহ): "
                  f"{np.nanmean([df_f[f'{L}_fQRS_Flag'].mean() for L in LEAD_NAMES if f'{L}_fQRS_Flag' in df_f.columns])*100:.1f}%")
            if df_f["_label"].notna().any():
                _g = df_f.groupby("_label")["fQRS_Territory_Flag"].agg(["mean", "size"])
                _g["হার_%"] = (_g["mean"] * 100).round(1)
                print(_g[["হার_%", "size"]].to_string())
            print("\n   ক্লিনিক্যাল প্রত্যাশা: MI সর্বোচ্চ (দাগ-fragmentation), NORM নিম্ন (আদর্শ ≤~8–10%)।")
            print("   CD কমও আসতে পারে — প্রশস্ত-QRS রেকর্ড সংজ্ঞামতো মূল্যায়ন-বহির্ভূত (NaN)।")

        if not _pilot_n:
            print(f"\n💾 সেভ: {FQRS_OUTPUT_CSV}")
            print("   পরবর্তী ধাপ: MODEL_ready-তে merge করতে যে সেল দেওয়া হয়েছে, সেটি চালাও।")
