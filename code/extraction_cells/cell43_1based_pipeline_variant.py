# ============================================================
# QRS-টাইমিং ডায়াগনস্টিক — Global_QRS_Duration ফুলে যাওয়ার কারণ-পৃথকীকরণ
# পূর্বশর্ত: একই Colab সেশনে fixed_file.py-এর পুরো কোড আগে রান করা
# (সব ফাংশন/কনস্ট্যান্ট মেমরিতে); প্রথমবার হলে →  !pip -q install wfdb
#
# কী মাপা হয় (~২৫০ ফাইলে, ১–২ মিনিট):
#   ১) লিড-ভেদে onset/offset/duration-এর মিডিয়ান — কোন লিড চরম চালায়
#   ২) Global-এর তিন অংশে বিভাজন: নিজস্ব per-lead মাপ + onset-চরম + offset-চরম
#   ৩) ৬টি সংজ্ঞায় wide-QRS হার (শ্রেণিভেদে) — কোন সংজ্ঞা NORM শুদ্ধ রাখে ও CD ধরে
#   ৪) QT/QTc স্বাস্থ্য — onset-জিটার QT-তেও চাপেছে কিনা
# এই স্ক্রিপ্ট কোনো CSV লেখে না — শুধু পরিমাপ ছাপে।
# ============================================================

import numpy as np
import pandas as pd

# ============================================================
# ধাপ ০ — নির্ভরতা-গার্ড: fixed_file.py-এর সংজ্ঞা এই সেশনে লোড আছে কিনা
# ============================================================
if "METADATA_CSV" not in globals():
    METADATA_CSV = "/content/drive/MyDrive/PTB-XL Dataset Analysis/ptbxl_primary_NORM_MI_STTC_HYP_CD_labeled_metadata.csv"
if "EXTRACT_DIR" not in globals():
    EXTRACT_DIR = "extracted_wfdb"

if "process_single_ecg" not in globals():
    raise SystemExit(
        "❌ fixed_file.py এই সেশনে এখনো রান হয়নি (ফাংশন পাওয়া যাচ্ছে না)।\n"
        "   সঠিক ক্রম:\n"
        "   (১) আগে fixed_file.py-এর পুরো কোড এক সেলে রান করো — সেল-শেষে পূর্ণ-রান\n"
        "       (run_extraction) শুরু হলে একবার Stop চাপো; সংজ্ঞা মেমরিতে থাকবে।\n"
        "   (২) তারপর এই ডায়াগনস্টিক সেল রান করো।\n"
        "   দ্রষ্টব্য: Colab রানটাইম রিস্টার্ট হলে সব সংজ্ঞা হারায় — তখন (১) আবার করতে হবে।"
    )
_ver = globals().get("PIPELINE_ID", "অজানা — fixed_file.py লোড হয়নি")
print(f"✓ পাইপলাইন-সংজ্ঞা পাওয়া গেছে (PIPELINE_ID = {_ver}) — ডায়াগনস্টিক শুরু হচ্ছে।")

N_DIAG = 250  # চাইলে বাড়াও (৫০০) — আরও স্থিতিস্থাপক সংখ্যা পাবে, সময় দ্বিগুণ

LEAD_NAMES_LOCAL = globals().get("LEAD_NAMES",
                                 ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
                                  'V1', 'V2', 'V3', 'V4', 'V5', 'V6'])

# ============================================================
# ধাপ ১ — এক্সট্রাকশন (~২৫০ ফাইল)
# ============================================================
df_meta_diag = pd.read_csv(METADATA_CSV).head(N_DIAG)
print(f"➡️ {len(df_meta_diag)} টি ফাইলে QRS-টাইমিং পরিমাপ চলছে...\n")

rows = []
for _, row in df_meta_diag.iterrows():
    rows.append(process_single_ecg(row.to_dict(), EXTRACT_DIR))
df_d = pd.DataFrame(rows)
print("✅ এক্সট্রাকশন সম্পন্ন।\n")

n_err = int(df_d["Status"].notna().sum()) if "Status" in df_d.columns else 0
print(f"Status-error রেকর্ড: {n_err}/{len(df_d)}"
      + ("  (এরর >২% হলে পরোয়ানা সংখ্যা দুর্বল হবে)" if n_err > 0.02 * len(df_d) else ""))

# label মার্জ (শ্রেণিভেদে তুলনার জন্য)
try:
    _meta = df_meta_diag.copy()
    _meta["ecg_id"] = _meta["ecg_id"].astype(str).str.replace(r"\D", "", regex=True).astype(int)
    df_d["_label"] = df_d["ECG_ID"].astype(str).str.replace(r"\D", "", regex=True).astype(int).map(
        _meta.set_index("ecg_id")["primary_label"])
    df_d["_label"] = df_d["_label"].astype(str).str.strip()
except Exception as e:
    print(f"(label মার্জ হয়নি: {e} — শুধু overall দেখানো হবে)")
    df_d["_label"] = np.nan

df_ok = df_d[df_d["Status"].isna()].copy() if "Status" in df_d.columns else df_d.copy()

MS = 1000.0  # সেকেন্ড → মিলিসেকেন্ড

# ============================================================
# ধাপ ২ — প্রতি রেকর্ডে cross-lead পরিমাণ (সব ms-এ)
#   on_min/on_med: ১২ লিডের onset_rel_R-এর ন্যূনতম/মিডিয়ান
#   off_max/off_med: offset_rel_R-এর সর্বোচ্চ/মিডিয়ান (প্রচলিত ও প্রসারিত)
#   dur_med/dur_med_ext: per-lead QRS duration-এর মিডিয়ান
# ============================================================
def _row_measures(r):
    on = np.array([r.get(f"{L}_QRS_Onset_Rel_R", np.nan) for L in LEAD_NAMES_LOCAL], dtype=float)
    off = np.array([r.get(f"{L}_QRS_Offset_Rel_R", np.nan) for L in LEAD_NAMES_LOCAL], dtype=float)
    offe = np.array([r.get(f"{L}_QRS_Offset_Rel_R_Extended", np.nan) for L in LEAD_NAMES_LOCAL], dtype=float)
    dur = np.array([r.get(f"{L}_QRS_Duration", np.nan) for L in LEAD_NAMES_LOCAL], dtype=float)
    dure = np.array([r.get(f"{L}_QRS_Duration_Extended", np.nan) for L in LEAD_NAMES_LOCAL], dtype=float)
    out = {}
    if np.all(np.isnan(on)) or np.all(np.isnan(off)):
        return out
    out["on_min"], out["on_med"] = np.nanmin(on) * MS, np.nanmedian(on) * MS
    out["off_max"], out["off_med"] = np.nanmax(off) * MS, np.nanmedian(off) * MS
    out["off_med_ext"] = np.nanmedian(offe) * MS if not np.all(np.isnan(offe)) else np.nan
    out["on_lead"] = LEAD_NAMES_LOCAL[int(np.nanargmin(on))]
    out["off_lead"] = LEAD_NAMES_LOCAL[int(np.nanargmax(off))]
    if not np.all(np.isnan(dur)):
        out["dur_med"] = np.nanmedian(dur) * MS
    if not np.all(np.isnan(dure)):
        out["dur_med_ext"] = np.nanmedian(dure) * MS
    # যৌগিক সংজ্ঞা (প্রতি রেকর্ডে)
    out["G_current"] = out["off_max"] - out["on_min"]            # বর্তমান min/max
    out["G_robust"] = out["off_med"] - out["on_med"]             # মিডিয়ান-অ্যাগ্রিগেশন
    out["G_robust_ext"] = (out["off_med_ext"] - out["on_med"]
                           if not np.isnan(out["off_med_ext"]) else np.nan)
    # উপাদান-বিভাজন: নিজস্ব মাপ + onset-চরম + offset-চরম + অবশিষ্ট
    if "dur_med" in out:
        out["c_self"] = out["dur_med"]
        out["c_onset_extreme"] = out["on_med"] - out["on_min"]
        out["c_offset_extreme"] = out["off_max"] - out["off_med"]
        out["c_residual"] = out["G_robust"] - out["dur_med"]     # cross-lead spread-গ্যাপ
    return out

measures = df_ok.apply(_row_measures, axis=1, result_type="expand")
df_ok = pd.concat([df_ok.reset_index(drop=True), measures.reset_index(drop=True)], axis=1)

# পাইপলাইন-সংরক্ষিত Global-এর সাথে সামঞ্জস্য-যাচাই (অভ্যন্তরীণ QC)
if "Global_QRS_Duration" in df_ok.columns and df_ok["G_current"].notna().any():
    _diff = (df_ok["G_current"] - df_ok["Global_QRS_Duration"] * MS).abs().max()
    print(f"অভ্যন্তরীণ সামঞ্জস্য-যাচাই: recomputed ► পাইপলাইন Global সর্বোচ্চ পার্থক্য {_diff:.2f} ms"
          f"  ({'✓ সম্পূর্ণ সামঞ্জস্যপূর্ণ' if _diff < 1.0 else '⚠️ পার্থক্য দেখা দাও'})")

# ============================================================
# অংশ ১ — লিড-ভেদে মিডিয়ান টাইমিং (সব রেকর্ড)
# ============================================================
print("\n=== অংশ ১: লিড-ভেদে মিডিয়ান টাইমিং (ms; onset/offset R-সাপেক্ষে) ===")
print(f"{'লিড':5s} {'onset_rel_R':>12s} {'offset_rel_R':>13s} {'QRS_dur':>8s} {'QRS_dur_ext':>12s} {'NaN%':>6s}")
lead_rows = []
for L in LEAD_NAMES_LOCAL:
    c_on, c_off = f"{L}_QRS_Onset_Rel_R", f"{L}_QRS_Offset_Rel_R"
    c_d, c_de = f"{L}_QRS_Duration", f"{L}_QRS_Duration_Extended"
    if c_on not in df_ok.columns:
        continue
    on_m = df_ok[c_on].median() * MS
    off_m = df_ok[c_off].median() * MS
    d_m = df_ok[c_d].median() * MS if c_d in df_ok.columns else np.nan
    de_m = df_ok[c_de].median() * MS if c_de in df_ok.columns else np.nan
    nanp = df_ok[c_d].isna().mean() * 100 if c_d in df_ok.columns else np.nan
    lead_rows.append((L, on_m, off_m, d_m, de_m, nanp))
    print(f"{L:5s} {on_m:11.0f}  {off_m:11.0f}   {d_m:7.0f} {de_m:11.0f} {nanp:6.1f}")

lr = pd.DataFrame(lead_rows, columns=["lead", "on", "off", "dur", "dur_ext", "nan"])
print(f"\n   ▸ সবচেয়ে আগের median-onset: {lr.loc[lr['on'].idxmin(), 'lead']} "
      f"({lr['on'].min():.0f} ms) | সবচেয়ে দেরির median-offset: {lr.loc[lr['off'].idxmax(), 'lead']} "
      f"(+{lr['off'].max():.0f} ms)")
print(f"   ▸ per-lead duration মিডিয়ান-পরিসর: {lr['dur'].min():.0f}–{lr['dur'].max():.0f} ms "
      f"(স্বাভাবিক প্রকৃত QRS ≈ 80–100 ms)")

# ============================================================
# অংশ ২ — Global-এর উপাদান-বিভাজন (overall ও NORM-আলাদা)
#   Global(বর্তমান) ≈ নিজস্ব per-lead মাপ + onset-চরম + offset-চরম (+ অবশিষ্ট)
# ============================================================
def _print_decomp(sub, tag):
    s = sub.dropna(subset=["G_current", "c_self"])
    if len(s) < 10:
        print(f"   ({tag}: পর্যাপ্ত রেকর্ড নেই)")
        return
    print(f"\n   — {tag} (n={len(s)}) —")
    print(f"   Global (বর্তমান min/max) মিডিয়ান: {s['G_current'].median():5.0f} ms")
    print(f"     = নিজস্ব per-lead duration-এর মিডিয়ান: {s['c_self'].median():5.0f} ms"
          f"   ← delineation-এর নিজের মাপ")
    print(f"     + onset-পার্শ্ব চরম (median−min):  +{s['c_onset_extreme'].median():4.0f} ms"
          f"   ← ১২ লিডের min-নেওয়ার জট")
    print(f"     + offset-পার্শ্ব চরম (max−median): +{s['c_offset_extreme'].median():4.0f} ms"
          f"   ← ১২ লিডের max-নেওয়ার জট")
    print(f"   Global (robust মিডিয়ান) মিডিয়ান: {s['G_robust'].median():5.0f} ms")

print("\n=== অংশ ২: Global_QRS_Duration-এর উপাদান-বিভাজন ===")
_print_decomp(df_ok, "সব রেকর্ড")
_norm = df_ok[df_ok["_label"] == "NORM"]
if len(_norm):
    _print_decomp(_norm, "শুধু NORM — এখানেই সত্যিকারের রেফারেন্স")
print("   পাঠ: নিজস্ব মাপ ~৯০–১০৫ ms হলে delineation সুस्थ → জট মূলত min/max অ্যাগ্রিগেশনে।")
print("        নিজস্ব মাপ-ই ≥১১৫–১২০ ms হলে per-lead onset/offset-এ systematic জট আছে।")

# ============================================================
# অংশ ৩ — কোন লিড চরম মান চালায় (min-onset / max-offset)
# ============================================================
print("\n=== অংশ ৩: কোন লিড min-onset / max-offset চালায় (রেকর্ড-শতাংশ) ===")
_vc_on = df_ok["on_lead"].value_counts(normalize=True) * 100
_vc_off = df_ok["off_lead"].value_counts(normalize=True) * 100
for L in LEAD_NAMES_LOCAL:
    print(f"   {L:4s}: min-onset {_vc_on.get(L, 0.0):5.1f}%  |  max-offset {_vc_off.get(L, 0.0):5.1f}%")
print("   পাঠ: এক-দুই লিডে চরম জমে থাকলে সেই লিডের delineation-স্বভাব দায়ী;")
print("        সমান ছড়িয়ে থাকলে সাধারণ per-lead জিটারেরই order-statistic প্রকাশ।")

# ============================================================
# অংশ ৪ — ৬টি সংজ্ঞায় wide-QRS (≥120 ms) হার, শ্রেণিভেদে
# ============================================================
print("\n=== অংশ ৪: wide-QRS (≥120 ms) হার — ছয়টি সংজ্ঞার তুলনা ===")
wide_defs = {
    "(ক) বর্তমান min/max Global":        df_ok["G_current"],
    "(খ) robust মিডিয়ান Global":        df_ok["G_robust"],
    "(গ) মিডিয়ান per-lead duration":     df_ok["dur_med"],
    "(ঘ) robust+extended Global":        df_ok["G_robust_ext"],
    "(ঙ) মিডিয়ান per-lead extended":    df_ok["dur_med_ext"],
    "(চ) QRS_Duration_Max (বিদ্যমান)":   df_ok["QRS_Duration_Max"] * MS if "QRS_Duration_Max" in df_ok.columns else pd.Series(np.nan, index=df_ok.index),
}
def_rows = []
for name, series in wide_defs.items():
    _w = (series >= 120.0) & series.notna()
    entry = {"সংজ্ঞা": name}
    entry["overall"] = _w.mean() * 100
    if df_ok["_label"].notna().any():
        for cls in ["CD", "HYP", "MI", "NORM", "STTC"]:
            m = df_ok["_label"] == cls
            entry[cls] = (100.0 * _w[m].mean()) if m.any() else np.nan
    def_rows.append(entry)

df_wide = pd.DataFrame(def_rows).set_index("সংজ্ঞা")
_fmt = {c: (lambda v: f"{v:5.1f}" if pd.notna(v) else "   - ") for c in df_wide.columns}
print(df_wide.to_string(formatters=_fmt))
print("   পাঠ: সঠিক সংজ্ঞা সেটিই — NORM-এ ≈০–৫% এবং CD স্পষ্টভাবে সর্বোচ্চ;")
print("        robust সংজ্ঞাগুলো NORM শুদ্ধ করে তোলে কিনা, extended CD ধরে রাখে কিনা — দেখো।")

# ============================================================
# অংশ ৫ — QT / QTc স্বাস্থ্য (onset-জট QT-তে চাপেছে কিনা)
# ============================================================
print("\n=== অংশ ৫: QT / QTc স্বাস্থ্য-পরখ ===")
if "HRV_RR_Interval" in df_ok.columns:
    _rr = df_ok["HRV_RR_Interval"].median()
    print(f"   HRV_RR_Interval মিডিয়ান: {_rr:.3f} s (HR ≈ {60.0/_rr:.0f} bpm)")
_qt_cols = [f"{L}_QT_Interval" for L in LEAD_NAMES_LOCAL if f"{L}_QT_Interval" in df_ok.columns]
if _qt_cols:
    df_ok["_qt_med"] = df_ok[_qt_cols].median(axis=1)
    print(f"   per-lead QT-এর cross-lead মিডিয়ান: median {df_ok['_qt_med'].median()*MS:.0f} ms"
          f"  (রেফারেন্স: এই RR-এ normal QT ≈ ৩৬০–৩৯০ ms)")
for _c, _nm in [("II_QT_Interval", "II_QT"), ("II_QTc_Bazett", "II_QTc_Bazett"),
                ("II_QTc_Fridericia", "II_QTc_Fridericia")]:
    if _c in df_ok.columns:
        s = df_ok[_c].dropna()
        extra = ""
        if "QTc" in _nm:
            extra = (f" | >450ms: {(s > 0.450).mean()*100:.1f}% | >500ms: {(s > 0.500).mean()*100:.1f}%")
        print(f"   {_nm}: median {s.median()*MS:.0f} ms{extra}")
print("   পাঠ: QTc মিডিয়ান ~৪১০–৪২০ ms-এর উপরে দীর্ঘস্থায়ী হলে onset-জট QT পর্যন্ত পৌঁছেছে —")
print("        তখন ফিক্সে QT-তেও একই সংশোধন প্রযোজ্য হবে কিনা সিদ্ধান্ত নিতে হবে।")

# ============================================================
# রায়-নির্দেশিকা
# ============================================================
print("""
================================================================
সিদ্ধান্ত-নিয়ম (চিকিৎসা নয়, পরিমাপ-বিজ্ঞান):
  🟢 নিজস্ব duration ≈ ৯০–১০৫ms + চরম-অংশ ≈ ৪০–৬০ms → জট min/max
     অ্যাগ্রিগেশনে → ফিক্স: robust মিডিয়ান অ্যাগ্রিগেশন (ছোট, নিরাপদ)।
  🟠 নিজস্ব duration-ই ≥১১৫ms (NORM-এ) → per-lead onset/offset-এ
     systematic জট → onset/offset-টাইটেনিংও লাগবে (QT-প্রভাব ঝুঁকিসহ)।
  🔵 QTc median স্বাভাবিকের মধ্যে থাকলে QT পৃথকভাবে ধরা অপ্রয়োজনীয়;
     ফুলে থাকলে QRS-ফিক্সের প্রভাব QT-তেও মাপতে হবে।
  আউটপুট পুরোটা পাঠাও — সংখ্যা দেখে ফিক্স চূড়ান্ত হবে।
================================================================
""")

