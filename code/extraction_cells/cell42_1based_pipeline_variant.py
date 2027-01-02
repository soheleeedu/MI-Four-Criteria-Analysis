# ============================================================
# Smoke Test — সম্পূর্ণ সংস্করণ
# পূর্বশর্ত: একই Colab সেশনে fixed_file.py-এর পুরো কোড আগে রান করা
# (সব ফাংশন/কনস্ট্যান্ট মেমরিতে); প্রথমবার হলে →  !pip -q install wfdb
#
# যা যাচাই হয় (~৫০০ ফাইলে):
#   ১) coverage — NaN-হার সহ্য-সীমার মধ্যে কিনা
#   ২) pathological Q — ক্লিনিক্যাল সংজ্ঞায় (territory ≥2 contiguous, aVR/V1 বাদ)
#   ৩) ST/T মডিউল — ST-dep/elev হার, II-লিড median মান
#   ৪) QRS-axis / V1 PTFV1 / biphasic-P
#   ৫) ওয়াইড-QRS প্রসারিত মেট্রিক — CD বনাম NORM তুলনা
#   ৬) লিড-ভেদে Q_R hit-মানচিত্র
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
        "   (২) তারপর এই smoke সেল রান করো।\n"
        "   দ্রষ্টব্য: Colab রানটাইম রিস্টার্ট হলে সব সংজ্ঞা হারায় — তখন (১) আবার করতে হবে।"
    )
_ver = globals().get("PIPELINE_ID", "অজানা — fixed_file.py লোড হয়নি")
print(f"✓ পাইপলাইন-সংজ্ঞা পাওয়া গেছে (PIPELINE_ID = {_ver}) — smoke শুরু হচ্ছে।")

N_SMOKE = 500  # চাইলে বাড়াও (1000)

# ============================================================
# অংশ ১ — এক্সট্রাকশন (৫০০ ফাইল)
# ============================================================
df_meta_smoke = pd.read_csv(METADATA_CSV).head(N_SMOKE)
print(f"➡️ {len(df_meta_smoke)} টি ফাইলে smoke test চলছে...\n")

rows = []
for _, row in df_meta_smoke.iterrows():
    rows.append(process_single_ecg(row.to_dict(), EXTRACT_DIR))
df_s = pd.DataFrame(rows)
print("✅ এক্সট্রাকশন সম্পন্ন।\n")

LEAD_NAMES_LOCAL = globals().get("LEAD_NAMES",
                                 ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
                                  'V1', 'V2', 'V3', 'V4', 'V5', 'V6'])

# ============================================================
# অংশ ২ — error ও coverage রিপোর্ট
# ============================================================
n_err = int(df_s["Status"].notna().sum()) if "Status" in df_s.columns else 0
print(f"Status-error রেকর্ড: {n_err}/{len(df_s)}")

delineate_cols = [f"{L}_Delineate_Error" for L in LEAD_NAMES_LOCAL
                  if f"{L}_Delineate_Error" in df_s.columns]
if delineate_cols:
    n_del = int(df_s[delineate_cols].notna().sum().sum())
    print(f"Delineate_Error entries: {n_del}")
    if n_del:
        for c in delineate_cols:
            vc = df_s[c].dropna().value_counts().head(2)
            if len(vc):
                print(f"   {c}: {dict(vc)}")

def nanpct(cols):
    cols = [c for c in cols if c in df_s.columns]
    return df_s[cols].isna().mean().mean() * 100 if cols else np.nan

print("\n📊 Coverage রিপোর্ট:")
checks = [
    ("Q_R_Ratio (12 লিড)",   nanpct([f"{L}_Q_R_Ratio" for L in LEAD_NAMES_LOCAL]),   "লক্ষ্য: <20%"),
    ("S_Amplitude (12 লিড)", nanpct([f"{L}_S_Amplitude" for L in LEAD_NAMES_LOCAL]), "লক্ষ্য: <20%"),
    ("Q_Amplitude (12 লিড)", nanpct([f"{L}_Q_Amplitude" for L in LEAD_NAMES_LOCAL]), "লক্ষ্য: <20%"),
    ("T_Amplitude (12 লিড)", nanpct([f"{L}_T_Amplitude" for L in LEAD_NAMES_LOCAL]), "লক্ষ্য: <30%"),
    ("ST80_Level (12 লিড)",  nanpct([f"{L}_ST80_Level" for L in LEAD_NAMES_LOCAL]),  "লক্ষ্য: <40%"),
]
for name, pct, ref in checks:
    print(f"   {name:26s} NaN {pct:5.1f}%   ({ref})")

if "Sokolow_Lyon_Index" in df_s.columns:
    v = int(df_s["Sokolow_Lyon_Index"].notna().sum())
    print(f"   Sokolow_Lyon_Index valid: {v}/{len(df_s)}")

# ============================================================
# অংশ ৩ — Pathological Q: QC-এর আসল সংজ্ঞা (≥2 contiguous, aVR/V1 বাদ)
# ============================================================
TERRITORIES = {
    "inferior": ["II", "III", "aVF"],
    "lateral": ["I", "aVL", "V5", "V6"],
    "anterior": ["V2", "V3", "V4"],
}

def has_pathological_q(r, thr=0.25):
    for leads in TERRITORIES.values():
        hits = sum(1 for L in leads
                   if pd.notna(r.get(f"{L}_Q_R_Ratio", np.nan))
                   and r[f"{L}_Q_R_Ratio"] > thr)
        if hits >= 2:
            return True
    return False

df_s["_pq"] = df_s.apply(has_pathological_q, axis=1)

# --- label মার্জ ---
try:
    _meta = df_meta_smoke.copy()
    _meta["ecg_id"] = _meta["ecg_id"].astype(str).str.replace(r"\D", "", regex=True).astype(int)
    df_s["_label"] = df_s["ECG_ID"].astype(str).str.replace(r"\D", "", regex=True).astype(int).map(
        _meta.set_index("ecg_id")["primary_label"])
    df_s["_label"] = df_s["_label"].astype(str).str.strip()
except Exception as e:
    print(f"\n(label মার্জ হয়নি: {e} — শুধু overall দেখানো হলো)")
    df_s["_label"] = np.nan

print("\n=== Pathological Q (territory, ≥2 contiguous, aVR/V1 বাদ) ===")
print(f"Overall: {df_s['_pq'].mean()*100:.1f}%  (n={len(df_s)})")

if df_s["_label"].notna().any():
    gb = df_s.groupby("_label")["_pq"].agg(["mean", "size"])
    gb["হার_%"] = (gb["mean"] * 100).round(1)
    print(gb[["হার_%", "size"]].to_string())
else:
    print("(label নেই — class-ভেদে দেখা সম্ভব না)")

# ============================================================
# অংশ ৩খ — ST/T মডিউল যাচাই (মূল ক্লিনিক্যাল মেট্রিক সরাসরি)
# ============================================================
print("\n=== ST/T মডিউল যাচাই ===")
NON_AVR = [L for L in LEAD_NAMES_LOCAL if L != "aVR"]

st_cols = [f"{L}_ST80_Level" for L in NON_AVR if f"{L}_ST80_Level" in df_s.columns]
if st_cols:
    n_dep = (df_s[st_cols] <= -0.10).sum(axis=1)
    df_s["_stdep2"] = n_dep >= 2
    print(f"≥2 লিডে ST-dep (ST80 ≤ −0.10, aVR বাদ): {df_s['_stdep2'].mean()*100:.1f}% "
          f"(লক্ষ্য: <30%)")
    if df_s["_label"].notna().any():
        gb2 = df_s.groupby("_label")["_stdep2"].agg(["mean", "size"])
        gb2["হার_%"] = (gb2["mean"] * 100).round(1)
        print(gb2[["হার_%", "size"]].to_string())
    elev2 = ((df_s[st_cols] >= 0.10).sum(axis=1) >= 2).mean() * 100
    print(f"≥2 লিডে ST-elevation (≥ +0.10): {elev2:.1f}%  (সন্দেহ-রেখা: >35%)")

if "II_T_Amplitude" in df_s.columns:
    s = df_s["II_T_Amplitude"].dropna()
    print(f"II_T_Amplitude: mean {s.mean():+.3f} | median {s.median():+.3f} mV "
          f"(স্বাভাবিক ≈ +0.15–0.45)")
    tin = s[(s <= -0.10)]
    print(f"II_T_Amplitude ≤ −0.10: {len(tin)/max(len(s),1)*100:.1f}%")

for col_name, thr in [("II_ST_J_Level", None), ("II_ST_Level", None), ("II_ST80_Level", None)]:
    if col_name in df_s.columns:
        s = df_s[col_name].dropna()
        print(f"{col_name}: NaN {df_s[col_name].isna().mean()*100:.1f}% | "
              f"median {s.median():+.3f} | ≤−0.10: {(s<=-0.10).mean()*100:.1f}% | "
              f"≥+0.10: {(s>=0.10).mean()*100:.1f}%")
print("(লক্ষ্য: II-তে median ≈ 0 ± 0.05; ≤−0.10 ও ≥+0.10 দুটোই এক-অঙ্কের মাঝামাঝি)")

# ============================================================
# অংশ ৩গ — QRS-Axis / V1 PTFV1 / Biphasic-P যাচাই
# ============================================================
print("\n=== QRS-Axis / V1 PTFV1 / Biphasic-P যাচাই ===")
if "Frontal_QRS_Axis_Degrees" in df_s.columns:
    _ax = df_s["Frontal_QRS_Axis_Degrees"]
    _v = _ax.dropna()
    print(f"Frontal_QRS_Axis: NaN {_ax.isna().mean()*100:.1f}% | median {_v.median():+.1f}° | "
          f"normal(−30..+90) {((_v>=-30)&(_v<=90)).mean()*100:.1f}% | "
          f"LAD {(_v<-30).mean()*100:.1f}% | RAD {(_v>90).mean()*100:.1f}%")
    print("   (তথ্য: মিশ্র জনসংখ্যায় median ~+30..+70°; NaN <5%)")
else:
    print("   ⚠️ Frontal_QRS_Axis_Degrees কলাম নেই!")

if "V1_P_Terminal_Force_mm_s" in df_s.columns:
    _cov = (df_s["V1_PTFV1_N_Valid_Beats"] >= 3).mean() * 100
    _v = df_s["V1_P_Terminal_Force_mm_s"].dropna()
    print(f"V1_PTFV1: valid-beats(≥3) coverage {_cov:.1f}% | median {_v.median():+.4f} mm·s | "
          f"≤−0.04 (প্যাথলজি-সীমা): {(_v<=-0.04).mean()*100:.1f}%")
    _bf = df_s["V1_P_Biphasic_Flag"].dropna()
    if len(_bf):
        print(f"V1_Biphasic_P: flag=1 হার {_bf.mean()*100:.1f}% (n={len(_bf)}) "
              f"(স্বাভাবিক V1-তে biphasic P সাধারণ — মোটামুটি 30–70%)")
    print("   ⚠️ গেট: coverage <40% হলে ফিচারটি low-reliability — ফুল রানের আগে জানাও।")
else:
    print("   ⚠️ V1_PTFV1 কলাম নেই — সঠিক সংজ্ঞা লোড হয়নি (fixed_file.py-এর সেল আবার রান করো)")

# ============================================================
# অংশ ৩ঘ — QRS-duration হাইব্রিড: প্রচলিত vs প্রসারিত (CD-সিগন্যাল)
# (কলাম না থাকলে এই ব্লক নিঃশব্দে এড়িয়ে যায়)
# ============================================================
if "Global_QRS_Duration_Extended" in df_s.columns:
    print("\n=== QRS-duration হাইব্রিড (প্রচলিত vs প্রসারিত) — CD সিগন্যাল ===")
    _m1 = df_s["Global_QRS_Duration"].median()
    _m2 = df_s["Global_QRS_Duration_Extended"].median()
    print(f"Global_QRS_Duration: median {_m1:.3f}s → extended {_m2:.3f}s  (Δ {_m2-_m1:+.3f}s)")
    for _gx in ["Global_QRS_Duration", "Global_QRS_Duration_Extended"]:
        df_s[f"_w"] = df_s[_gx] >= 0.120
        print(f"--- wide QRS (≥120ms) বাই [{_gx}]: overall {df_s['_w'].mean()*100:.1f}%")
        if df_s["_label"].notna().any():
            _gb = df_s.groupby("_label")["_w"].agg(["mean", "size"])
            _gb["হার_%"] = (_gb["mean"] * 100).round(1)
            print(_gb[["হার_%", "size"]].to_string())
    print("   প্রত্যাশা: extended-এ CD স্পষ্ট ঊর্ধ্বে ও ≥existing; NORM ~০–৫%-ই থাকুক।")

# ============================================================
# অংশ ৪ — লিড-ভেদে hit-মানচিত্র
# ============================================================
print("\n=== লিড-ভেদে Q_R>0.25 হার (hit কোথায় জমছে দেখো) ===")
for L in LEAD_NAMES_LOCAL:
    col = f"{L}_Q_R_Ratio"
    if col not in df_s.columns:
        continue
    s = df_s[col].dropna()
    if len(s):
        print(f"   {L:4s}: {(s > 0.25).mean()*100:5.1f}%   (median Q_R = {s.median():.3f}, n={len(s)})")

# ============================================================
# রায়-নির্দেশিকা
# ============================================================
print("""
================================================================
সিদ্ধান্ত-নিয়ম:
  🟢 ফুল রান: NORM-এ territory-হার ≤ ~10–15% এবং MI স্পষ্টভাবে বেশি।
  ⚠️  hit শুধু III/aVF-তে: নরমাল-ভ্যারিয়েন্ট inferior q সম্ভব — বলো,
      MIN_Q_DEPTH টিউন করা হবে (0.10→0.15/0.20)।
  🔴 থামো: সর্বত্র ছড়ানো হারে NORM বেশি হলে — আউটপুট পাঠাও।
================================================================
""")
