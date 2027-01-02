import pandas as pd
import numpy as np

MODEL_CSV = "/content/drive/MyDrive/PTB-XL Dataset Analysis/ECG_Master_Features_MODEL_ready.csv"
df = pd.read_csv(MODEL_CSV)
LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

# ── ১) আকার ─────────────────────────────────────────────
print("=" * 66)
print(f"আকার: {df.shape[0]} রো × {df.shape[1]} কলাম")
print("=" * 66)

# ── ২) লেবেল/টার্গেট কলাম ও শ্রেণি-বণ্টন ─────────────────
label_cols = ["Disease_Name", "Disease_Label_Encoded",
              "Disease_CD", "Disease_HYP", "Disease_MI", "Disease_NORM", "Disease_STTC"]
print("\n── ২) লেবেল কলাম (এগুলো X-এ যাবে না — শুধু টার্গেট) ──")
print([c for c in label_cols if c in df.columns])
print("\nশ্রেণি-বণ্টন:")
print(df["Disease_Name"].value_counts().to_string())
print("\nএনকোডিং রেফারেন্স:", dict(enumerate(sorted(df["Disease_Name"].unique()))))

# ── ৩) per-lead ফিচার-পরিবার (১২ লিড × কী কী মেট্রিক) ────
suffixes = {}
for c in df.columns:
    for L in LEAD_NAMES:
        if c.startswith(f"{L}_"):
            suffixes.setdefault(c[len(L) + 1:], []).append(c)
            break

print("\n── ৩) per-lead ফিচার-পরিবার (প্রতি মেট্রিক কয় লিডে + NaN%) ──")
rows = []
for sfx in sorted(suffixes):
    cols = suffixes[sfx]
    nanpct = df[cols].isna().mean().mean() * 100
    rows.append((sfx, len(cols), round(nanpct, 1)))
per_lead_total = sum(len(v) for v in suffixes.values())
print(f"{'ফিচার (প্রতি লিডে)':38s} {'লিড-সংখ্যা':>10s} {'গড়_NaN%':>9s}")
for sfx, n, npc in rows:
    mark = "  ← উচ্চ NaN" if npc > 30 else ""
    print(f"{sfx:38s} {n:10d} {npc:9.1f}{mark}")
print(f"\n   per-lead মোট কলাম: {per_lead_total}")

# ── ৪) গ্লোবাল/রেকর্ড-লেভেল কলাম (লিড-বহির্ভূত সব) ────────
per_lead_set = {c for v in suffixes.values() for c in v}
extra_cols = [c for c in df.columns if c not in per_lead_set]
print("\n── ৪) গ্লোবাল / রেকর্ড-লেভেল / লেবেল কলাম ──")
for c in extra_cols:
    if df[c].dtype == object:
        info = f"টেক্সট (যেমন: {df[c].dropna().iloc[0] if df[c].notna().any() else '—'})"
    else:
        info = f"NaN {df[c].isna().mean()*100:.1f}% | median {df[c].median():.4g}"
    print(f"   {c:46s} {info}")

# ── ৫) উচ্চ-NaN কলামের তালিকা (৩০%+) ─────────────────────
print("\n── ৫) যেসব কলামে NaN ৩০%+ (জেনে রাখা জরুরি) ──")
hi_nan = [(c, df[c].isna().mean() * 100) for c in df.columns
          if c not in label_cols + ["ECG_ID"] and df[c].isna().mean() > 0.30]
if hi_nan:
    for c, p in sorted(hi_nan, key=lambda x: -x[1]):
        print(f"   {c:46s} NaN {p:.1f}%")
else:
    print("   কোনোটিতেই নেই ✓")

# ── ৬) প্রথম রেকর্ডের নমুনা মান (মূল ক্লিনিক্যাল কলামে) ────
print("\n── ৬) নমুনা: প্রথম রেকর্ডের কিছু মূল মান ──")
key_cols = ["ECG_ID", "Disease_Name", "Heart_Rate_BPM", "II_QRS_Duration",
            "Global_QRS_Duration_MedianPerLead", "Global_QRS_Duration_MedianPerLead_Extended",
            "II_QT_Interval", "II_QTc_Fridericia", "II_PR_Interval",
            "Frontal_QRS_Axis_Degrees", "Sokolow_Lyon_Index", "Cornell_Voltage",
            "Cornell_Voltage_Duration_Product_Clean", "V1_P_Terminal_Force_mm_s",
            "Leads_With_ST_Depression", "Leads_With_T_Inversion", "HRV_SDNN"]
for c in key_cols:
    if c in df.columns:
        print(f"   {c:46s} : {df[c].iloc[0]}")