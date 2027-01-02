import pandas as pd

FINAL_CSV = "/content/drive/MyDrive/PTB-XL Dataset Analysis/ECG_Master_Features_Fixed_File_FINAL.csv"
MODEL_CSV = "/content/drive/MyDrive/PTB-XL Dataset Analysis/ECG_Master_Features_MODEL_ready.csv"

LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
df = pd.read_csv(FINAL_CSV)
print("শুরু:", df.shape)

# ── ১) HRV forensic ফিল্টার: median-RR বনাম peak-count ব্যবধান >10 bpm রেকর্ড বাদ ──
mask_ok = (df["Heart_Rate_BPM"] - df["HR_By_Peak_Count"]).abs() <= 10
print(f"HRV ফিল্টারে বাদ: {(~mask_ok).sum()} রেকর্ড ({(~mask_ok).mean()*100:.1f}%)")
df = df[mask_ok].reset_index(drop=True)

# ── ২) drop-তালিকা (QC-নির্ধারিত) ──
drop_cols = (
    [f"{L}_Delineate_Error" for L in LEAD_NAMES] +              # সব-NaN diagnostic কলাম
    [f"{L}_Fragmented_QRS_Fraction" for L in LEAD_NAMES] +      # প্রক্সি ব্যর্থ — QC-এর ⚠️১
    ["Leads_With_Zero_Valid_Beats", "Global_Min_Lead_Valid_Fraction",  # near-constant
     "Global_QRS_Activation_Window",                             # ডুপ্লিকেট কলাম
     "Global_QRS_Duration", "Global_QRS_Duration_Extended",      # অ্যাক্টিভেশন-উইন্ডো — MedianPerLead-ই প্রাথমিক
     "QRS_Duration_Max",                                         # per-lead max-জিটারে ফুলা
     "Ref_Lead", "HR_By_Peak_Count", "BMI"]                      # টেক্সট/ফিল্টার-সরঞ্জাম/৬৯% NaN
)
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# ── ৩) ঐচ্ছিক শুদ্ধ Cornell product (QRS-স্থিতিকাল এখন প্রাথমিক মেট্রিকে) ──
if "Cornell_Voltage" in df.columns and "Global_QRS_Duration_MedianPerLead_Extended" in df.columns:
    df["Cornell_Voltage_Duration_Product_Clean"] = (
        df["Cornell_Voltage"] * df["Global_QRS_Duration_MedianPerLead_Extended"] * 1000)
    df = df.drop(columns=["Cornell_Voltage_Duration_Product"])

df.to_csv(MODEL_CSV, index=False)
print("সেভ:", df.shape, "→", MODEL_CSV)