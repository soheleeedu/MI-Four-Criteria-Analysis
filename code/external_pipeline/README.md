# External Validation Pipeline (CPSC-Extra)

এই স্ক্রিপ্টগুলো আগের সেশনে যেভাবে external ফল (panel AUC 0.738, full 0.813) তৈরি করেছিল সেই চেইনের পুনরুৎপাদন। 11, 12, 13a, 14, 15, 16 নম্বর স্ক্রিপ্টগুলো সেশনের **হুবহু (verbatim)** কপি; 13 নম্বরটি গঠন-অনুযায়ী পুনর্নির্মিত wrapper।

## দ্রুততম পথ (Colab / Linux) — এক কমান্ডে সব

```bash
pip install -q gdown neurokit2 wfdb tqdm
python run_external_on_colab.py     # ZIP একই ফোল্ডারে রাখুন; বাকি সব স্বয়ংক্রিয়
```
এটি নিচের ধাপ ১–৫ স্বয়ংক্রিয়ভাবে চালায়, শেষে ৩টি বাদ পড়া ফিগার `figures/`-এ বসায়
(fig4_external_roc, figS_external_calibration_bins, figS_external_transport_shift)।
Checkpoint-সহ: মাঝপথে থেমে গেলে আবার চালালে resume হয়।

## চালানোর ক্রম

```
# 0. ভেতরের দুই স্ক্রিপ্টের default path আপনার লেআউট অনুযায়ী বসান
#    (আগের সেশনে path ছিল /home/user/ecg_reanalysis/...)

# 1. raw CPSC-Extra ডাউনলোড (~500 MB, 3,453 record)
python 12_download_cpsc_extra.py

# 2. মূল fixed_file extractor দিয়ে ফিচার extraction
#    (Cell-41 + fQRS Cell-52; NeuroKit2/wfdb লাগবে: pip install neurokit2 wfdb tqdm)
python 13_extract_cpsc_extra_features.py
# বা resume-সুবিধাসহ: python 13a_preextract_downloaded_cpsc.py

# 3. frozen model family তৈরি (16 exact + 20/25/50 reconstructed + full)
#    আগে internal refit চালিয়ে /tmp/frozen_internal.joblib বানাতে হবে:
#    ../01_fit_internal_models_and_figures.py
python 14_prepare_frozen_panel_family.py

# 4. মূল evaluation — AUC, subgroup, locked threshold, calibration, DCA,
#    contrasts, feature-transport audit (5,000 record-level bootstrap)
python 15_evaluate_cpsc_exact_external.py

# 5. ফিগার ৫টি (ROC, calibration, DCA, AUC-by-panel, transport shift)
python 16_plot_external_validation.py
```

## রানটাইম সতর্কতা

- Extraction ধাপে প্রতি record-এ ~1–2 সেকেন্ড লাগে। ২০ core-এ ~৫–১০ মিনিট; **২ core-এ ~1.5–2 ঘণ্টা**। Colab-এ চালানোই দ্রুততম।
- `/tmp/sources/model.csv` (ECG_MODEL_ready...) internal refit-এর ইনপুট — Google Drive থেকে আবার নামাতে হবে নতুন সেশনে।

## প্রত্যাশিত ফল (আগের সেশনের যাচাইকৃত মান)

| চেক | মান |
|---|---|
| RAW records | 3,453 |
| Manuscript-count cohort | 3,446 (excl 4+3) |
| MI / controls | 1,511 / 1,935 |
| Acute-pattern / old-MI | 343 / 1,168 |
| Panel 16 external AUC | 0.738 (0.722–0.755) |
| Full 276 external AUC | 0.813 (0.798–0.828) |
| Full − panel | 0.075 (0.062–0.089), p<0.001 |

13_extract wrapper-এর `zero_valid_beat_leads()` ফাংশনটি per-lead `Valid_Beats` column খোঁজে; আপনার Cell-41 output-এ column নাম ভিন্ন হলে সেখানে ছোট সমন্বয় লাগতে পারে (আগের সেশনে `Leads_With_Zero_Valid_Beats` ছিল — postprocess cell দেখুন)।
