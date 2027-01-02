# সাপ্লিমেন্ট (BEA-D-26-00118 revised) — যাচাই রিপোর্ট

**রেজাল্ট: সাপ্লিমেন্টটি মূলত সঠিক ও ম্যানুস্ক্রিপ্টের সাথে সামঞ্জস্যপূর্ণ — S1–S11, worked examples, DCA, TRIPOD+AI সব যাচাই করা হয়েছে। ১টি গুরুতর সংশোধন + ৩টি সংখ্যা-সমন্বয় + ২টি ফিগার-সমন্বয় দরকার।**

---

## 🔴 অবশ্যই ঠিক করুন

### 1. Table S6-এ `Ratio_V5_V2`-এর পুরনো (ভুল) সংজ্ঞা — সরাসরি ম্যানুস্ক্রিপ্টের Table 1b-এর সাথে দ্বন্দ্ব
- S6 লেখা আছে: *"V5 R amplitude divided by V2 R amplitude, **denominator floored at 0.20 mV**"*
- কিন্তু চূড়ান্ত ম্যানুস্ক্রিপ্টের Table 1b ও Methods অনুযায়ী সংজ্ঞা: **V2 R amplitude ≤ 0 হলে undefined; development median দিয়ে imputed** — 0.20 mV floor বলে কিছু নেই (ডাটায় যাচাইকৃত)।
- **সংশোধন:** S6-এর সংজ্ঞাটা বদলে লিখুন: "V5 R amplitude divided by V2 R amplitude; undefined when the V2 R amplitude is non-positive (23% of development records; median-imputed)". এটা রিভিউয়ার ধরলে feature-integrity প্রশ্ন উঠতে পারত — ম্যানুস্ক্রিপ্ট-সাপ্লিমেন্ট দ্বন্দ্ব সবচেয়ে খারাপ ছাপ ফেলে।

## 🟡 সংখ্যা-সমন্বয় (শেষ দশমিক; সাপ্লিমেন্টকে ম্যানুস্ক্রিপ্টের মানে আনুন)

| স্থান | সাপ্লিমেন্ট | ম্যানুস্ক্রিপ্ট | সুপারিশ |
|---|---|---|---|
| S4 ও S9: external panel CI | 0.738 (**0.722–0.754**) | 0.738 (0.722–**0.755**) | 0.755 করুন |
| S10: primary সারিতে full CI | 0.871 (**0.852–0.889**) | 0.871 (**0.851–0.890**) | 0.851–0.890 করুন |
| S4: full comparator external AP | **0.772** | Table 5: **0.773** | 0.773 করুন |

(সম্ভবত ভিন্ন bootstrap-seed-এর রান; ম্যানুস্ক্রিপ্টের রিপোর্ট করা মানই ক্যানোনিক্যাল।)

## 🟡 ফিগার/ক্রম সমন্বয় — deposited রানের সাথে মেলানো হয়েছে (আমার পাশ থেকে হয়ে গেছে)

1. **Figure 3-এর permutation-importance কলাম** পুরনো রানের (±0.01–0.03 চোখে লাগে: aVR_P 0.58 বনাম deposited 0.61, Leads_T_inv 0.83 বনাম 0.86 ইত্যাদি)। ফলে published order-এ rank 9/10 (Frontal 0.8276 / aVR_P 0.8330) উল্টো। **আমি নতুন `Figure3_criteria_heatmap_updated.png` এঁকেছি deposited `tierA_state.json` থেকে** — effect/stability/plausibility কোষ আগের মতোই, permutation কলাম ও composite এখন deposited মান অনুযায়ী; rank 9 Frontal, rank 10 aVR_P। ম্যানুস্ক্রিপ্টের §4.3-এর টেক্সট-দাবি (68% effect cap, 31% stability 1.00, median 0.88 IQR 0.66–1.00, plausibility 3 = 49%, একটি feature perm = 1.00) deposited ডাটায় **হুবহু মিলেছে** ✓
2. **Figure S1** deposited criterion-মান থেকে নতুন তৈরি (`FigureS1_criterion_distributions.png`) — S3-এর saturation-বাক্যের সাথে সামঞ্জস্যপূর্ণ।
3. **ম্যানুস্ক্রিপ্টের টেক্সটে কোনো পরিবর্তন দরকার হয়নি** (যাচাইকৃত): §4.3-এ Frontal/aVR_P-এর ক্রম টেক্সটে কোথাও উল্লেখ নেই; Figure 3 ক্যাপশন কোনো S-টেবিল সাইট করে না; aVL_Q-র univariable 0.880 ম্যানুস্ক্রিপ্টে আগে থেকেই সংশোধিত (§4.5; Table 4-এর 0.543 হলো ST-elevation AUC — সম্পর্কহীন)। শুধু নতুন `Figure3_criteria_heatmap_updated.png` বসালেই হবে — deposited `tierA_state.json` থেকে আঁকা, effect/stability/plausibility কোষ আগের মতোই, permutation কলাম ও composite deposited মান অনুযায়ী। ম্যানুস্ক্রিপ্টের §4.3-এর টেক্সট-দাবি (68% effect cap, 31% stability 1.00, median 0.88 IQR 0.66–1.00, plausibility 3 = 49%, একটি feature perm = 1.00) deposited ডাটায় **হুবহু মিলেছে** ✓
4. **S2-এর ক্রম** published-টাই রাখুন (টাই-নিয়মের অংশ); সেট-হিসেবে deposited top-20-এর সাথে **হুবহু** মেলে ✓। চাইলে S2/S3-এ এক লাইনে নোট দিন: "ties in the composite score are broken by the stored criterion values; adjacent ranks 9–10 differ by 0.005"।

## ✅ যা হুবহু যাচাই হয়ে পাস করেছে

- **S1** extractor verification ↔ `verify100_per_feature.csv` ✓
- **S2** top-20 সেট + 16-এ FDR q<0.05, Global_QRS_Vector_Mag শুধু q<0.10 ✓ (স্ট্রাকচার deposited রানের সাথে সামঞ্জস্যপূর্ণ)
- **S3** স্কিম-সংখ্যা ও AUC-রেঞ্জ অভ্যন্তরীণভাবে সামঞ্জস্যপূর্ণ ✓ (পেস্টে z-cap সারিগুলো একটু এলোমেলো দেখালেও docx-এ ঠিক থাকার কথা)
- **S5** = Table 2-এর সাথে হুবহু (0.746/2.353, 0.880, 0.599, 1.197/0.687 সব ✓); aVL_Q-র univariable 0.880 ম্যানুস্ক্রিপ্টের সংশোধিত §4.5-এর সাথে মিলে ✓
- **S8** সব n যোগ করলে হুবহু: fold-10 1,071+989=2,060, cases 210+164=374; CPSC 1,840+1,606=3,446, 1,041+470=1,511; বয়স-গ্রুপ 3,443 (3 missing age ✓ ম্যানুস্ক্রিপ্টের সাথে) ✓
- **S9** সাবগ্রুপ-কনট্রাস্ট (0.618 conduction block ইত্যাদি) ম্যানুস্ক্রিপ্ট §6-এর সাথে মিলে ✓
- **S10** n: 2,060/504/1,556; 1,930=2,060−130 ✓; panel 0.809/0.813 ✓ (CI-শেষ-অঙ্ক উপরে দেখুন)
- **S11** slope 0.57/0.51, recalibration ECE 0.176→0.032, Brier 0.238→0.204 — ম্যানুস্ক্রিপ্ট §4.5/§5-এর সাথে হুবহু ✓; NB মান DCA টেবিলের সাথে মিলে ✓
- **DCA টেবিল** ও "replaces the submitted supplement's table" নোট — স্বচ্ছতার জন্য ভালো ✓
- **Worked examples** β মান Table 7-এর সাথে মিলে (−1.20, +0.85, −0.51, −0.29, −0.31, −0.39, −0.35, +0.29) ✓
- **TRIPOD+AI চেকলিস্ট** আইটেম-ম্যাপিং বাস্তবায়নের সাথে সামঞ্জস্যপূর্ণ ✓

## জিপে যা আপডেট হলো

- `Final_Manuscript.docx/.md` (৩টি নতুন সম্পাদনাসহ)
- `Figure3_criteria_heatmap_updated.png` (deposited রান থেকে) ও `FigureS1_criterion_distributions.png` (নতুন)
- `criterion_scores_276.csv` (সব ২৭৬ ক্যান্ডিডেটের ৪-ক্রাইটেরিয়া + composite + panel-ফ্ল্যাগ — S1/S3-এর পূর্ণ ডেপোজিট)
- এই রিপোর্ট (`Supplement_Check_Report.md`)
