# SiHSOLD-3K: Perso-Arabic Sindhi Hate Speech, Direct Abuse, Demotivation & Sarcasm Dataset

**SiHSOLD-3K** is a curated, domain-stratified **Perso-Arabic Sindhi** toxicity and abusive-language benchmark designed for low-resource South Asian NLP research (targeting **INCCST’27**, hosted by Mehran University of Engineering and Technology [MUET], Jamshoro) and fine-tuning vocabulary-extended Sindhi transformer encoders (building on our **ACLING 2026** Sindhi tokenizer & encoder work).

It addresses key blind spots in existing South Asian toxicity corpora by combining:
1. **Standardized Perso-Arabic Sindhi script (`52`-letter normalization)** rather than Romanized or machine-translated text.
2. **Authentic Sindh socio-linguistic context** (Jamshoro/MUET/SU/LUMHS, Karachi, Hyderabad, Sukkur, Larkana, Dadu, Badin, Thar, Nawabshah, Khairpur, Shikarpur, HESCO/SEPCO, Kotri/Sukkur Barrage irrigation, SPSC/IBA merit debates, Wadera/feudal discussions, Ajrak/Bhitai culture, and Sindhi TikTok/vlogger threads).
3. **Hard Negatives & Subtle Toxicity Subtypes**, explicitly separating **Direct Insults**, **Demotivation & Youth Cyberbullying**, **Sarcasm & Proverbial Mockery**, and **Political Hostility** from non-abusive civic critique (`Hard_Negative_Critique`) and `Counter_Speech`.

---

## Current Repository Status (`3,000` Clean Balanced Rows + `550` Optional RUHSOLD Templates)

- **Clean Verified & Balanced Dataset:** **`3,000`** Perso-Arabic Sindhi rows (**`1,500` Label `0` / `1,500` Label `1` — exact 50/50 binary balance**) passing 100% of Unicode, script-purity, and cosine deduplication checks (`data/processed/sihsold_clean.csv`; `0` rejected rows).
- **Ready-to-Train Stratified Splits (`data/splits/`):** `train.csv` (`2,100`), `val.csv` (`450`), `test.csv` (`450`) stratified by `(label, target_category)` with `0` text overlap and precomputed class weights in `data/splits/label_maps.json`.
- **Optional RUHSOLD-Derived Label `1` Templates:** `550` Roman Urdu source rows (`data/batches/*_template.csv`) for optional native transcreation of explicit profanity/group-hate slurs (`ETHNICITY_TRIBE_CASTE`, `RELIGION_SECT`, `GENDER`).

---

## Repository Structure (Merged Dataset & Separate Batch Files)

```text
.
├── README.md
├── EXPERIMENT_EXECUTION_MANUAL.md        # Complete annotation codebook, SOP & benchmark protocol
├── data/
│   ├── batches/                          # Separate domain-wise CSV files (B1–B18)
│   │   ├── batch_B1_politics.csv
│   │   ├── batch_B2_direct_abuse_label0.csv
│   │   ├── batch_B2_direct_abuse_label1_template.csv
│   │   ├── batch_B3_regional_ethnic_label0.csv
│   │   ├── batch_B3_B4_B5_group_hate_label1_template.csv
│   │   ├── batch_B4_religious_label0.csv
│   │   ├── batch_B5_gender_label0.csv
│   │   ├── batch_B6_sports_media.csv
│   │   ├── batch_B7_civic_news.csv
│   │   ├── batch_B8_sarcasm_idioms.csv
│   │   ├── batch_B9_direct_insult_short.csv
│   │   ├── batch_B10_demotivation_bullying.csv
│   │   ├── batch_B11_sarcasm_mockery.csv
│   │   ├── batch_B12_campus_jobs_merit.csv
│   │   ├── batch_B13_tiktok_vloggers.csv
│   │   ├── batch_B14_rural_water_feudal.csv
│   │   ├── batch_B15_hate_ext_label0.csv
│   │   ├── batch_B15_hate_ext_label1_template.csv
│   │   ├── batch_B16_org_institution.csv
│   │   ├── batch_B17_region_origin.csv
│   │   └── batch_B18_untargeted_rants.csv
│   ├── processed/                        # Merged, normalized, purity-verified output
│   │   ├── sihsold_clean.csv             # Merged 3,000 clean rows (text_raw + text_norm)
│   │   ├── sihsold_rejected.csv          # Rejected rows audit log (0 rows)
│   │   └── purity_report.json            # Per-batch counts & pass-rate telemetry
│   └── splits/                           # Stratified 70/15/15 training splits (0 overlap)
│       ├── train.csv                     # 2,100 rows (1,050 L0 / 1,050 L1)
│       ├── val.csv                       # 450 rows (225 L0 / 225 L1)
│       ├── test.csv                      # 450 rows (225 L0 / 225 L1)
│       └── label_maps.json               # target2id, id2target, class weights, split stats
└── scripts/
    ├── sindhi_purity_pipeline.py         # Zero-dependency Sindhi Unicode norm + purity + dedup
    ├── fetch_ruhsold_templates.py        # Stratified RUHSOLD Task-2 template extractor
    ├── prepare_training_splits.py        # Stratified 70/15/15 split & class-weight builder
    ├── train_hierarchical_multitask.py   # Hierarchical Masked Multi-Task Transformer trainer
    └── eval_gemma4_target.py             # Stage 2 Gemma 4 SLM target-resolution evaluator
```

---

## Hierarchical Masked Multi-Task & Two-Stage Architecture

- **Hierarchical Masked Multi-Task Encoder (`scripts/train_hierarchical_multitask.py`):** Shares one transformer backbone (e.g., our **ACLING 2026 Vocabulary-Extended Sindhi Encoder**) with **Head 1** (`label` 0 vs. 1 trained on all `3,000` rows) and **Head 2** (`target_category` trained *only* when `label == 1` by setting `target_id = -100` for `label == 0`). At inference, `label = 0` deterministically outputs `NONE`.
- **Stage 2 Gemma 4 Evaluator (`scripts/eval_gemma4_target.py`):** Benchmarks Gemma 4 SLM target resolution on detected `label == 1` comments.

| # | `target_category` | Scope / Target Entity | Clean Rows (`Train/Val/Test`) | Template Rows |
| :---: | :--- | :--- | :---: | :---: |
| 1 | `INDIVIDUAL` | Private person, commenter, student, or ordinary individual | **`515`** (`360/77/78`) | `147` |
| 2 | `ORGANIZATION_INSTITUTION` | Govt. departments, SEPCO/HESCO, universities, SPSC/IBA, police | **`204`** (`143/31/30`) | — |
| 3 | `PUBLIC_CREATOR_ATHLETE` | Cricketers, TV anchors, TikTokers, vloggers, or artists | **`200`** (`140/30/30`) | — |
| 4 | `REGION_ORIGIN` | Geographic region, province, city, or rural/urban origin | **`200`** (`140/30/30`) | — |
| 5 | `POLITICAL_FIGURE_PARTY` | Politician, minister, feudal/wadera leader, or political party | **`191`** (`134/29/28`) | — |
| 6 | `UNTARGETED` | General swearing/profanity/venting with no identifiable target | **`190`** (`133/28/29`) | `38` |
| 7 | `ETHNICITY_TRIBE_CASTE` | Ethnic group, race, tribe, or caste (`ذات / قبيلو / قوم`) | — | `144` |
| 8 | `GENDER` | Women, men, or gender-based group targeting | — | `112` |
| 9 | `RELIGION_SECT` | Religious group, sect, or belief community | — | `109` |
| — | `NONE` | Non-abusive / benign / hard-negative / counter-speech (`label = 0`) | **`1,500`** (`1050/225/225`) | — |

---

## Domain & Batch Matrix (`B1`–`B18`)

| Batch | Domain (Sindh Context) | Label `0` (Clean) | Label `1` (Clean) | Label `1` Template | Separate Batch File(s) |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **B1** | Political & Governance | `100` | `100` | — | `data/batches/batch_B1_politics.csv` |
| **B2** | Direct Personal Abuse & Trolling | `100` | — | `100` | `batch_B2_direct_abuse_label0.csv`, `..._label1_template.csv` |
| **B3** | Regional, Ethnic & Tribal/Caste | `100` | — | `100` | `batch_B3_regional_ethnic_label0.csv`, `batch_B3_B4_B5_..._template.csv` |
| **B4** | Religious & Sectarian | `100` | — | `100` | `batch_B4_religious_label0.csv`, `batch_B3_B4_B5_..._template.csv` |
| **B5** | Gender & Social Roles | `100` | — | `100` | `batch_B5_gender_label0.csv`, `batch_B3_B4_B5_..._template.csv` |
| **B6** | Sports, Media & Celebrities | `100` | `100` | — | `data/batches/batch_B6_sports_media.csv` |
| **B7** | Civic Issues & Viral News | `100` | `100` | — | `data/batches/batch_B7_civic_news.csv` |
| **B8** | Implicit Sarcasm & Idioms | `50` | `50` | — | `data/batches/batch_B8_sarcasm_idioms.csv` |
| **B9** | Direct Insult & Short Social Comments *(5–14 words)* | `100` | `100` | — | `data/batches/batch_B9_direct_insult_short.csv` |
| **B10** | Demotivation & Youth Cyberbullying | `100` | `100` | — | `data/batches/batch_B10_demotivation_bullying.csv` |
| **B11** | Sarcasm, Irony & Proverbial Mockery | `100` | `100` | — | `data/batches/batch_B11_sarcasm_mockery.csv` |
| **B12** | Sindh Campus, Jobs & Merit Debates | `100` | `100` | — | `data/batches/batch_B12_campus_jobs_merit.csv` |
| **B13** | Sindhi TikTok, Vloggers & Creators | `100` | `100` | — | `data/batches/batch_B13_tiktok_vloggers.csv` |
| **B14** | Rural, Farming, Water & Local Disputes | `100` | `100` | — | `data/batches/batch_B14_rural_water_feudal.csv` |
| **B15** | Explicit Abuse & Hate Social Comments (Ext.) | `150` | — | `150` | `batch_B15_hate_ext_label0.csv`, `..._label1_template.csv` |
| **B16** | Institutional & Utility Hostility (`ORGANIZATION_INSTITUTION`) | — | `160` | — | `data/batches/batch_B16_org_institution.csv` |
| **B17** | Regional & Rural-Urban Stereotyping (`REGION_ORIGIN`) | — | `200` | — | `data/batches/batch_B17_region_origin.csv` |
| **B18** | Untargeted Toxic Venting (`UNTARGETED`) | — | `190` | — | `data/batches/batch_B18_untargeted_rants.csv` |
| **Total** | **`SiHSOLD-3K` (Balanced Clean)** | **`1,500`** | **`1,500`** | **`550`** *(opt.)* | **Merged: `data/processed/sihsold_clean.csv` (`3,000` clean)** |

---

## Schema & Label Taxonomy

### Merged Output Schema (`data/processed/sihsold_clean.csv`)
| Column | Description |
| :--- | :--- |
| `id` | Unique sample identifier (e.g., `B1_001`, `B9_101`, `B15_L0_001`) |
| `batch_id` | Batch code (`B1`–`B15`) |
| `domain` | Topic/domain name |
| `label` | Primary binary toxicity label (`1` = Toxic/Abusive/Hate/Mockery, `0` = Normal/Hard Negative/Counter-Speech) |
| `subtype` | Fine-grained category (see below) |
| `target_category` | 9-class target entity (`INDIVIDUAL`, `POLITICAL_FIGURE_PARTY`, `ORGANIZATION_INSTITUTION`, `ETHNICITY_TRIBE_CASTE`, `REGION_ORIGIN`, `RELIGION_SECT`, `GENDER`, `PUBLIC_CREATOR_ATHLETE`, `UNTARGETED`, or `NONE` for `label=0`) |
| `text_raw` | PII-anonymized raw Perso-Arabic Sindhi text |
| `text_norm` | Unicode-normalized Perso-Arabic Sindhi text |
| `source` | Provenance (`synthetic_curated`, `ruhsold:*`, `real`) |

### Subtype Taxonomy
- **Label `1` Subtypes (`1,500` clean + `550` optional templates):** `Direct_Insult` (`250`), `Demotivation_Bullying` (`200`), `Political_Hostility` (`200`), `Regional_Mockery` (`200`), `Untargeted_Toxicity` (`190`), `Institutional_Hostility` (`160`), `Sarcasm_Mockery` (`100`), `Media_Toxicity` (`100`), `Direct_Abuse` (`50` + `175` templates), `Implicit_Sarcasm` (`50`), plus `Group_Hate_*` (`375` templates).
- **Label `0` Subtypes (`1,500` clean):** `Hard_Negative_Critique` (`560`), `Benign_General` (`455`), `Counter_Speech` (`185`), `Encouragement_Support` (`100`), `Sincere_Praise_Proverb` (`100`), `Short_Benign_Reply` (`100`).

---

## Perso-Arabic Sindhi Normalization & Purity Pipeline

`scripts/sindhi_purity_pipeline.py` runs with **zero external dependencies** (Python 3.12 standard library only) and enforces four quality gates:

1. **PII Anonymization:** Masks `@handles` $\rightarrow$ `[USER]`, URLs $\rightarrow$ `[URL]`, and phone numbers $\rightarrow$ `[PHONE]`.
2. **Perso-Arabic Sindhi Unicode Normalization:**
   - Applies Unicode `NFC` normalization and strips Tatweel/Kashida (`\u0640`), BOM, and bidi control characters.
   - Maps misused Arabic Kaf (`\u0643` `ك`) $\rightarrow$ Sindhi Kaf (`\u06aa` `ڪ`) and Arabic/Urdu Yeh variants (`\u0649`, `\u06cc`, `\u06d2`) $\rightarrow$ Sindhi Yeh (`\u064a` `ي`).
   - Converts Arabic/Persian digits to ASCII `0–9`, strips optional diacritics (`\u064b`–`\u065f`, `\u0670`) while preserving all 52 Sindhi letters (`ٻ، ڀ، ٽ، ٺ، ٿ، ڃ، ڄ، ڇ، ڌ، ڍ، ڏ، ڙ، ڦ، ڪ، ڳ، ڱ، ڻ`), and collapses $>2$ repeated characters.
3. **Linguistic & Script Purity Gate:** Enforces `4–65` word bounds, $\ge 80\%$ Perso-Arabic script character ratio, and rejects pure-Urdu sentences lacking Sindhi orthographic/lexical markers (`REJECT_PURE_URDU`).
4. **TF-IDF Cosine Deduplication & Leakage Firewall:** Builds sparse `char_wb` (3–5 gram) TF-IDF vectors via an inverted index to drop near-duplicates (`cosine > 0.80`) and optional test-set leakage (`cosine > 0.70` when `--test-csv` is provided).

### Usage

Run the normalization, purity, and deduplication pipeline across all populated batch CSVs:
```bash
python3 scripts/sindhi_purity_pipeline.py \
  --input-dir data/batches \
  --output data/processed/sihsold_clean.csv \
  --rejected data/processed/sihsold_rejected.csv \
  --report data/processed/purity_report.json
```

Optional test-leakage check once a locked real test set (`test.csv`) is ready:
```bash
python3 scripts/sindhi_purity_pipeline.py \
  --input-dir data/batches \
  --test-csv data/processed/test.csv \
  --output data/processed/sihsold_clean.csv \
  --rejected data/processed/sihsold_rejected.csv \
  --report data/processed/purity_report.json
```

Regenerate or re-sample RUHSOLD adaptation templates (`B2`, `B3–B5`, `B15`):
```bash
python3 scripts/fetch_ruhsold_templates.py --output-dir data/batches --seed 42
```

Generate stratified 70/15/15 training splits and class weights:
```bash
python3 scripts/prepare_training_splits.py
```

Train the Hierarchical Masked Multi-Task Classifier (replace `<MODEL>` with your ACLING 2026 Sindhi encoder path/HF repo or `xlm-roberta-base`):
```bash
python3 scripts/train_hierarchical_multitask.py \
  --model_name_or_path <MODEL> \
  --splits_dir data/splits \
  --output_dir outputs/acling2026_multitask \
  --epochs 5 --batch_size 16 --lr 2e-5 --lambda_tgt 0.7 --seed 42
```

Run Stage 2 Gemma 4 target resolution on detected toxic (`label=1`) comments (supports `dry-run`, local `ollama`, or `openai`-compatible endpoints):
```bash
python3 scripts/eval_gemma4_target.py \
  --input data/processed/sihsold_clean.csv \
  --output results/gemma4_target_eval.json \
  --shots 5 \
  --backend ollama \
  --model gemma4
```

---

## Ethical Use & References

> **Research Purpose Only:** This repository is released strictly for academic research on automated toxicity moderation, cyberbullying prevention, and low-resource Perso-Arabic Sindhi NLP safety. All social media references are anonymized and do not target private individuals.

- **RUHSOLD:** Hammad Rizwan, Muhammad Haroon Shakeel, and Asim Karim (2020). *Hate-Speech and Offensive Language Detection in Roman Urdu*. EMNLP 2020 ([GitHub](https://github.com/haroonshakeel/roman_urdu_hate_speech)).
- **SiNFluD:** *SiNFluD: Creating and Evaluating Figurative Language Dataset for Sindhi* (idioms, proverbs, metaphors, and non-literal Sindhi benchmarks).
