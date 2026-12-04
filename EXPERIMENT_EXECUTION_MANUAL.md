# Experiment Execution Manual: `SiHate-5K` Dataset & Sindhi Encoder Benchmark (INCCST’27)

**Target Venue:** 5th International Conference on Computational Sciences and Technologies (INCCST’27), MUET Jamshoro  
**Paper Format:** IEEE Double-Column Conference Proceedings (Max 6 Pages including References)  
**Primary Assets:** `SiHate-5K` Benchmark Corpus + ACLING 2026 Vocabulary-Extended Sindhi Encoder  

---

## 1. Dataset Sizing & Publication Standard (`SiHate-5K`)

To make the dataset **genuinely publishable as a standalone benchmark contribution** (comparable to published South Asian benchmarks like *HASOC* Urdu/Marathi tracks [2.5K–4.6K], *SNHD* [~4K], and *SiNFluD* [~3.5K]) while still executable within days with one junior researcher:

- **Minimum Publishable Floor:** `3,500` samples (`500` 100% Real Gold Test + `3,000` Train/Val).
- **Recommended Target (`SiHate-5K`):** **`5,000` clean, deduplicated Perso-Arabic Sindhi samples**, structured as:

| Split | Total Rows | Data Origin | Class Balance (`Neutral` / `Offensive` / `Hate`) | Purpose |
| :--- | :---: | :--- | :---: | :--- |
| **`test.csv` (Gold Test)** | **600** | **100% Real Social Media** (Human double-annotated) | `200` / `200` / `200` *(or natural ~40/30/30)* | **Strict evaluation benchmark** (zero synthetic text). |
| **`val.csv` (Dev Split)** | **400** | **200 Real + 200 Curated Synthetic** | `160` / `120` / `120` | Hyperparameter tuning & early stopping. |
| **`train.csv` (Train Split)** | **4,000** | **400 Real Seeds + 3,600 Seed-Anchored LLM** (Junior-verified) | `1,600` / `1,200` / `1,200` (`40% / 30% / 30%`) | Model fine-tuning & data-scaling ablations. |
| **Total (`SiHate-5K`)** | **5,000** | **1,200 Real (24%) + 3,800 Verified Synthetic (76%)** | **`1,960` Neutral / `1,520` Offensive / `1,520` Hate** | Public Hugging Face / GitHub release. |

### Why 3 Classes (Instead of Binary) Makes the Dataset Stronger for Publication
Reviewers consistently rate **3-class toxicity datasets** (*Davidson et al., 2017; HASOC*) much higher than binary datasets because real social media is full of casual swearing/insults (`Offensive`) that are **not** group-targeted hate speech (`Hate Speech`). Keeping 3 classes takes almost no extra annotation effort once clear rules are defined below.

---

## 2. Phase 1 — Real Data Collection & Annotation SOP (Assigned to Junior)

### Step 1.1: Where to Collect the `1,200` Real Sindhi Comments
Collect public comments written in **Perso-Arabic Sindhi script** from:
1. **YouTube Comment Sections** (fastest — use `youtube-comment-downloader` with no API limits):
   - Channels: *Time News HD*, *Awami Awaz*, *Kawish TV*, *Sindh TV News*, regional political talk shows, social debate clips, cultural/gender controversy discussions.
2. **Facebook Public Pages & X (Twitter) Search**:
   - Search polarizing Perso-Arabic Sindhi keywords covering politics, ethnic/tribal disputes, religious/sectarian debates, women's rights/education debates, and everyday viral news.

**Filtering Rules During Collection:**
- Must contain **at least 4 words and at most 65 words** in Perso-Arabic Sindhi script.
- Discard pure Urdu posts (check for Sindhi-specific characters/function words such as `آهي، ناهي، ڪيئن، ڇا، پنهنجي، سنڌ، ماڻهو، هنن`).
- Strip `@handles`, phone numbers, URLs, and personal full names of private individuals (`[USER]`, `[URL]`).

### Step 1.2: Formal 3-Class Annotation Codebook (Decision Tree)

Instruct annotators to apply the following **top-down decision rule** to every comment:

1. **Label `2` — `Hate Speech` (Targeted Group Attack):**
   - Does the text attack, dehumanize, stereotype, wish harm upon, or promote hatred/exclusion against a person or group **based on a protected or collective identity**?
   - *Target Groups:*
     - `ETH`: Ethnicity, language group, province/nationality, caste, or tribe (`ذات / قبيلي / قوم`).
     - `REL`: Religion, sect, or belief system (`مذهب / فرقو`).
     - `GEN`: Gender, women, or gender-basedhonor/moral slurs (`عورتن خلاف نفرت`).
     - `OTH`: Disability, class/indigeneity, or collective group dehumanization.
   - *Rule:* Even if no vulgar swear word is used, dehumanizing metaphors (e.g., calling a community "parasites/traitors who should be wiped out") = **`2` (`Hate Speech`)**.

2. **Label `1` — `Offensive / Abusive` (Non-Identity Insult or Profanity):**
   - If **NOT** attacking an identity group, does the text contain **personal insults, vulgarity, profanity, character assassination, or aggressive name-calling** aimed at an individual (e.g., calling a politician or commenter "stupid, thief, shameless, idiot" — `بيوقوف، چور، بي غيرت، ڪوڙو`)?
   - *Rule:* Vulgar or abusive language *without* group/identity hatred = **`1` (`Offensive`)**.

3. **Label `0` — `Neutral / Benign` (Including Hard Negatives):**
   - Normal conversation, praise, prayers, factual news reporting, counter-speech condemning hate, **AND strong/angry political or civic criticism that uses respectful/non-abusive language** (e.g., *"The government failed to fix roads and schools in Sindh"*).
   - *Crucial:* Do **not** label negative sentiment as `1` or `2` unless it contains insults (`1`) or identity hatred (`2`).

### Step 1.3: Inter-Annotator Agreement (IAA) Protocol
1. **Junior** labels all `1,200` real comments (`label` $\in \{0, 1, 2\}$, plus `target_group` $\in \{\text{ETH, REL, GEN, OTH, NONE}\}$ for class `2`).
2. **Senior Lead (You)** independently labels a **blind random subset of `300` comments** from the `600`-row Gold Test candidate pool (takes ~40–45 minutes).
3. Run the IAA script to compute **Cohen’s Kappa ($\kappa$)** and **Percentage Agreement**:
   - **Target Gate:** $\kappa \ge 0.75$ (Substantial to Almost Perfect Agreement).
   - Any disagreements in `test.csv` are resolved together to form the **Gold Standard labels**.

---

## 3. Phase 2 — Seed-Anchored Synthetic Expansion & Quality Gate SOP

### Step 2.1: Partition Real Data First (Prevent Data Leakage!)
Before running any LLM prompt:
1. Lock **`test.csv` (`600` real rows)** and **`200` real rows of `val.csv`** in a read-only folder. **Never** pass `test.csv` examples into LLM prompts!
2. Use ONLY the remaining **`400` real training seed rows** as few-shot style anchors for LLM generation.

### Step 2.2: Controlled Seed-Anchored Generation Matrix (`~4,400` Raw Candidates $\rightarrow$ `3,800` Clean)
Prompt the LLM in small batches of `10–15` outputs per call, injecting `3` randomly sampled real Sindhi seeds from `train_seeds` each time so vocabulary and phrasing constantly vary:

| Class | Raw Candidates to Generate | Sub-Prompts / Diversity Controls |
| :--- | :---: | :--- |
| **`0` (`Neutral`)** | `1,650` | **50% Hard Negatives:** Benign sentences mentioning tribes, sects, women's empowerment, counter-speech, and sharp *non-abusive* political critique; **50% Everyday:** sports, weather, poetry, news, culture. |
| **`1` (`Offensive`)** | `1,350` | Colloquial Sindh social media arguments, sarcasm, non-group personal mockery, political anger with mild-to-strong Sindhi insults, dialectical spellings. |
| **`2` (`Hate Speech`)** | `1,400` | Balanced across `ETH` (400), `REL` (350), `GEN` (350), `OTH` (300); mix **explicit slurs** (50%) and **implicit/idiomatic stereotyping** (50%) for research research/safety classifier training only. |

### Step 2.3: 4-Stage Automated & Human Filtering Pipeline
Every generated row must pass four gates before entering `train.csv` / `val.csv`:
1. **Gate 1 — Script & Length Check:** Keep rows with `4–65` whitespace tokens and `\ge 80%` Perso-Arabic script characters (allow natural code-switched numbers/emojis).
2. **Gate 2 — Dual Text Representation (`text_raw` & `text_norm`):**
   - Preserve `text_raw` exactly as generated/scraped (with natural orthographic noise).
   - Create `text_norm` via standardized **Perso-Arabic Sindhi Unicode Normalization**:
     - Normalize Arabic Kaf/Yeh/Heh where misused in Sindhi context (e.g., strip Kashida/Tatweel `ـ`, unify zero-width non-joiners, collapse `>2` repeated characters like `اااا -> اا`, standardize whitespace and punctuation).
3. **Gate 3 — Deduplication & Train-Test Contamination Check:**
   - Compute `char_wb` (3–5 gram) TF-IDF cosine similarity across the entire dataset:
     - Drop any synthetic row with similarity **`> 0.80`** to another synthetic row.
     - Drop any synthetic row with similarity **`> 0.70`** to **any row in `test.csv`** (guarantees zero leakage!).
4. **Gate 4 — Junior Human Verification Pass:**
   - Junior reviews the filtered synthetic pool in Excel/Google Sheets, marking rows `KEEP`, `EDIT` (fixing unnatural Urdu-isms into natural Sindhi), or `DROP`.
   - **Log the exact `DROP` and `EDIT` percentages** (e.g., *"Out of 4,320 generated candidates, 3,800 (88.0%) passed deduplication and native linguistic verification"*) — reporting this statistic in Section III makes reviewers trust the dataset completely!

### Step 2.4: Final Dataset Schema (`CSV` / `Parquet`)
```text
id,split,source_type,text_raw,text_norm,label,label_name,target_group
SH_0001,test,real,"...", "...",2,hate,ETH
SH_0002,train,real_seed,"...", "...",0,neutral,NONE
SH_0601,train,synthetic_verified,"...", "...",1,offensive,NONE
```

---

## 4. Phase 3 — Model Benchmarking & Hyperparameter Protocol

To ensure **apples-to-apples fairness**, every transformer is trained under the **exact same hyperparameter configuration** across **3 random seeds (`42`, `123`, `2027`)**, reporting `Mean ± Std` on `test.csv` (`600` Gold Real samples).

### Step 3.1: Model Roster
| ID | Model | HuggingFace / Implementation | Role |
| :--- | :--- | :--- | :--- |
| **`M1`** | **Linear SVM + Char/Word TF-IDF** | `scikit-learn` (`word 1-2` + `char_wb 3-5`, `C=1.0`, `class_weight='balanced'`) | Strong surface/morphological baseline. |
| **`M2`** | **Logistic Regression + TF-IDF** | `scikit-learn` (`max_iter=1000`, `class_weight='balanced'`) | Linear probabilistic baseline. |
| **`M3`** | **`mBERT`** | `google-bert/bert-base-multilingual-cased` | Classic multilingual encoder baseline. |
| **`M4`** | **`XLM-RoBERTa-base`** | `FacebookAI/xlm-roberta-base` | Dominant low-resource multilingual baseline. |
| **`M5`** | **Unadapted Base Encoder** | Original pre-ACLING checkpoint *(if distinct from `M3`/`M4`; otherwise add `microsoft/mdeberta-v3-base`)* | Isolates exact gain of Sindhi vocabulary extension + continued pretraining. |
| **`M6`** | **Ours (`ACLING-2026 Sindhi Encoder`)** | Your open-weight Sindhi-adapted checkpoint | **Proposed Method.** |

### Step 3.2: Locked Transformer Training Hyperparameters
- **Input Column:** `text_norm` (with `text_raw` tested in Ablation 3)
- **Max Sequence Length:** `128` tokens
- **Optimizer:** `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`, linear warmup = `10%` of total steps)
- **Batch Size:** `16` (effective `16` or `32`)
- **Epochs:** `5` (evaluate on `val.csv` every `0.5` epoch; load best checkpoint by **`val` Macro-F1**)
- **Loss Function:** **Class-Weighted Cross-Entropy** (weights inversely proportional to `train.csv` class counts)
- **Precision:** `fp16` / `bf16` mixed precision

---

## 5. Phase 4 — Exact Experiments, Tables & Figures to Generate

Run the automated experiment suite to produce **4 Tables and 2 Figures** directly for the 6-page IEEE manuscript:

### Experiment 1: Main Benchmark Table (*Table III in Paper*)
- Evaluate `M1`–`M6` on the **600-sample Real Gold Test Set (`test.csv`)**.
- Report: **Accuracy**, **Macro-Precision**, **Macro-Recall**, **Macro-F1** (`Mean ± Std`), and **Per-Class F1** (`F1-Neutral`, `F1-Offensive`, `F1-Hate`).
- Run **McNemar's test / paired bootstrap test** (`p < 0.05`) between `M6 (Ours)` and best baseline (`M4`/`M5`) to report statistical significance (`*`).

### Experiment 2: Tokenizer Fertility & Efficiency Diagnostic (*Table IV in Paper*)
On `test.csv`, compute without any training overhead:
1. **Token Fertility:** Average subword tokens generated per whitespace-delimited Sindhi word (`Tokens / Words` — lower is better; `1.0` = zero word splitting).
2. **Split-Word Ratio (%):** Percentage of Sindhi words fractured into `\ge 2` subwords.
3. **UNK / Byte-Fallback Rate (%):** Unknown or lost characters.
4. **Inference Speed:** Latency (`ms / 100 comments`) on identical GPU batch size.

### Experiment 3: Dataset Composition & Scaling Ablation (*Figure 2 in Paper*)
Fine-tune `M6 (Ours)` on 5 training configurations, all evaluated on the **exact same 600 Real Gold Test Set**:
1. `Real-Seeds Only (400 rows)`
2. `Synthetic-Verified Only (3,600 rows)`
3. `Hybrid: 400 Real + 1,000 Synthetic (1,400 rows)`
4. `Hybrid: 400 Real + 2,000 Synthetic (2,400 rows)`
5. `Hybrid Full: 400 Real + 3,600 Synthetic (4,000 rows)`
- *Purpose:* Proves visually that (a) synthetic data alone misses real-world nuances, (b) 400 real samples alone aren't enough to generalize, and (c) **`SiHate-5K` Hybrid scaling drives monotonic Macro-F1 gains**.

### Experiment 4: Normalization & Loss Ablation (*Table V in Paper*)
Test `M6 (Ours)` across 3 quick variants:
- `Ours (Full: text_norm + Class-Weighted CE)`
- `w/o Sindhi Unicode Normalization (using text_raw)`
- `w/o Class Weighting (Standard CE)`

### Experiment 5: Confusion Matrix + Qualitative Error Analysis (*Figure 3 & Table VI*)
- Plot the normalized `3 × 3` Confusion Matrix of `XLM-R` side-by-side with `Ours (ACLING-2026)` (highlighting reduced confusion between `Offensive` and `Hate`).
- Export `4` real test examples (Perso-Arabic + Roman transliteration + English translation) showing subword tokenization comparison and prediction differences.

---

## 6. Execution Schedule & Role Sign-Off Tracker

| Step | Task Deliverable | Owner | Est. Effort | Output File |
| :---: | :--- | :---: | :---: | :--- |
| **1** | Scrape/collect `1,200` raw Perso-Arabic Sindhi comments & anonymize | **Junior** | 5–6 hrs | `data/raw/real_pool_1200.csv` |
| **2** | Annotate `1,200` real rows (`0/1/2` + `target_group`) using Codebook | **Junior** | 5–6 hrs | `data/interim/real_labeled_1200.csv` |
| **3** | Blind-annotate `300` test rows + compute Cohen's $\kappa$ & lock `test.csv` (`600`) | **Lead (You)** | 45 mins | `data/processed/test.csv` + `iaa_report.json` |
| **4** | Run seed-anchored LLM generator (`4,400` raw) + Unicode norm + deduplication | **Lead + Script** | 1 hr | `data/interim/synth_filtered.csv` |
| **5** | Verify/edit synthetic rows to finalize `3,800` clean rows (`train.csv` + `val.csv`) | **Junior** | 5–6 hrs | `data/processed/{train,val}.csv` |
| **6** | Run Benchmark (`M1`–`M6` × 3 seeds) + Fertility + Scaling & Norm Ablations | **Lead + Script** | 1.5 hrs GPU | `results/all_metrics_latex.tex` |
| **7** | Draft IEEE 6-page paper (Junior: Related Work & Data stats; Lead: Method, Results, Polish) | **Both** | 1.5 days | `paper/main.tex` -> Submit on CMT |

