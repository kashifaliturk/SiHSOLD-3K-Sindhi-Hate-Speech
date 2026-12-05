#!/usr/bin/env python3
"""Perso-Arabic Sindhi normalization, script purity, and deduplication pipeline."""

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# Unique Sindhi Perso-Arabic letters and common Sindhi function words
SINDHI_UNIQUE_CHARS = set("ٻڀٽٺٿڃڄڇڌڍڏڙڦڪڳڱڻ۽")
SINDHI_MARKERS = {
    "آهي", "ناهي", "آھي", "ناھي", "ڪيئن", "ڇا", "پنهنجي", "پنهنجو", "پنهنجا",
    "سنڌ", "سنڌي", "ماڻهو", "ماڻهن", "هنن", "توهان", "اسان", "وٽ", "کان",
    "لاءِ", "سان", "تي", "۾", "جو", "جي", "جا", "جنهن", "ڪنهن", "ڪجهه",
    "گهڻو", "ٿو", "ٿي", "ٿا", "ٿين", "ويو", "ويو آهي", "هجي", "گهرجي", "سگهجي",
}
PURE_URDU_MARKERS = {"ہے", "ہیں", "نہیں", "کیا", "ہوں", "تمہارا", "مجھ", "ہمیں", "انھوں", "کیوں", "کچھ"}

# Regexes for PII masking
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.]{2,}")
PHONE_RE = re.compile(r"(?:\+?92|0)3\d{2}[-\s]?\d{7}\b|\b\d{10,13}\b")

# Unicode hygiene & Sindhi mapping
BIDI_CONTROL_RE = re.compile(r"[\u0640\ufeff\u200e\u200f\u202a-\u202e\u2066-\u2069]")
DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
WHITESPACE_RE = re.compile(r"\s+")

CHAR_MAP = str.maketrans({
    "\u0643": "\u06aa",  # Arabic Kaf ك -> Sindhi Kaf ڪ
    "\u0649": "\u064a",  # Alef Maksura ى -> Sindhi Yeh ي
    "\u06cc": "\u064a",  # Farsi/Urdu Yeh ی -> Sindhi Yeh ي
    "\u06d2": "\u064a",  # Urdu Yeh Barree ے -> Sindhi Yeh ي
    "\u06c1": "\u06be",  # Heh Goal ہ -> Heh Doachashmee/Sindhi context where misused? Wait: keep Heh Goal/Arabic Heh distinct unless needed; let's stick strictly to plan's Kaf/Yeh/digits
    # Wait: the plan says: "Map Arabic Kaf \u0643 -> Sindhi Kaf \u06aa; Arabic/Urdu Yeh variants (\u0649, \u06cc, \u06d2) -> standard Sindhi Yeh \u064a; Arabic/Persian digits -> ASCII 0-9."
    # Removing \u06c1 mapping so we follow exact specification.
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
})
# Re-define CHAR_MAP cleanly without \u06c1
CHAR_MAP = str.maketrans({
    "\u0643": "\u06aa",
    "\u0649": "\u064a",
    "\u06cc": "\u064a",
    "\u06d2": "\u064a",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
})


def is_perso_arabic_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    )


def anonymize_pii(text: str) -> str:
    """Mask handles, URLs, and phone numbers."""
    text = URL_RE.sub("[URL]", text)
    text = HANDLE_RE.sub("[USER]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text


def normalize_sindhi_unicode(text: str) -> str:
    """Normalize Perso-Arabic Sindhi text while preserving all 52 Sindhi letters."""
    text = unicodedata.normalize("NFC", text)
    text = BIDI_CONTROL_RE.sub("", text)
    text = text.translate(CHAR_MAP)
    text = DIACRITICS_RE.sub("", text)
    text = REPEATED_CHAR_RE.sub(r"\1\1", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def check_sindhi_purity(
    text_norm: str,
    min_words: int = 4,
    max_words: int = 65,
    min_script_ratio: float = 0.80,
) -> tuple[bool, str, dict]:
    """Validate word bounds, Perso-Arabic script ratio, and Sindhi vs Urdu markers."""
    words = text_norm.split()
    word_count = len(words)
    if word_count < min_words or word_count > max_words:
        return False, "REJECT_LENGTH", {"word_count": word_count}

    # Exclude anonymized placeholders when measuring alphabetic script purity
    cleaned_for_alpha = re.sub(r"\[(?:USER|URL|PHONE)\]", "", text_norm)
    alpha_chars = [ch for ch in cleaned_for_alpha if ch.isalpha()]
    if not alpha_chars:
        return False, "REJECT_SCRIPT_RATIO", {"script_ratio": 0.0, "word_count": word_count}

    pa_count = sum(1 for ch in alpha_chars if is_perso_arabic_char(ch))
    script_ratio = pa_count / len(alpha_chars)
    if script_ratio < min_script_ratio:
        return False, "REJECT_SCRIPT_RATIO", {
            "script_ratio": round(script_ratio, 4),
            "word_count": word_count,
        }

    # Check Sindhi vs pure-Urdu markers
    stripped_tokens = {re.sub(r"[^\w\u0600-\u06FF]", "", w) for w in words}
    has_sindhi_char = any(ch in SINDHI_UNIQUE_CHARS for ch in text_norm)
    has_sindhi_word = bool(stripped_tokens & SINDHI_MARKERS)
    has_urdu_word = bool(stripped_tokens & PURE_URDU_MARKERS)

    if not (has_sindhi_char or has_sindhi_word) and has_urdu_word:
        return False, "REJECT_PURE_URDU", {
            "script_ratio": round(script_ratio, 4),
            "word_count": word_count,
        }

    return True, "PASS", {
        "script_ratio": round(script_ratio, 4),
        "word_count": word_count,
        "has_sindhi_marker": has_sindhi_char or has_sindhi_word,
    }


def char_wb_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> Counter:
    """Extract word-boundary character n-grams matching sklearn's char_wb."""
    counts: Counter = Counter()
    for word in text.split():
        padded = f" {word} "
        length = len(padded)
        for n in range(n_min, n_max + 1):
            if length >= n:
                for i in range(length - n + 1):
                    counts[padded[i : i + n]] += 1
    return counts


def build_tfidf_vectors(texts: list[str]) -> list[dict[str, float]]:
    """Build L2-normalized sparse TF-IDF vectors for char_wb (3-5) n-grams."""
    tf_list = [char_wb_ngrams(t, 3, 5) for t in texts]
    df: Counter = Counter()
    for tf in tf_list:
        for ng in tf:
            df[ng] += 1

    n_docs = max(len(texts), 1)
    vectors: list[dict[str, float]] = []
    for tf in tf_list:
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for ng, cnt in tf.items():
            idf = math.log((1.0 + n_docs) / (1.0 + df[ng])) + 1.0
            val = cnt * idf
            vec[ng] = val
            norm_sq += val * val
        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        for ng in vec:
            vec[ng] /= norm
        vectors.append(vec)
    return vectors


def sparse_cosine(v1: dict[str, float], v2: dict[str, float]) -> float:
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(val * v2[k] for k, val in v1.items() if k in v2)


def deduplicate_rows(
    rows: list[dict],
    threshold: float = 0.80,
    test_rows: list[dict] | None = None,
    leakage_threshold: float = 0.70,
) -> tuple[list[dict], list[dict]]:
    """Deduplicate rows and filter test leakage using an inverted index for fast cosine lookup."""
    test_rows = test_rows or []
    all_texts = [r["text_norm"] for r in rows] + [r["text_norm"] for r in test_rows]
    all_vecs = build_tfidf_vectors(all_texts) if all_texts else []
    row_vecs = all_vecs[: len(rows)]
    test_vecs = all_vecs[len(rows) :]

    # Inverted index for test rows
    test_inv: dict[str, list[int]] = defaultdict(list)
    for t_idx, vec in enumerate(test_vecs):
        for ng in vec:
            test_inv[ng].append(t_idx)

    # Check leakage against locked test rows first, then intra-dataset duplicates
    kept: list[dict] = []
    rejected: list[dict] = []
    kept_inv: dict[str, list[int]] = defaultdict(list)
    kept_vecs: list[dict[str, float]] = []

    for idx, row in enumerate(rows):
        vec = row_vecs[idx]

        # 1. Test leakage check
        if test_vecs:
            cand_test = set()
            for ng in vec:
                if ng in test_inv:
                    cand_test.update(test_inv[ng])
            leaked = False
            for t_idx in cand_test:
                sim = sparse_cosine(vec, test_vecs[t_idx])
                if sim > leakage_threshold:
                    r_copy = dict(row)
                    r_copy["reject_reason"] = "REJECT_TEST_LEAKAGE"
                    r_copy["max_similarity"] = round(sim, 4)
                    rejected.append(r_copy)
                    leaked = True
                    break
            if leaked:
                continue

        # 2. Intra-dataset duplicate check via candidate dot-product accumulation
        dot_acc: dict[int, float] = defaultdict(float)
        for ng, val in vec.items():
            if ng in kept_inv:
                for k_idx in kept_inv[ng]:
                    dot_acc[k_idx] += val * kept_vecs[k_idx][ng]

        max_sim = max(dot_acc.values(), default=0.0)
        if max_sim > threshold:
            r_copy = dict(row)
            r_copy["reject_reason"] = "REJECT_DUPLICATE"
            r_copy["max_similarity"] = round(max_sim, 4)
            rejected.append(r_copy)
            continue

        k_idx = len(kept)
        kept.append(row)
        kept_vecs.append(vec)
        for ng in vec:
            kept_inv[ng].append(k_idx)

    return kept, rejected


def load_batch_csvs(input_dir: Path) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    skipped_templates: list[str] = []
    for csv_path in sorted(input_dir.glob("*.csv")):
        if csv_path.name.endswith("_template.csv"):
            skipped_templates.append(csv_path.name)
            continue
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for raw_row in reader:
                text = (raw_row.get("text_sindhi_pa") or raw_row.get("text_raw") or "").strip()
                if not text:
                    continue
                rows.append({
                    "id": (raw_row.get("id") or "").strip(),
                    "batch_id": (raw_row.get("batch_id") or "").strip(),
                    "domain": (raw_row.get("domain") or "").strip(),
                    "label": (raw_row.get("label") or "").strip(),
                    "subtype": (raw_row.get("subtype") or "").strip(),
                    "target_category": (raw_row.get("target_category") or "").strip(),
                    "text_raw": text,
                    "source": (raw_row.get("source") or "").strip(),
                    "_file": csv_path.name,
                })
    return rows, skipped_templates


VALID_TARGETS = {
    "NONE",
    "INDIVIDUAL",
    "POLITICAL_FIGURE_PARTY",
    "ORGANIZATION_INSTITUTION",
    "ETHNICITY_TRIBE_CASTE",
    "REGION_ORIGIN",
    "RELIGION_SECT",
    "GENDER",
    "PUBLIC_CREATOR_ATHLETE",
    "UNTARGETED",
}

INSTITUTION_KEYWORDS = (
    "سيپڪو", "حيسڪو", "ايس پي ايس سي", "آءِ بي اي", "آء بي اي", "پوليس",
    "يونيورسٽي", "اسپتال", "بورڊ", "کاتي", "ادارن", "انتظاميه", "حڪومت",
    "اسڪول", "ڪاليج", "محڪمي", "اٿارٽي",
)
POLITICAL_KEYWORDS = (
    "وزير", "سياستدان", "وڏير", "ايم اين اي", "ايم پي اي", "پارٽي",
    "حڪمران", "ليڊر", "چيئرمين", "ميمبر",
)


def infer_target_category(row: dict, text_norm: str) -> str:
    """Resolve the 9-category hate/abuse target (+ NONE for benign rows)."""
    existing = (row.get("target_category") or "").strip()
    if existing in VALID_TARGETS:
        return existing

    if str(row.get("label", "")).strip() == "0":
        return "NONE"
    if (row.get("source") or "").strip() == "ruhsold:4":
        return "UNTARGETED"

    subtype = (row.get("subtype") or "").strip()
    batch_id = (row.get("batch_id") or "").strip()

    if subtype == "Group_Hate_REL" or batch_id == "B4":
        return "RELIGION_SECT"
    if subtype == "Group_Hate_GEN" or batch_id == "B5":
        return "GENDER"
    if subtype == "Group_Hate_ETH" or batch_id == "B3":
        return "ETHNICITY_TRIBE_CASTE"
    if batch_id in ("B6", "B13") or subtype == "Media_Toxicity":
        return "PUBLIC_CREATOR_ATHLETE"
    if batch_id == "B1":
        return "POLITICAL_FIGURE_PARTY"
    if batch_id in ("B7", "B12", "B14"):
        if any(kw in text_norm for kw in INSTITUTION_KEYWORDS):
            return "ORGANIZATION_INSTITUTION"
        if subtype == "Political_Hostility" or any(kw in text_norm for kw in POLITICAL_KEYWORDS):
            return "POLITICAL_FIGURE_PARTY"
        return "INDIVIDUAL"
    if batch_id in ("B2", "B8", "B9", "B10", "B11", "B15"):
        return "INDIVIDUAL"
    return "INDIVIDUAL"


def load_test_csv(test_csv: Path | None) -> list[dict]:
    if not test_csv or not test_csv.exists():
        return []
    out = []
    with test_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            txt = (row.get("text_norm") or row.get("text_sindhi_pa") or row.get("text_raw") or "").strip()
            if txt:
                out.append({"text_norm": normalize_sindhi_unicode(anonymize_pii(txt))})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Sindhi Unicode normalization and purity pipeline.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/batches"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/sihsold_clean.csv"))
    parser.add_argument("--rejected", type=Path, default=Path("data/processed/sihsold_rejected.csv"))
    parser.add_argument("--report", type=Path, default=Path("data/processed/purity_report.json"))
    parser.add_argument("--test-csv", type=Path, default=None, help="Optional locked test CSV for leakage check.")
    parser.add_argument("--dedup-threshold", type=float, default=0.80)
    parser.add_argument("--leakage-threshold", type=float, default=0.70)
    args = parser.parse_args()

    raw_rows, skipped_templates = load_batch_csvs(args.input_dir)
    if not raw_rows:
        print(f"No populated batch CSV rows found in {args.input_dir}", file=sys.stderr)
        return 1

    stage1_passed: list[dict] = []
    rejected_rows: list[dict] = []
    reason_counts: Counter = Counter()
    batch_input_counts: Counter = Counter()

    for row in raw_rows:
        batch_input_counts[row["batch_id"]] += 1
        anon = anonymize_pii(row["text_raw"])
        norm = normalize_sindhi_unicode(anon)
        ok, reason, meta = check_sindhi_purity(norm)
        row_out = {
            "id": row["id"],
            "batch_id": row["batch_id"],
            "domain": row["domain"],
            "label": row["label"],
            "subtype": row["subtype"],
            "target_category": infer_target_category(row, norm),
            "text_raw": anon,
            "text_norm": norm,
            "source": row["source"],
        }
        if ok:
            stage1_passed.append(row_out)
        else:
            r_rej = dict(row_out)
            r_rej["reject_reason"] = reason
            r_rej["max_similarity"] = ""
            rejected_rows.append(r_rej)
            reason_counts[reason] += 1

    test_rows = load_test_csv(args.test_csv)
    clean_rows, dup_rejected = deduplicate_rows(
        stage1_passed,
        threshold=args.dedup_threshold,
        test_rows=test_rows,
        leakage_threshold=args.leakage_threshold,
    )
    for r in dup_rejected:
        reason_counts[r["reject_reason"]] += 1
        rejected_rows.append(r)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.rejected.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    clean_fields = [
        "id",
        "batch_id",
        "domain",
        "label",
        "subtype",
        "target_category",
        "text_raw",
        "text_norm",
        "source",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=clean_fields)
        writer.writeheader()
        writer.writerows(clean_rows)

    rej_fields = clean_fields + ["reject_reason", "max_similarity"]
    with args.rejected.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rej_fields)
        writer.writeheader()
        writer.writerows(rejected_rows)

    per_batch: dict[str, dict] = {}
    batch_clean_counts: Counter = Counter()
    batch_label_counts: dict[str, Counter] = defaultdict(Counter)
    target_counts: Counter = Counter()
    for r in clean_rows:
        b = r["batch_id"]
        batch_clean_counts[b] += 1
        batch_label_counts[b][str(r["label"])] += 1
        target_counts[r["target_category"]] += 1

    for b in sorted(set(batch_input_counts) | set(batch_clean_counts)):
        inp = batch_input_counts[b]
        cln = batch_clean_counts[b]
        per_batch[b] = {
            "input_rows": inp,
            "clean_rows": cln,
            "rejected_rows": inp - cln,
            "pass_rate": round(cln / inp, 4) if inp else 0.0,
            "label_counts": dict(sorted(batch_label_counts[b].items())),
        }

    total_in = len(raw_rows)
    total_clean = len(clean_rows)
    report = {
        "input_dir": str(args.input_dir),
        "skipped_templates": skipped_templates,
        "total_input_rows": total_in,
        "total_clean_rows": total_clean,
        "total_rejected_rows": len(rejected_rows),
        "overall_pass_rate": round(total_clean / total_in, 4) if total_in else 0.0,
        "rejection_reasons": dict(reason_counts),
        "target_category_counts": dict(sorted(target_counts.items())),
        "per_batch": per_batch,
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

