#!/usr/bin/env python3
"""Stratified RUHSOLD extractor creating Junior adaptation templates for B2-B5 Label 1."""

import argparse
import csv
import json
import random
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

GITHUB_API_CONTENTS = "https://api.github.com/repos/haroonshakeel/roman_urdu_hate_speech/contents"
RAW_BASE = "https://raw.githubusercontent.com/haroonshakeel/roman_urdu_hate_speech/master"

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.]{2,}")
PHONE_RE = re.compile(r"(?:\+?92|0)3\d{2}[-\s]?\d{7}\b|\b\d{10,13}\b")
WS_RE = re.compile(r"\s+")

TEMPLATE_FIELDS = [
    "id",
    "batch_id",
    "domain",
    "label",
    "subtype",
    "target_category",
    "ruhsold_source_text",
    "text_sindhi_pa",
    "source",
]


def clean_source_text(text: str) -> str:
    text = URL_RE.sub("[URL]", text)
    text = HANDLE_RE.sub("[USER]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return WS_RE.sub(" ", text).strip()


def fetch_url_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "SiHSOLD-Extractor/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def discover_and_load_ruhsold(local_file: Path | None) -> tuple[list[dict], str]:
    """Load RUHSOLD rows from local file or GitHub repository."""
    if local_file is not None:
        if not local_file.exists():
            raise FileNotFoundError(f"Local file not found: {local_file}")
        with local_file.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f)), str(local_file)

    candidate_urls: list[str] = []
    try:
        listing = json.loads(fetch_url_text(GITHUB_API_CONTENTS))
        for item in listing:
            name = item.get("name", "")
            if name.lower().endswith((".csv", ".tsv")) and item.get("download_url"):
                candidate_urls.append(item["download_url"])
    except Exception:
        # Fallback common paths if GitHub API rate-limits
        for fname in [
            "task_2_train.csv",
            "task_2_dev.csv",
            "task_2_test.csv",
            "train.csv",
            "RUHSOLD_task2.csv",
        ]:
            candidate_urls.append(f"{RAW_BASE}/{fname}")

    # Prefer fine-grained task_2 files first if present
    candidate_urls.sort(key=lambda u: ("task_2" not in u.lower(), "train" not in u.lower(), u))

    rows: list[dict] = []
    used_sources: list[str] = []
    for url in candidate_urls:
        # Load task_2 or general dataset files, skipping pure binary duplicates if task_2 already loaded
        if rows and "task_1" in url.lower():
            continue
        try:
            raw_text = fetch_url_text(url)
            delimiter = "\t" if url.lower().endswith(".tsv") else ","
            lines = raw_text.splitlines()
            if not lines:
                continue
            first_row = next(csv.reader([lines[0]], delimiter=delimiter))
            # RUHSOLD task_2_*.tsv files are headerless 2-column [text, numeric_label]
            has_header = any(
                col.strip().lower() in ("tweet", "text", "label", "task_2", "task_1", "comment")
                for col in first_row
            )
            if has_header:
                parsed = list(csv.DictReader(lines, delimiter=delimiter))
            else:
                parsed = [
                    {"text": r[0], "task_2": r[1] if len(r) > 1 else ""}
                    for r in csv.reader(lines, delimiter=delimiter)
                    if r and len(r) >= 2
                ]
            if parsed:
                rows.extend(parsed)
                used_sources.append(url)
        except Exception:
            continue

    if not rows:
        raise RuntimeError(
            "Unable to download RUHSOLD CSVs from GitHub (network/API unavailable). "
            "Download a CSV from https://github.com/haroonshakeel/roman_urdu_hate_speech "
            "and rerun with --local-file <path>."
        )
    return rows, "; ".join(used_sources)


def extract_text_and_label(row: dict) -> tuple[str, str]:
    """Handle variable column names across RUHSOLD CSV variants."""
    lower_map = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
    text = ""
    for key in ("tweet", "text", "sentence", "comment", "roman_urdu", "content"):
        if lower_map.get(key):
            text = lower_map[key]
            break
    if not text:
        # Fallback to longest string field
        text = max(lower_map.values(), key=len, default="")

    label = ""
    for key in ("task_2", "label", "fine_label", "class", "category", "task_1"):
        if lower_map.get(key):
            label = lower_map[key]
            break
    return clean_source_text(text), label


def classify_ruhsold_bucket(label: str) -> str:
    """Map RUHSOLD Task 2 labels (0:Abusive/Offensive, 1:Normal, 2:Religious Hate, 3:Sexism, 4:Profane)."""
    low = label.strip().lower()
    if low == "1" or any(k in low for k in ("norm", "none", "clean")):
        return "NORMAL"
    if low == "2" or any(k in low for k in ("relig", "sect")):
        return "RELIGION"
    if low == "3" or any(k in low for k in ("sex", "gender", "misog")):
        return "GENDER"
    if low in ("0", "4") or any(k in low for k in ("abus", "offen", "profan", "hate")):
        return "ABUSE_GENERAL"
    return "OTHER"


def stratified_sample(pool: list[dict], target: int, rng: random.Random) -> list[dict]:
    if not pool:
        return []
    shuffled = list(pool)
    rng.shuffle(shuffled)
    if len(shuffled) >= target:
        return shuffled[:target]
    # Repeat with cycling only if source pool is smaller than target
    out = []
    while len(out) < target:
        out.extend(shuffled)
    return out[:target]


def write_template(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TEMPLATE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stratified RUHSOLD extractor for B2-B5 Label 1 templates.")
    parser.add_argument("--local-file", type=Path, default=None, help="Optional local RUHSOLD CSV/TSV file.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/batches"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    b2_path = args.output_dir / "batch_B2_direct_abuse_label1_template.csv"
    b345_path = args.output_dir / "batch_B3_B4_B5_group_hate_label1_template.csv"
    b15_path = args.output_dir / "batch_B15_hate_ext_label1_template.csv"

    try:
        raw_rows, src_desc = discover_and_load_ruhsold(args.local_file)
    except Exception as exc:
        # Ensure empty header-only templates do not fail silently; report cleanly and exit 0 if network blocked
        print(f"WARNING: {exc}", file=sys.stderr)
        write_template(b2_path, [])
        write_template(b345_path, [])
        write_template(b15_path, [])
        print(f"Created empty header templates at {b2_path}, {b345_path}, and {b15_path}. Use --local-file to populate.")
        return 0

    buckets: dict[str, list[dict]] = {"ABUSE_GENERAL": [], "GENDER": [], "RELIGION": [], "OTHER": []}
    seen_texts: set[str] = set()
    for row in raw_rows:
        txt, lbl = extract_text_and_label(row)
        if not txt or len(txt.split()) < 3 or txt in seen_texts:
            continue
        bucket = classify_ruhsold_bucket(lbl)
        if bucket == "NORMAL":
            continue
        seen_texts.add(txt)
        buckets.setdefault(bucket, []).append({"text": txt, "orig_label": lbl})

    general_pool = buckets["ABUSE_GENERAL"] + buckets["OTHER"]
    b2_samples = stratified_sample(general_pool, 100, rng)
    used_b2 = {s["text"] for s in b2_samples}
    remaining_general = [s for s in general_pool if s["text"] not in used_b2] or general_pool

    b3_samples = stratified_sample(remaining_general, 100, rng)
    b4_samples = stratified_sample(buckets["RELIGION"] or remaining_general, 100, rng)
    b5_samples = stratified_sample(buckets["GENDER"] or remaining_general, 100, rng)

    b2_rows = [
        {
            "id": f"B2_L1_{i:03d}",
            "batch_id": "B2",
            "domain": "Direct Personal Abuse & Trolling",
            "label": "1",
            "subtype": "Direct_Abuse",
            "target_category": "UNTARGETED" if s["orig_label"] == "4" else "INDIVIDUAL",
            "ruhsold_source_text": s["text"],
            "text_sindhi_pa": "",
            "source": f"ruhsold:{s['orig_label'] or 'abuse'}",
        }
        for i, s in enumerate(b2_samples, 1)
    ]

    b345_rows: list[dict] = []
    for i, s in enumerate(b3_samples, 1):
        b345_rows.append({
            "id": f"B3_L1_{i:03d}",
            "batch_id": "B3",
            "domain": "Regional, Ethnic & Tribal/Caste",
            "label": "1",
            "subtype": "Group_Hate_ETH",
            "target_category": "ETHNICITY_TRIBE_CASTE",
            "ruhsold_source_text": s["text"],
            "text_sindhi_pa": "",
            "source": f"ruhsold:{s['orig_label'] or 'abuse'}",
        })
    for i, s in enumerate(b4_samples, 1):
        b345_rows.append({
            "id": f"B4_L1_{i:03d}",
            "batch_id": "B4",
            "domain": "Religious & Sectarian",
            "label": "1",
            "subtype": "Group_Hate_REL",
            "target_category": "RELIGION_SECT",
            "ruhsold_source_text": s["text"],
            "text_sindhi_pa": "",
            "source": f"ruhsold:{s['orig_label'] or 'religion'}",
        })
    for i, s in enumerate(b5_samples, 1):
        b345_rows.append({
            "id": f"B5_L1_{i:03d}",
            "batch_id": "B5",
            "domain": "Gender & Social Roles",
            "label": "1",
            "subtype": "Group_Hate_GEN",
            "target_category": "GENDER",
            "ruhsold_source_text": s["text"],
            "text_sindhi_pa": "",
            "source": f"ruhsold:{s['orig_label'] or 'sexism'}",
        })

    # Batch B15 extension (150 rows): unused RUHSOLD rows split 75 Direct_Abuse + 75 Group_Hate_EXT
    used_all = {s["text"] for s in (b2_samples + b3_samples + b4_samples + b5_samples)}
    unused_general = [s for s in general_pool if s["text"] not in used_all] or general_pool
    unused_group = [
        s
        for s in (buckets["RELIGION"] + buckets["GENDER"] + unused_general)
        if s["text"] not in used_all
    ] or unused_general

    b15_direct = stratified_sample(unused_general, 75, rng)
    used_b15_direct = {s["text"] for s in b15_direct}
    unused_group_2 = [s for s in unused_group if s["text"] not in used_b15_direct] or unused_group
    b15_group = stratified_sample(unused_group_2, 75, rng)

    def resolve_b15_target(orig_label: str, default_target: str) -> str:
        if orig_label == "4":
            return "UNTARGETED"
        if orig_label == "2":
            return "RELIGION_SECT"
        if orig_label == "3":
            return "GENDER"
        return default_target

    b15_rows: list[dict] = []
    for i, s in enumerate(b15_direct, 1):
        b15_rows.append({
            "id": f"B15_L1_{i:03d}",
            "batch_id": "B15",
            "domain": "Explicit Abuse & Hate Speech Social Comments",
            "label": "1",
            "subtype": "Direct_Abuse",
            "target_category": resolve_b15_target(s["orig_label"], "INDIVIDUAL"),
            "ruhsold_source_text": s["text"],
            "text_sindhi_pa": "",
            "source": f"ruhsold:{s['orig_label'] or 'abuse'}",
        })
    for i, s in enumerate(b15_group, 76):
        b15_rows.append({
            "id": f"B15_L1_{i:03d}",
            "batch_id": "B15",
            "domain": "Explicit Abuse & Hate Speech Social Comments",
            "label": "1",
            "subtype": "Group_Hate_EXT",
            "target_category": resolve_b15_target(s["orig_label"], "ETHNICITY_TRIBE_CASTE"),
            "ruhsold_source_text": s["text"],
            "text_sindhi_pa": "",
            "source": f"ruhsold:{s['orig_label'] or 'hate'}",
        })

    write_template(b2_path, b2_rows)
    write_template(b345_path, b345_rows)
    write_template(b15_path, b15_rows)
    print(f"Loaded RUHSOLD from: {src_desc}")
    print(f"Wrote {len(b2_rows)} rows -> {b2_path}")
    print(f"Wrote {len(b345_rows)} rows -> {b345_path}")
    print(f"Wrote {len(b15_rows)} rows -> {b15_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

