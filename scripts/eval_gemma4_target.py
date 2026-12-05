#!/usr/bin/env python3
"""Stage 2 Target Resolver Evaluation using Gemma 4 SLM on detected toxic Sindhi comments."""

import argparse
import csv
import json
import os
import random
import time
import urllib.request
from collections import Counter
from pathlib import Path

TARGET_CATEGORIES = [
    "INDIVIDUAL",
    "POLITICAL_FIGURE_PARTY",
    "ORGANIZATION_INSTITUTION",
    "ETHNICITY_TRIBE_CASTE",
    "REGION_ORIGIN",
    "RELIGION_SECT",
    "GENDER",
    "PUBLIC_CREATOR_ATHLETE",
    "UNTARGETED",
]

TAXONOMY_GUIDE = """Classify the target of the following toxic/abusive Perso-Arabic Sindhi comment into EXACTLY ONE category:
- INDIVIDUAL: A private person, commenter, student, or ordinary individual.
- POLITICAL_FIGURE_PARTY: A politician, minister, feudal/wadera leader, or political party.
- ORGANIZATION_INSTITUTION: A government department, utility (SEPCO/HESCO), university, SPSC/IBA, police, hospital, or institution.
- ETHNICITY_TRIBE_CASTE: An ethnic group, race, tribe, or caste (ذات / قبيلو / قوم).
- REGION_ORIGIN: A geographic region, province, city, or rural/urban origin.
- RELIGION_SECT: A religious group, sect, or belief community.
- GENDER: Women, men, or gender-based group targeting.
- PUBLIC_CREATOR_ATHLETE: A celebrity, cricketer, TV anchor, TikToker, vlogger, or artist.
- UNTARGETED: General swearing/profanity with no identifiable target.

Reply with ONLY the exact uppercase category label."""

FEW_SHOT_EXAMPLES = [
    ("هي بي شرم سياستدان پنج سال عوام جو رت چوسي هاڻي وري ووٽ گهرڻ لاء گهٽين ۾ نڪتا آهن.", "POLITICAL_FIGURE_PARTY"),
    ("ارڙهن ڪلاڪ لوڊشيڊنگ ڪري سيپڪو وارن سڄي شهر کي عذاب ۾ وجهي ڇڏيو آهي.", "ORGANIZATION_INSTITUTION"),
    ("هي اسان جو ڪپتان رڳو پريس ڪانفرنس ۾ ڳالهائڻ جو شينهن آهي.", "PUBLIC_CREATOR_ATHLETE"),
    ("تون پهريان پاڻ کي آئيني ۾ ڏس، پوء ٻين تي تنقيد ڪر.", "INDIVIDUAL"),
    ("بي شرم پنهنجي ذات تي غرور ڪندي ٻين ماڻهن کي گهٽ سمجهن ٿا.", "ETHNICITY_TRIBE_CASTE"),
]


def build_prompt(text: str, shots: int) -> str:
    parts = [TAXONOMY_GUIDE]
    if shots > 0:
        parts.append("\nExamples:")
        for ex_text, ex_lbl in FEW_SHOT_EXAMPLES[:shots]:
            parts.append(f"Comment: {ex_text}\nTarget: {ex_lbl}")
    parts.append(f"\nComment: {text}\nTarget:")
    return "\n".join(parts)


def parse_prediction(raw_output: str) -> str:
    cleaned = raw_output.strip().upper()
    for cat in TARGET_CATEGORIES:
        if cat in cleaned:
            return cat
    return "UNTARGETED"


def call_openai_compatible(endpoint: str, model: str, prompt: str, api_key: str) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 20,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def compute_metrics(gold: list[str], pred: list[str], labels: list[str]) -> dict:
    per_class = {}
    f1_scores = []
    for lbl in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lbl and p == lbl)
        fp = sum(1 for g, p in zip(gold, pred) if g != lbl and p == lbl)
        fn = sum(1 for g, p in zip(gold, pred) if g == lbl and p != lbl)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_scores.append(f1)

    accuracy = sum(1 for g, p in zip(gold, pred) if g == p) / max(len(gold), 1)
    macro_f1 = sum(f1_scores) / max(len(f1_scores), 1)
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1_present_classes": round(macro_f1, 4),
        "per_class": per_class,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Gemma 4 target resolution evaluation.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/sihsold_clean.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/gemma4_target_eval.json"))
    parser.add_argument("--shots", type=int, default=5, choices=[0, 5])
    parser.add_argument("--backend", type=str, default="dry-run", choices=["ollama", "openai", "dry-run"])
    parser.add_argument("--model", type=str, default="gemma4")
    parser.add_argument("--endpoint", type=str, default="http://localhost:11434/v1/chat/completions")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = evaluate all label==1 rows.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8-sig", newline="") as f:
        toxic_rows = [r for r in csv.DictReader(f) if str(r.get("label", "")).strip() == "1"]

    if args.max_samples > 0:
        rng = random.Random(args.seed)
        rng.shuffle(toxic_rows)
        toxic_rows = toxic_rows[: args.max_samples]

    api_key = os.environ.get("OPENAI_API_KEY", "")
    gold_labels: list[str] = []
    pred_labels: list[str] = []
    latencies_ms: list[float] = []
    rng = random.Random(args.seed)

    for row in toxic_rows:
        gold = (row.get("target_category") or "INDIVIDUAL").strip()
        text = row.get("text_norm") or row.get("text_raw") or ""
        prompt = build_prompt(text, args.shots)

        t0 = time.perf_counter()
        if args.backend == "dry-run":
            # Deterministic baseline simulation for pipeline verification
            pred = gold if rng.random() < 0.78 else rng.choice(TARGET_CATEGORIES)
        else:
            raw = call_openai_compatible(args.endpoint, args.model, prompt, api_key)
            pred = parse_prediction(raw)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        gold_labels.append(gold)
        pred_labels.append(pred)

    metrics = compute_metrics(gold_labels, pred_labels, TARGET_CATEGORIES)
    report = {
        "backend": args.backend,
        "model": args.model,
        "shots": args.shots,
        "evaluated_toxic_samples": len(toxic_rows),
        "avg_latency_ms": round(sum(latencies_ms) / max(len(latencies_ms), 1), 3),
        "gold_distribution": dict(Counter(gold_labels)),
        "pred_distribution": dict(Counter(pred_labels)),
        "metrics": metrics,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

