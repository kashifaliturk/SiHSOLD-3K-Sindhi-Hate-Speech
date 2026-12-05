#!/usr/bin/env python3
"""Create stratified 70/15/15 train/val/test splits grouped by (label, target_category)."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def compute_inverse_weights(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    n_classes = max(len(counts), 1)
    weights = {}
    for cls, cnt in sorted(counts.items()):
        weights[cls] = round(total / (n_classes * max(cnt, 1)), 4)
    return weights


def main() -> int:
    parser = argparse.ArgumentParser(description="Stratified 70/15/15 split generator for SiHSOLD-3K.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/sihsold_clean.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"No rows found in {args.input}")

    rng = random.Random(args.seed)
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        key = (str(row["label"]).strip(), str(row["target_category"]).strip())
        strata[key].append(row)

    train_rows, val_rows, test_rows = [], [], []
    for key in sorted(strata):
        group = list(strata[key])
        rng.shuffle(group)
        n = len(group)
        n_train = round(n * 0.70)
        n_val = round(n * 0.15)
        n_test = n - n_train - n_val
        if n >= 3 and n_test == 0:
            n_train -= 1
            n_test = 1
        train_rows.extend(group[:n_train])
        val_rows.extend(group[n_train : n_train + n_val])
        test_rows.extend(group[n_train + n_val :])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    # Assert zero text overlap across splits
    train_texts = {r["text_norm"] for r in train_rows}
    val_texts = {r["text_norm"] for r in val_rows}
    test_texts = {r["text_norm"] for r in test_rows}
    assert not (train_texts & val_texts), "Overlap between train and val!"
    assert not (train_texts & test_texts), "Overlap between train and test!"
    assert not (val_texts & test_texts), "Overlap between val and test!"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, split_rows in [("train.csv", train_rows), ("val.csv", val_rows), ("test.csv", test_rows)]:
        out_path = args.output_dir / name
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(split_rows)

    # Active non-NONE targets from train.csv
    active_targets = sorted({
        r["target_category"] for r in train_rows if str(r["label"]).strip() == "1" and r["target_category"] != "NONE"
    })
    target2id = {t: idx for idx, t in enumerate(active_targets)}
    id2target = {str(idx): t for idx, t in enumerate(active_targets)}

    det_counts = Counter(str(r["label"]).strip() for r in train_rows)
    tgt_counts = Counter(r["target_category"] for r in train_rows if str(r["label"]).strip() == "1")

    def summarize(split_rows: list[dict]) -> dict:
        by_pair = Counter(f"{r['label']}:{r['target_category']}" for r in split_rows)
        return {
            "total": len(split_rows),
            "label_counts": dict(sorted(Counter(str(r["label"]) for r in split_rows).items())),
            "target_category_counts": dict(sorted(Counter(r["target_category"] for r in split_rows).items())),
            "label_target_counts": dict(sorted(by_pair.items())),
        }

    label_maps = {
        "seed": args.seed,
        "target2id": target2id,
        "id2target": id2target,
        "det_class_weights": compute_inverse_weights(dict(det_counts)),
        "tgt_class_weights": compute_inverse_weights(dict(tgt_counts)),
        "splits": {
            "train": summarize(train_rows),
            "val": summarize(val_rows),
            "test": summarize(test_rows),
        },
    }
    maps_path = args.output_dir / "label_maps.json"
    maps_path.write_text(json.dumps(label_maps, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(label_maps, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

