#!/usr/bin/env python3
"""Controlled A/B benchmark: TF-IDF+SVM, mBERT, and Kashif786/sindhi-mbert-base-136k-cpt."""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_hierarchical_multitask import (
    HierarchicalSindhiClassifier,
    SiHSOLDDataset,
    compute_fertility,
    evaluate,
    macro_f1,
    set_seed,
)

MODELS = [
    ("mBERT_Base", "google-bert/bert-base-multilingual-cased"),
    ("Sindhi_mBERT_136K_CPT", "Kashif786/sindhi-mbert-base-136k-cpt"),
]


def run_svm_baseline(splits_dir: Path, text_col: str, id2target: dict[str, str]) -> dict | None:
    """Optional TF-IDF + LinearSVC baseline when scikit-learn is installed."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion
        from sklearn.svm import LinearSVC
    except ImportError:
        return None

    def load_rows(p: Path):
        return list(csv.DictReader(p.open("r", encoding="utf-8-sig", newline="")))

    train_rows = load_rows(splits_dir / "train.csv")
    test_rows = load_rows(splits_dir / "test.csv")

    vec = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    X_train = vec.fit_transform([r[text_col] for r in train_rows])
    X_test = vec.transform([r[text_col] for r in test_rows])

    det_clf = LinearSVC(class_weight="balanced", random_state=42)
    det_clf.fit(X_train, [int(r["label"]) for r in train_rows])
    det_preds = det_clf.predict(X_test).tolist()
    det_golds = [int(r["label"]) for r in test_rows]
    det_acc = round(sum(1 for g, p in zip(det_golds, det_preds) if g == p) / max(len(det_golds), 1), 4)
    det_f1, _ = macro_f1(det_golds, det_preds, [0, 1])

    toxic_train = [r for r in train_rows if int(r["label"]) == 1]
    toxic_test = [r for r in test_rows if int(r["label"]) == 1]
    tgt_clf = LinearSVC(class_weight="balanced", random_state=42)
    tgt_clf.fit(vec.transform([r[text_col] for r in toxic_train]), [r["target_category"] for r in toxic_train])
    tgt_preds_toxic = tgt_clf.predict(vec.transform([r[text_col] for r in toxic_test])).tolist()
    tgt_golds_toxic = [r["target_category"] for r in toxic_test]
    tgt_names = [id2target[str(i)] for i in range(len(id2target))]
    tgt_f1, tgt_per_cls = macro_f1(tgt_golds_toxic, tgt_preds_toxic, tgt_names)

    return {
        "det_accuracy": det_acc,
        "det_macro_f1": det_f1,
        "tgt_macro_f1_on_toxic": tgt_f1,
        "tgt_per_class_on_toxic": tgt_per_cls,
    }


@torch.no_grad()
def predict_detailed(model, loader, device, id2target: dict[str, str], tokenizer) -> list[dict]:
    model.eval()
    rows_out = []
    idx = 0
    raw_rows = loader.dataset.rows
    for batch in loader:
        det_logits, tgt_logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        d_preds = det_logits.argmax(dim=-1).cpu().tolist()
        t_preds = tgt_logits.argmax(dim=-1).cpu().tolist()
        for dp, tp_idx in zip(d_preds, t_preds):
            r = raw_rows[idx]
            pred_tgt = "NONE" if dp == 0 else id2target[str(tp_idx)]
            rows_out.append({
                "id": r["id"],
                "subtype": r["subtype"],
                "gold_label": int(r["label"]),
                "pred_label": int(dp),
                "gold_target": r["target_category"],
                "pred_target": pred_tgt,
                "pred_target_raw_toxic": id2target[str(tp_idx)],
                "text_norm": r["text_norm"],
                "tokens": " | ".join(tokenizer.tokenize(r["text_norm"])),
            })
            idx += 1
    return rows_out


def compute_subtype_diagnostics(preds: list[dict]) -> dict:
    by_sub = defaultdict(list)
    for p in preds:
        by_sub[p["subtype"]].append(p)
    out = {}
    for sub, items in sorted(by_sub.items()):
        gold_l = items[0]["gold_label"]
        if gold_l == 1:
            rec = sum(1 for x in items if x["pred_label"] == 1) / len(items)
            out[sub] = {"count": len(items), "recall": round(rec, 4)}
        else:
            fpr = sum(1 for x in items if x["pred_label"] == 1) / len(items)
            out[sub] = {"count": len(items), "false_positive_rate": round(fpr, 4)}
    return out


def mcnemar_test(preds_a: list[dict], preds_b: list[dict]) -> dict:
    """Paired McNemar test on Stage 1 detection correctness (with continuity correction)."""
    b = 0  # A wrong, B right
    c = 0  # A right, B wrong
    for pa, pb in zip(preds_a, preds_b):
        ca = pa["pred_label"] == pa["gold_label"]
        cb = pb["pred_label"] == pb["gold_label"]
        if not ca and cb:
            b += 1
        elif ca and not cb:
            c += 1
    if (b + c) == 0:
        return {"a_wrong_b_right": 0, "a_right_b_wrong": 0, "chi2": 0.0, "p_value": 1.0}
    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c) if abs(b - c) >= 1 else 0.0
    # 1-df chi2 survival function: erfc(sqrt(chi2 / 2))
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "a_wrong_b_right": b,
        "a_right_b_wrong": c,
        "chi2": round(chi2, 4),
        "p_value": round(p_val, 6),
    }


def train_and_eval_one(
    model_id: str,
    splits_dir: Path,
    text_col: str,
    max_length: int,
    batch_size: int,
    epochs: int,
    lr: float,
    lambda_tgt: float,
    seed: int,
    device: torch.device,
    label_maps: dict,
    out_dir: Path,
) -> tuple[dict, list[dict]]:
    set_seed(seed)
    target2id = label_maps["target2id"]
    id2target = label_maps["id2target"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    train_ds = SiHSOLDDataset(splits_dir / "train.csv", tokenizer, target2id, text_col, max_length)
    val_ds = SiHSOLDDataset(splits_dir / "val.csv", tokenizer, target2id, text_col, max_length)
    test_ds = SiHSOLDDataset(splits_dir / "test.csv", tokenizer, target2id, text_col, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2)

    model = HierarchicalSindhiClassifier(model_id, num_targets=len(target2id)).to(device)
    det_w = torch.tensor([label_maps["det_class_weights"]["0"], label_maps["det_class_weights"]["1"]], device=device)
    tgt_w = torch.tensor(
        [label_maps["tgt_class_weights"][id2target[str(i)]] for i in range(len(id2target))],
        device=device,
    )
    det_loss_fn = nn.CrossEntropyLoss(weight=det_w)
    tgt_loss_fn = nn.CrossEntropyLoss(weight=tgt_w, ignore_index=-100)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best_model.pt"
    best_score = -1.0
    epoch_curve = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                det_logits, tgt_logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                loss_det = det_loss_fn(det_logits, batch["det_label"].to(device))
                tgt_labels = batch["tgt_label"].to(device)
                if (tgt_labels != -100).any():
                    loss_tgt = tgt_loss_fn(tgt_logits, tgt_labels)
                    loss = loss_det + lambda_tgt * loss_tgt
                else:
                    loss = loss_det
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        val_m = evaluate(model, val_loader, device, id2target)
        score = 0.5 * (val_m["det_macro_f1"] + val_m["tgt_macro_f1_on_toxic"])
        epoch_curve.append({
            "epoch": epoch,
            "train_loss": round(total_loss / max(len(train_loader), 1), 4),
            "val_det_macro_f1": val_m["det_macro_f1"],
            "val_tgt_macro_f1": val_m["tgt_macro_f1_on_toxic"],
            "val_joint_exact": val_m["joint_exact_match"],
        })
        print(f"[{model_id} | seed={seed}] Epoch {epoch}/{epochs} | val_det_f1={val_m['det_macro_f1']} | val_tgt_f1={val_m['tgt_macro_f1_on_toxic']}")
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    test_m = evaluate(model, test_loader, device, id2target)
    preds = predict_detailed(model, test_loader, device, id2target, tokenizer)
    test_m["fertility"] = compute_fertility([r["raw_text"] for r in test_ds], tokenizer)
    test_m["subtype_diagnostics"] = compute_subtype_diagnostics(preds)
    test_m["epoch_curve"] = epoch_curve
    return test_m, preds


def aggregate_seed_metrics(runs: list[dict]) -> dict:
    keys = ["det_accuracy", "det_macro_f1", "tgt_macro_f1_on_toxic", "joint_exact_match"]
    agg = {}
    for k in keys:
        vals = [r[k] for r in runs]
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        agg[k] = {"mean": round(mean, 4), "std": round(std, 4)}
    return agg


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled A/B comparison: mBERT vs Sindhi-mBERT-136K-CPT.")
    parser.add_argument("--splits_dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/ab_comparison"))
    parser.add_argument("--text_col", type=str, default="text_norm")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lambda_tgt", type=float, default=0.7)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_maps = json.loads((args.splits_dir / "label_maps.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "device": str(device),
        "seeds": args.seeds,
        "svm_baseline": run_svm_baseline(args.splits_dir, args.text_col, label_maps["id2target"]),
        "models": {},
        "mcnemar_mbert_vs_sindhi_cpt": {},
    }

    preds_by_model_seed = defaultdict(dict)
    for tag, model_id in MODELS:
        seed_runs = []
        for seed in args.seeds:
            run_dir = args.output_dir / f"{tag}_seed{seed}"
            metrics, preds = train_and_eval_one(
                model_id=model_id,
                splits_dir=args.splits_dir,
                text_col=args.text_col,
                max_length=args.max_length,
                batch_size=args.batch_size,
                epochs=args.epochs,
                lr=args.lr,
                lambda_tgt=args.lambda_tgt,
                seed=seed,
                device=device,
                label_maps=label_maps,
                out_dir=run_dir,
            )
            seed_runs.append(metrics)
            preds_by_model_seed[tag][seed] = preds
        summary["models"][tag] = {
            "model_id": model_id,
            "aggregate": aggregate_seed_metrics(seed_runs),
            "runs": {str(s): r for s, r in zip(args.seeds, seed_runs)},
        }

    # McNemar + error export for first seed
    s0 = args.seeds[0]
    p_base = preds_by_model_seed["mBERT_Base"][s0]
    p_ours = preds_by_model_seed["Sindhi_mBERT_136K_CPT"][s0]
    summary["mcnemar_mbert_vs_sindhi_cpt"] = mcnemar_test(p_base, p_ours)

    disagree_rows = []
    for pb, po in zip(p_base, p_ours):
        base_ok = (pb["pred_label"] == pb["gold_label"]) and (pb["pred_target"] == pb["gold_target"])
        ours_ok = (po["pred_label"] == po["gold_label"]) and (po["pred_target"] == po["gold_target"])
        if not base_ok and ours_ok:
            disagree_rows.append({
                "id": pb["id"],
                "subtype": pb["subtype"],
                "gold_label": pb["gold_label"],
                "gold_target": pb["gold_target"],
                "mbert_pred": f"{pb['pred_label']}:{pb['pred_target']}",
                "sindhi_cpt_pred": f"{po['pred_label']}:{po['pred_target']}",
                "text_norm": pb["text_norm"],
                "mbert_tokens": pb["tokens"],
                "sindhi_cpt_tokens": po["tokens"],
            })

    disagree_path = args.output_dir / "mbert_wrong_ours_right.csv"
    if disagree_rows:
        with disagree_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(disagree_rows[0].keys()))
            w.writeheader()
            w.writerows(disagree_rows)

    summary_path = args.output_dir / "ab_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["models"], ensure_ascii=False, indent=2))
    print("McNemar (mBERT vs Sindhi-mBERT-136K-CPT):", summary["mcnemar_mbert_vs_sindhi_cpt"])
    print(f"Saved {len(disagree_rows)} qualitative examples -> {disagree_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
