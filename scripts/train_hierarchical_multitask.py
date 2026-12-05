#!/usr/bin/env python3
"""Hierarchical Masked Multi-Task Transformer for Sindhi Toxicity & Target Resolution."""

import argparse
import csv
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SiHSOLDDataset(Dataset):
    def __init__(self, csv_path: Path, tokenizer, target2id: dict[str, int], text_col: str, max_length: int):
        self.rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8-sig", newline="")))
        self.tokenizer = tokenizer
        self.target2id = target2id
        self.text_col = text_col
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        text = row.get(self.text_col) or row.get("text_norm") or row.get("text_raw") or ""
        det_label = int(row["label"])
        tgt_name = row["target_category"]
        tgt_label = self.target2id.get(tgt_name, -100) if det_label == 1 else -100
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "det_label": torch.tensor(det_label, dtype=torch.long),
            "tgt_label": torch.tensor(tgt_label, dtype=torch.long),
            "raw_text": text,
            "gold_target_name": tgt_name,
        }


class HierarchicalSindhiClassifier(nn.Module):
    """Shared encoder + binary detection head + masked target classification head."""

    def __init__(self, model_name_or_path: str, num_targets: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name_or_path)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.det_head = nn.Linear(hidden, 2)
        self.tgt_head = nn.Linear(hidden, num_targets)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_emb = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_emb.size()).float()
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = self.dropout(pooled)
        return self.det_head(pooled), self.tgt_head(pooled)


def macro_f1(gold: list, pred: list, labels: list) -> tuple[float, dict]:
    per_cls = {}
    scores = []
    for lbl in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lbl and p == lbl)
        fp = sum(1 for g, p in zip(gold, pred) if g != lbl and p == lbl)
        fn = sum(1 for g, p in zip(gold, pred) if g == lbl and p != lbl)
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / sup if sup > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_cls[str(lbl)] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": sup}
        if sup > 0:
            scores.append(f1)
    return round(sum(scores) / max(len(scores), 1), 4), per_cls


def compute_fertility(texts: list[str], tokenizer) -> dict:
    total_words, total_tokens, split_words = 0, 0, 0
    for txt in texts:
        for w in txt.split():
            total_words += 1
            toks = tokenizer.tokenize(w)
            n_toks = max(len(toks), 1)
            total_tokens += n_toks
            if n_toks >= 2:
                split_words += 1
    return {
        "tokens_per_word_fertility": round(total_tokens / max(total_words, 1), 4),
        "split_word_ratio": round(split_words / max(total_words, 1), 4),
        "total_words": total_words,
        "total_tokens": total_tokens,
    }


@torch.no_grad()
def evaluate(model, loader, device, id2target: dict[str, str]) -> dict:
    model.eval()
    gold_det, pred_det = [], []
    gold_tgt_all, pred_tgt_gated = [], []
    gold_tgt_toxic, pred_tgt_toxic = [], []

    for batch in loader:
        det_logits, tgt_logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        d_preds = det_logits.argmax(dim=-1).cpu().tolist()
        t_preds = tgt_logits.argmax(dim=-1).cpu().tolist()
        d_golds = batch["det_label"].tolist()
        t_golds_names = batch["gold_target_name"]

        for dg, dp, tg_name, tp_idx in zip(d_golds, d_preds, t_golds_names, t_preds):
            gold_det.append(dg)
            pred_det.append(dp)
            pred_t_name = "NONE" if dp == 0 else id2target[str(tp_idx)]
            gold_tgt_all.append(tg_name)
            pred_tgt_gated.append(pred_t_name)
            if dg == 1:
                gold_tgt_toxic.append(tg_name)
                pred_tgt_toxic.append(id2target[str(tp_idx)])

    det_acc = round(sum(1 for g, p in zip(gold_det, pred_det) if g == p) / max(len(gold_det), 1), 4)
    det_macro_f1, det_per_cls = macro_f1(gold_det, pred_det, [0, 1])
    target_names = [id2target[str(i)] for i in range(len(id2target))]
    tgt_macro_f1, tgt_per_cls = macro_f1(gold_tgt_toxic, pred_tgt_toxic, target_names)
    joint_exact = round(
        sum(1 for gd, pd, gt, pt in zip(gold_det, pred_det, gold_tgt_all, pred_tgt_gated) if gd == pd and gt == pt)
        / max(len(gold_det), 1),
        4,
    )
    return {
        "det_accuracy": det_acc,
        "det_macro_f1": det_macro_f1,
        "det_per_class": det_per_cls,
        "tgt_macro_f1_on_toxic": tgt_macro_f1,
        "tgt_per_class_on_toxic": tgt_per_cls,
        "joint_exact_match": joint_exact,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Hierarchical Masked Multi-Task Sindhi Classifier.")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--splits_dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/run1"))
    parser.add_argument("--text_col", type=str, default="text_norm")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lambda_tgt", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_maps = json.loads((args.splits_dir / "label_maps.json").read_text(encoding="utf-8"))
    target2id = label_maps["target2id"]
    id2target = label_maps["id2target"]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    train_ds = SiHSOLDDataset(args.splits_dir / "train.csv", tokenizer, target2id, args.text_col, args.max_length)
    val_ds = SiHSOLDDataset(args.splits_dir / "val.csv", tokenizer, target2id, args.text_col, args.max_length)
    test_ds = SiHSOLDDataset(args.splits_dir / "test.csv", tokenizer, target2id, args.text_col, args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2)

    model = HierarchicalSindhiClassifier(args.model_name_or_path, num_targets=len(target2id)).to(device)
    det_w = torch.tensor([label_maps["det_class_weights"]["0"], label_maps["det_class_weights"]["1"]], device=device)
    tgt_w = torch.tensor(
        [label_maps["tgt_class_weights"][id2target[str(i)]] for i in range(len(id2target))],
        device=device,
    )
    det_loss_fn = nn.CrossEntropyLoss(weight=det_w)
    tgt_loss_fn = nn.CrossEntropyLoss(weight=tgt_w, ignore_index=-100)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_ckpt = args.output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            det_logits, tgt_logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss_det = det_loss_fn(det_logits, batch["det_label"].to(device))
            tgt_labels = batch["tgt_label"].to(device)
            if (tgt_labels != -100).any():
                loss_tgt = tgt_loss_fn(tgt_logits, tgt_labels)
                loss = loss_det + args.lambda_tgt * loss_tgt
            else:
                loss = loss_det
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        val_metrics = evaluate(model, val_loader, device, id2target)
        score = 0.5 * (val_metrics["det_macro_f1"] + val_metrics["tgt_macro_f1_on_toxic"])
        print(f"Epoch {epoch}/{args.epochs} | loss={total_loss/max(len(train_loader),1):.4f} | val={val_metrics}")
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    test_metrics = evaluate(model, test_loader, device, id2target)
    test_metrics["fertility"] = compute_fertility([r["raw_text"] for r in test_ds], tokenizer)
    test_metrics["model_name_or_path"] = args.model_name_or_path
    test_metrics["seed"] = args.seed
    (args.output_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print("TEST METRICS:", json.dumps(test_metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

