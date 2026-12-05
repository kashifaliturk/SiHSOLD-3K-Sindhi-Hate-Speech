#!/usr/bin/env python3
"""Verify Kashif786/distillmbert-sindhi-extended-Reduced-learning-rate health & MLM loss on SiHSOLD-5K."""

import json
import math
import random
from pathlib import Path

import modal

MODEL_ID = "Kashif786/distillmbert-sindhi-extended-Reduced-learning-rate"

app = modal.App("verify-distilmbert-sindhi-136k")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "safetensors", "sentencepiece")
    .add_local_file("data/splits/test.csv", remote_path="/app/test.csv")
)


@app.function(image=image, gpu="T4", timeout=300)
def verify_checkpoint() -> dict:
    import csv
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    torch.manual_seed(42)
    rng = random.Random(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_ID).to(device)
    model.eval()

    # 1. Weight & vocab integrity checks
    nan_inf_params = 0
    total_params = 0
    for _, p in model.named_parameters():
        total_params += p.numel()
        if not torch.isfinite(p).all():
            nan_inf_params += 1

    emb_size = model.get_input_embeddings().num_embeddings
    tok_len = len(tokenizer)
    cfg_vocab = model.config.vocab_size

    # 2. Sample 100 random rows from test.csv
    rows = list(csv.DictReader(Path("/app/test.csv").open("r", encoding="utf-8-sig", newline="")))
    rng.shuffle(rows)
    sample_rows = rows[:100]
    texts = [r["text_norm"] for r in sample_rows]

    # Tokenize & measure UNK + fertility
    total_words, total_subwords, unk_tokens = 0, 0, 0
    unk_id = tokenizer.unk_token_id
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id

    for t in texts:
        total_words += len(t.split())
        ids = tokenizer.encode(t, add_special_tokens=False)
        total_subwords += len(ids)
        unk_tokens += sum(1 for i in ids if i == unk_id)

    # 3. Compute 15% MLM loss & perplexity
    enc = tokenizer(texts, truncation=True, max_length=128, padding=True, return_tensors="pt")
    input_ids = enc["input_ids"].clone()
    attention_mask = enc["attention_mask"]
    labels = torch.full_like(input_ids, -100)

    special_ids = {tokenizer.cls_token_id, tokenizer.sep_token_id, pad_id}
    for i in range(input_ids.size(0)):
        cand_positions = [
            j for j in range(input_ids.size(1)) if int(input_ids[i, j]) not in special_ids
        ]
        n_mask = max(1, int(round(0.15 * len(cand_positions))))
        chosen = rng.sample(cand_positions, min(n_mask, len(cand_positions)))
        for j in chosen:
            labels[i, j] = input_ids[i, j]
            input_ids[i, j] = mask_id

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            labels=labels.to(device),
        )
        mlm_loss = float(outputs.loss.item())
        perplexity = float(math.exp(min(mlm_loss, 20.0)))

    # 4. Live top-5 [MASK] predictions on 8 random sentences
    fill_examples = []
    for r in sample_rows[:8]:
        words = r["text_norm"].split()
        if len(words) < 5:
            continue
        mid_idx = len(words) // 2
        gold_word = words[mid_idx]
        masked_words = words[:mid_idx] + [tokenizer.mask_token] + words[mid_idx + 1 :]
        masked_text = " ".join(masked_words)
        inps = tokenizer(masked_text, return_tensors="pt", truncation=True, max_length=128).to(device)
        mask_pos = (inps["input_ids"][0] == mask_id).nonzero(as_tuple=True)[0]
        if len(mask_pos) == 0:
            continue
        pos = int(mask_pos[0].item())
        with torch.no_grad():
            logits = model(**inps).logits[0, pos]
            probs = torch.softmax(logits, dim=-1)
            top_probs, top_ids = torch.topk(probs, 5)
        preds = [
            {"token": tokenizer.decode([int(tid)]).strip(), "prob": round(float(tp), 4)}
            for tid, tp in zip(top_ids.tolist(), top_probs.tolist())
        ]
        fill_examples.append({
            "id": r["id"],
            "gold_word": gold_word,
            "masked_text": masked_text,
            "top5": preds,
        })

    return {
        "model_id": MODEL_ID,
        "device": str(device),
        "total_params": total_params,
        "nan_inf_tensors": nan_inf_params,
        "tokenizer_len": tok_len,
        "config_vocab_size": cfg_vocab,
        "embedding_num_embeddings": emb_size,
        "vocab_aligned": (tok_len == cfg_vocab == emb_size),
        "sample_size": len(texts),
        "tokens_per_word_fertility": round(total_subwords / max(total_words, 1), 4),
        "unk_token_rate": round(unk_tokens / max(total_subwords, 1), 6),
        "mlm_loss_100_samples": round(mlm_loss, 4),
        "perplexity_100_samples": round(perplexity, 2),
        "fill_mask_examples": fill_examples,
    }


@app.local_entrypoint()
def main():
    res = verify_checkpoint.remote()
    print(json.dumps(res, ensure_ascii=False, indent=2))

