#!/usr/bin/env python3
"""
Parallel upload of all 5 seed-42 SiHSOLD-5K Hierarchical Multi-Task checkpoints
from Modal volume (sihsold-5k-vol) to Hugging Face (Kashif786/*), complete with
safetensors weights, tokenizer, config.json, label_maps.json, standalone inference
module (modeling_sihsold.py), and detailed Model Cards (README.md).

Usage:
  MODAL_PROFILE=craat-foc /home/kashif-ali/Desktop/sindhi-dataset-engine/backend/.venv/bin/modal run \
    scripts/modal_push_hf_models.py
"""

import json
from pathlib import Path

import modal

app = modal.App("sihsold-5k-push-hf")
vol = modal.Volume.from_name("sihsold-5k-vol", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "huggingface_hub", "safetensors", "sentencepiece")
    .add_local_file("data/splits/label_maps.json", remote_path="/app/label_maps.json")
    .add_local_file("results/final_paper_benchmark_5k.json", remote_path="/app/benchmark.json")
)

MODELING_CODE = '''"""Standalone loader & inference helper for SiHSOLD-5K Hierarchical Multi-Task encoders."""

import json
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

BIDI_CONTROL_RE = re.compile(r"[\\u0640\\ufeff\\u200e\\u200f\\u202a-\\u202e\\u2066-\\u2069]")
DIACRITICS_RE = re.compile(r"[\\u064b-\\u065f\\u0670]")
REPEATED_CHAR_RE = re.compile(r"(.)\\1{2,}")
WHITESPACE_RE = re.compile(r"\\s+")
CHAR_MAP = str.maketrans({
    "\\u0643": "\\u06aa", "\\u0649": "\\u064a", "\\u06cc": "\\u064a", "\\u06d2": "\\u064a",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
})


def normalize_sindhi(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = BIDI_CONTROL_RE.sub("", text).translate(CHAR_MAP)
    text = DIACRITICS_RE.sub("", text)
    text = REPEATED_CHAR_RE.sub(r"\\1\\1", text)
    return WHITESPACE_RE.sub(" ", text).strip()


class HierarchicalSindhiClassifier(nn.Module):
    def __init__(self, config, num_targets: int = 6):
        super().__init__()
        self.encoder = AutoModel.from_config(config)
        hidden = config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.det_head = nn.Linear(hidden, 2)
        self.tgt_head = nn.Linear(hidden, num_targets)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_emb = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_emb.size()).float()
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = self.dropout(pooled)
        return self.det_head(pooled), self.tgt_head(pooled)

    @classmethod
    def from_pretrained(cls, repo_id_or_dir: str, device: str | None = None):
        p = Path(repo_id_or_dir)
        if p.exists():
            cfg_path = p / "config.json"
            weights_path = p / "model.safetensors"
            maps_path = p / "label_maps.json"
        else:
            cfg_path = Path(hf_hub_download(repo_id_or_dir, "config.json"))
            weights_path = Path(hf_hub_download(repo_id_or_dir, "model.safetensors"))
            maps_path = Path(hf_hub_download(repo_id_or_dir, "label_maps.json"))

        config = AutoConfig.from_pretrained(str(cfg_path.parent))
        label_maps = json.loads(maps_path.read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(repo_id_or_dir)
        model = cls(config, num_targets=len(label_maps["target2id"]))
        state = load_file(str(weights_path))
        model.load_state_dict(state, strict=True)
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(dev).eval()
        return model, tokenizer, label_maps

    @torch.no_grad()
    def predict(self, texts: list[str], tokenizer, label_maps: dict, max_length: int = 128) -> list[dict]:
        dev = next(self.parameters()).device
        norm_texts = [normalize_sindhi(t) for t in texts]
        enc = tokenizer(norm_texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(dev)
        det_logits, tgt_logits = self(enc["input_ids"], enc["attention_mask"])
        det_probs = torch.softmax(det_logits, dim=-1)
        tgt_probs = torch.softmax(tgt_logits, dim=-1)
        id2target = label_maps["id2target"]

        outputs = []
        for i in range(len(texts)):
            d_idx = int(det_probs[i].argmax().item())
            t_idx = int(tgt_probs[i].argmax().item())
            target_cat = "NONE" if d_idx == 0 else id2target[str(t_idx)]
            outputs.append({
                "label": d_idx,
                "label_name": "Toxic/Hate" if d_idx == 1 else "Normal",
                "confidence": round(float(det_probs[i, d_idx].item()), 4),
                "target_category": target_cat,
                "target_confidence": round(float(tgt_probs[i, t_idx].item()), 4) if d_idx == 1 else 1.0,
            })
        return outputs
'''

UPLOAD_SPECS = [
    {
        "run_tag": "DistilmBERT_Full_136K_CPT",
        "hf_repo": "Kashif786/Mdistillbert-Sindhi-Hate-Speech",
        "base_model": "Kashif786/distillmbert-sindhi-extended-Reduced-learning-rate",
        "title": "Mdistillbert-Sindhi-Hate-Speech (6-Layer, 136K Extended Vocab + CPT)",
        "layers_desc": "6-layer DistilBERT (768 hidden, 12 heads, ~148.5M params)",
        "vocab_desc": "136,521 WordPiece tokens (+16,974 Perso-Arabic Sindhi tokens; 0% UNK)",
        "role": "Fast, lightweight 6-layer Sindhi-adapted encoder (vocabulary-extended + continued-pretrained on Sindhi before SiHSOLD-5K fine-tuning).",
        "is_extended": True,
    },
    {
        "run_tag": "Sindhi_mBERT_136K_CPT",
        "hf_repo": "Kashif786/Sindhi-mBERT-136K-Sindhi-Hate-Speech",
        "base_model": "Kashif786/sindhi-mbert-base-136k-cpt",
        "title": "Sindhi-mBERT-136K-Sindhi-Hate-Speech (12-Layer Flagship, 136K Extended Vocab + CPT)",
        "layers_desc": "12-layer BERT (768 hidden, 12 heads, ~191.5M params)",
        "vocab_desc": "136,521 WordPiece tokens (+16,974 Perso-Arabic Sindhi tokens; 0% UNK)",
        "role": "Flagship 12-layer Sindhi-adapted encoder achieving the highest Target Identification Macro-F1 (90.06% 3-seed mean; 90.36% seed 42) across all benchmarks.",
        "is_extended": True,
    },
    {
        "run_tag": "mBERT_Base",
        "hf_repo": "Kashif786/mBERT-Base-Sindhi-Hate-Speech",
        "base_model": "google-bert/bert-base-multilingual-cased",
        "title": "mBERT-Base-Sindhi-Hate-Speech (12-Layer Unadapted Baseline, 119K Vocab)",
        "layers_desc": "12-layer BERT (768 hidden, 12 heads, ~177.9M params)",
        "vocab_desc": "119,547 standard multilingual WordPiece tokens (~34.7% UNK on Perso-Arabic Sindhi)",
        "role": "Unadapted multilingual BERT baseline fine-tuned on SiHSOLD-5K for controlled comparison against vocabulary-extended Sindhi-mBERT-136K-CPT.",
        "is_extended": False,
    },
    {
        "run_tag": "XLMR_Base",
        "hf_repo": "Kashif786/XLM-RoBERTa-Base-Sindhi-Hate-Speech",
        "base_model": "FacebookAI/xlm-roberta-base",
        "title": "XLM-RoBERTa-Base-Sindhi-Hate-Speech (12-Layer Multilingual Baseline, 250K Vocab)",
        "layers_desc": "12-layer RoBERTa (768 hidden, 12 heads, ~278M params)",
        "vocab_desc": "250,002 SentencePiece tokens",
        "role": "Strong multilingual baseline fine-tuned on SiHSOLD-5K (achieving 96.14% 3-seed Detection Macro-F1 and 88.37% Target Macro-F1).",
        "is_extended": False,
    },
    {
        "run_tag": "DistilmBERT_Base",
        "hf_repo": "Kashif786/DistilmBERT-Base-Sindhi-Hate-Speech",
        "base_model": "distilbert/distilbert-base-multilingual-cased",
        "title": "DistilmBERT-Base-Sindhi-Hate-Speech (6-Layer Unadapted Baseline, 119K Vocab)",
        "layers_desc": "6-layer DistilBERT (768 hidden, 12 heads, ~134.7M params)",
        "vocab_desc": "119,547 standard multilingual WordPiece tokens (~34.7% UNK on Perso-Arabic Sindhi)",
        "role": "Unadapted 6-layer DistilmBERT baseline fine-tuned on SiHSOLD-5K for controlled comparison against Mdistillbert-Sindhi-Hate-Speech.",
        "is_extended": False,
    },
]


def build_model_card(spec: dict, benchmark: dict) -> str:
    models = benchmark["models"]
    info = models[spec["run_tag"]]
    r42 = info["runs"]["42"]
    agg = info["aggregate"]
    n_seeds = len(info["runs"])

    if n_seeds > 1:
        det_3s = f"{agg['det_macro_f1']['mean']*100:.2f} ± {agg['det_macro_f1']['std']*100:.2f}%"
        tgt_3s = f"{agg['tgt_macro_f1_on_toxic']['mean']*100:.2f} ± {agg['tgt_macro_f1_on_toxic']['std']*100:.2f}%"
        jnt_3s = f"{agg['joint_exact_match']['mean']*100:.2f} ± {agg['joint_exact_match']['std']*100:.2f}%"
    else:
        det_3s = f"{r42['det_macro_f1']*100:.2f}% (seed 42)"
        tgt_3s = f"{r42['tgt_macro_f1_on_toxic']*100:.2f}% (seed 42)"
        jnt_3s = f"{r42['joint_exact_match']*100:.2f}% (seed 42)"

    fert = r42["fertility"]["tokens_per_word_fertility"]
    split_ratio = r42["fertility"]["split_word_ratio"] * 100.0

    per_target_rows = "\n".join(
        f"| `{tgt}` | {m['precision']*100:.2f}% | {m['recall']*100:.2f}% | **{m['f1']*100:.2f}%** | {m['support']} |"
        for tgt, m in r42["tgt_per_class_on_toxic"].items()
    )

    # Full comparison table across all 5 models
    comp_lines = []
    for tag, disp in [
        ("mBERT_Base", "mBERT Base (12L, 119K)"),
        ("DistilmBERT_Base", "DistilmBERT Base (6L, 119K)"),
        ("XLMR_Base", "XLM-RoBERTa Base (12L, 250K)"),
        ("DistilmBERT_Full_136K_CPT", "Mdistillbert-Sindhi-Hate-Speech (6L, 136K CPT)"),
        ("Sindhi_mBERT_136K_CPT", "Sindhi-mBERT-136K-Sindhi-Hate-Speech (12L, 136K CPT)"),
    ]:
        m_info = models[tag]
        m_r42 = m_info["runs"]["42"]
        m_agg = m_info["aggregate"]
        multi = len(m_info["runs"]) > 1
        d_str = f"{m_agg['det_macro_f1']['mean']*100:.2f} ± {m_agg['det_macro_f1']['std']*100:.2f}%" if multi else f"{m_r42['det_macro_f1']*100:.2f}%"
        t_str = f"{m_agg['tgt_macro_f1_on_toxic']['mean']*100:.2f} ± {m_agg['tgt_macro_f1_on_toxic']['std']*100:.2f}%" if multi else f"{m_r42['tgt_macro_f1_on_toxic']*100:.2f}%"
        j_str = f"{m_agg['joint_exact_match']['mean']*100:.2f} ± {m_agg['joint_exact_match']['std']*100:.2f}%" if multi else f"{m_r42['joint_exact_match']*100:.2f}%"
        f_str = f"{m_r42['fertility']['tokens_per_word_fertility']:.2f}"
        bold = "**" if tag == spec["run_tag"] else ""
        comp_lines.append(f"| {bold}{disp}{bold} | {d_str} | {t_str} | {j_str} | {f_str} |")
    comp_table = "\n".join(comp_lines)

    sub_diag = r42.get("subtype_diagnostics", {})
    sub_rows = "\n".join(
        f"| `{sub}` | {vals['count']} | {'Recall' if 'recall' in vals else 'False Positive Rate'} | **{vals.get('recall', vals.get('false_positive_rate'))*100:.2f}%** |"
        for sub, vals in sorted(sub_diag.items())
    )

    return f"""---
language:
- sd
- en
license: apache-2.0
base_model: {spec['base_model']}
library_name: transformers
tags:
- sindhi
- perso-arabic
- hate-speech-detection
- toxic-comment-classification
- target-identification
- multi-task-learning
- hierarchical-classification
- sihsold-5k
- inccst-2027
metrics:
- f1
- accuracy
---

# {spec['title']}

{spec['role']}

Trained on **`SiHSOLD-5K`** (**5,000** balanced Perso-Arabic Sindhi social media & commentary samples: `3,500` Train / `750` Val / `750` Test) using a **Hierarchical Masked Multi-Task Architecture** (`Shared Encoder` $\\rightarrow$ `Head 1: Binary Detection` + `Head 2: Masked 6-Class Target Resolution`).

- **GitHub Repository (Dataset, Pipeline & Training Code):** https://github.com/kashifaliturk/SiHSOLD-3K-Sindhi-Hate-Speech
- **Uploaded Checkpoint:** `seed=42` (`best_model.pt` exported cleanly to `model.safetensors` + `modeling_sihsold.py`)

---

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Backbone** | `{spec['base_model']}` |
| **Architecture** | {spec['layers_desc']} |
| **Vocabulary** | {spec['vocab_desc']} |
| **Task 1 (`det_head`)** | Binary Toxicity / Hate Detection (`0: Normal`, `1: Toxic/Hate`) |
| **Task 2 (`tgt_head`)** | Conditional 6-Class Target Resolution (trained with `ignore_index=-100` when `label=0`) |
| **Training Hyperparameters** | `max_length=128`, `batch_size=16`, `lr=2e-5`, `AdamW`, `epochs=5`, `lambda_tgt=0.7`, `seed=42` |
| **Token Fertility (`test.csv`)** | **`{fert:.4f}`** tokens/word (`{split_ratio:.2f}%` split words) |

---

## Architecture & Inference Gating

```text
Perso-Arabic Sindhi Comment (x)
            │
            ▼
  [ Shared Transformer Encoder ]  ──►  Masked Mean-Pooled Representation (h)
            │
     ┌──────┴─────────────────────────┐
     ▼                                ▼
Head 1: det_head (2 classes)    Head 2: tgt_head (6 classes, masked on label=0)
  0: Normal / Benign              INDIVIDUAL, ORGANIZATION_INSTITUTION,
  1: Toxic / Abusive / Hate       POLITICAL_FIGURE_PARTY, PUBLIC_CREATOR_ATHLETE,
                                  REGION_ORIGIN, UNTARGETED
```

At inference, if **Head 1** predicts `0` (*Normal*), the model deterministically outputs **`target_category = "NONE"`**; if **Head 1** predicts `1` (*Toxic/Hate*), **Head 2** resolves the target entity.

---

## Evaluation Results on `SiHSOLD-5K` Gold Test Set (`750` Samples)

### Headline Scores (`{spec['hf_repo']}`)
- **Seed 42 Detection Accuracy:** `{r42['det_accuracy']*100:.2f}%` | **Detection Macro-F1:** **`{r42['det_macro_f1']*100:.2f}%`**
- **Seed 42 Target Macro-F1 (on Toxic Rows):** **`{r42['tgt_macro_f1_on_toxic']*100:.2f}%`**
- **Seed 42 Joint Exact-Match (Label + Target):** **`{r42['joint_exact_match']*100:.2f}%`**
- **Multi-Seed Summary:** Detection F1 = **`{det_3s}`**, Target F1 = **`{tgt_3s}`**, Joint Exact = **`{jnt_3s}`**

### Cross-Model Comparison (`SiHSOLD-5K` Test Split)

| Model | Det Macro-F1 | Target Macro-F1 | Joint Exact-Match | Fertility |
| :--- | :---: | :---: | :---: | :---: |
{comp_table}

### Per-Target Performance (Seed 42, Evaluated on `375` Toxic Test Rows)

| Target Category | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
{per_target_rows}

### Per-Subtype Diagnostics (Seed 42)

| Subtype | Test Count | Metric | Score |
| :--- | :---: | :--- | :---: |
{sub_rows}

---

## Quick Usage (Python)

Because this model uses two custom multi-task heads (`det_head` and `tgt_head`), load it using the bundled `modeling_sihsold.py` helper inside this repository:

```python
from huggingface_hub import hf_hub_download
import importlib.util

repo_id = "{spec['hf_repo']}"
mod_path = hf_hub_download(repo_id, "modeling_sihsold.py")
spec = importlib.util.spec_from_file_location("modeling_sihsold", mod_path)
modeling_sihsold = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modeling_sihsold)

model, tokenizer, label_maps = modeling_sihsold.HierarchicalSindhiClassifier.from_pretrained(repo_id)

samples = [
    "مهراڻ يونيورسٽي جا شاگرد هجن يا ڳوٺاڻن اسڪولن جا، جيڪو روزانو محنت ڪري ٿو اهو اڳتي وڌي ٿو.",
    "ارڙهن ڪلاڪ لوڊشيڊنگ ڪري سيپڪو وارن سڄي شهر کي عذاب ۾ وجهي ڇڏيو آهي.",
]
print(model.predict(samples, tokenizer, label_maps))
```

---

## Limitations & Ethical Use

- **Synthetic Training Distribution:** `SiHSOLD-5K` (`5,000` rows) was curated with controlled LLM-assisted Perso-Arabic Sindhi generation and automated Unicode/deduplication purity filtering (`100%` pass rate), so benchmark scores reflect the curated distribution; evaluation on in-the-wild Sindhi social media threads is recommended prior to production moderation deployment.
- **Intended Use:** Strictly for academic research on low-resource Perso-Arabic Sindhi content moderation, cyberbullying detection, and target-aware hate speech analysis.
"""


@app.function(
    image=image,
    timeout=900,
    volumes={"/storage": vol},
    secrets=[modal.Secret.from_name("kashif786")],
)
def push_single_model(spec: dict, card_md: str) -> dict:
    import os
    import shutil
    import torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoTokenizer

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing in Modal secret 'kashif786'")

    run_dir = Path(f"/storage/runs/{spec['run_tag']}_seed42")
    ckpt_path = run_dir / "best_model.pt"
    metrics_path = run_dir / "test_metrics.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    staging = Path(f"/tmp/hf_stage_{spec['run_tag']}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    # Save tokenizer + config from base model
    tokenizer = AutoTokenizer.from_pretrained(spec["base_model"], token=token)
    config = AutoConfig.from_pretrained(spec["base_model"], token=token)
    tokenizer.save_pretrained(str(staging))
    config.save_pretrained(str(staging))

    # Convert best_model.pt state_dict cleanly to safetensors
    state_dict = torch.load(str(ckpt_path), map_location="cpu")
    clean_state = {k: v.contiguous().cpu() for k, v in state_dict.items()}
    save_file(clean_state, str(staging / "model.safetensors"))

    # Save helper code, label maps, metrics, and model card
    (staging / "modeling_sihsold.py").write_text(MODELING_CODE, encoding="utf-8")
    shutil.copyfile("/app/label_maps.json", staging / "label_maps.json")
    if metrics_path.exists():
        shutil.copyfile(metrics_path, staging / "eval_results.json")
    (staging / "README.md").write_text(card_md, encoding="utf-8")

    # Quick local sanity verification before uploading
    import importlib.util
    mod_spec = importlib.util.spec_from_file_location("modeling_sihsold", str(staging / "modeling_sihsold.py"))
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    loaded_model, loaded_tok, loaded_maps = mod.HierarchicalSindhiClassifier.from_pretrained(str(staging), device="cpu")
    sample_preds = loaded_model.predict(
        [
            "مهراڻ يونيورسٽي جا شاگرد محنت ڪري اڳتي وڌي رهيا آهن.",
            "ارڙهن ڪلاڪ لوڊشيڊنگ ڪري سيپڪو وارن سڄي شهر کي عذاب ۾ وجهي ڇڏيو آهي.",
        ],
        loaded_tok,
        loaded_maps,
    )

    api = HfApi(token=token)
    api.create_repo(repo_id=spec["hf_repo"], repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(staging),
        repo_id=spec["hf_repo"],
        repo_type="model",
        commit_message=f"Upload {spec['run_tag']} (seed=42) trained on SiHSOLD-5K with full model card & modeling_sihsold.py",
    )

    return {
        "run_tag": spec["run_tag"],
        "hf_repo": spec["hf_repo"],
        "url": f"https://huggingface.co/{spec['hf_repo']}",
        "uploaded_files": sorted(p.name for p in staging.iterdir()),
        "sanity_preds": sample_preds,
    }


@app.local_entrypoint()
def main():
    benchmark = json.loads(Path("results/final_paper_benchmark_5k.json").read_text(encoding="utf-8"))
    cards = [build_model_card(spec, benchmark) for spec in UPLOAD_SPECS]
    print(f"Uploading {len(UPLOAD_SPECS)} seed=42 models in parallel to Hugging Face (Kashif786/*)...")
    results = list(push_single_model.map(UPLOAD_SPECS, cards))
    out_path = Path("results/hf_uploaded_models.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        print(f"OK: {r['url']} | files={len(r['uploaded_files'])} | sanity={r['sanity_preds']}")

