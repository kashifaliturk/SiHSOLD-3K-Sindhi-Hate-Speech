#!/usr/bin/env python3
"""
Parallel Modal GPU benchmark for SiHSOLD-5K (craat-foc workspace).

Runs simultaneously across L4 GPUs:
  - TF-IDF + LinearSVC baseline (CPU)
  - google-bert/bert-base-multilingual-cased (mBERT Base)
  - Kashif786/sindhi-mbert-base-136k-cpt (Ours, ACLING 2026)
  - FacebookAI/xlm-roberta-base (XLM-R Base)
  - 3 Ablations on Ours: text_raw, lambda_tgt=0.0, lambda_tgt=1.0

Usage:
  MODAL_PROFILE=craat-foc /home/kashif-ali/Desktop/sindhi-dataset-engine/backend/.venv/bin/modal run \
    scripts/modal_train_parallel_sihsold.py --seeds 42 --epochs 5
"""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import modal

app = modal.App("sihsold-5k-parallel-benchmark")
vol = modal.Volume.from_name("sihsold-5k-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "scikit-learn",
        "safetensors",
        "sentencepiece",
    )
    .add_local_dir("data/splits", remote_path="/app/data/splits")
    .add_local_file(
        "scripts/train_hierarchical_multitask.py",
        remote_path="/app/scripts/train_hierarchical_multitask.py",
    )
    .add_local_file(
        "scripts/run_ab_comparison.py",
        remote_path="/app/scripts/run_ab_comparison.py",
    )
)


@app.function(image=image, gpu="L4", timeout=1800, volumes={"/storage": vol})
def train_single_job(job: dict) -> dict:
    import torch

    if "/app/scripts" not in sys.path:
        sys.path.insert(0, "/app/scripts")
    from run_ab_comparison import train_and_eval_one

    splits_dir = Path("/app/data/splits")
    label_maps = json.loads((splits_dir / "label_maps.json").read_text(encoding="utf-8"))
    out_dir = Path(f"/storage/runs/{job['tag']}_seed{job['seed']}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metrics, preds = train_and_eval_one(
        model_id=job["model_id"],
        splits_dir=splits_dir,
        text_col=job["text_col"],
        max_length=128,
        batch_size=16,
        epochs=job["epochs"],
        lr=2e-5,
        lambda_tgt=job["lambda_tgt"],
        seed=job["seed"],
        device=device,
        label_maps=label_maps,
        out_dir=out_dir,
    )
    (out_dir / "test_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    vol.commit()
    return {
        "tag": job["tag"],
        "model_id": job["model_id"],
        "text_col": job["text_col"],
        "lambda_tgt": job["lambda_tgt"],
        "seed": job["seed"],
        "metrics": metrics,
        "preds": preds,
    }


@app.function(image=image, timeout=300)
def run_svm_job() -> dict:
    if "/app/scripts" not in sys.path:
        sys.path.insert(0, "/app/scripts")
    from run_ab_comparison import run_svm_baseline

    splits_dir = Path("/app/data/splits")
    label_maps = json.loads((splits_dir / "label_maps.json").read_text(encoding="utf-8"))
    return run_svm_baseline(splits_dir, "text_norm", label_maps["id2target"]) or {}


@app.local_entrypoint()
def main(seeds: str = "42", epochs: int = 5):
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    base_models = [
        ("mBERT_Base", "google-bert/bert-base-multilingual-cased"),
        ("Sindhi_mBERT_136K_CPT", "Kashif786/sindhi-mbert-base-136k-cpt"),
        ("XLMR_Base", "FacebookAI/xlm-roberta-base"),
    ]

    jobs = []
    for seed in seed_list:
        for tag, model_id in base_models:
            jobs.append({
                "tag": tag,
                "model_id": model_id,
                "text_col": "text_norm",
                "lambda_tgt": 0.7,
                "epochs": epochs,
                "seed": seed,
            })

    # Ablations on first seed
    s0 = seed_list[0]
    for tag, text_col, lam in [
        ("Ablation_RawText", "text_raw", 0.7),
        ("Ablation_DetOnly", "text_norm", 0.0),
        ("Ablation_Lambda1", "text_norm", 1.0),
    ]:
        jobs.append({
            "tag": tag,
            "model_id": "Kashif786/sindhi-mbert-base-136k-cpt",
            "text_col": text_col,
            "lambda_tgt": lam,
            "epochs": epochs,
            "seed": s0,
        })

    print(f"Launching {len(jobs)} parallel L4 GPU jobs + 1 CPU SVM baseline on Modal...")
    svm_future = run_svm_job.spawn()
    gpu_results = list(train_single_job.map(jobs))
    svm_metrics = svm_future.get()

    def aggregate_seed_metrics(runs: list[dict]) -> dict:
        keys = ["det_accuracy", "det_macro_f1", "tgt_macro_f1_on_toxic", "joint_exact_match"]
        agg = {}
        for k in keys:
            vals = [r[k] for r in runs]
            mean = sum(vals) / len(vals)
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
            agg[k] = {"mean": round(mean, 4), "std": round(std, 4)}
        return agg

    def mcnemar_test(preds_a: list[dict], preds_b: list[dict]) -> dict:
        b = 0
        c = 0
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
        p_val = math.erfc(math.sqrt(chi2 / 2.0))
        return {
            "a_wrong_b_right": b,
            "a_right_b_wrong": c,
            "chi2": round(chi2, 4),
            "p_value": round(p_val, 6),
        }

    by_tag = defaultdict(list)
    preds_s0 = {}
    for res in gpu_results:
        by_tag[res["tag"]].append(res)
        if res["seed"] == s0:
            preds_s0[res["tag"]] = res["preds"]

    summary = {
        "seeds": seed_list,
        "epochs": epochs,
        "svm_baseline": svm_metrics,
        "models": {},
        "mcnemar_mbert_vs_sindhi_cpt": mcnemar_test(
            preds_s0["mBERT_Base"], preds_s0["Sindhi_mBERT_136K_CPT"]
        ),
    }
    for tag, items in by_tag.items():
        runs_metrics = [x["metrics"] for x in items]
        summary["models"][tag] = {
            "model_id": items[0]["model_id"],
            "text_col": items[0]["text_col"],
            "lambda_tgt": items[0]["lambda_tgt"],
            "aggregate": aggregate_seed_metrics(runs_metrics),
            "runs": {str(x["seed"]): x["metrics"] for x in items},
        }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "modal_sihsold_5k_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save qualitative examples where mBERT failed and Sindhi-mBERT-136K-CPT succeeded
    disagree_rows = []
    for pb, po in zip(preds_s0["mBERT_Base"], preds_s0["Sindhi_mBERT_136K_CPT"]):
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

    disagree_path = out_dir / "mbert_wrong_ours_right.csv"
    if disagree_rows:
        with disagree_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(disagree_rows[0].keys()))
            w.writeheader()
            w.writerows(disagree_rows)

    print("\n| Model / Run | Det Macro-F1 | Tgt Macro-F1 | Joint Exact | Fertility |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    if svm_metrics:
        print(f"| TF-IDF + LinearSVC | {svm_metrics['det_macro_f1']} | {svm_metrics['tgt_macro_f1_on_toxic']} | — | — |")
    for tag in [
        "mBERT_Base",
        "XLMR_Base",
        "Sindhi_mBERT_136K_CPT",
        "Ablation_RawText",
        "Ablation_DetOnly",
        "Ablation_Lambda1",
    ]:
        if tag in summary["models"]:
            agg = summary["models"][tag]["aggregate"]
            fert = summary["models"][tag]["runs"][str(s0)]["fertility"]["tokens_per_word_fertility"]
            print(
                f"| {tag} | {agg['det_macro_f1']['mean']} | {agg['tgt_macro_f1_on_toxic']['mean']} | {agg['joint_exact_match']['mean']} | {fert} |"
            )
    print("\nMcNemar (mBERT vs Sindhi-mBERT-136K-CPT):", summary["mcnemar_mbert_vs_sindhi_cpt"])
    print(f"Saved summary -> {summary_path}")
    print(f"Saved {len(disagree_rows)} qualitative wins -> {disagree_path}")
