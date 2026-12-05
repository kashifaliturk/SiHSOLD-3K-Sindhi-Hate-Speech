#!/usr/bin/env python3
"""
Parallel Modal L4 GPU Suite (craat-foc):
  1. 4-way 2x2 DistilmBERT Factorial Ablation (seed=42):
     - Base (distilbert/distilbert-base-multilingual-cased)
     - Vocab-Only (Kashif786/distilbert-base-multilingual-sindhi-extended-nocpt)
     - CPT-Only (Kashif786/distilbert-base-multilingual-cased-sindhi-cpt)
     - Full Vocab+CPT (Kashif786/distillmbert-sindhi-extended-Reduced-learning-rate)
  2. 3-Seed Completion (seeds 123, 2027) merged with existing seed=42 results:
     - mBERT_Base, XLMR_Base, DistilmBERT_Full_136K_CPT, Sindhi_mBERT_136K_CPT
  3. Generates results/final_paper_benchmark_5k.json + results/ieee_tables.tex
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import modal

app = modal.App("sihsold-5k-distil-3seed")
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


def aggregate_runs(runs: list[dict]) -> dict:
    keys = ["det_accuracy", "det_macro_f1", "tgt_macro_f1_on_toxic", "joint_exact_match"]
    agg = {}
    for k in keys:
        vals = [r[k] for r in runs]
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        agg[k] = {"mean": round(mean, 4), "std": round(std, 4)}
    return agg


def mcnemar_test(preds_a: list[dict], preds_b: list[dict]) -> dict:
    b, c = 0, 0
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
    return {"a_wrong_b_right": b, "a_right_b_wrong": c, "chi2": round(chi2, 4), "p_value": round(p_val, 6)}


def fmt_pct(stat: dict, multi_seed: bool) -> str:
    m = stat["mean"] * 100.0
    if not multi_seed:
        return f"{m:.2f}"
    s = stat["std"] * 100.0
    return f"{m:.2f} $\\pm$ {s:.2f}"


def generate_ieee_latex(final_data: dict) -> str:
    models = final_data["models"]
    svm = final_data.get("svm_baseline", {})

    lines = [
        "% Auto-generated IEEE LaTeX Tables for SiHSOLD-5K (INCCST'27)",
        "",
        "% === Table III: Main 3-Seed Benchmark ===",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Main Benchmark on SiHSOLD-5K Gold Test Split (Mean $\\pm$ Std over 3 Seeds: 42, 123, 2027).}",
        "\\label{tab:main_benchmark}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "\\textbf{Model} & \\textbf{Det F1 (\\%)} & \\textbf{Tgt F1 (\\%)} & \\textbf{Joint (\\%)} & \\textbf{Fertility} \\\\",
        "\\hline",
    ]
    if svm:
        lines.append(
            f"TF-IDF + LinearSVC & {svm['det_macro_f1']*100:.2f} & {svm['tgt_macro_f1_on_toxic']*100:.2f} & -- & -- \\\\"
        )

    main_order = [
        ("mBERT_Base", "mBERT Base (12L, 119K)"),
        ("XLMR_Base", "XLM-RoBERTa Base (12L, 250K)"),
        ("DistilmBERT_Full_136K_CPT", "Sindhi-DistilmBERT-136K-CPT (6L, Ours)"),
        ("Sindhi_mBERT_136K_CPT", "Sindhi-mBERT-136K-CPT (12L, Ours)"),
    ]
    for tag, label in main_order:
        if tag not in models:
            continue
        info = models[tag]
        agg = info["aggregate"]
        n_seeds = len(info["runs"]) > 1
        first_run = next(iter(info["runs"].values()))
        fert = first_run["fertility"]["tokens_per_word_fertility"]
        lines.append(
            f"{label} & {fmt_pct(agg['det_macro_f1'], n_seeds)} & {fmt_pct(agg['tgt_macro_f1_on_toxic'], n_seeds)} & {fmt_pct(agg['joint_exact_match'], n_seeds)} & {fert:.2f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}}", "\\end{table}", ""])

    # Table IV: 2x2 DistilmBERT Factorial Ablation
    lines.extend([
        "% === Table IV: 2x2 DistilmBERT Factorial Ablation ===",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{2$\\times$2 Factorial Ablation on 6-Layer DistilmBERT (Seed 42): Vocabulary Extension vs. Continued Pretraining.}",
        "\\label{tab:distil_ablation}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\hline",
        "\\textbf{Variant} & \\textbf{Vocab} & \\textbf{CPT} & \\textbf{Det F1 (\\%)} & \\textbf{Tgt F1 (\\%)} & \\textbf{Joint (\\%)} & \\textbf{Fert.} \\\\",
        "\\hline",
    ])
    ab_order = [
        ("DistilmBERT_Base", "Base DistilmBERT", "119K", "No"),
        ("DistilmBERT_VocabOnly", "+ Vocab Extension Only", "136K", "No"),
        ("DistilmBERT_CPTOnly", "+ CPT Only", "119K", "Yes"),
        ("DistilmBERT_Full_136K_CPT", "+ Vocab Ext. + CPT (Ours)", "136K", "Yes"),
    ]
    for tag, label, vocab, cpt in ab_order:
        if tag not in models:
            continue
        r = models[tag]["runs"]["42"]
        fert = r["fertility"]["tokens_per_word_fertility"]
        lines.append(
            f"{label} & {vocab} & {cpt} & {r['det_macro_f1']*100:.2f} & {r['tgt_macro_f1_on_toxic']*100:.2f} & {r['joint_exact_match']*100:.2f} & {fert:.2f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}}", "\\end{table}", ""])

    # Table V: Normalization & Multi-Task Loss Ablations
    lines.extend([
        "% === Table V: Normalization & Multi-Task Loss Ablation ===",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Ablation of Unicode Normalization and Multi-Task Target Loss Weight ($\\lambda$) on Sindhi-mBERT-136K-CPT (Seed 42).}",
        "\\label{tab:norm_lambda_ablation}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lccc}",
        "\\hline",
        "\\textbf{Configuration} & \\textbf{Det F1 (\\%)} & \\textbf{Tgt F1 (\\%)} & \\textbf{Joint (\\%)} \\\\",
        "\\hline",
    ])
    v_order = [
        ("Sindhi_mBERT_136K_CPT", "Full (text\\_norm, $\\lambda=0.7$)"),
        ("Ablation_RawText", "w/o Unicode Norm (text\\_raw, $\\lambda=0.7$)"),
        ("Ablation_DetOnly", "Detection-Only ($\\lambda=0.0$)"),
        ("Ablation_Lambda1", "Equal Weight ($\\lambda=1.0$)"),
    ]
    for tag, label in v_order:
        if tag not in models:
            continue
        r = models[tag]["runs"]["42"]
        lines.append(
            f"{label} & {r['det_macro_f1']*100:.2f} & {r['tgt_macro_f1_on_toxic']*100:.2f} & {r['joint_exact_match']*100:.2f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}}", "\\end{table}"])
    return "\n".join(lines) + "\n"


@app.local_entrypoint()
def main(epochs: int = 5):
    jobs = [
        # 2x2 DistilmBERT Factorial Ablation (seed=42)
        {"tag": "DistilmBERT_Base", "model_id": "distilbert/distilbert-base-multilingual-cased", "text_col": "text_norm", "lambda_tgt": 0.7, "epochs": epochs, "seed": 42},
        {"tag": "DistilmBERT_VocabOnly", "model_id": "Kashif786/distilbert-base-multilingual-sindhi-extended-nocpt", "text_col": "text_norm", "lambda_tgt": 0.7, "epochs": epochs, "seed": 42},
        {"tag": "DistilmBERT_CPTOnly", "model_id": "Kashif786/distilbert-base-multilingual-cased-sindhi-cpt", "text_col": "text_norm", "lambda_tgt": 0.7, "epochs": epochs, "seed": 42},
        {"tag": "DistilmBERT_Full_136K_CPT", "model_id": "Kashif786/distillmbert-sindhi-extended-Reduced-learning-rate", "text_col": "text_norm", "lambda_tgt": 0.7, "epochs": epochs, "seed": 42},
    ]
    # 3-Seed completion (seeds 123, 2027)
    for seed in (123, 2027):
        for tag, mid in [
            ("DistilmBERT_Full_136K_CPT", "Kashif786/distillmbert-sindhi-extended-Reduced-learning-rate"),
            ("mBERT_Base", "google-bert/bert-base-multilingual-cased"),
            ("XLMR_Base", "FacebookAI/xlm-roberta-base"),
            ("Sindhi_mBERT_136K_CPT", "Kashif786/sindhi-mbert-base-136k-cpt"),
        ]:
            jobs.append({"tag": tag, "model_id": mid, "text_col": "text_norm", "lambda_tgt": 0.7, "epochs": epochs, "seed": seed})

    print(f"Launching {len(jobs)} parallel L4 GPU jobs on Modal (craat-foc)...")
    gpu_results = list(train_single_job.map(jobs))

    prev_path = Path("results/modal_sihsold_5k_summary.json")
    prev = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.exists() else {}

    merged_models = {}
    for tag, info in prev.get("models", {}).items():
        merged_models[tag] = {
            "model_id": info["model_id"],
            "text_col": info["text_col"],
            "lambda_tgt": info["lambda_tgt"],
            "runs": dict(info["runs"]),
        }

    preds_seed42 = {}
    for res in gpu_results:
        tag = res["tag"]
        if tag not in merged_models:
            merged_models[tag] = {
                "model_id": res["model_id"],
                "text_col": res["text_col"],
                "lambda_tgt": res["lambda_tgt"],
                "runs": {},
            }
        merged_models[tag]["runs"][str(res["seed"])] = res["metrics"]
        if res["seed"] == 42:
            preds_seed42[tag] = res["preds"]

    for tag, info in merged_models.items():
        run_list = [info["runs"][s] for s in sorted(info["runs"], key=int)]
        info["aggregate"] = aggregate_runs(run_list)

    final_data = {
        "seeds_completed": [42, 123, 2027],
        "svm_baseline": prev.get("svm_baseline", {}),
        "mcnemar_mbert_vs_sindhi_cpt_seed42": prev.get("mcnemar_mbert_vs_sindhi_cpt", {}),
        "mcnemar_distil_base_vs_full_seed42": mcnemar_test(
            preds_seed42["DistilmBERT_Base"], preds_seed42["DistilmBERT_Full_136K_CPT"]
        ),
        "models": merged_models,
    }

    out_json = Path("results/final_paper_benchmark_5k.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(final_data, ensure_ascii=False, indent=2), encoding="utf-8")

    out_tex = Path("results/ieee_tables.tex")
    out_tex.write_text(generate_ieee_latex(final_data), encoding="utf-8")

    print("\n=== 3-SEED MAIN BENCHMARK (Mean +/- Std) ===")
    for tag in ["mBERT_Base", "XLMR_Base", "DistilmBERT_Full_136K_CPT", "Sindhi_mBERT_136K_CPT"]:
        agg = merged_models[tag]["aggregate"]
        print(
            f"{tag:28s} | Det F1: {agg['det_macro_f1']['mean']:.4f} +/- {agg['det_macro_f1']['std']:.4f}"
            f" | Tgt F1: {agg['tgt_macro_f1_on_toxic']['mean']:.4f} +/- {agg['tgt_macro_f1_on_toxic']['std']:.4f}"
            f" | Joint: {agg['joint_exact_match']['mean']:.4f} +/- {agg['joint_exact_match']['std']:.4f}"
        )

    print("\n=== 2x2 DISTILMBERT FACTORIAL ABLATION (Seed 42) ===")
    for tag in ["DistilmBERT_Base", "DistilmBERT_VocabOnly", "DistilmBERT_CPTOnly", "DistilmBERT_Full_136K_CPT"]:
        r = merged_models[tag]["runs"]["42"]
        print(
            f"{tag:28s} | Det F1: {r['det_macro_f1']:.4f} | Tgt F1: {r['tgt_macro_f1_on_toxic']:.4f}"
            f" | Joint: {r['joint_exact_match']:.4f} | Fert: {r['fertility']['tokens_per_word_fertility']:.4f}"
        )

    print("\nMcNemar (DistilmBERT Base vs Full 136K CPT):", final_data["mcnemar_distil_base_vs_full_seed42"])
    print(f"Saved -> {out_json} & {out_tex}")

