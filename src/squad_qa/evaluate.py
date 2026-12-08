"""Final evaluation on frozen eval split and structured error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from .features import apply_abstention_threshold, decode_example_predictions, encode_qa_examples
from .modeling import load_role_examples, predict_logits
from .utils import (
    DEFAULT_DATASET_DIR,
    compute_squad_v2_metrics,
    ensure_dir,
    read_json,
    score_example,
    write_json,
    write_jsonl,
)


def _select_error_inspection_cases(
    eval_examples: List[Dict[str, Any]],
    selected_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Select deterministic inspection cases across success and failure modes."""
    ex_by_id = {str(ex["example_id"]): ex for ex in eval_examples}

    success_ans: List[Dict[str, Any]] = []
    success_unans: List[Dict[str, Any]] = []
    partial_spans: List[Dict[str, Any]] = []
    false_answers_unans: List[Dict[str, Any]] = []
    false_abstentions: List[Dict[str, Any]] = []
    multi_window_cases: List[Dict[str, Any]] = []

    for row in selected_rows:
        ex_id = row["example_id"]
        ex = ex_by_id[ex_id]
        enriched = {
            "example_id": ex_id,
            "title": ex["title"],
            "question": ex["question"],
            "context_preview": ex["context"][:320] + ("..." if len(ex["context"]) > 320 else ""),
            "context_char_len": len(ex["context"]),
            "is_answerable": row["is_answerable"],
            "references": row["references"],
            "predicted_answer": row["predicted_answer"],
            "no_answer": row["no_answer"],
            "start": row["start"],
            "end": row["end"],
            "score_diff": row["score_diff"],
            "num_windows": row["num_windows"],
            "em": row["em"],
            "f1": row["f1"],
        }

        if row["num_windows"] > 1:
            multi_window_cases.append(enriched)

        if row["is_answerable"]:
            if not row["no_answer"] and row["em"] == 1.0:
                success_ans.append(enriched)
            elif not row["no_answer"] and 0.0 < row["f1"] < 1.0:
                partial_spans.append(enriched)
            elif row["no_answer"]:
                false_abstentions.append(enriched)
        else:
            if row["no_answer"]:
                success_unans.append(enriched)
            else:
                false_answers_unans.append(enriched)

    # Sort deterministically for reproducible inspection
    partial_spans.sort(key=lambda x: (-x["f1"], x["example_id"]))
    false_answers_unans.sort(key=lambda x: (x["score_diff"] if x["score_diff"] is not None else 0.0, x["example_id"]))
    false_abstentions.sort(key=lambda x: (-(x["score_diff"] if x["score_diff"] is not None else 0.0), x["example_id"]))
    multi_window_cases.sort(key=lambda x: (-x["num_windows"], -x["context_char_len"], x["example_id"]))
    success_ans.sort(key=lambda x: (-x["context_char_len"], x["example_id"]))
    success_unans.sort(key=lambda x: (-(x["score_diff"] if x["score_diff"] is not None else 0.0), x["example_id"]))

    return {
        "selection_rules": {
            "partial_spans": "Answerable examples where model predicted a span with 0 < F1 < 1.0, sorted by highest F1 then example_id.",
            "false_answers_on_unanswerable": "Unanswerable examples where model did not abstain, sorted by lowest score_diff (highest span confidence).",
            "false_abstentions": "Answerable examples where model abstained, sorted by highest score_diff (strongest abstention error).",
            "multi_window_long_contexts": "Examples spanning >1 sliding window, sorted by num_windows desc then context length.",
            "success_examples": "Exact matches for answerable and unanswerable groups.",
        },
        "counts": {
            "exact_match_answerable": len(success_ans),
            "exact_match_unanswerable": len(success_unans),
            "partial_span_errors": len(partial_spans),
            "false_answers_on_unanswerable": len(false_answers_unans),
            "false_abstentions": len(false_abstentions),
            "multi_window_examples": len(multi_window_cases),
            "multi_window_em": round(
                100.0 * sum(x["em"] for x in multi_window_cases) / max(1, len(multi_window_cases)),
                2,
            )
            if multi_window_cases
            else None,
            "multi_window_f1": round(
                100.0 * sum(x["f1"] for x in multi_window_cases) / max(1, len(multi_window_cases)),
                2,
            )
            if multi_window_cases
            else None,
        },
        "samples": {
            "success_answerable": success_ans[:5],
            "success_unanswerable": success_unans[:5],
            "partial_spans": partial_spans[:8],
            "false_answers_on_unanswerable": false_answers_unans[:8],
            "false_abstentions": false_abstentions[:8],
            "multi_window_long_contexts": multi_window_cases[:8],
        },
    }


def run_evaluate(
    output_dir: Path,
    batch_size: int = 32,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> Dict[str, Any]:
    """Evaluate baseline and locked selected model on the frozen eval split."""
    ensure_dir(output_dir / "metrics")
    ensure_dir(output_dir / "predictions")

    selected_dir = output_dir / "models" / "selected"
    baseline_cfg_path = output_dir / "models" / "always_abstain" / "model_config.json"
    eff_cfg_path = output_dir / "effective_config.json"
    selection_path = output_dir / "training" / "selection.json"

    if not selected_dir.exists() or not (selected_dir / "qa_config.json").exists():
        raise FileNotFoundError(f"Missing selected model at {selected_dir}. Run `train` first.")
    if not baseline_cfg_path.exists():
        raise FileNotFoundError(f"Missing baseline config at {baseline_cfg_path}. Run `train` first.")

    qa_cfg = read_json(selected_dir / "qa_config.json")
    baseline_cfg = read_json(baseline_cfg_path)
    eff_cfg = read_json(eff_cfg_path) if eff_cfg_path.exists() else {}
    selection_cfg = read_json(selection_path) if selection_path.exists() else {}

    role_data = load_role_examples(output_dir, roles=("eval",), dataset_dir=dataset_dir)
    eval_examples = role_data["eval"]
    if not eval_examples:
        raise ValueError("Evaluation split is empty.")

    # 1. Baseline (always_abstain) on frozen eval IDs
    baseline_pred_rows: List[Dict[str, Any]] = []
    for ex in eval_examples:
        refs = ex["answers"]["text"] if ex["is_answerable"] else []
        em, f1 = score_example("", refs if ex["is_answerable"] else [""])
        baseline_pred_rows.append(
            {
                "example_id": ex["example_id"],
                "model": "always_abstain",
                "split": "eval",
                "is_answerable": ex["is_answerable"],
                "references": refs,
                "predicted_answer": "",
                "no_answer": True,
                "start": None,
                "end": None,
                "min_null_score": None,
                "best_span_score": None,
                "score_diff": None,
                "num_windows": 0,
                "em": em,
                "f1": f1,
            }
        )
    baseline_eval_metrics = compute_squad_v2_metrics(baseline_pred_rows)

    # 2. Reload selected model & tokenizer from disk
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(selected_dir, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(selected_dir)
    model.to(device)

    max_length = int(qa_cfg["max_length"])
    doc_stride = int(qa_cfg["doc_stride"])
    max_answer_length = int(qa_cfg["max_answer_length"])
    n_best_size = int(qa_cfg["n_best_size"])
    locked_threshold = float(qa_cfg["threshold"])

    eval_features, eval_feat_stats = encode_qa_examples(
        eval_examples,
        tokenizer=tokenizer,
        max_length=max_length,
        doc_stride=doc_stride,
        is_training=False,
    )
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    s_logits, e_logits = predict_logits(
        model,
        eval_features,
        pad_token_id=pad_token_id,
        device=device,
        batch_size=batch_size,
        use_amp=(device.type == "cuda"),
    )
    decoded = decode_example_predictions(
        eval_examples,
        eval_features,
        s_logits,
        e_logits,
        n_best_size=n_best_size,
        max_answer_length=max_answer_length,
    )
    final_preds = apply_abstention_threshold(decoded, threshold=locked_threshold)

    selected_model_name = qa_cfg["model_name"]
    selected_pred_rows: List[Dict[str, Any]] = []
    for ex, pred in zip(eval_examples, final_preds):
        refs = ex["answers"]["text"] if ex["is_answerable"] else []
        pred_text = "" if pred["no_answer"] else pred["predicted_answer"]
        em, f1 = score_example(pred_text, refs if ex["is_answerable"] else [""])
        selected_pred_rows.append(
            {
                "example_id": ex["example_id"],
                "model": selected_model_name,
                "split": "eval",
                "is_answerable": ex["is_answerable"],
                "references": refs,
                "predicted_answer": pred_text,
                "no_answer": bool(pred["no_answer"]),
                "start": pred["start"],
                "end": pred["end"],
                "min_null_score": pred["min_null_score"],
                "best_span_score": pred["best_span_score"],
                "score_diff": pred["score_diff"],
                "num_windows": pred["num_windows"],
                "em": em,
                "f1": f1,
            }
        )

    selected_eval_metrics = compute_squad_v2_metrics(selected_pred_rows)

    # Save combined evaluation.jsonl (one row per example per model)
    eval_jsonl_path = output_dir / "predictions" / "evaluation.jsonl"
    write_jsonl(eval_jsonl_path, baseline_pred_rows + selected_pred_rows)

    # Update window_stats.json with eval feature stats
    win_stats_path = output_dir / "training" / "window_stats.json"
    win_stats = read_json(win_stats_path) if win_stats_path.exists() else {}
    win_stats["eval"] = eval_feat_stats
    write_json(win_stats_path, win_stats)

    # Error analysis
    error_analysis = _select_error_inspection_cases(eval_examples, selected_pred_rows)
    write_json(output_dir / "metrics" / "error_analysis.json", error_analysis)

    def _diff(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return round(a - b, 4)

    final_metrics = {
        "split": "eval",
        "num_eval_examples": len(eval_examples),
        "locked_threshold": locked_threshold,
        "metric_units": "percentage (0-100)",
        "rounding_rule": "4 decimal places in JSON; 2 decimal places in tables/charts.",
        "evaluator_normalization": (
            "SQuAD v2 official normalization: lowercase, strip ASCII punctuation, "
            "remove English articles (a, an, the), collapse whitespace; max over all valid references; "
            "empty string scores 1.0 on unanswerable and 0.0 on answerable."
        ),
        "models": {
            "always_abstain": baseline_eval_metrics,
            selected_model_name: selected_eval_metrics,
        },
        "selected_model_name": selected_model_name,
        "selected_vs_baseline_delta": {
            "exact_match": _diff(selected_eval_metrics["exact_match"], baseline_eval_metrics["exact_match"]),
            "f1": _diff(selected_eval_metrics["f1"], baseline_eval_metrics["f1"]),
            "has_ans_exact_match": _diff(selected_eval_metrics["has_ans_exact_match"], baseline_eval_metrics["has_ans_exact_match"]),
            "has_ans_f1": _diff(selected_eval_metrics["has_ans_f1"], baseline_eval_metrics["has_ans_f1"]),
            "no_ans_exact_match": _diff(selected_eval_metrics["no_ans_exact_match"], baseline_eval_metrics["no_ans_exact_match"]),
            "no_ans_f1": _diff(selected_eval_metrics["no_ans_f1"], baseline_eval_metrics["no_ans_f1"]),
        },
        "validation_tuning_reference": {
            "split": "tuning",
            "always_abstain": baseline_cfg.get("tuning_metrics"),
            selected_model_name: qa_cfg.get("tuning_metrics"),
            "candidates_compared": selection_cfg.get("candidates_compared", []),
        },
        "eval_window_stats": eval_feat_stats,
        "effective_config_ref": eff_cfg.get("selected_model", {}),
    }
    write_json(output_dir / "metrics" / "final.json", final_metrics)
    return final_metrics
