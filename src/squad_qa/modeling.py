"""Training, threshold tuning, baseline, and model selection for SQuAD v2 QA."""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import datasets
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .features import apply_abstention_threshold, decode_example_predictions, encode_qa_examples
from .utils import (
    DEFAULT_DATASET_DIR,
    compute_squad_v2_metrics,
    ensure_dir,
    get_environment_info,
    read_json,
    read_jsonl,
    score_example,
    set_seed,
    write_json,
)


def load_role_examples(
    output_dir: Path,
    roles: Sequence[str],
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load dataset rows grouped by frozen split assignment roles."""
    assignments_path = output_dir / "splits" / "assignments.jsonl"
    if not assignments_path.exists():
        raise FileNotFoundError(
            f"Missing split assignments at {assignments_path}. Run `prepare` first."
        )

    assignments = read_jsonl(assignments_path)
    ds = datasets.load_from_disk(str(dataset_dir))

    needed_roles = set(roles)
    by_role: Dict[str, List[Dict[str, Any]]] = {r: [] for r in roles}

    # Index row lookups by source_split for fast batched selection
    role_rows_by_split: Dict[str, List[Tuple[int, str, str]]] = {"train": [], "validation": []}
    for row in assignments:
        role = row["role"]
        if role in needed_roles:
            role_rows_by_split[row["source_split"]].append(
                (int(row["row_index"]), str(row["example_id"]), role)
            )

    for split_name, entries in role_rows_by_split.items():
        if not entries:
            continue
        split_ds = ds[split_name]
        indices = [e[0] for e in entries]
        tbl = split_ds.data.table.take(indices)
        ids = tbl["id"].to_pylist()
        titles = tbl["title"].to_pylist()
        contexts = tbl["context"].to_pylist()
        questions = tbl["question"].to_pylist()
        answers = tbl["answers"].to_pylist()

        for i, (_, ex_id, role) in enumerate(entries):
            if str(ids[i]) != ex_id:
                raise RuntimeError(
                    f"Row alignment mismatch in {split_name}: expected {ex_id}, got {ids[i]}"
                )
            ans = answers[i]
            by_role[role].append(
                {
                    "example_id": ex_id,
                    "source_split": split_name,
                    "row_index": indices[i],
                    "title": str(titles[i]),
                    "context": str(contexts[i]),
                    "question": str(questions[i]),
                    "answers": {
                        "text": list(ans["text"]),
                        "answer_start": [int(x) for x in ans["answer_start"]],
                    },
                    "is_answerable": len(ans["text"]) > 0,
                }
            )

    return by_role


class _FeatureDataset(Dataset):
    """Lightweight map-style dataset wrapping tokenized QA windows."""

    def __init__(self, features: List[Dict[str, Any]], is_training: bool) -> None:
        self.features = features
        self.is_training = is_training

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.features[idx]


def _make_collate_fn(pad_token_id: int, is_training: bool):
    """Create a dynamic padding collator for QA window batches."""

    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        has_tti = "token_type_ids" in batch[0]
        token_type_ids = torch.zeros((bsz, max_len), dtype=torch.long) if has_tti else None

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(item["attention_mask"], dtype=torch.long)
            if has_tti and token_type_ids is not None:
                token_type_ids[i, :seq_len] = torch.tensor(
                    item["token_type_ids"], dtype=torch.long
                )

        out: Dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            out["token_type_ids"] = token_type_ids

        if is_training:
            out["start_positions"] = torch.tensor(
                [int(x["start_positions"]) for x in batch], dtype=torch.long
            )
            out["end_positions"] = torch.tensor(
                [int(x["end_positions"]) for x in batch], dtype=torch.long
            )
        return out

    return collate


def predict_logits(
    model: torch.nn.Module,
    features: List[Dict[str, Any]],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 32,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run forward pass over QA features and return padded start/end logits arrays."""
    model.eval()
    loader = DataLoader(
        _FeatureDataset(features, is_training=False),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_make_collate_fn(pad_token_id=pad_token_id, is_training=False),
    )
    max_seq = max((len(f["input_ids"]) for f in features), default=1)
    n_total = len(features)
    start_logits_out = np.full((n_total, max_seq), -1e9, dtype=np.float32)
    end_logits_out = np.full((n_total, max_seq), -1e9, dtype=np.float32)

    offset = 0
    amp_enabled = use_amp and device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            bsz, seq_len = batch["input_ids"].shape
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                outputs = model(**inputs)
            s_np = outputs.start_logits.detach().float().cpu().numpy()
            e_np = outputs.end_logits.detach().float().cpu().numpy()
            start_logits_out[offset : offset + bsz, :seq_len] = s_np
            end_logits_out[offset : offset + bsz, :seq_len] = e_np
            offset += bsz

    return start_logits_out, end_logits_out


def sweep_abstention_threshold(
    examples: List[Dict[str, Any]],
    decoded_candidates: List[Dict[str, Any]],
    num_curve_points: int = 101,
) -> Dict[str, Any]:
    """Find optimal abstention threshold (`score_diff > threshold`) maximizing SQuAD v2 F1.

    Uses exact precomputed per-example span vs null EM/F1 arrays for O(N log N) sweep.
    """
    n = len(examples)
    if n == 0:
        raise ValueError("Cannot tune threshold on 0 examples.")

    em_span = np.zeros(n, dtype=np.float64)
    f1_span = np.zeros(n, dtype=np.float64)
    em_null = np.zeros(n, dtype=np.float64)
    f1_null = np.zeros(n, dtype=np.float64)
    diffs = np.zeros(n, dtype=np.float64)
    is_ans_arr = np.zeros(n, dtype=bool)

    for i, (ex, cand) in enumerate(zip(examples, decoded_candidates)):
        is_ans = bool(ex["is_answerable"])
        is_ans_arr[i] = is_ans
        refs = ex["answers"]["text"] if is_ans else [""]

        null_em, null_f1 = score_example("", refs)
        em_null[i] = null_em
        f1_null[i] = null_f1

        if cand["has_valid_span"] and cand["score_diff"] is not None:
            s_em, s_f1 = score_example(cand["candidate_answer"], refs)
            em_span[i] = s_em
            f1_span[i] = s_f1
            diffs[i] = float(cand["score_diff"])
        else:
            em_span[i] = null_em
            f1_span[i] = null_f1
            diffs[i] = float("inf")

    finite_diffs = diffs[np.isfinite(diffs)]
    if finite_diffs.size == 0:
        return {
            "best_threshold": 0.0,
            "best_metrics": compute_squad_v2_metrics(
                [
                    {
                        "is_answerable": ex["is_answerable"],
                        "references": ex["answers"]["text"],
                        "predicted_answer": "",
                        "no_answer": True,
                    }
                    for ex in examples
                ]
            ),
            "curve": [],
        }

    # Exact scan over sorted unique finite score_diffs (include a point below min to cover all-abstain)
    order = np.argsort(diffs, kind="mergesort")
    sorted_diffs = diffs[order]
    sorted_f1_span = f1_span[order]
    sorted_f1_null = f1_null[order]
    sorted_em_span = em_span[order]
    sorted_em_null = em_null[order]

    # Prefix sum of span metrics (chosen when diff <= thr), suffix sum of null metrics (diff > thr)
    pref_f1_span = np.concatenate([[0.0], np.cumsum(sorted_f1_span)])
    pref_em_span = np.concatenate([[0.0], np.cumsum(sorted_em_span)])
    total_f1_null = float(sorted_f1_null.sum())
    total_em_null = float(sorted_em_null.sum())
    pref_f1_null = np.concatenate([[0.0], np.cumsum(sorted_f1_null)])
    pref_em_null = np.concatenate([[0.0], np.cumsum(sorted_em_null)])

    best_f1 = -1.0
    best_em = -1.0
    best_thr = 0.0

    # Evaluate boundary thresholds at every change point where sorted_diffs[k] < sorted_diffs[k+1]
    candidate_cutpoints: List[Tuple[int, float]] = [(0, float(finite_diffs.min()) - 1e-4)]
    finite_count = int(np.isfinite(sorted_diffs).sum())
    for k in range(finite_count):
        if k == finite_count - 1:
            thr = float(sorted_diffs[k]) + 1e-4
            candidate_cutpoints.append((k + 1, thr))
        elif sorted_diffs[k] < sorted_diffs[k + 1]:
            thr = 0.5 * (float(sorted_diffs[k]) + float(sorted_diffs[k + 1]))
            candidate_cutpoints.append((k + 1, thr))

    for split_k, thr in candidate_cutpoints:
        tot_f1 = (pref_f1_span[split_k] + (total_f1_null - pref_f1_null[split_k])) / n
        tot_em = (pref_em_span[split_k] + (total_em_null - pref_em_null[split_k])) / n
        if (tot_f1 > best_f1 + 1e-12) or (
            abs(tot_f1 - best_f1) <= 1e-12
            and (
                tot_em > best_em + 1e-12
                or (abs(tot_em - best_em) <= 1e-12 and abs(thr) < abs(best_thr))
            )
        ):
            best_f1 = tot_f1
            best_em = tot_em
            best_thr = thr

    best_thr = round(float(best_thr), 6)
    tuned_preds = apply_abstention_threshold(decoded_candidates, threshold=best_thr)
    best_metrics = compute_squad_v2_metrics(
        [
            {
                "is_answerable": ex["is_answerable"],
                "references": ex["answers"]["text"],
                "predicted_answer": p["predicted_answer"],
                "no_answer": p["no_answer"],
            }
            for ex, p in zip(examples, tuned_preds)
        ]
    )

    # Build smooth threshold curve covering 1st to 99th percentile (plus best_thr and 0.0)
    lo = float(np.percentile(finite_diffs, 1)) - 0.5
    hi = float(np.percentile(finite_diffs, 99)) + 0.5
    if best_thr < lo:
        lo = best_thr - 0.5
    if best_thr > hi:
        hi = best_thr + 0.5
    grid = np.linspace(lo, hi, num_curve_points).tolist()
    grid_thresholds = sorted(set([round(x, 4) for x in grid] + [round(best_thr, 4), 0.0]))

    curve: List[Dict[str, Any]] = []
    ans_count = int(is_ans_arr.sum())
    unans_count = int((~is_ans_arr).sum())

    for thr in grid_thresholds:
        abstain_mask = diffs > thr
        chosen_em = np.where(abstain_mask, em_null, em_span)
        chosen_f1 = np.where(abstain_mask, f1_null, f1_span)
        curve.append(
            {
                "threshold": float(thr),
                "exact_match": round(100.0 * float(chosen_em.mean()), 4),
                "f1": round(100.0 * float(chosen_f1.mean()), 4),
                "has_ans_f1": round(100.0 * float(chosen_f1[is_ans_arr].mean()), 4)
                if ans_count > 0
                else None,
                "no_ans_f1": round(100.0 * float(chosen_f1[~is_ans_arr].mean()), 4)
                if unans_count > 0
                else None,
                "abstain_rate": round(100.0 * float(abstain_mask.mean()), 4),
            }
        )

    return {
        "best_threshold": best_thr,
        "best_metrics": best_metrics,
        "curve": curve,
    }


def save_always_abstain_baseline(
    output_dir: Path,
    tuning_examples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate and save the always-abstain baseline artifacts."""
    t0 = time.perf_counter()
    baseline_dir = ensure_dir(output_dir / "models" / "always_abstain")

    preds = [
        {
            "is_answerable": ex["is_answerable"],
            "references": ex["answers"]["text"],
            "predicted_answer": "",
            "no_answer": True,
        }
        for ex in tuning_examples
    ]
    tuning_metrics = compute_squad_v2_metrics(preds)
    duration = round(time.perf_counter() - t0, 4)

    baseline_cfg = {
        "model_name": "always_abstain",
        "model_type": "rule_baseline",
        "rule": "Predict empty string ('') and no_answer=True (start=None, end=None) for every input.",
        "requires_weights": False,
        "tuning_metrics": tuning_metrics,
    }
    write_json(baseline_dir / "model_config.json", baseline_cfg)

    return {
        "experiment_id": "baseline_always_abstain",
        "model_name": "always_abstain",
        "checkpoint": "rule://always_abstain",
        "revision": "n/a",
        "parameters": 0,
        "epochs": 0,
        "learning_rate": 0.0,
        "batch_size": 0,
        "max_length": 0,
        "doc_stride": 0,
        "max_answer_length": 0,
        "train_examples": 0,
        "tuning_examples": len(tuning_examples),
        "seed": 0,
        "duration_seconds": duration,
        "best_threshold": None,
        "tuning_em": tuning_metrics["exact_match"],
        "tuning_f1": tuning_metrics["f1"],
        "tuning_has_ans_f1": tuning_metrics["has_ans_f1"],
        "tuning_no_ans_f1": tuning_metrics["no_ans_f1"],
        "status": "completed",
        "warnings": "",
    }


def _train_single_encoder(
    candidate_name: str,
    model_checkpoint: str,
    train_examples: List[Dict[str, Any]],
    tuning_examples: List[Dict[str, Any]],
    output_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    max_length: int,
    doc_stride: int,
    max_answer_length: int,
    n_best_size: int,
    grad_accum_steps: int,
) -> Dict[str, Any]:
    """Train one Transformer QA encoder, tune abstention threshold per epoch, and save best."""
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(seed)
    env_info = get_environment_info()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    t0 = time.perf_counter()
    cand_dir = ensure_dir(output_dir / "models" / "candidates" / candidate_name)
    warnings_list: List[str] = []

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_checkpoint)
    model.to(device)

    revision = getattr(model.config, "_commit_hash", None)
    if not revision:
        try:
            from huggingface_hub import HfApi

            revision = HfApi().model_info(model_checkpoint).sha
        except Exception:
            revision = "unknown"
    num_params = sum(p.numel() for p in model.parameters())

    train_features, train_feat_stats = encode_qa_examples(
        train_examples,
        tokenizer=tokenizer,
        max_length=max_length,
        doc_stride=doc_stride,
        is_training=True,
    )
    tuning_features, tuning_feat_stats = encode_qa_examples(
        tuning_examples,
        tokenizer=tokenizer,
        max_length=max_length,
        doc_stride=doc_stride,
        is_training=False,
    )

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    train_loader = DataLoader(
        _FeatureDataset(train_features, is_training=True),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_make_collate_fn(pad_token_id=pad_token_id, is_training=True),
    )

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=learning_rate)

    steps_per_epoch = max(1, (len(train_loader) + grad_accum_steps - 1) // grad_accum_steps)
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_epoch = 0
    best_tuning_f1 = -1.0
    best_sweep: Optional[Dict[str, Any]] = None
    epoch_history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        num_batches = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"[{candidate_name}] Epoch {epoch}/{epochs}",
            leave=True,
        )
        for step_idx, batch in pbar:
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**inputs)
                loss = outputs.loss / grad_accum_steps

            if not torch.isfinite(loss):
                warnings_list.append(f"non_finite_loss_epoch_{epoch}_step_{step_idx}")
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            running_loss += float(outputs.loss.detach().item())
            num_batches += 1

            if (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if not use_amp or scaler.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if (step_idx + 1) % 100 == 0 or (step_idx + 1) == len(train_loader):
                pbar.set_postfix(loss=f"{running_loss / max(1, num_batches):.4f}")

        avg_loss = round(running_loss / max(1, num_batches), 5)

        # Evaluate on tuning and sweep abstention threshold
        s_logits, e_logits = predict_logits(
            model,
            tuning_features,
            pad_token_id=pad_token_id,
            device=device,
            batch_size=max(batch_size * 2, 32),
            use_amp=use_amp,
        )
        decoded_tuning = decode_example_predictions(
            tuning_examples,
            tuning_features,
            s_logits,
            e_logits,
            n_best_size=n_best_size,
            max_answer_length=max_answer_length,
        )
        sweep = sweep_abstention_threshold(tuning_examples, decoded_tuning)
        val_metrics = sweep["best_metrics"]
        val_f1 = float(val_metrics["f1"])
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "best_threshold": sweep["best_threshold"],
                "tuning_em": val_metrics["exact_match"],
                "tuning_f1": val_f1,
                "tuning_has_ans_f1": val_metrics["has_ans_f1"],
                "tuning_no_ans_f1": val_metrics["no_ans_f1"],
            }
        )

        if val_f1 > best_tuning_f1:
            best_tuning_f1 = val_f1
            best_epoch = epoch
            best_sweep = sweep
            model.save_pretrained(cand_dir)
            tokenizer.save_pretrained(cand_dir)

    duration = round(time.perf_counter() - t0, 2)
    assert best_sweep is not None
    best_metrics = best_sweep["best_metrics"]

    qa_config = {
        "model_name": candidate_name,
        "checkpoint": model_checkpoint,
        "revision": revision,
        "num_parameters": int(num_params),
        "best_epoch": best_epoch,
        "epochs_trained": epochs,
        "seed": seed,
        "device": env_info.get("device"),
        "gpu_name": env_info.get("gpu_name"),
        "max_length": max_length,
        "doc_stride": doc_stride,
        "max_answer_length": max_answer_length,
        "n_best_size": n_best_size,
        "abstention_rule": "Abstain (no_answer=True) if no valid context span OR (min_null_score - best_span_score) > threshold.",
        "null_label_handling": "Position 0 ([CLS]/<s>) start+end logits represent null score; windows without complete answer span map to cls_index.",
        "threshold": best_sweep["best_threshold"],
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "train_feature_stats": train_feat_stats,
        "tuning_feature_stats": tuning_feat_stats,
        "epoch_history": epoch_history,
        "tuning_metrics": best_metrics,
        "duration_seconds": duration,
    }
    write_json(cand_dir / "qa_config.json", qa_config)
    write_json(cand_dir / "threshold_curve.json", best_sweep["curve"])

    # Explicitly release CUDA/PyTorch references before next candidate or interpreter exit
    import gc
    del model, optimizer, scheduler, scaler, train_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "experiment_id": candidate_name,
        "model_name": candidate_name,
        "checkpoint": model_checkpoint,
        "revision": revision,
        "parameters": int(num_params),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size * grad_accum_steps,
        "max_length": max_length,
        "doc_stride": doc_stride,
        "max_answer_length": max_answer_length,
        "train_examples": len(train_examples),
        "tuning_examples": len(tuning_examples),
        "seed": seed,
        "duration_seconds": duration,
        "best_threshold": best_sweep["best_threshold"],
        "tuning_em": best_metrics["exact_match"],
        "tuning_f1": best_metrics["f1"],
        "tuning_has_ans_f1": best_metrics["has_ans_f1"],
        "tuning_no_ans_f1": best_metrics["no_ans_f1"],
        "status": "completed",
        "warnings": ";".join(warnings_list),
        "_qa_config": qa_config,
        "_cand_dir": str(cand_dir),
    }


def _write_experiments_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write training experiment ledger to CSV."""
    ensure_dir(path.parent)
    fieldnames = [
        "experiment_id",
        "model_name",
        "checkpoint",
        "revision",
        "parameters",
        "epochs",
        "learning_rate",
        "batch_size",
        "max_length",
        "doc_stride",
        "max_answer_length",
        "train_examples",
        "tuning_examples",
        "seed",
        "duration_seconds",
        "best_threshold",
        "tuning_em",
        "tuning_f1",
        "tuning_has_ans_f1",
        "tuning_no_ans_f1",
        "status",
        "warnings",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})


DEFAULT_CANDIDATES = [
    {
        "name": "electra_small",
        "checkpoint": "google/electra-small-discriminator",
        "epochs": 3,
        "batch_size": 32,
        "grad_accum_steps": 1,
        "learning_rate": 1.5e-4,
    },
    {
        "name": "distilbert_base",
        "checkpoint": "distilbert/distilbert-base-uncased",
        "epochs": 2,
        "batch_size": 32,
        "grad_accum_steps": 1,
        "learning_rate": 3e-5,
    },
]


def run_train(
    output_dir: Path,
    seed: int = 42,
    candidates: Optional[List[Dict[str, Any]]] = None,
    max_length: int = 384,
    doc_stride: int = 128,
    max_answer_length: int = 30,
    n_best_size: int = 20,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    smoke: bool = False,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> Dict[str, Any]:
    """Run baseline + candidate QA encoder training, select best on tuning, lock config."""
    set_seed(seed)
    ensure_dir(output_dir / "training")
    ensure_dir(output_dir / "models")

    split_meta_path = output_dir / "splits" / "split_meta.json"
    audit_path = output_dir / "data_audit.json"
    if not split_meta_path.exists() or not audit_path.exists():
        raise FileNotFoundError("Missing prepare artifacts. Run `prepare` before `train`.")
    split_meta = read_json(split_meta_path)
    audit_data = read_json(audit_path)

    role_data = load_role_examples(output_dir, roles=("train", "tuning"), dataset_dir=dataset_dir)
    train_examples = role_data["train"]
    tuning_examples = role_data["tuning"]

    experiments: List[Dict[str, Any]] = []
    baseline_row = save_always_abstain_baseline(output_dir, tuning_examples)
    baseline_row["seed"] = seed
    experiments.append(baseline_row)

    cand_specs = candidates or DEFAULT_CANDIDATES
    if smoke:
        cand_specs = [
            {
                "name": "electra_small_smoke",
                "checkpoint": "google/electra-small-discriminator",
                "epochs": 1,
                "batch_size": 16,
                "grad_accum_steps": 1,
                "learning_rate": 1e-4,
            }
        ]

    completed_candidates: List[Dict[str, Any]] = []
    for spec in cand_specs:
        try:
            res = _train_single_encoder(
                candidate_name=spec["name"],
                model_checkpoint=spec["checkpoint"],
                train_examples=train_examples,
                tuning_examples=tuning_examples,
                output_dir=output_dir,
                seed=seed,
                epochs=int(spec["epochs"]),
                batch_size=int(spec["batch_size"]),
                learning_rate=float(spec["learning_rate"]),
                weight_decay=weight_decay,
                warmup_ratio=warmup_ratio,
                max_length=max_length,
                doc_stride=doc_stride,
                max_answer_length=max_answer_length,
                n_best_size=n_best_size,
                grad_accum_steps=int(spec.get("grad_accum_steps", 1)),
            )
            experiments.append(res)
            completed_candidates.append(res)
        except Exception as exc:
            experiments.append(
                {
                    "experiment_id": spec["name"],
                    "model_name": spec["name"],
                    "checkpoint": spec["checkpoint"],
                    "revision": "unknown",
                    "parameters": 0,
                    "epochs": spec["epochs"],
                    "learning_rate": spec["learning_rate"],
                    "batch_size": spec["batch_size"],
                    "max_length": max_length,
                    "doc_stride": doc_stride,
                    "max_answer_length": max_answer_length,
                    "train_examples": len(train_examples),
                    "tuning_examples": len(tuning_examples),
                    "seed": seed,
                    "duration_seconds": 0.0,
                    "best_threshold": None,
                    "tuning_em": None,
                    "tuning_f1": None,
                    "tuning_has_ans_f1": None,
                    "tuning_no_ans_f1": None,
                    "status": "failed",
                    "warnings": repr(exc),
                }
            )

    _write_experiments_csv(output_dir / "training" / "experiments.csv", experiments)

    if not completed_candidates:
        raise RuntimeError("All candidate QA models failed to train. Check training/experiments.csv.")

    # Select candidate with highest tuning SQuAD v2 Token F1
    best_cand = max(completed_candidates, key=lambda c: float(c["tuning_f1"]))
    selected_dir = output_dir / "models" / "selected"
    if selected_dir.exists():
        shutil.rmtree(selected_dir)
    shutil.copytree(Path(best_cand["_cand_dir"]), selected_dir)

    selection_summary = {
        "selected_model": best_cand["model_name"],
        "selected_checkpoint": best_cand["checkpoint"],
        "selected_revision": best_cand["revision"],
        "selection_criterion": "Highest overall SQuAD v2 Token F1 on grouped tuning split after threshold calibration.",
        "selected_threshold": best_cand["best_threshold"],
        "selected_tuning_metrics": best_cand["_qa_config"]["tuning_metrics"],
        "baseline_tuning_metrics": {
            "exact_match": baseline_row["tuning_em"],
            "f1": baseline_row["tuning_f1"],
            "has_ans_f1": baseline_row["tuning_has_ans_f1"],
            "no_ans_f1": baseline_row["tuning_no_ans_f1"],
        },
        "candidates_compared": [
            {
                "model_name": c["model_name"],
                "checkpoint": c["checkpoint"],
                "tuning_em": c["tuning_em"],
                "tuning_f1": c["tuning_f1"],
                "tuning_has_ans_f1": c["tuning_has_ans_f1"],
                "tuning_no_ans_f1": c["tuning_no_ans_f1"],
                "best_threshold": c["best_threshold"],
                "duration_seconds": c["duration_seconds"],
            }
            for c in completed_candidates
        ],
    }
    write_json(output_dir / "training" / "selection.json", selection_summary)

    # Save window stats for visualization 02_context_lengths.png
    qa_cfg = best_cand["_qa_config"]
    window_stats = {
        "tokenizer_checkpoint": best_cand["checkpoint"],
        "max_length": max_length,
        "doc_stride": doc_stride,
        "train": qa_cfg["train_feature_stats"],
        "tuning": qa_cfg["tuning_feature_stats"],
    }
    write_json(output_dir / "training" / "window_stats.json", window_stats)

    effective_config = {
        "seed": seed,
        "environment": get_environment_info(),
        "dataset": {
            "source_repo": audit_data["dataset_contract"]["source_repo"],
            "source_config": audit_data["dataset_contract"]["source_config"],
            "revision": audit_data["dataset_contract"]["revision"],
            "split_meta": split_meta,
        },
        "preprocessing": {
            "max_length": max_length,
            "doc_stride": doc_stride,
            "max_answer_length": max_answer_length,
            "n_best_size": n_best_size,
        },
        "selected_model": {
            "model_name": best_cand["model_name"],
            "checkpoint": best_cand["checkpoint"],
            "revision": best_cand["revision"],
            "num_parameters": best_cand["parameters"],
            "best_epoch": qa_cfg["best_epoch"],
            "threshold": best_cand["best_threshold"],
            "abstention_rule": qa_cfg["abstention_rule"],
            "model_dir": "models/selected",
        },
        "baseline": {
            "model_name": "always_abstain",
            "model_dir": "models/always_abstain",
        },
    }
    write_json(output_dir / "effective_config.json", effective_config)
    return selection_summary
