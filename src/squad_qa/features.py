"""Sliding-window tokenization, span alignment, and decoding utilities."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def encode_qa_examples(
    examples: List[Dict[str, Any]],
    tokenizer: Any,
    max_length: int = 384,
    doc_stride: int = 128,
    is_training: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Tokenize QA examples with sliding windows and optional training span labels.

    Each item in `examples` must contain `example_id`, `question`, `context`,
    and (when `is_training=True`) `answers` with `text` and `answer_start`.
    """
    if not examples:
        return [], {
            "num_examples": 0,
            "num_windows": 0,
            "windows_per_example": {},
            "span_coverage": None,
        }

    questions = [str(ex["question"]).lstrip() for ex in examples]
    contexts = [str(ex["context"]) for ex in examples]

    tokenized = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")
    cls_token_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 0

    features: List[Dict[str, Any]] = []
    windows_per_example: Counter = Counter()
    answerable_example_ids = set()
    covered_example_ids = set()

    has_token_type_ids = "token_type_ids" in tokenized

    for win_idx in range(len(tokenized["input_ids"])):
        sample_idx = sample_mapping[win_idx]
        ex = examples[sample_idx]
        ex_id = str(ex["example_id"])
        windows_per_example[ex_id] += 1

        input_ids = tokenized["input_ids"][win_idx]
        attention_mask = tokenized["attention_mask"][win_idx]
        seq_ids = tokenized.sequence_ids(win_idx)
        offsets = offset_mapping[win_idx]

        cls_index = input_ids.index(cls_token_id) if cls_token_id in input_ids else 0

        # Identify context token span (sequence_id == 1)
        ctx_indices = [i for i, sid in enumerate(seq_ids) if sid == 1]

        feat: Dict[str, Any] = {
            "example_id": ex_id,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "cls_index": cls_index,
        }
        if has_token_type_ids:
            feat["token_type_ids"] = tokenized["token_type_ids"][win_idx]

        if is_training:
            answers = ex.get("answers") or {"text": [], "answer_start": []}
            texts = answers.get("text", [])
            starts = answers.get("answer_start", [])

            if len(texts) == 0:
                feat["start_positions"] = cls_index
                feat["end_positions"] = cls_index
            else:
                answerable_example_ids.add(ex_id)
                start_char = int(starts[0])
                end_char = start_char + len(texts[0])

                if not ctx_indices:
                    feat["start_positions"] = cls_index
                    feat["end_positions"] = cls_index
                else:
                    first_ctx = ctx_indices[0]
                    last_ctx = ctx_indices[-1]
                    if not (
                        offsets[first_ctx][0] <= start_char
                        and offsets[last_ctx][1] >= end_char
                    ):
                        feat["start_positions"] = cls_index
                        feat["end_positions"] = cls_index
                    else:
                        tok_start = first_ctx
                        while tok_start <= last_ctx and offsets[tok_start][0] <= start_char:
                            tok_start += 1
                        start_pos = tok_start - 1

                        tok_end = last_ctx
                        while tok_end >= first_ctx and offsets[tok_end][1] >= end_char:
                            tok_end -= 1
                        end_pos = tok_end + 1

                        if first_ctx <= start_pos <= end_pos <= last_ctx:
                            feat["start_positions"] = start_pos
                            feat["end_positions"] = end_pos
                            covered_example_ids.add(ex_id)
                        else:
                            feat["start_positions"] = cls_index
                            feat["end_positions"] = cls_index
        else:
            # Retain only context offsets (None for non-context tokens)
            cleaned_offsets: List[Optional[Tuple[int, int]]] = [
                (int(off[0]), int(off[1])) if seq_ids[i] == 1 else None
                for i, off in enumerate(offsets)
            ]
            feat["offset_mapping"] = cleaned_offsets

        features.append(feat)

    win_counts = [windows_per_example[str(ex["example_id"])] for ex in examples]
    win_hist = Counter(win_counts)
    stats: Dict[str, Any] = {
        "num_examples": len(examples),
        "num_windows": len(features),
        "max_length": max_length,
        "doc_stride": doc_stride,
        "windows_per_example_mean": round(float(np.mean(win_counts)), 4),
        "windows_per_example_max": int(max(win_counts)),
        "windows_per_example_histogram": {str(k): int(v) for k, v in sorted(win_hist.items())},
        "multi_window_examples": int(sum(1 for c in win_counts if c > 1)),
    }
    if is_training:
        n_ans = len(answerable_example_ids)
        stats["answerable_examples"] = n_ans
        stats["answerable_span_covered"] = len(covered_example_ids)
        stats["answerable_span_coverage_ratio"] = (
            round(len(covered_example_ids) / n_ans, 6) if n_ans > 0 else None
        )

    return features, stats


def decode_example_predictions(
    examples: List[Dict[str, Any]],
    features: List[Dict[str, Any]],
    start_logits_all: np.ndarray,
    end_logits_all: np.ndarray,
    n_best_size: int = 20,
    max_answer_length: int = 30,
) -> List[Dict[str, Any]]:
    """Aggregate window logits per example_id to produce candidate span & null scores.

    Aggregation rule:
      - `min_null_score` = min over windows of (start_logits[cls_index] + end_logits[cls_index])
      - `best_span_score` = max over valid context spans in all windows of (start_logit + end_logit)
      - `score_diff` = `min_null_score - best_span_score`
    If no valid span candidate exists, `has_valid_span` is False and `score_diff` is +inf (handled as no_answer).
    """
    features_by_example: Dict[str, List[int]] = defaultdict(list)
    for feat_idx, feat in enumerate(features):
        features_by_example[str(feat["example_id"])].append(feat_idx)

    decoded: List[Dict[str, Any]] = []

    for ex in examples:
        ex_id = str(ex["example_id"])
        context = str(ex["context"])
        win_indices = features_by_example.get(ex_id, [])

        min_null_score: Optional[float] = None
        best_span: Optional[Dict[str, Any]] = None

        for feat_idx in win_indices:
            feat = features[feat_idx]
            s_logits = start_logits_all[feat_idx]
            e_logits = end_logits_all[feat_idx]
            offsets = feat["offset_mapping"]
            cls_idx = int(feat["cls_index"])

            null_score = float(s_logits[cls_idx] + e_logits[cls_idx])
            if min_null_score is None or null_score < min_null_score:
                min_null_score = null_score

            # Restrict top-k indices to context tokens only to keep decoding O(n_best^2)
            ctx_mask = np.array([off is not None for off in offsets], dtype=bool)
            ctx_indices = np.flatnonzero(ctx_mask)
            if ctx_indices.size == 0:
                continue

            top_s_rel = np.argsort(s_logits[ctx_indices])[::-1][:n_best_size]
            top_e_rel = np.argsort(e_logits[ctx_indices])[::-1][:n_best_size]
            top_s = ctx_indices[top_s_rel]
            top_e = ctx_indices[top_e_rel]

            for s_idx in top_s:
                s_off = offsets[s_idx]
                if s_off is None:
                    continue
                for e_idx in top_e:
                    if e_idx < s_idx or (e_idx - s_idx + 1) > max_answer_length:
                        continue
                    e_off = offsets[e_idx]
                    if e_off is None:
                        continue
                    char_start = int(s_off[0])
                    char_end = int(e_off[1])
                    if char_start < 0 or char_end > len(context) or char_start >= char_end:
                        continue

                    span_score = float(s_logits[s_idx] + e_logits[e_idx])
                    if best_span is None or span_score > best_span["score"]:
                        best_span = {
                            "score": span_score,
                            "start": char_start,
                            "end": char_end,
                            "text": context[char_start:char_end],
                        }

        if min_null_score is None:
            min_null_score = 0.0

        if best_span is None:
            decoded.append(
                {
                    "example_id": ex_id,
                    "num_windows": len(win_indices),
                    "has_valid_span": False,
                    "candidate_answer": "",
                    "candidate_start": None,
                    "candidate_end": None,
                    "min_null_score": round(min_null_score, 6),
                    "best_span_score": None,
                    "score_diff": None,
                }
            )
        else:
            score_diff = min_null_score - best_span["score"]
            decoded.append(
                {
                    "example_id": ex_id,
                    "num_windows": len(win_indices),
                    "has_valid_span": True,
                    "candidate_answer": best_span["text"],
                    "candidate_start": best_span["start"],
                    "candidate_end": best_span["end"],
                    "min_null_score": round(min_null_score, 6),
                    "best_span_score": round(best_span["score"], 6),
                    "score_diff": round(score_diff, 6),
                }
            )

    return decoded


def apply_abstention_threshold(
    decoded_candidates: List[Dict[str, Any]],
    threshold: float,
) -> List[Dict[str, Any]]:
    """Apply `score_diff > threshold` (or missing span) rule to produce final predictions."""
    results: List[Dict[str, Any]] = []
    for cand in decoded_candidates:
        has_span = bool(cand["has_valid_span"])
        diff = cand["score_diff"]
        abstain = (not has_span) or (diff is None) or (float(diff) > threshold)
        if abstain:
            results.append(
                {
                    **cand,
                    "no_answer": True,
                    "predicted_answer": "",
                    "start": None,
                    "end": None,
                }
            )
        else:
            results.append(
                {
                    **cand,
                    "no_answer": False,
                    "predicted_answer": cand["candidate_answer"],
                    "start": cand["candidate_start"],
                    "end": cand["candidate_end"],
                }
            )
    return results
