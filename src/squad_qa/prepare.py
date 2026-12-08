"""Dataset loading, contract verification, leakage auditing, and grouped splitting."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import datasets
import numpy as np

from .utils import (
    DEFAULT_DATASET_DIR,
    ensure_dir,
    normalize_audit_text,
    read_json,
    set_seed,
    write_json,
    write_jsonl,
)


def _summarize_numeric(values: List[int]) -> Dict[str, Any]:
    """Return summary statistics and histogram counts for a list of integers."""
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.int64)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.percentile(arr, 50)),
        "mean": round(float(arr.mean()), 2),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
    }


def _histogram_bins(values: List[int], bin_edges: List[int]) -> List[Dict[str, Any]]:
    """Compute exact histogram bin counts for visualization from audit artifacts."""
    if not values:
        return []
    arr = np.asarray(values, dtype=np.int64)
    result: List[Dict[str, Any]] = []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == len(bin_edges) - 2:
            cnt = int(((arr >= lo) & (arr <= hi)).sum())
            label = f"{lo}-{hi}"
        else:
            cnt = int(((arr >= lo) & (arr < hi)).sum())
            label = f"{lo}-{hi - 1}"
        result.append({"bin_start": lo, "bin_end": hi, "label": label, "count": cnt})
    overflow = int((arr > bin_edges[-1]).sum())
    if overflow > 0:
        result.append(
            {
                "bin_start": bin_edges[-1] + 1,
                "bin_end": int(arr.max()),
                "label": f">{bin_edges[-1]}",
                "count": overflow,
            }
        )
    return result


class _UnionFind:
    """Disjoint-set structure for merging rows sharing title or normalized context."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _verify_dataset_contract(dataset_dir: Path, ds: datasets.DatasetDict) -> Dict[str, Any]:
    """Verify loaded Arrow dataset against manifest.json and split metadata."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing dataset manifest at {manifest_path}")
    manifest = read_json(manifest_path)

    expected_splits = manifest.get("spec", {}).get("splits", ["train", "validation"])
    expected_rows = manifest.get("rows", {})
    split_metadata: Dict[str, Any] = {}

    for split_name in expected_splits:
        if split_name not in ds:
            raise ValueError(f"Split '{split_name}' missing from loaded dataset.")
        split_ds = ds[split_name]
        actual_rows = len(split_ds)
        if split_name in expected_rows and actual_rows != expected_rows[split_name]:
            raise ValueError(
                f"Row count mismatch for split '{split_name}': "
                f"expected {expected_rows[split_name]}, got {actual_rows}"
            )

        info_path = dataset_dir / split_name / "dataset_info.json"
        split_info = read_json(info_path) if info_path.exists() else {}
        expected_cols = ["id", "title", "context", "question", "answers"]
        if list(split_ds.column_names) != expected_cols:
            raise ValueError(
                f"Column mismatch in '{split_name}': expected {expected_cols}, "
                f"got {split_ds.column_names}"
            )
        split_metadata[split_name] = {
            "num_rows": actual_rows,
            "columns": list(split_ds.column_names),
            "features": {k: str(v) for k, v in split_ds.features.items()},
            "config_name": split_info.get("config_name"),
            "dataset_name": split_info.get("dataset_name"),
        }

    return {
        "source_repo": manifest.get("spec", {}).get("repo"),
        "source_config": manifest.get("spec", {}).get("config"),
        "revision": manifest.get("revision"),
        "downloaded_at_utc": manifest.get("downloaded_at_utc"),
        "manifest_rows": expected_rows,
        "splits": split_metadata,
    }


def _audit_split_rows(
    split_name: str,
    split_ds: datasets.Dataset,
    seen_ids_global: Set[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Audit every row in a split for integrity, offsets, duplicates, and stats."""
    records: List[Dict[str, Any]] = []
    seen_ids_split: Set[str] = set()

    duplicate_within_split = 0
    duplicate_across_splits = 0
    empty_question = 0
    empty_context = 0
    answer_list_mismatch = 0
    invalid_offset = 0
    text_mismatch = 0
    multi_reference_count = 0
    answerable_valid = 0
    unanswerable_valid = 0

    ctx_char_lens: List[int] = []
    ctx_word_lens: List[int] = []
    q_char_lens: List[int] = []
    q_word_lens: List[int] = []
    title_counts: Counter = Counter()
    norm_ctx_set: Set[str] = set()
    title_set: Set[str] = set()
    norm_ctx_to_titles: Dict[str, Set[str]] = defaultdict(set)

    # Read columns in bulk via PyArrow table for fast extraction over 130k+ rows
    tbl = split_ds.data.table
    ids = tbl["id"].to_pylist()
    titles = tbl["title"].to_pylist()
    contexts = tbl["context"].to_pylist()
    questions = tbl["question"].to_pylist()
    answers_col = tbl["answers"].to_pylist()

    for idx in range(len(split_ds)):
        ex_id = str(ids[idx])
        title = str(titles[idx])
        context = str(contexts[idx])
        question = str(questions[idx])
        ans = answers_col[idx]
        texts = list(ans["text"])
        starts = list(ans["answer_start"])

        reason: Optional[str] = None
        if ex_id in seen_ids_split:
            duplicate_within_split += 1
            reason = "duplicate_id_within_split"
        elif ex_id in seen_ids_global:
            duplicate_across_splits += 1
            reason = "duplicate_id_across_splits"
        seen_ids_split.add(ex_id)
        seen_ids_global.add(ex_id)

        if not question.strip():
            empty_question += 1
            reason = reason or "empty_question"
        if not context.strip():
            empty_context += 1
            reason = reason or "empty_context"
        if len(texts) != len(starts):
            answer_list_mismatch += 1
            reason = reason or "answer_list_length_mismatch"
        else:
            for t, s in zip(texts, starts):
                if s < 0 or s + len(t) > len(context):
                    invalid_offset += 1
                    reason = reason or "invalid_answer_offset"
                    break
                if context[s : s + len(t)] != t:
                    text_mismatch += 1
                    reason = reason or "answer_text_offset_mismatch"
                    break

        is_valid = reason is None
        is_answerable = len(texts) > 0
        norm_ctx = normalize_audit_text(context)

        if is_valid:
            if is_answerable:
                answerable_valid += 1
                if len(texts) > 1:
                    multi_reference_count += 1
            else:
                unanswerable_valid += 1

            ctx_char_lens.append(len(context))
            ctx_word_lens.append(len(context.split()))
            q_char_lens.append(len(question))
            q_word_lens.append(len(question.split()))
            title_counts[title] += 1
            title_set.add(title)
            norm_ctx_set.add(norm_ctx)
            norm_ctx_to_titles[norm_ctx].add(title)

        records.append(
            {
                "source_split": split_name,
                "row_index": idx,
                "example_id": ex_id,
                "title": title,
                "norm_ctx": norm_ctx,
                "is_answerable": is_answerable,
                "num_references": len(texts),
                "ctx_char_len": len(context),
                "ctx_word_len": len(context.split()),
                "q_char_len": len(question),
                "is_valid": is_valid,
                "reason": reason,
            }
        )

    multi_title_contexts = sum(1 for ts in norm_ctx_to_titles.values() if len(ts) > 1)
    q_per_title = list(title_counts.values())

    stats = {
        "initial_rows": len(split_ds),
        "valid_rows": answerable_valid + unanswerable_valid,
        "invalid_rows": len(split_ds) - (answerable_valid + unanswerable_valid),
        "duplicate_id_within_split": duplicate_within_split,
        "duplicate_id_across_splits": duplicate_across_splits,
        "empty_question": empty_question,
        "empty_context": empty_context,
        "answer_list_length_mismatch": answer_list_mismatch,
        "invalid_answer_offset": invalid_offset,
        "answer_text_offset_mismatch": text_mismatch,
        "answerable_rows": answerable_valid,
        "unanswerable_rows": unanswerable_valid,
        "unanswerable_ratio": round(
            unanswerable_valid / max(1, answerable_valid + unanswerable_valid), 6
        ),
        "multi_reference_rows": multi_reference_count,
        "unique_titles": len(title_set),
        "unique_normalized_contexts": len(norm_ctx_set),
        "contexts_shared_across_multiple_titles": multi_title_contexts,
        "context_char_length": _summarize_numeric(ctx_char_lens),
        "context_word_length": _summarize_numeric(ctx_word_lens),
        "question_char_length": _summarize_numeric(q_char_lens),
        "question_word_length": _summarize_numeric(q_word_lens),
        "questions_per_title": _summarize_numeric(q_per_title),
    }
    return records, stats


def _split_train_tuning_groups(
    eligible_records: List[Dict[str, Any]],
    tuning_fraction: float,
    seed: int,
) -> Tuple[Set[int], Dict[str, Any]]:
    """Group eligible train records by (title, norm_ctx) union-find and split ~10% to tuning."""
    n = len(eligible_records)
    uf = _UnionFind(n)
    title_first: Dict[str, int] = {}
    ctx_first: Dict[str, int] = {}

    for i, rec in enumerate(eligible_records):
        t = rec["title"]
        c = rec["norm_ctx"]
        if t in title_first:
            uf.union(i, title_first[t])
        else:
            title_first[t] = i
        if c in ctx_first:
            uf.union(i, ctx_first[c])
        else:
            ctx_first[c] = i

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    group_list = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(group_list)

    # Stratify groups into two buckets by unanswerable ratio so train & tuning stay balanced
    overall_unans = sum(1 for r in eligible_records if not r["is_answerable"]) / max(1, n)
    low_unans_groups: List[List[int]] = []
    high_unans_groups: List[List[int]] = []
    for grp in group_list:
        grp_unans = sum(1 for idx in grp if not eligible_records[idx]["is_answerable"]) / len(grp)
        if grp_unans >= overall_unans:
            high_unans_groups.append(grp)
        else:
            low_unans_groups.append(grp)

    tuning_indices: Set[int] = set()
    target_total = round(n * tuning_fraction)
    high_target = round(
        sum(len(g) for g in high_unans_groups) * tuning_fraction
    )
    low_target = max(0, target_total - high_target)

    def _pick_from_bucket(bucket: List[List[int]], bucket_target: int) -> int:
        picked = 0
        for grp in bucket:
            if picked >= bucket_target:
                break
            # Stop if adding this group overshoots worse than skipping
            if picked > 0 and abs((picked + len(grp)) - bucket_target) > abs(picked - bucket_target):
                continue
            for idx in grp:
                tuning_indices.add(idx)
            picked += len(grp)
        return picked

    picked_high = _pick_from_bucket(high_unans_groups, high_target)
    picked_low = _pick_from_bucket(low_unans_groups, low_target)

    # Check if we still need groups to approach target_total
    if len(tuning_indices) < int(target_total * 0.9):
        for grp in group_list:
            if len(tuning_indices) >= target_total:
                break
            if grp[0] not in tuning_indices:
                for idx in grp:
                    tuning_indices.add(idx)

    split_info = {
        "num_connected_groups": len(group_list),
        "target_tuning_fraction": tuning_fraction,
        "picked_high_unans_rows": picked_high,
        "picked_low_unans_rows": picked_low,
    }
    return tuning_indices, split_info


def _apply_deterministic_subset(
    records: List[Dict[str, Any]],
    role: str,
    max_rows: Optional[int],
    seed: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Deterministically keep up to max_rows in a role, preserving title groups when possible."""
    role_recs = [r for r in records if r["role"] == role]
    if max_rows is None or len(role_recs) <= max_rows:
        return role_recs, 0

    by_title: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in role_recs:
        by_title[r["title"]].append(r)

    titles = sorted(by_title.keys())
    rng = random.Random(seed + hash(role) % 10000)
    rng.shuffle(titles)

    kept_ids: Set[str] = set()
    for t in titles:
        if len(kept_ids) >= max_rows:
            break
        rows_for_title = by_title[t]
        remaining = max_rows - len(kept_ids)
        if len(rows_for_title) <= remaining:
            for r in rows_for_title:
                kept_ids.add(r["example_id"])
        else:
            # Deterministic slice within the title to hit exact max_rows without breaking single-title smoke runs
            sub = list(rows_for_title)
            rng.shuffle(sub)
            for r in sub[:remaining]:
                kept_ids.add(r["example_id"])

    excluded = 0
    kept_recs: List[Dict[str, Any]] = []
    for r in role_recs:
        if r["example_id"] in kept_ids:
            kept_recs.append(r)
        else:
            r["role"] = "excluded"
            r["reason"] = f"subset_excluded_{role}"
            excluded += 1
    return kept_recs, excluded


def run_prepare(
    output_dir: Path,
    seed: int = 42,
    tuning_fraction: float = 0.10,
    max_train_rows: Optional[int] = None,
    max_tuning_rows: Optional[int] = None,
    max_eval_rows: Optional[int] = None,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> Dict[str, Any]:
    """Execute full data contract verification, audit, leakage filtering, and split assignment."""
    set_seed(seed)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "splits")

    ds = datasets.load_from_disk(str(dataset_dir))
    contract = _verify_dataset_contract(dataset_dir, ds)

    seen_ids_global: Set[str] = set()
    train_records, train_raw_stats = _audit_split_rows("train", ds["train"], seen_ids_global)
    val_records, val_raw_stats = _audit_split_rows("validation", ds["validation"], seen_ids_global)

    # Check title and normalized-context overlap between raw train and validation
    train_titles = {r["title"] for r in train_records if r["is_valid"]}
    val_titles = {r["title"] for r in val_records if r["is_valid"]}
    overlapping_titles = sorted(train_titles & val_titles)

    train_ctxs = {r["norm_ctx"] for r in train_records if r["is_valid"]}
    val_ctxs = {r["norm_ctx"] for r in val_records if r["is_valid"]}
    overlapping_ctxs = train_ctxs & val_ctxs

    # Assign eval role for valid validation rows
    for r in val_records:
        if r["is_valid"]:
            r["role"] = "eval"
        else:
            r["role"] = "excluded"

    # Remove any train records whose normalized context overlaps with eval (and entire connected title/ctx group)
    valid_train_indices = [i for i, r in enumerate(train_records) if r["is_valid"]]
    overlap_excluded_count = 0
    eligible_train_records: List[Dict[str, Any]] = []

    if overlapping_ctxs:
        # Build union-find over valid train rows so any group touching an overlapping context is excluded together
        uf_leak = _UnionFind(len(valid_train_indices))
        t_first: Dict[str, int] = {}
        c_first: Dict[str, int] = {}
        for local_i, global_i in enumerate(valid_train_indices):
            rec = train_records[global_i]
            if rec["title"] in t_first:
                uf_leak.union(local_i, t_first[rec["title"]])
            else:
                t_first[rec["title"]] = local_i
            if rec["norm_ctx"] in c_first:
                uf_leak.union(local_i, c_first[rec["norm_ctx"]])
            else:
                c_first[rec["norm_ctx"]] = local_i

        bad_roots: Set[int] = set()
        for local_i, global_i in enumerate(valid_train_indices):
            if train_records[global_i]["norm_ctx"] in overlapping_ctxs:
                bad_roots.add(uf_leak.find(local_i))

        for local_i, global_i in enumerate(valid_train_indices):
            rec = train_records[global_i]
            if uf_leak.find(local_i) in bad_roots:
                rec["role"] = "excluded"
                rec["reason"] = "context_overlap_with_eval"
                overlap_excluded_count += 1
            else:
                eligible_train_records.append(rec)
    else:
        for global_i in valid_train_indices:
            eligible_train_records.append(train_records[global_i])

    for r in train_records:
        if not r["is_valid"]:
            r["role"] = "excluded"

    tuning_local_indices, group_split_info = _split_train_tuning_groups(
        eligible_train_records, tuning_fraction=tuning_fraction, seed=seed
    )

    for local_i, rec in enumerate(eligible_train_records):
        rec["role"] = "tuning" if local_i in tuning_local_indices else "train"

    all_records = train_records + val_records

    # Optional deterministic subsetting (used for smoke runs or constrained budgets)
    subset_counts = {
        "train": _apply_deterministic_subset(all_records, "train", max_train_rows, seed)[1],
        "tuning": _apply_deterministic_subset(all_records, "tuning", max_tuning_rows, seed)[1],
        "eval": _apply_deterministic_subset(all_records, "eval", max_eval_rows, seed)[1],
    }

    # Verify zero leakage across final active roles (train, tuning, eval)
    role_ctxs: Dict[str, Set[str]] = defaultdict(set)
    role_titles: Dict[str, Set[str]] = defaultdict(set)
    role_stats: Dict[str, Dict[str, Any]] = {}

    for role_name in ("train", "tuning", "eval"):
        role_rows = [r for r in all_records if r["role"] == role_name]
        for r in role_rows:
            role_ctxs[role_name].add(r["norm_ctx"])
            role_titles[role_name].add(r["title"])
        ans_cnt = sum(1 for r in role_rows if r["is_answerable"])
        unans_cnt = len(role_rows) - ans_cnt
        ctx_chars = [r["ctx_char_len"] for r in role_rows]
        ctx_words = [r["ctx_word_len"] for r in role_rows]
        role_stats[role_name] = {
            "total": len(role_rows),
            "answerable": ans_cnt,
            "unanswerable": unans_cnt,
            "answerable_ratio": round(ans_cnt / max(1, len(role_rows)), 6),
            "unanswerable_ratio": round(unans_cnt / max(1, len(role_rows)), 6),
            "unique_titles": len(role_titles[role_name]),
            "unique_normalized_contexts": len(role_ctxs[role_name]),
            "context_char_length": _summarize_numeric(ctx_chars),
            "context_word_length": _summarize_numeric(ctx_words),
            "context_char_histogram": _histogram_bins(
                ctx_chars, [0, 300, 600, 900, 1200, 1500, 2000, 3000]
            ),
        }

    leakage_checks = {
        "train_tuning_context_overlap": len(role_ctxs["train"] & role_ctxs["tuning"]),
        "train_eval_context_overlap": len(role_ctxs["train"] & role_ctxs["eval"]),
        "tuning_eval_context_overlap": len(role_ctxs["tuning"] & role_ctxs["eval"]),
        "train_tuning_title_overlap": len(role_titles["train"] & role_titles["tuning"]),
        "train_eval_title_overlap": len(role_titles["train"] & role_titles["eval"]),
        "tuning_eval_title_overlap": len(role_titles["tuning"] & role_titles["eval"]),
    }

    if (
        leakage_checks["train_tuning_context_overlap"] != 0
        or leakage_checks["train_eval_context_overlap"] != 0
        or leakage_checks["tuning_eval_context_overlap"] != 0
        or leakage_checks["train_tuning_title_overlap"] != 0
    ):
        raise RuntimeError(f"Split leakage check failed: {leakage_checks}")

    # Write assignments.jsonl without heavy norm_ctx string
    assignment_rows = []
    for r in all_records:
        row_out = {
            "source_split": r["source_split"],
            "row_index": r["row_index"],
            "example_id": r["example_id"],
            "title": r["title"],
            "is_answerable": r["is_answerable"],
            "role": r["role"],
        }
        if r["reason"] is not None:
            row_out["reason"] = r["reason"]
        assignment_rows.append(row_out)

    assignments_path = output_dir / "splits" / "assignments.jsonl"
    write_jsonl(assignments_path, assignment_rows)

    split_meta = {
        "seed": seed,
        "tuning_fraction_target": tuning_fraction,
        "is_subset": any(x is not None for x in (max_train_rows, max_tuning_rows, max_eval_rows)),
        "subset_limits": {
            "max_train_rows": max_train_rows,
            "max_tuning_rows": max_tuning_rows,
            "max_eval_rows": max_eval_rows,
        },
        "subset_excluded_counts": subset_counts,
        "assignments_file": str(assignments_path.relative_to(output_dir)),
        "role_counts": {k: v["total"] for k, v in role_stats.items()},
    }
    write_json(output_dir / "splits" / "split_meta.json", split_meta)

    excluded_reason_counts = Counter(
        r["reason"] for r in all_records if r["role"] == "excluded" and r["reason"]
    )

    audit_report = {
        "dataset_contract": contract,
        "seed": seed,
        "filtering_rules": [
            "Exclude rows with duplicate ID, empty question/context, mismatched answer list lengths, or out-of-bounds/mismatched answer character offsets.",
            "Identify normalized context overlaps between official train and official validation (eval), and exclude any train connected (title, normalized_context) group touching an overlapping context.",
            "Merge train rows sharing either title or normalized context via Union-Find before carving out ~10% grouped tuning split.",
        ],
        "raw_split_audit": {
            "train": train_raw_stats,
            "validation": val_raw_stats,
        },
        "cross_split_raw_overlap": {
            "overlapping_titles_count": len(overlapping_titles),
            "overlapping_titles_sample": overlapping_titles[:10],
            "overlapping_normalized_contexts_count": len(overlapping_ctxs),
            "excluded_from_train_due_to_eval_overlap": overlap_excluded_count,
        },
        "grouped_split_info": group_split_info,
        "excluded_reasons": dict(excluded_reason_counts),
        "final_roles": role_stats,
        "post_split_leakage_checks": leakage_checks,
        "subset_config": split_meta,
    }
    write_json(output_dir / "data_audit.json", audit_report)
    return audit_report
