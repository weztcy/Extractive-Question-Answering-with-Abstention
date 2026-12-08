"""Shared utilities, deterministic seeding, I/O helpers, and SQuAD v2 metrics."""

from __future__ import annotations

import json
import os
import platform
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"

WHITESPACE_RE = re.compile(r"\s+")
ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def resolve_project_path(path_like: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    p = Path(path_like)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def ensure_dir(path: Path) -> Path:
    """Create directory if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (if available)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_environment_info() -> Dict[str, Any]:
    """Collect actual Python, OS, RAM, disk, and compute device metadata."""
    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        info["torch_version"] = torch.__version__
        info["cuda_available"] = cuda_available
        if cuda_available:
            info["device"] = "cuda"
            info["cuda_version"] = torch.version.cuda
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        else:
            info["device"] = "cpu"
    except ImportError:
        info["device"] = "cpu"
    return info


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Write data as formatted UTF-8 JSON."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    """Write an iterable of dicts to a UTF-8 JSONL file and return row count."""
    ensure_dir(path.parent)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def normalize_audit_text(text: str) -> str:
    """Normalize text solely for duplicate/overlap audit keys without altering offsets."""
    return WHITESPACE_RE.sub(" ", text.strip().lower())


def normalize_squad_answer(text: str) -> str:
    """Official SQuAD v2 answer normalization: lowercase, remove punct, articles, extra space."""
    if not text:
        return ""
    lowered = text.lower()
    no_punct = lowered.translate(PUNCT_TABLE)
    no_articles = ARTICLES_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Compute SQuAD v2 Exact Match between a single prediction and ground truth."""
    return float(normalize_squad_answer(prediction) == normalize_squad_answer(ground_truth))


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute SQuAD v2 Token F1 between a single prediction and ground truth."""
    pred_tokens = normalize_squad_answer(prediction).split()
    gold_tokens = normalize_squad_answer(ground_truth).split()

    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def score_example(prediction: str, references: List[str]) -> Tuple[float, float]:
    """Compute max EM and max Token F1 against all valid references (or empty string if none)."""
    gold_list = references if references else [""]
    best_em = max(compute_exact_match(prediction, g) for g in gold_list)
    best_f1 = max(compute_token_f1(prediction, g) for g in gold_list)
    return best_em, best_f1


def compute_squad_v2_metrics(
    predictions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate SQuAD v2 EM, Token F1, group breakdowns, and abstention metrics.

    Each item in `predictions` expects:
      - `is_answerable`: bool
      - `references`: List[str]
      - `predicted_answer`: str
      - `no_answer`: bool
    """
    n_total = len(predictions)
    if n_total == 0:
        raise ValueError("Cannot compute metrics on an empty prediction list.")

    ems: List[float] = []
    f1s: List[float] = []
    ans_ems: List[float] = []
    ans_f1s: List[float] = []
    unans_ems: List[float] = []
    unans_f1s: List[float] = []

    tp_no_ans = 0  # gold unanswerable, pred no_answer
    fp_no_ans = 0  # gold answerable, pred no_answer (false abstention)
    fn_no_ans = 0  # gold unanswerable, pred answer (false answer)
    tn_no_ans = 0  # gold answerable, pred answer

    for item in predictions:
        is_ans = bool(item["is_answerable"])
        pred_no_ans = bool(item["no_answer"])
        pred_text = "" if pred_no_ans else str(item["predicted_answer"])
        refs = list(item["references"]) if is_ans else [""]

        em, f1 = score_example(pred_text, refs)
        ems.append(em)
        f1s.append(f1)

        if is_ans:
            ans_ems.append(em)
            ans_f1s.append(f1)
            if pred_no_ans:
                fp_no_ans += 1
            else:
                tn_no_ans += 1
        else:
            unans_ems.append(em)
            unans_f1s.append(f1)
            if pred_no_ans:
                tp_no_ans += 1
            else:
                fn_no_ans += 1

    def _mean(vals: List[float]) -> Optional[float]:
        return round(100.0 * float(np.mean(vals)), 4) if vals else None

    pred_no_ans_total = tp_no_ans + fp_no_ans
    gold_no_ans_total = tp_no_ans + fn_no_ans

    abstain_precision = (
        round(100.0 * tp_no_ans / pred_no_ans_total, 4) if pred_no_ans_total > 0 else None
    )
    abstain_recall = (
        round(100.0 * tp_no_ans / gold_no_ans_total, 4) if gold_no_ans_total > 0 else None
    )
    if abstain_precision is not None and abstain_recall is not None and (abstain_precision + abstain_recall) > 0:
        abstain_f1 = round(
            2.0 * abstain_precision * abstain_recall / (abstain_precision + abstain_recall),
            4,
        )
    else:
        abstain_f1 = 0.0 if (abstain_precision is not None and abstain_recall is not None) else None

    return {
        "count_total": n_total,
        "count_answerable": len(ans_ems),
        "count_unanswerable": len(unans_ems),
        "exact_match": _mean(ems),
        "f1": _mean(f1s),
        "has_ans_exact_match": _mean(ans_ems),
        "has_ans_f1": _mean(ans_f1s),
        "no_ans_exact_match": _mean(unans_ems),
        "no_ans_f1": _mean(unans_f1s),
        "abstention": {
            "true_positives_no_answer": tp_no_ans,
            "false_abstentions": fp_no_ans,
            "false_answers_on_unanswerable": fn_no_ans,
            "true_negatives_answered": tn_no_ans,
            "precision": abstain_precision,
            "recall": abstain_recall,
            "f1": abstain_f1,
        },
    }
