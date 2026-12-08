"""Standalone inference module loading saved QA artifacts and validating inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from .features import apply_abstention_threshold, decode_example_predictions, encode_qa_examples
from .modeling import predict_logits
from .utils import ensure_dir, read_json, write_jsonl


class QAPredictor:
    """Reusable extractive QA + abstention predictor backed by saved artifacts."""

    def __init__(self, model_dir: Path, device: Optional[str] = None) -> None:
        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "qa_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Missing saved QA config at {cfg_path}. Run `train` before `predict`."
            )
        self.config: Dict[str, Any] = read_json(cfg_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_dir)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

        self.max_length = int(self.config["max_length"])
        self.doc_stride = int(self.config["doc_stride"])
        self.max_answer_length = int(self.config["max_answer_length"])
        self.n_best_size = int(self.config["n_best_size"])
        self.threshold = float(self.config["threshold"])
        self.pad_token_id = (
            self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        )

    @staticmethod
    def validate_record(record: Any, line_no: Optional[int] = None) -> Dict[str, str]:
        """Validate a single QA input dictionary and return normalized fields."""
        prefix = f"Line {line_no}: " if line_no is not None else ""
        if not isinstance(record, dict):
            raise ValueError(f"{prefix}Expected JSON object, got {type(record).__name__}.")
        if "question" not in record or "context" not in record:
            missing = [k for k in ("question", "context") if k not in record]
            raise ValueError(f"{prefix}Missing required field(s): {', '.join(missing)}.")
        q = record["question"]
        c = record["context"]
        if not isinstance(q, str) or not isinstance(c, str):
            raise ValueError(f"{prefix}'question' and 'context' must both be strings.")
        if not q.strip():
            raise ValueError(f"{prefix}'question' must not be empty or whitespace-only.")
        if not c.strip():
            raise ValueError(f"{prefix}'context' must not be empty or whitespace-only.")
        out: Dict[str, str] = {"question": q, "context": c}
        if "id" in record and record["id"] is not None:
            out["id"] = str(record["id"])
        return out

    def predict_batch(
        self,
        items: List[Dict[str, Any]],
        batch_size: int = 16,
        threshold_override: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Predict answer spans and abstention decisions for a batch of validated inputs."""
        if not items:
            raise ValueError("Input batch is empty; provide at least one question-context pair.")

        examples: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            validated = self.validate_record(item, line_no=idx + 1)
            ex_id = validated.get("id", f"infer-{idx}")
            examples.append(
                {
                    "example_id": ex_id,
                    "question": validated["question"],
                    "context": validated["context"],
                }
            )

        features, _ = encode_qa_examples(
            examples,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            doc_stride=self.doc_stride,
            is_training=False,
        )
        s_logits, e_logits = predict_logits(
            self.model,
            features,
            pad_token_id=self.pad_token_id,
            device=self.device,
            batch_size=batch_size,
            use_amp=(self.device.type == "cuda"),
        )
        decoded = decode_example_predictions(
            examples,
            features,
            s_logits,
            e_logits,
            n_best_size=self.n_best_size,
            max_answer_length=self.max_answer_length,
        )
        thr = self.threshold if threshold_override is None else float(threshold_override)
        preds = apply_abstention_threshold(decoded, threshold=thr)

        outputs: List[Dict[str, Any]] = []
        for idx, (ex, pred) in enumerate(zip(examples, preds)):
            ctx = ex["context"]
            no_ans = bool(pred["no_answer"])
            ans = "" if no_ans else str(pred["predicted_answer"])
            start = None if no_ans else int(pred["start"])
            end = None if no_ans else int(pred["end"])

            if not no_ans:
                if start is None or end is None or ctx[start:end] != ans:
                    raise RuntimeError(
                        f"Span integrity assertion failed for item {idx}: "
                        f"context[{start}:{end}] != {ans!r}"
                    )

            row: Dict[str, Any] = {
                "id": items[idx].get("id", ex["example_id"]),
                "question": ex["question"],
                "answer": ans,
                "no_answer": no_ans,
                "start": start,
                "end": end,
                "score_diff": pred["score_diff"],
                "min_null_score": pred["min_null_score"],
                "best_span_score": pred["best_span_score"],
                "threshold_used": thr,
                "num_windows": pred["num_windows"],
            }
            outputs.append(row)
        return outputs


def load_and_validate_jsonl(input_path: Path) -> List[Dict[str, Any]]:
    """Load JSONL input file and validate every line with explicit line numbers."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    raw_text = input_path.read_text(encoding="utf-8-sig")
    if not raw_text.strip():
        raise ValueError(f"Input file '{input_path}' is empty.")

    records: List[Dict[str, Any]] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            raise ValueError(f"Line {line_no}: Blank line is not allowed in strict JSONL input.")
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: Invalid JSON ({exc.msg}).") from exc
        QAPredictor.validate_record(obj, line_no=line_no)
        records.append(obj)

    if not records:
        raise ValueError(f"Input file '{input_path}' produced zero valid records.")
    return records


def run_predict(
    output_dir: Path,
    input_path: Path,
    output_path: Path,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """Load saved selected model, validate JSONL input, run inference, and write JSONL output."""
    records = load_and_validate_jsonl(input_path)
    predictor = QAPredictor(model_dir=output_dir / "models" / "selected")
    predictions = predictor.predict_batch(records, batch_size=batch_size)
    ensure_dir(output_path.parent)
    write_jsonl(output_path, predictions)
    return predictions
