"""Main CLI entry point for Extractive Question Answering with Abstention."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from src.squad_qa.evaluate import run_evaluate
from src.squad_qa.modeling import DEFAULT_CANDIDATES, run_train
from src.squad_qa.predict import run_predict
from src.squad_qa.prepare import run_prepare
from src.squad_qa.utils import DEFAULT_DATASET_DIR, resolve_project_path


SMOKE_LIMITS = {
    "max_train_rows": 240,
    "max_tuning_rows": 80,
    "max_eval_rows": 80,
}


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--output-dir",
        default=argparse.SUPPRESS,
        help="Output artifact directory (relative to project root unless absolute). Default: outputs",
    )

    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Extractive Question Answering with Abstention (SQuAD v2) CLI",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Output artifact directory (relative to project root unless absolute). Default: outputs",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = subparsers.add_parser(
        "prepare",
        parents=[common],
        help="Verify dataset contract, audit data & leakage, and freeze grouped splits.",
    )
    p_prep.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_prep.add_argument(
        "--tuning-fraction",
        type=float,
        default=0.10,
        help="Target fraction of eligible train rows to assign to tuning (default: 0.10).",
    )
    p_prep.add_argument(
        "--smoke",
        action="store_true",
        help=(
            f"Use deterministic smoke subset ({SMOKE_LIMITS['max_train_rows']} train, "
            f"{SMOKE_LIMITS['max_tuning_rows']} tuning, {SMOKE_LIMITS['max_eval_rows']} eval)."
        ),
    )
    p_prep.add_argument("--max-train-rows", type=int, default=None, help="Optional train row cap.")
    p_prep.add_argument("--max-tuning-rows", type=int, default=None, help="Optional tuning row cap.")
    p_prep.add_argument("--max-eval-rows", type=int, default=None, help="Optional eval row cap.")

    # train
    p_train = subparsers.add_parser(
        "train",
        parents=[common],
        help="Run always-abstain baseline, train QA encoders, tune abstention threshold, and select model.",
    )
    p_train.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_train.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast 1-epoch smoke training with electra_small_smoke.",
    )
    p_train.add_argument("--max-length", type=int, default=384, help="Max token sequence length.")
    p_train.add_argument("--doc-stride", type=int, default=128, help="Sliding window stride.")
    p_train.add_argument(
        "--max-answer-length", type=int, default=30, help="Max predicted answer tokens."
    )
    p_train.add_argument("--n-best-size", type=int, default=20, help="Top logits considered per window.")
    p_train.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated candidate keys from [electra_small, distilbert_base].",
    )
    p_train.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")

    # evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        parents=[common],
        help="Evaluate baseline and locked selected model on frozen eval split.",
    )
    p_eval.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size.")

    # predict
    p_pred = subparsers.add_parser(
        "predict",
        parents=[common],
        help="Run inference on JSONL input using saved selected model and locked threshold.",
    )
    p_pred.add_argument("--input", required=True, help="Path to input JSONL file.")
    p_pred.add_argument("--output", required=True, help="Path to output JSONL file.")
    p_pred.add_argument("--batch-size", type=int, default=16, help="Inference batch size.")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    output_dir = resolve_project_path(args.output_dir)

    if args.command == "prepare":
        max_tr = SMOKE_LIMITS["max_train_rows"] if args.smoke else args.max_train_rows
        max_tu = SMOKE_LIMITS["max_tuning_rows"] if args.smoke else args.max_tuning_rows
        max_ev = SMOKE_LIMITS["max_eval_rows"] if args.smoke else args.max_eval_rows
        audit = run_prepare(
            output_dir=output_dir,
            seed=args.seed,
            tuning_fraction=args.tuning_fraction,
            max_train_rows=max_tr,
            max_tuning_rows=max_tu,
            max_eval_rows=max_ev,
            dataset_dir=DEFAULT_DATASET_DIR,
        )
        print(
            json.dumps(
                {
                    "status": "prepare_complete",
                    "output_dir": str(output_dir),
                    "final_roles": {
                        k: {
                            "total": v["total"],
                            "answerable": v["answerable"],
                            "unanswerable": v["unanswerable"],
                            "unanswerable_ratio": v["unanswerable_ratio"],
                        }
                        for k, v in audit["final_roles"].items()
                    },
                    "leakage_checks": audit["post_split_leakage_checks"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        candidates: Optional[List[Dict[str, Any]]] = None
        if args.models:
            requested = {m.strip() for m in args.models.split(",") if m.strip()}
            candidates = [dict(c) for c in DEFAULT_CANDIDATES if c["name"] in requested]
            if not candidates:
                raise ValueError(
                    f"No matching candidates for --models={args.models}. "
                    f"Available: {[c['name'] for c in DEFAULT_CANDIDATES]}"
                )
        if args.epochs is not None:
            base = candidates or [dict(c) for c in DEFAULT_CANDIDATES]
            for c in base:
                c["epochs"] = args.epochs
            candidates = base

        summary = run_train(
            output_dir=output_dir,
            seed=args.seed,
            candidates=candidates,
            max_length=args.max_length,
            doc_stride=args.doc_stride,
            max_answer_length=args.max_answer_length,
            n_best_size=args.n_best_size,
            smoke=args.smoke,
            dataset_dir=DEFAULT_DATASET_DIR,
        )
        print(json.dumps({"status": "train_complete", **summary}, indent=2))
        return 0

    if args.command == "evaluate":
        final_metrics = run_evaluate(
            output_dir=output_dir,
            batch_size=args.batch_size,
            dataset_dir=DEFAULT_DATASET_DIR,
        )
        print(
            json.dumps(
                {
                    "status": "evaluate_complete",
                    "selected_model": final_metrics["selected_model_name"],
                    "locked_threshold": final_metrics["locked_threshold"],
                    "models": final_metrics["models"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict":
        try:
            preds = run_predict(
                output_dir=output_dir,
                input_path=resolve_project_path(args.input),
                output_path=resolve_project_path(args.output),
                batch_size=args.batch_size,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Input validation error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "predict_complete",
                    "num_predictions": len(preds),
                    "output_file": str(resolve_project_path(args.output)),
                },
                indent=2,
            )
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
