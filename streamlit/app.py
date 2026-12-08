"""Streamlit dashboard for Extractive Question Answering with Abstention (SQuAD v2)."""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from squad_qa.predict import QAPredictor  # noqa: E402


st.set_page_config(
    page_title="Extractive QA with Abstention (SQuAD v2)",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _artifact_path(*parts: str) -> Path:
    """Resolve an artifact path from project root, falling back to outputs/ if present."""
    direct = PROJECT_ROOT.joinpath(*parts)
    if direct.exists():
        return direct
    legacy = PROJECT_ROOT.joinpath("outputs", *parts)
    if legacy.exists():
        return legacy
    return direct


@st.cache_resource(show_spinner="Loading fine-tuned ELECTRA QA model...")
def get_predictor() -> QAPredictor:
    model_dir = _artifact_path("models", "selected")
    if not model_dir.exists():
        raise FileNotFoundError(f"Saved QA model directory not found: {model_dir}")
    return QAPredictor(model_dir=model_dir)


@st.cache_data(show_spinner=False)
def load_json_artifact(rel_parts: tuple[str, ...]) -> Any:
    path = _artifact_path(*rel_parts)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_experiments_df() -> pd.DataFrame:
    path = _artifact_path("training", "experiments.csv")
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _dark_figure_path(filename: str) -> Path:
    """Resolve dark-theme figure in streamlit/figures_dark/, falling back to figures/."""
    dark_path = Path(__file__).resolve().parent / "figures_dark" / filename
    if dark_path.exists():
        return dark_path
    return _artifact_path("figures", filename)


@st.cache_data(show_spinner=False)
def load_presets() -> dict[str, dict[str, str]]:
    path = _artifact_path("examples", "inference.jsonl")
    presets: dict[str, dict[str, str]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            label = f"{obj.get('id', 'example')}: {obj.get('question', '')}"
            presets[label] = {
                "id": str(obj.get("id", "")),
                "question": str(obj.get("question", "")),
                "context": str(obj.get("context", "")),
            }
    if not presets:
        presets["ex-answerable-1: Where is the library?"] = {
            "id": "ex-answerable-1",
            "question": "Where is the library?",
            "context": "The library is on King Street.",
        }
    return presets


@st.cache_data(show_spinner=False)
def run_cached_qa(question: str, context: str, threshold: float) -> dict[str, Any]:
    predictor = get_predictor()
    return predictor.predict_batch(
        [{"id": "live-query", "question": question, "context": context}],
        batch_size=1,
        threshold_override=threshold,
    )[0]


def _render_highlighted_context(context: str, start: int | None, end: int | None) -> str:
    if start is None or end is None:
        return html.escape(context)
    prefix = html.escape(context[:start])
    span = html.escape(context[start:end])
    suffix = html.escape(context[end:])
    return (
        f"{prefix}"
        f"<span style='background-color:#0ea5e9;color:#ffffff;padding:2px 6px;"
        f"border-radius:4px;font-weight:600;'>{span}</span>"
        f"{suffix}"
    )


def page_inference() -> None:
    st.title("Extractive Question Answering with Abstention")
    st.caption(
        "Enter an English question and context passage. The saved encoder predicts either "
        "an exact substring span `[start, end)` or abstains (`no_answer = true`) when the "
        "context does not support an answer."
    )

    predictor = get_predictor()
    locked_thr = float(predictor.threshold)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Model", str(predictor.config.get("model_name", "electra_small")))
    m2.metric("Locked Threshold", f"{locked_thr:.4f}")
    m3.metric("Window / Stride", f"{predictor.max_length} / {predictor.doc_stride}")
    m4.metric("Device", predictor.device.type.upper())

    presets = load_presets()
    preset_labels = list(presets.keys())
    if "qa_question" not in st.session_state:
        first = presets[preset_labels[0]]
        st.session_state["qa_question"] = first["question"]
        st.session_state["qa_context"] = first["context"]

    selected_preset = st.selectbox("Load Preset Example", options=preset_labels, index=0)
    if st.button("Apply Preset"):
        chosen = presets[selected_preset]
        st.session_state["qa_question"] = chosen["question"]
        st.session_state["qa_context"] = chosen["context"]

    with st.container(border=True):
        question = st.text_input("Question", key="qa_question")
        context = st.text_area("Context Passage", key="qa_context", height=130)
        use_custom_thr = st.checkbox(
            "Preview custom abstention threshold (default uses locked tuning threshold)",
            value=False,
        )
        custom_thr = st.slider(
            "Abstention Threshold (`score_diff > threshold` → abstain)",
            min_value=-20.0,
            max_value=20.0,
            value=round(locked_thr, 2),
            step=0.05,
            disabled=not use_custom_thr,
        )
        clicked = st.button("Run Inference", type="primary")

    applied_thr = float(custom_thr) if use_custom_thr else locked_thr

    if not question.strip() or not context.strip():
        if clicked:
            st.error("Validation Error: Both 'Question' and 'Context Passage' must be non-empty.")
        else:
            st.info("Enter a question and context passage above, then click **Run Inference**.")
        return

    try:
        res = run_cached_qa(question, context, applied_thr)
    except Exception as exc:
        st.error(f"Inference error: {exc}")
        return

    st.subheader("Prediction Result")
    if res["no_answer"]:
        st.markdown(
            "<span style='background-color:#9a3412;color:#ffedd5;padding:4px 10px;"
            "border-radius:999px;font-size:0.78rem;font-weight:700;'>"
            "ABSTAINED (NO ANSWER)</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span style='background-color:#065f46;color:#d1fae5;padding:4px 10px;"
            "border-radius:999px;font-size:0.78rem;font-weight:700;'>"
            "ANSWER EXTRACTED</span>",
            unsafe_allow_html=True,
        )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Answer", res["answer"] if not res["no_answer"] else '"" (Abstained)')
    r2.metric("no_answer", str(res["no_answer"]))
    offsets_str = f"[{res['start']}, {res['end']})" if not res["no_answer"] else "null"
    r3.metric("Offsets [start, end)", offsets_str)
    r4.metric("Sliding Windows", str(res["num_windows"]))

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("min_null_score", f"{float(res['min_null_score']):.4f}")
    s2.metric("best_span_score", f"{float(res['best_span_score']):.4f}")
    s3.metric("score_diff (null - span)", f"{float(res['score_diff']):.4f}")
    s4.metric("Threshold Applied", f"{float(res['threshold_used']):.4f}")

    st.markdown("**Context Span Visualization**")
    if res["no_answer"]:
        st.info(
            f"Model abstained because `score_diff` ({res['score_diff']:.4f}) > "
            f"threshold ({res['threshold_used']:.4f})."
        )
    else:
        highlighted = _render_highlighted_context(context, res["start"], res["end"])
        st.markdown(
            f"<div style='background-color:rgba(30, 58, 138, 0.25);border:1px solid rgba(59,130,246,0.35);"
            f"border-radius:8px;padding:14px 16px;line-height:1.6;'>{highlighted}</div>",
            unsafe_allow_html=True,
        )

    st.markdown("**JSON Output Contract**")
    st.json(
        {
            "answer": res["answer"],
            "no_answer": res["no_answer"],
            "start": res["start"],
            "end": res["end"],
        }
    )


def page_evaluation() -> None:
    st.title("Evaluation & Abstention Threshold Calibration")
    st.caption("Separation of grouped tuning calibration from frozen official evaluation results.")

    final_metrics = load_json_artifact(("metrics", "final.json")) or {}
    experiments_df = load_experiments_df()
    selection = load_json_artifact(("training", "selection.json")) or {}

    models_m = final_metrics.get("models", {})
    base_m = models_m.get("always_abstain", {})
    sel_m = models_m.get("electra_small", {})
    deltas = final_metrics.get("selected_vs_baseline_delta", {})
    thr = float(final_metrics.get("locked_threshold", 0.545899))

    st.subheader(
        f"Final Evaluation Split (`eval`, n = {final_metrics.get('num_eval_examples', 11873):,})"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Overall Exact Match",
        f"{sel_m.get('exact_match', 0.0):.2f}%",
        f"{deltas.get('exact_match', 0.0):+.2f} pp vs baseline",
    )
    c2.metric(
        "Overall Token F1",
        f"{sel_m.get('f1', 0.0):.2f}%",
        f"{deltas.get('f1', 0.0):+.2f} pp vs baseline",
    )
    c3.metric(
        "Answerable F1",
        f"{sel_m.get('has_ans_f1', 0.0):.2f}%",
        f"{deltas.get('has_ans_f1', 0.0):+.2f} pp vs baseline",
    )
    c4.metric(
        "Unanswerable EM / F1",
        f"{sel_m.get('no_ans_f1', 0.0):.2f}%",
        f"{deltas.get('no_ans_f1', 0.0):+.2f} pp vs baseline",
    )

    eval_rows = []
    for label, m_dict in (
        ("always_abstain (baseline)", base_m),
        (f"electra_small (thr={thr:.4f})", sel_m),
    ):
        abst = m_dict.get("abstention", {})
        eval_rows.append(
            {
                "Model": label,
                "EM (%)": f"{float(m_dict.get('exact_match', 0.0)):.2f}",
                "F1 (%)": f"{float(m_dict.get('f1', 0.0)):.2f}",
                "Has-Ans F1 (%)": f"{float(m_dict.get('has_ans_f1', 0.0)):.2f}",
                "No-Ans F1 (%)": f"{float(m_dict.get('no_ans_f1', 0.0)):.2f}",
                "Abstain Prec (%)": f"{float(abst.get('precision', 0.0)):.2f}",
                "Abstain Rec (%)": f"{float(abst.get('recall', 0.0)):.2f}",
                "False Abst.": int(abst.get("false_abstentions", 0)),
                "False Ans.": int(abst.get("false_answers_on_unanswerable", 0)),
            }
        )
    st.dataframe(pd.DataFrame(eval_rows), hide_index=True, use_container_width=True)

    st.image(
        str(_dark_figure_path("04_final_qa_metrics.png")),
        caption="Final QA Metrics Comparison (Official Eval Split)",
        use_container_width=True,
    )

    st.subheader("Tuning Calibration & Candidate Experiments")
    p3 = _dark_figure_path("03_validation_abstention_threshold.png")
    if p3.exists():
        st.image(
            str(p3),
            caption="Abstention Threshold Sweep on Grouped Tuning Split",
            use_container_width=True,
        )

    st.markdown("**Experiment Ledger (`experiments.csv`)**")
    if not experiments_df.empty:
        exp_rows = []
        for _, row in experiments_df.iterrows():
            thr_val = row.get("best_threshold")
            exp_rows.append(
                {
                    "Experiment": row.get("experiment_id", ""),
                    "Checkpoint": row.get("checkpoint", ""),
                    "Params": f"{int(row.get('parameters', 0)):,}",
                    "Epochs": int(row.get("epochs", 0)),
                    "Threshold": "n/a" if pd.isna(thr_val) else f"{float(thr_val):.4f}",
                    "Tuning EM (%)": f"{float(row.get('tuning_em', 0.0)):.2f}",
                    "Tuning F1 (%)": f"{float(row.get('tuning_f1', 0.0)):.2f}",
                    "Has-Ans F1 (%)": f"{float(row.get('tuning_has_ans_f1', 0.0)):.2f}",
                    "No-Ans F1 (%)": f"{float(row.get('tuning_no_ans_f1', 0.0)):.2f}",
                    "Time (s)": f"{float(row.get('duration_seconds', 0.0)):.1f}",
                    "Status": row.get("status", ""),
                }
            )
        st.table(pd.DataFrame(exp_rows), hide_index=True)

    st.info(
        f"Selection Decision: Selected `{selection.get('selected_model', 'electra_small')}` "
        f"(`{selection.get('selected_checkpoint', 'google/electra-small-discriminator')}`) "
        f"with locked threshold `{selection.get('selected_threshold', 0.545899)}`. "
        f"Criterion: {selection.get('selection_criterion', '')}"
    )


def page_audit() -> None:
    st.title("Data Audit, Leakage Checks & Error Inspection")
    st.caption(
        "Frozen split verification, context windowing statistics, and qualitative error samples."
    )

    audit = load_json_artifact(("data_audit.json",)) or {}
    err = load_json_artifact(("metrics", "error_analysis.json")) or {}

    st.subheader("Dataset Split Sizes & Leakage Verification")
    roles = audit.get("final_roles", {})
    role_rows = []
    for rname in ("train", "tuning", "eval"):
        r = roles.get(rname, {})
        if not r:
            continue
        role_rows.append(
            {
                "Role": rname,
                "Total Questions": r.get("total", 0),
                "Answerable": r.get("answerable", 0),
                "Unanswerable": r.get("unanswerable", 0),
                "Unanswerable Ratio": f"{100.0 * float(r.get('unanswerable_ratio', 0.0)):.2f}%",
                "Unique Titles": r.get("unique_titles", 0),
                "Unique Contexts": r.get("unique_normalized_contexts", 0),
                "Median Context Chars": int(round(r.get("context_char_length", {}).get("median", 0))),
            }
        )
    if role_rows:
        st.dataframe(pd.DataFrame(role_rows), hide_index=True, use_container_width=True)

    leak = audit.get("post_split_leakage_checks", {})
    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Train-Tuning Context Overlap", str(leak.get("train_tuning_context_overlap", 0)))
    l2.metric("Train-Eval Context Overlap", str(leak.get("train_eval_context_overlap", 0)))
    l3.metric("Tuning-Eval Context Overlap", str(leak.get("tuning_eval_context_overlap", 0)))
    l4.metric("Train-Tuning Title Overlap", str(leak.get("train_tuning_title_overlap", 0)))

    g1, g2 = st.columns(2)
    with g1:
        st.image(
            str(_dark_figure_path("01_answerability_by_split.png")),
            caption="Answerability by Frozen Split",
            use_container_width=True,
        )
    with g2:
        st.image(
            str(_dark_figure_path("02_context_lengths.png")),
            caption="Context Lengths & Sliding Windows",
            use_container_width=True,
        )

    st.subheader("Eval Error Inspection Summary")
    cnts = err.get("counts", {})
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Partial Span Errors", f"{cnts.get('partial_span_errors', 633):,}")
    e2.metric("False Answers (Unans)", f"{cnts.get('false_answers_on_unanswerable', 1778):,}")
    e3.metric("False Abstentions (Ans)", f"{cnts.get('false_abstentions', 824):,}")
    e4.metric("Multi-Window F1", f"{float(cnts.get('multi_window_f1', 75.7)):.1f}%")

    samples = err.get("samples", {})
    preferred_order = [
        "partial_spans",
        "false_answers_on_unanswerable",
        "false_abstentions",
        "multi_window_long_contexts",
        "success_answerable",
        "success_unanswerable",
    ]
    cat_options = [k for k in preferred_order if k in samples] + [
        k for k in samples.keys() if k not in preferred_order
    ]
    if cat_options:
        chosen_cat = st.selectbox("Inspect Qualitative Category", options=cat_options, index=0)
        items = samples.get(chosen_cat, [])
        trows = []
        for it in items:
            refs = it.get("references", [])
            uniq_refs = " | ".join(dict.fromkeys(str(x) for x in refs)) if refs else "<unanswerable>"
            pred_str = "<abstained>" if it.get("no_answer") else str(it.get("predicted_answer", ""))
            trows.append(
                {
                    "example_id": it.get("example_id", ""),
                    "title": it.get("title", ""),
                    "question": it.get("question", ""),
                    "unique_references": uniq_refs,
                    "predicted": pred_str,
                    "score_diff": f"{float(it.get('score_diff', 0.0)):.3f}",
                    "win": int(it.get("num_windows", 1)),
                    "F1": f"{float(it.get('f1', 0.0)):.2f}",
                }
            )
        if trows:
            df_err = pd.DataFrame(trows)
            if chosen_cat == "partial_spans":
                df_err = df_err.head(5)
            st.table(df_err, hide_index=True)


def main() -> None:
    pages = [
        st.Page(page_inference, title="Inference Playground", icon="🔍"),
        st.Page(page_evaluation, title="Evaluation & Thresholds", icon="📊"),
        st.Page(page_audit, title="Data Audit & Errors", icon="🧪"),
    ]
    nav = st.navigation(pages)

    with st.sidebar:
        st.subheader("Project Artifacts")
        st.markdown("Output directory: `project root`")
        st.markdown('Theme: Dark (`base = "dark"`)')
        st.markdown("Contract: `answer`, `no_answer`, `start`, `end`")

    nav.run()


if __name__ == "__main__":
    main()
