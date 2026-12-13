"""Generate a Markdown evaluation report for vi-to-en speech translation models.

Reads one or more JSON files produced by ``eval_vi2en.py`` (or legacy
``eval_val.py`` ``evaluation_results.json``) and writes a structured comparison
report to ``reports/vi2en_mmbert.md`` by default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from eval_vi2en import compute_metrics

DEFAULT_OUTPUT = "reports/vi2en_mmbert.md"
DEFAULT_NUM_SAMPLES = 20


def _infer_label(path: str, data: dict[str, Any], index: int) -> str:
    """Infer a concise human-readable column label for a result JSON."""
    cfg = data.get("config", {})
    repo_id = str(cfg.get("repo_id", Path(path).stem))
    short_repo = repo_id.rstrip("/").split("/")[-1]
    if "length_mode" in cfg:
        mode = cfg["length_mode"]
    elif cfg.get("oracle_length"):
        mode = "oracle"
    else:
        mode = "predicted"

    if "from-vi-v1" in short_repo:
        return f"v1 ({mode})"
    if index == 0 and len(short_repo) > 28:
        return f"run-{index + 1} ({mode})"
    return f"{short_repo} ({mode})"


def _parse_input_spec(spec: str) -> tuple[str | None, str]:
    """Parse an optional ``label=path`` input specification."""
    if "=" in spec:
        label, path = spec.split("=", 1)
        if label.strip() and Path(path.strip()).exists():
            return label.strip(), path.strip()
    return None, spec.strip()


def _load_run(spec: str, index: int) -> dict[str, Any]:
    """Load an evaluation JSON and backfill missing English metrics."""
    explicit_label, path = _parse_input_spec(spec)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    summary = dict(data.get("summary", {}).get("english", {}))
    details = data.get("details", {}).get("english", {})
    refs = details.get("refs", [])
    hyps = details.get("hyps", [])
    lengths = details.get("lengths")
    ref_lengths = details.get("ref_lengths")
    cut_flags = details.get("cut_flags")
    times = details.get("times")
    audio_durations = details.get("audio_durations")

    if refs and hyps:
        recomputed = compute_metrics(
            hyps,
            refs,
            pred_lengths=lengths,
            ref_lengths=ref_lengths,
            cut_flags=cut_flags,
            timed_times=times,
            timed_audio_durations=audio_durations,
        )
        original_summary = data.get("summary", {}).get("english", {})
        is_legacy_json = "bleu-1-raw" not in original_summary
        # Preserve original recorded speed/summary metrics when present, except
        # legacy eval_val.py BLEU scores which were computed on raw text.
        for key, value in recomputed.items():
            if key not in summary or (
                is_legacy_json and key in ("bleu-1", "bleu-2", "bleu-3", "bleu-4")
            ):
                summary[key] = value
        if lengths and summary.get("mean_pred_length", 0.0) == 0.0:
            summary["mean_pred_length"] = float(np.mean(lengths))

    # Track whether fields were genuinely recorded vs unavailable in legacy JSON.
    available = {
        "ref_lengths": ref_lengths is not None
        or "mean_ref_length" in data.get("summary", {}).get("english", {}),
        "cut_rate": cut_flags is not None
        or "cut_rate" in data.get("summary", {}).get("english", {}),
    }

    label = explicit_label or _infer_label(path, data, index)
    return {
        "label": label,
        "path": path,
        "config": data.get("config", {}),
        "summary": summary,
        "details": details,
        "available": available,
    }


def _fmt_float(value: Any, digits: int = 2, suffix: str = "") -> str:
    """Format a numeric metric value or return ``N/A``."""
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}{suffix}"


def _escape_md_cell(text: str) -> str:
    """Escape pipes and newlines for safe Markdown table cells."""
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def build_report_markdown(
    runs: list[dict[str, Any]], *, num_samples: int = DEFAULT_NUM_SAMPLES
) -> str:
    """Build the complete Markdown evaluation report.

    Args:
        runs: Loaded evaluation run dictionaries from ``_load_run``.
        num_samples: Number of qualitative sample rows to include.

    Returns:
        Rendered Markdown report string.
    """
    lines: list[str] = [
        "# vi-to-en Evaluation Report (mmBERT-small vs v1 Baseline)",
        "",
        (
            "Evaluation report for offline Vietnamese-to-English (`vi -> en`) discrete "
            "diffusion speech translation models on "
            "`aiai-laboratory/vietspeech-validation-translated`."
        ),
        "",
    ]

    # Build display columns; include placeholders when new-model runs are not yet attached.
    display_runs: list[dict[str, Any] | None] = list(runs)
    labels: list[str] = [r["label"] for r in runs]
    if len(runs) == 1:
        display_runs.extend([None, None])
        labels.extend(["New Model (oracle)", "New Model (predicted)"])

    # 1. Comparison Table
    lines.extend(["## Comparison Table", ""])
    header = "| Metric | " + " | ".join(labels) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in labels) + " |"
    lines.extend([header, sep])

    metric_rows: list[tuple[str, str, int, str, str | None]] = [
        ("BLEU-1 (norm)", "bleu-1", 2, "", None),
        ("BLEU-2 (norm)", "bleu-2", 2, "", None),
        ("BLEU-3 (norm)", "bleu-3", 2, "", None),
        ("BLEU-4 (norm)", "bleu-4", 2, "", None),
        ("BLEU-1 (raw)", "bleu-1-raw", 2, "", None),
        ("BLEU-2 (raw)", "bleu-2-raw", 2, "", None),
        ("BLEU-3 (raw)", "bleu-3-raw", 2, "", None),
        ("BLEU-4 (raw)", "bleu-4-raw", 2, "", None),
        ("chrF++ (norm)", "chrf++", 2, "", None),
        ("chrF++ (raw)", "chrf++-raw", 2, "", None),
        ("Avg time / sample (s)", "avg_time_per_sample_sec", 3, "s", None),
        ("RTF", "rtf", 4, "", None),
        ("Speed (tok/s)", "tokens_per_sec", 1, "", None),
        ("Mean pred length (tok)", "mean_pred_length", 2, "", None),
        ("Mean ref length (tok)", "mean_ref_length", 2, "", "ref_lengths"),
        ("Length ratio (pred/ref)", "length_ratio", 3, "", "ref_lengths"),
        ("Canvas cut rate", "cut_rate", 3, "", "cut_rate"),
        ("3-gram repeat rate", "repeat_3gram_rate", 3, "", None),
        ("Non-Latin char rate", "non_latin_rate", 3, "", None),
    ]

    for row_label, key, digits, suffix, avail_key in metric_rows:
        cells: list[str] = []
        for run in display_runs:
            if run is None:
                cells.append("TBD")
            elif avail_key and not run["available"].get(avail_key, True):
                cells.append("N/A")
            else:
                cells.append(_fmt_float(run["summary"].get(key), digits, suffix))
        lines.append(f"| {row_label} | " + " | ".join(cells) + " |")

    lines.append("")
    if len(runs) == 1:
        lines.extend(
            [
                (
                    "> Note: Only the v1 baseline JSON was provided. Placeholder columns "
                    "for the new mmBERT-small model (`oracle` and `predicted` length) are "
                    "marked `TBD` until those evaluation JSON files are passed to "
                    "`make_vi2en_report.py`."
                ),
                "",
            ]
        )

    # 2. Metric Definitions
    lines.extend(
        [
            "## Metric Definitions",
            "",
            (
                '- **BLEU-1..4 (norm)**: Corpus sacreBLEU (`tokenize="13a"`) computed on '
                "NFKC-normalized, lowercased, punctuation-stripped text."
            ),
            (
                '- **BLEU-1..4 (raw)**: Corpus sacreBLEU (`tokenize="13a"`) computed on '
                "original casing and punctuation."
            ),
            (
                "- **chrF++ (norm / raw)**: Corpus sacreBLEU `CHRF(word_order=2)` on "
                "normalized and original text."
            ),
            (
                "- **Avg time / sample (s)**: Mean wall-clock inference time per sample "
                "measured after warm-up (with `torch.cuda.synchronize()` on CUDA)."
            ),
            "- **RTF**: Real-time factor (`total_inference_time / total_audio_duration`).",
            "- **Speed (tok/s)**: Generated tokens per second during timed inference.",
            (
                "- **Mean pred / ref length (tok)**: Mean token counts for predictions "
                "and references; legacy JSON files without stored reference token lengths "
                "show `N/A`."
            ),
            "- **Length ratio (pred/ref)**: `mean_pred_length / mean_ref_length`.",
            (
                "- **Canvas cut rate**: Fraction of outputs whose last active canvas slot "
                "is neither EOS nor PAD (indicates a too-short canvas)."
            ),
            (
                "- **3-gram repeat rate**: Fraction of outputs containing at least one "
                "repeated whitespace-delimited 3-gram."
            ),
            (
                "- **Non-Latin char rate**: Fraction of English outputs containing any "
                "non-Latin alphabetic character (e.g., CJK, Hangul, Cyrillic)."
            ),
            "",
        ]
    )

    # 3. Qualitative Samples
    lines.extend([f"## Qualitative Samples (First {num_samples})", ""])
    base_refs = runs[0]["details"].get("refs", [])
    sample_count = min(num_samples, len(base_refs))
    if sample_count == 0:
        lines.append("No per-sample details available in the provided JSON files.")
        lines.append("")
    else:
        q_header = "| # | Reference | " + " | ".join(labels) + " |"
        q_sep = "| ---: | --- | " + " | ".join("---" for _ in labels) + " |"
        lines.extend([q_header, q_sep])
        for i in range(sample_count):
            ref_cell = _escape_md_cell(base_refs[i])
            out_cells: list[str] = []
            for run in display_runs:
                if run is None:
                    out_cells.append("TBD")
                else:
                    hyps = run["details"].get("hyps", [])
                    hyp_text = hyps[i] if i < len(hyps) else ""
                    out_cells.append(_escape_md_cell(hyp_text))
            lines.append(f"| {i + 1} | {ref_cell} | " + " | ".join(out_cells) + " |")
        lines.append("")

    # 4. Run Settings
    lines.extend(["## Run Settings", ""])
    cfg_keys = [
        ("repo_id", "Model / Repo ID"),
        ("checkpoint_format", "Checkpoint Format"),
        ("dataset_id", "Dataset ID"),
        ("split", "Split"),
        ("limit", "Limit"),
        ("batch_size", "Batch Size"),
        ("iterations", "Iterations"),
        ("strategy", "Strategy"),
        ("length_mode", "Length Mode"),
        ("oracle_length", "Oracle Length (legacy)"),
        ("length_beam", "Length Beam"),
        ("max_length", "Max Length"),
        ("seed", "Seed"),
        ("resolved_device", "Device"),
        ("device", "Device (requested)"),
    ]
    s_header = "| Setting | " + " | ".join(r["label"] for r in runs) + " |"
    s_sep = "| --- | " + " | ".join("---" for _ in runs) + " |"
    lines.extend([s_header, s_sep])
    for key, display_name in cfg_keys:
        vals = [str(r["config"].get(key, "N/A")) for r in runs]
        if all(v == "N/A" for v in vals):
            continue
        lines.append(f"| {display_name} | " + " | ".join(vals) + " |")
    lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for report generation."""
    parser = argparse.ArgumentParser(
        description="Generate a Markdown evaluation report from vi-to-en JSON results."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more evaluation JSON paths (optionally prefixed as label=path).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help=f"Output Markdown file path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help=f"Number of qualitative samples to include (default: {DEFAULT_NUM_SAMPLES}).",
    )
    return parser.parse_args()


def main() -> None:
    """Load input JSON files and write the formatted Markdown report."""
    args = parse_args()
    runs = [_load_run(spec, idx) for idx, spec in enumerate(args.inputs)]
    markdown = build_report_markdown(runs, num_samples=args.num_samples)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    main()
