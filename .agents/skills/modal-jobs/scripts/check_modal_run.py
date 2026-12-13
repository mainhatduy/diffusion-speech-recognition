"""Inspect Modal run call graph, Volume files, and job completion status."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from typing import Any

import modal


def read_volume_json(vol: modal.Volume, path: str) -> dict[str, Any]:
    """Read and parse a JSON file stored on a Modal Volume.

    Args:
        vol: Modal Volume handle.
        path: Absolute Volume path starting with `/`.

    Returns:
        Parsed JSON object as a dictionary.
    """
    normalized = path if path.startswith("/") else f"/{path}"
    payload = b"".join(vol.read_file(normalized))
    data: dict[str, Any] = json.loads(payload)
    return data


def print_call_graph(call_id: str) -> None:
    """Print the FunctionCall tree and status codes for a Modal call ID.

    Args:
        call_id: Modal FunctionCall ID (for example, `fc-...`).
    """
    print("=== Call Graph ===")
    try:
        fc = modal.FunctionCall.from_id(call_id)
        for node in fc.get_call_graph():
            print(
                f"fn={getattr(node, 'function_name', '?')} "
                f"id={getattr(node, 'function_call_id', '?')} "
                f"status={getattr(node, 'status', '?')}"
            )
            for child in getattr(node, "children", []) or []:
                print(
                    f"  child fn={getattr(child, 'function_name', '?')} "
                    f"id={getattr(child, 'function_call_id', '?')} "
                    f"status={getattr(child, 'status', '?')}"
                )
    except Exception as exc:  # pragma: no cover - defensive diagnostics
        print(f"Call graph error: {exc!r}")


def resolve_entries(vol: modal.Volume, run_id: str) -> tuple[str, list[Any]]:
    """Locate and list recursive entries for a run ID on a Modal Volume.

    Args:
        vol: Modal Volume handle.
        run_id: Run identifier or subdirectory path.

    Returns:
        Tuple of `(resolved_prefix_without_leading_slash, sorted_entries)`.
    """
    clean = run_id.strip("/")
    candidates = [f"/{clean}"]
    if "/" not in clean:
        candidates.append(f"/runs/{clean}")
    for candidate in candidates:
        try:
            entries = vol.listdir(candidate, recursive=True)
            if entries:
                return candidate.lstrip("/"), sorted(
                    entries, key=lambda item: item.path
                )
        except Exception:
            continue
    return clean, []


def summarize_jobs(vol: modal.Volume, prefix: str, files: set[str]) -> None:
    """Summarize per-job training and evaluation artifacts under a run prefix.

    Args:
        vol: Modal Volume handle.
        prefix: Resolved run prefix without leading `/`.
        files: Set of file paths relative to Volume root without leading `/`.
    """
    print("\n=== Job Summaries ===")
    markers = (
        "complete.json",
        "selection.json",
        "schedule.yaml",
        "resolved_config.yaml",
        "evaluation-complete.json",
        "final.json",
        "metrics.json",
    )
    job_dirs = sorted(
        {
            path.rsplit("/", 1)[0]
            for path in files
            if path.startswith(f"{prefix}/")
            and path.rsplit("/", 1)[-1] in markers
            and "/smoke/" not in path
        }
    )
    if not job_dirs:
        print(f"No job directories found under /{prefix}")
        return

    for job_dir in job_dirs:
        label = job_dir.removeprefix(f"{prefix}/")
        complete_path = f"{job_dir}/complete.json"
        selection_path = f"{job_dir}/selection.json"
        eval_path = f"{job_dir}/evaluation-complete.json"
        final_path = f"{job_dir}/final.json"
        metrics_path = f"{job_dir}/metrics.json"

        parts = [f"{label:<28}"]
        if complete_path in files:
            data = read_volume_json(vol, complete_path)
            sel = data.get("selection", {})
            parts.append(
                f"TRAIN=DONE gpu_s={data.get('gpu_function_seconds')} "
                f"winner_step={sel.get('step')} metric={sel.get('metric', sel.get('score'))}"
            )
        elif selection_path in files:
            data = read_volume_json(vol, selection_path)
            sel = data.get("selection", {})
            parts.append(
                f"TRAIN=SEL_WRITTEN winner_step={sel.get('step')} "
                f"metric={sel.get('metric', sel.get('score'))}"
            )
        elif metrics_path in files:
            parts.append("RUN=DONE (metrics.json)")
        else:
            ckpts = sorted(
                path.rsplit("/", 1)[-1]
                for path in files
                if path.startswith(f"{job_dir}/") and path.endswith(".pt")
            )
            parts.append(f"TRAIN=RUNNING/PENDING ckpts={ckpts}")

        if eval_path in files or final_path in files:
            parts.append(f"EVAL={'DONE' if eval_path in files else 'PARTIAL'}")
        print(" ".join(parts))

    for top_level in ("locked-selections.json", "confirmation.json"):
        candidate = f"{prefix}/{top_level}"
        if candidate in files:
            print(f"Found {top_level} at /{candidate}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Modal run inspection.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", required=True, help="Modal Volume name.")
    parser.add_argument("--run-id", required=True, help="Run ID or path on the Volume.")
    parser.add_argument(
        "--call-id", default=None, help="Optional coordinator FunctionCall ID."
    )
    return parser.parse_args()


def main() -> None:
    """Inspect a Modal run via its optional call graph and Volume artifacts."""
    args = parse_args()
    if args.call_id:
        print_call_graph(args.call_id)

    print("\n=== Volume Listing ===")
    vol = modal.Volume.from_name(args.volume)
    prefix, entries = resolve_entries(vol, args.run_id)
    if not entries:
        print(f"No entries found for run ID {args.run_id!r} on volume {args.volume!r}.")
        return

    files: set[str] = set()
    for entry in entries:
        mtime = (
            datetime.fromtimestamp(entry.mtime, tz=UTC)
            .astimezone()
            .strftime("%Y-%m-%d %H:%M:%S %Z")
        )
        kind = "DIR " if entry.type == modal.volume.FileEntryType.DIRECTORY else "FILE"
        print(f"{kind} {mtime} {entry.size:>10} {entry.path}")
        if entry.type == modal.volume.FileEntryType.FILE:
            files.add(entry.path.lstrip("/"))

    summarize_jobs(vol, prefix, files)


if __name__ == "__main__":
    main()
