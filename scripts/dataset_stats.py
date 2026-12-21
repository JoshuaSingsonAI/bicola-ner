"""Compute summary statistics (sentence, token, and entity distributions) for BicolaNER JSONL datasets."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loaders.hf_dataset import load_records  # noqa: E402

DEFAULT_DATASET_PATH = ROOT / "nerCombined.jsonl"


def count_record_tokens(record: dict[str, Any]) -> int:
    """Return the token count for a Prodigy JSONL record, falling back to whitespace tokens."""
    tokens = record.get("tokens")
    if isinstance(tokens, list) and tokens:
        return len(tokens)
    text = record.get("text")
    if isinstance(text, str) and text.strip():
        return len(text.split())
    return 0


def compute_dataset_stats(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Compute sentence count, token count, and entity label distribution for records."""
    sentence_count = 0
    sentences_with_entities = 0
    token_count = 0
    label_counter: Counter[str] = Counter()

    for record in records:
        sentence_count += 1
        token_count += count_record_tokens(record)

        spans = record.get("spans") or []
        has_valid_entity = False
        for span in spans:
            if not isinstance(span, dict):
                continue
            label = span.get("label")
            if isinstance(label, str) and label.strip():
                label_counter[label.strip()] += 1
                has_valid_entity = True
        if has_valid_entity:
            sentences_with_entities += 1

    entity_count = sum(label_counter.values())
    sorted_labels = sorted(label_counter.items(), key=lambda item: (-item[1], item[0]))
    entity_counts = dict(sorted_labels)
    entity_percentages = {
        label: round((count / entity_count) * 100.0, 2)
        for label, count in sorted_labels
    } if entity_count > 0 else {}

    avg_tokens = round(token_count / sentence_count, 2) if sentence_count > 0 else 0.0

    return {
        "sentence_count": sentence_count,
        "sentences_with_entities": sentences_with_entities,
        "token_count": token_count,
        "avg_tokens_per_sentence": avg_tokens,
        "entity_count": entity_count,
        "entity_counts": entity_counts,
        "entity_percentages": entity_percentages,
    }


def summarize_paths(paths: list[Path]) -> dict[str, Any]:
    """Compute per-file statistics and an overall summary when multiple files are provided."""
    file_reports: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        records = load_records(path)
        all_records.extend(records)
        stats = compute_dataset_stats(records)
        file_reports.append({"path": str(path), **stats})

    result: dict[str, Any] = {"files": file_reports}
    if len(paths) > 1:
        result["total"] = compute_dataset_stats(all_records)
    return result


def _format_single_section(title: str, stats: dict[str, Any]) -> list[str]:
    lines = [
        f"Dataset: {title}",
        f"  Sentences:              {stats['sentence_count']}",
        f"  Sentences w/ entities:  {stats['sentences_with_entities']}",
        f"  Tokens:                 {stats['token_count']}",
        f"  Avg tokens / sentence:  {stats['avg_tokens_per_sentence']:.2f}",
        f"  Total entities:         {stats['entity_count']}",
        "  Entity distribution:",
    ]
    entity_counts = stats["entity_counts"]
    entity_percentages = stats["entity_percentages"]
    if not entity_counts:
        lines.append("    (none)")
    else:
        for label, count in entity_counts.items():
            pct = entity_percentages[label]
            lines.append(f"    {label:<8} {count:>6} ({pct:>6.2f}%)")
    return lines


def format_stats_report(summary: dict[str, Any]) -> str:
    """Render dataset summary statistics as a human-readable report."""
    sections: list[str] = []
    for file_stats in summary["files"]:
        sections.append("\n".join(_format_single_section(file_stats["path"], file_stats)))
    if "total" in summary:
        sections.append("\n".join(_format_single_section("Combined Total", summary["total"])))
    return "\n\n".join(sections)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for dataset summary statistics."""
    parser = argparse.ArgumentParser(
        description="Print sentence, token, and entity distribution statistics for BicolaNER JSONL files."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="JSONL dataset file(s) to inspect (defaults to nerCombined.jsonl).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit summary statistics as formatted JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for dataset statistics."""
    parser = build_parser()
    args = parser.parse_args(argv)
    target_paths = args.paths if args.paths else [DEFAULT_DATASET_PATH]

    try:
        summary = summarize_paths(target_paths)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_stats_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
