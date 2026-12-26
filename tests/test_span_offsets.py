"""Unit tests validating entity span and BIO token offsets against text length."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from loaders.hf_dataset import load_records, to_bio_example

ROOT = Path(__file__).resolve().parent.parent


def validate_record_offsets(record: dict[str, Any]) -> list[str]:
    """Return a list of offset/BIO validation errors for a Prodigy-style NER record."""
    errors: list[str] = []
    text = record.get("text")
    if not isinstance(text, str):
        return ["missing or non-string 'text' field"]

    text_len = len(text)
    tokens = record.get("tokens")
    if tokens is not None:
        if not isinstance(tokens, list):
            errors.append("'tokens' must be a list when present")
            tokens = None
        else:
            for idx, tok in enumerate(tokens):
                start = tok.get("start")
                end = tok.get("end")
                if start is not None or end is not None:
                    if not (isinstance(start, int) and isinstance(end, int)):
                        errors.append(f"token[{idx}] has non-integer offsets ({start}, {end})")
                    elif not (0 <= start <= end <= text_len):
                        errors.append(
                            f"token[{idx}] char span [{start}, {end}) exceeds text length {text_len}"
                        )
                    elif "text" in tok and text[start:end] != tok["text"]:
                        errors.append(
                            f"token[{idx}] slice {text[start:end]!r} != token text {tok['text']!r}"
                        )

    for idx, span in enumerate(record.get("spans") or []):
        start = span.get("start")
        end = span.get("end")
        if start is not None or end is not None:
            if not (isinstance(start, int) and isinstance(end, int)):
                errors.append(f"span[{idx}] has non-integer char offsets ({start}, {end})")
            elif not (0 <= start < end <= text_len):
                errors.append(
                    f"span[{idx}] char span [{start}, {end}) out of bounds for text length {text_len}"
                )

        tok_start = span.get("token_start")
        tok_end = span.get("token_end")
        if tok_start is not None or tok_end is not None:
            if tokens is None:
                errors.append(f"span[{idx}] specifies token offsets without 'tokens'")
            elif not (isinstance(tok_start, int) and isinstance(tok_end, int)):
                errors.append(f"span[{idx}] has non-integer token offsets ({tok_start}, {tok_end})")
            elif not (0 <= tok_start <= tok_end < len(tokens)):
                errors.append(
                    f"span[{idx}] token span [{tok_start}, {tok_end}] exceeds token count {len(tokens)}"
                )
            elif start is not None and end is not None:
                first_tok = tokens[tok_start]
                last_tok = tokens[tok_end]
                if first_tok.get("start") != start or last_tok.get("end") != end:
                    errors.append(
                        f"span[{idx}] char offsets ({start}, {end}) mismatch token boundaries "
                        f"({first_tok.get('start')}, {last_tok.get('end')})"
                    )

    return errors


def validate_bio_sequence(tag_names: list[str]) -> list[str]:
    """Validate that BIO tag transitions never produce an orphan I- tag."""
    errors: list[str] = []
    prev_tag = "O"
    for idx, tag in enumerate(tag_names):
        if tag.startswith("I-"):
            entity_type = tag[2:]
            if prev_tag not in (f"B-{entity_type}", f"I-{entity_type}"):
                errors.append(f"token[{idx}] has invalid BIO transition {prev_tag!r} -> {tag!r}")
        prev_tag = tag
    return errors


def test_all_jsonl_dataset_span_offsets_within_text_length():
    jsonl_files = sorted(ROOT.rglob("*.jsonl"))
    assert jsonl_files, "Expected at least one .jsonl file in repository"

    violations: list[str] = []
    for path in jsonl_files:
        for line_no, record in enumerate(load_records(path), start=1):
            for err in validate_record_offsets(record):
                violations.append(f"{path.relative_to(ROOT)}:{line_no}: {err}")

    assert not violations, "Span offset violations found:\n" + "\n".join(violations[:20])


def test_combined_dataset_bio_tags_align_with_tokens_and_text():
    records = load_records(ROOT / "nerCombined.jsonl")
    assert len(records) > 0

    violations: list[str] = []
    for line_no, record in enumerate(records, start=1):
        bio = to_bio_example(record)
        text = bio["text"]
        tokens = bio["tokens"]
        tag_names = bio["ner_tag_names"]

        if len(tokens) != len(tag_names) or len(tokens) != len(bio["ner_tags"]):
            violations.append(f"nerCombined.jsonl:{line_no}: token/BIO tag length mismatch")
        if sum(len(tok) for tok in tokens) > len(text):
            violations.append(f"nerCombined.jsonl:{line_no}: combined token chars exceed text length")
        for err in validate_bio_sequence(tag_names):
            violations.append(f"nerCombined.jsonl:{line_no}: {err}")

    assert not violations, "BIO sequence violations found:\n" + "\n".join(violations[:20])


@pytest.mark.parametrize(
    ("record", "expected_fragment"),
    [
        (
            {"text": "Sa Naga", "spans": [{"start": 3, "end": 12, "label": "LOC"}]},
            "out of bounds for text length 7",
        ),
        (
            {"text": "Sa Naga", "spans": [{"start": -1, "end": 2, "label": "LOC"}]},
            "out of bounds for text length 7",
        ),
        (
            {"text": "Sa Naga", "spans": [{"start": 5, "end": 5, "label": "LOC"}]},
            "out of bounds for text length 7",
        ),
        (
            {
                "text": "Sa Naga",
                "tokens": [{"text": "Sa", "start": 0, "end": 2}, {"text": "Naga", "start": 3, "end": 9}],
            },
            "exceeds text length 7",
        ),
        (
            {
                "text": "Sa Naga",
                "tokens": [{"text": "Sa", "start": 0, "end": 2}, {"text": "Naga", "start": 3, "end": 7}],
                "spans": [{"start": 3, "end": 7, "token_start": 1, "token_end": 2, "label": "LOC"}],
            },
            "exceeds token count 2",
        ),
    ],
)
def test_validate_record_offsets_catches_out_of_bounds(record: dict[str, Any], expected_fragment: str):
    errors = validate_record_offsets(record)
    assert errors, "Expected offset validation to fail for malformed record"
    assert any(expected_fragment in err for err in errors), f"Expected {expected_fragment!r} in {errors}"


def test_validate_bio_sequence_rejects_orphan_inside_tag():
    assert validate_bio_sequence(["O", "B-LOC", "I-LOC", "O"]) == []
    errors = validate_bio_sequence(["O", "I-PER", "O"])
    assert len(errors) == 1
    assert "invalid BIO transition" in errors[0]
