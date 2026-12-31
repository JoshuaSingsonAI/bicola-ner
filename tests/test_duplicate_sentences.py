"""Unit tests checking for duplicate sentences within and across train/test splits."""

from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest

from loaders.hf_dataset import load_records, load_splits

ROOT = Path(__file__).resolve().parent.parent
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_sentence(text: str) -> str:
    """Normalize whitespace and casing for duplicate sentence comparison."""
    return _WHITESPACE_RE.sub(" ", text.strip()).casefold()


def find_internal_duplicates(
    records: list[dict[str, Any]],
    *,
    normalize: bool = True,
) -> list[str]:
    """Return sentences appearing more than once within a single record collection."""
    key_fn = normalize_sentence if normalize else lambda s: s
    counts = Counter(key_fn(str(rec.get("text", ""))) for rec in records)
    return sorted(text for text, count in counts.items() if count > 1)


def find_cross_split_duplicates(
    splits: dict[str, list[dict[str, Any]]],
    *,
    normalize: bool = True,
) -> dict[tuple[str, str], list[str]]:
    """Return overlapping sentences for every pair of dataset splits."""
    key_fn = normalize_sentence if normalize else lambda s: s
    split_texts: dict[str, set[str]] = {
        name: {key_fn(str(rec.get("text", ""))) for rec in rows}
        for name, rows in splits.items()
    }
    overlaps: dict[tuple[str, str], list[str]] = {}
    for split_a, split_b in combinations(splits.keys(), 2):
        shared = sorted(split_texts[split_a] & split_texts[split_b])
        if shared:
            overlaps[(split_a, split_b)] = shared
    return overlaps


def test_ner_combined_has_no_duplicate_sentences():
    records = load_records(ROOT / "nerCombined.jsonl")
    assert len(records) > 0, "nerCombined.jsonl must contain records"

    exact_dups = find_internal_duplicates(records, normalize=False)
    normalized_dups = find_internal_duplicates(records, normalize=True)
    assert not exact_dups, f"Exact duplicate sentences in nerCombined.jsonl: {exact_dups}"
    assert not normalized_dups, (
        f"Normalized duplicate sentences in nerCombined.jsonl: {normalized_dups}"
    )


@pytest.mark.parametrize("seed", [42, 0, 123])
def test_load_splits_has_no_duplicate_sentences_across_train_validation_test(seed: int):
    splits = load_splits(ROOT / "nerCombined.jsonl", seed=seed)
    assert set(splits.keys()) == {"train", "validation", "test"}

    for split_name, rows in splits.items():
        dups = find_internal_duplicates(rows, normalize=True)
        assert not dups, f"Duplicate sentences within {split_name} split (seed={seed}): {dups}"

    overlaps = find_cross_split_duplicates(splits, normalize=True)
    assert not overlaps, f"Duplicate sentences across splits (seed={seed}): {overlaps}"


def test_annotated_split_files_have_no_cross_file_duplicates():
    annotated_dir = ROOT / "datasets" / "annotated"
    split_files = sorted(annotated_dir.glob("*.jsonl"))
    assert split_files, "Expected annotated split JSONL files under datasets/annotated/"

    splits = {path.name: load_records(path) for path in split_files}
    for name, rows in splits.items():
        dups = find_internal_duplicates(rows, normalize=True)
        assert not dups, f"Duplicate sentences inside {name}: {dups}"

    overlaps = find_cross_split_duplicates(splits, normalize=True)
    assert not overlaps, f"Duplicate sentences across annotated split files: {overlaps}"


def test_find_cross_split_duplicates_detects_exact_and_normalized_leakage():
    splits = {
        "train": [
            {"text": "Sa Legazpi City an tiripon."},
            {"text": "Nagbisita si Juan sa Naga."},
        ],
        "validation": [
            {"text": "Bagong bareta hale sa Sorsogon."},
        ],
        "test": [
            {"text": "  sa  legazpi   city an tiripon. "},
            {"text": "Nagbisita si Juan sa Naga."},
        ],
    }

    exact_overlaps = find_cross_split_duplicates(splits, normalize=False)
    assert exact_overlaps == {("train", "test"): ["Nagbisita si Juan sa Naga."]}

    norm_overlaps = find_cross_split_duplicates(splits, normalize=True)
    assert norm_overlaps == {
        ("train", "test"): [
            "nagbisita si juan sa naga.",
            "sa legazpi city an tiripon.",
        ]
    }


def test_find_cross_split_duplicates_returns_empty_when_disjoint():
    splits = {
        "train": [{"text": "Sentence one."}],
        "validation": [{"text": "Sentence two."}],
        "test": [{"text": "Sentence three."}],
    }
    assert find_cross_split_duplicates(splits, normalize=True) == {}


def test_find_internal_duplicates_detects_repeated_sentences():
    records = [
        {"text": "Marhay na aga."},
        {"text": "  marhay   na aga. "},
        {"text": "Dios mabalos."},
    ]
    assert find_internal_duplicates(records, normalize=False) == []
    assert find_internal_duplicates(records, normalize=True) == ["marhay na aga."]
