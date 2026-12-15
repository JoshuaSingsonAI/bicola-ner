from pathlib import Path

import pytest

from loaders.hf_dataset import LABEL2ID, LABELS, load_splits, to_bio_example

ROOT = Path(__file__).resolve().parent.parent


def test_to_bio_example_tags_single_and_multi_token_spans():
    record = {
        "text": "Department of Foreign Affairs (DFA) sa Ayungin Shoal.",
        "tokens": [
            {"text": "Department", "id": 0},
            {"text": "of", "id": 1},
            {"text": "Foreign", "id": 2},
            {"text": "Affairs", "id": 3},
            {"text": "(", "id": 4},
            {"text": "DFA", "id": 5},
            {"text": ")", "id": 6},
            {"text": "sa", "id": 7},
            {"text": "Ayungin", "id": 8},
            {"text": "Shoal", "id": 9},
            {"text": ".", "id": 10},
        ],
        "spans": [
            {"token_start": 0, "token_end": 3, "label": "ORG"},
            {"token_start": 5, "token_end": 5, "label": "ORG"},
            {"token_start": 8, "token_end": 9, "label": "LOC"},
        ],
    }

    ex = to_bio_example(record)
    assert ex["ner_tag_names"] == [
        "B-ORG",
        "I-ORG",
        "I-ORG",
        "I-ORG",
        "O",
        "B-ORG",
        "O",
        "O",
        "B-LOC",
        "I-LOC",
        "O",
    ]
    assert ex["ner_tags"] == [LABEL2ID[t] for t in ex["ner_tag_names"]]


def test_to_bio_example_handles_no_spans():
    record = {
        "text": "Marhay na aldaw.",
        "tokens": [{"text": "Marhay"}, {"text": "na"}, {"text": "aldaw"}, {"text": "."}],
    }
    ex = to_bio_example(record)
    assert ex["ner_tag_names"] == ["O", "O", "O", "O"]
    assert ex["ner_tags"] == [0, 0, 0, 0]


def test_load_splits_is_deterministic_on_combined_dataset():
    path = ROOT / "nerCombined.jsonl"
    splits_a = load_splits(path, seed=42)
    splits_b = load_splits(path, seed=42)

    assert splits_a == splits_b
    assert len(splits_a["train"]) > 0
    assert len(splits_a["validation"]) > 0
    assert len(splits_a["test"]) > 0
    for rows in splits_a.values():
        for row in rows:
            assert len(row["tokens"]) == len(row["ner_tags"])
            assert all(0 <= tag < len(LABELS) for tag in row["ner_tags"])


def test_load_splits_rejects_invalid_ratios():
    with pytest.raises(ValueError):
        load_splits(ROOT / "nerCombined.jsonl", train_ratio=0.9, dev_ratio=0.2)
