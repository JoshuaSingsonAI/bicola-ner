"""HuggingFace-compatible BIO dataset loader for BicolaNER JSONL files."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

LABELS = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC")
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 Prodigy-format JSONL file into a list of dicts."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def to_bio_example(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a Prodigy NER record into HuggingFace token-classification format."""
    raw_tokens = record.get("tokens") or []
    tokens = [tok["text"] for tok in raw_tokens]
    tag_names = ["O"] * len(tokens)

    for span in record.get("spans") or []:
        label = span.get("label")
        start = span.get("token_start")
        end = span.get("token_end")
        if label is None or start is None or end is None:
            continue
        b_tag, i_tag = f"B-{label}", f"I-{label}"
        if b_tag not in LABEL2ID:
            continue
        for idx in range(max(0, start), min(len(tokens), end + 1)):
            tag_names[idx] = b_tag if idx == start else i_tag

    return {
        "text": record.get("text", ""),
        "tokens": tokens,
        "ner_tag_names": tag_names,
        "ner_tags": [LABEL2ID[t] for t in tag_names],
    }


def load_splits(
    path: str | Path,
    *,
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically split a BicolaNER JSONL file into train/validation/test BIO lists."""
    if not (0.0 < train_ratio < 1.0 and 0.0 <= dev_ratio < 1.0 and train_ratio + dev_ratio < 1.0):
        raise ValueError("train_ratio and dev_ratio must be in (0, 1) and sum to < 1.0")

    examples = [to_bio_example(rec) for rec in load_records(path)]
    rng = random.Random(seed)
    rng.shuffle(examples)

    n = len(examples)
    train_end = int(n * train_ratio)
    dev_end = train_end + int(n * dev_ratio)

    return {
        "train": examples[:train_end],
        "validation": examples[train_end:dev_end],
        "test": examples[dev_end:],
    }


def to_hf_dataset_dict(
    path: str | Path,
    *,
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    seed: int = 42,
):
    """Build a HuggingFace datasets.DatasetDict with ClassLabel features."""
    try:
        from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required for to_hf_dataset_dict(). "
            "Install it with: pip install datasets"
        ) from exc

    features = Features(
        {
            "text": Value("string"),
            "tokens": Sequence(Value("string")),
            "ner_tag_names": Sequence(Value("string")),
            "ner_tags": Sequence(ClassLabel(names=list(LABELS))),
        }
    )
    splits = load_splits(path, train_ratio=train_ratio, dev_ratio=dev_ratio, seed=seed)
    return DatasetDict(
        {
            split_name: Dataset.from_list(rows, features=features)
            for split_name, rows in splits.items()
        }
    )
