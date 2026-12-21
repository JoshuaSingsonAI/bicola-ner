import json
from pathlib import Path

import pytest

from scripts.dataset_stats import (
    compute_dataset_stats,
    count_record_tokens,
    main,
    summarize_paths,
)

ROOT = Path(__file__).resolve().parent.parent


def test_compute_dataset_stats_counts_sentences_tokens_and_entities():
    records = [
        {
            "text": "DFA sa Ayungin Shoal.",
            "tokens": [{"text": "DFA"}, {"text": "sa"}, {"text": "Ayungin"}, {"text": "Shoal"}, {"text": "."}],
            "spans": [
                {"token_start": 0, "token_end": 0, "label": "ORG"},
                {"token_start": 2, "token_end": 3, "label": "LOC"},
            ],
        },
        {
            "text": "Si Juan nagduman sa Naga.",
            "tokens": [{"text": "Si"}, {"text": "Juan"}, {"text": "nagduman"}, {"text": "sa"}, {"text": "Naga"}, {"text": "."}],
            "spans": [
                {"token_start": 1, "token_end": 1, "label": "PER"},
                {"token_start": 4, "token_end": 4, "label": "LOC"},
            ],
        },
        {
            "text": "Marhay na aldaw.",
            "tokens": [{"text": "Marhay"}, {"text": "na"}, {"text": "aldaw"}, {"text": "."}],
            "spans": [],
        },
    ]

    stats = compute_dataset_stats(records)
    assert stats["sentence_count"] == 3
    assert stats["sentences_with_entities"] == 2
    assert stats["token_count"] == 15
    assert stats["avg_tokens_per_sentence"] == 5.0
    assert stats["entity_count"] == 4
    assert stats["entity_counts"] == {"LOC": 2, "ORG": 1, "PER": 1}
    assert stats["entity_percentages"] == {"LOC": 50.0, "ORG": 25.0, "PER": 25.0}


def test_compute_dataset_stats_empty_records():
    stats = compute_dataset_stats([])
    assert stats == {
        "sentence_count": 0,
        "sentences_with_entities": 0,
        "token_count": 0,
        "avg_tokens_per_sentence": 0.0,
        "entity_count": 0,
        "entity_counts": {},
        "entity_percentages": {},
    }


def test_count_record_tokens_falls_back_to_whitespace():
    assert count_record_tokens({"text": "Marhay na aldaw"}) == 3
    assert count_record_tokens({"text": "   ", "tokens": []}) == 0
    assert count_record_tokens({"text": "ignored", "tokens": [{"text": "a"}, {"text": "b"}]}) == 2


def test_summarize_paths_aggregates_multiple_files(tmp_path: Path):
    file_a = tmp_path / "a.jsonl"
    file_b = tmp_path / "b.jsonl"
    file_a.write_text(
        json.dumps({"text": "DFA", "tokens": [{"text": "DFA"}], "spans": [{"label": "ORG"}]}) + "\n",
        encoding="utf-8",
    )
    file_b.write_text(
        json.dumps({"text": "Naga City", "tokens": [{"text": "Naga"}, {"text": "City"}], "spans": [{"label": "LOC"}]}) + "\n",
        encoding="utf-8",
    )

    summary = summarize_paths([file_a, file_b])
    assert len(summary["files"]) == 2
    assert summary["total"]["sentence_count"] == 2
    assert summary["total"]["token_count"] == 3
    assert summary["total"]["entity_count"] == 2
    assert summary["total"]["entity_counts"] == {"LOC": 1, "ORG": 1}


def test_summarize_paths_raises_for_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        summarize_paths([tmp_path / "missing.jsonl"])


def test_cli_json_output_on_combined_dataset(capsys: pytest.CaptureFixture[str]):
    exit_code = main(["--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert len(payload["files"]) == 1
    file_stats = payload["files"][0]
    assert file_stats["sentence_count"] == 221
    assert file_stats["token_count"] > 0
    assert file_stats["entity_count"] > 0
    assert set(file_stats["entity_counts"].keys()).issubset({"PER", "ORG", "LOC"})


def test_cli_text_output_and_missing_file_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    exit_code = main([str(ROOT / "nerCombined.jsonl")])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Sentences:" in out
    assert "Entity distribution:" in out

    missing_code = main([str(tmp_path / "does_not_exist.jsonl")])
    assert missing_code == 1
    err = capsys.readouterr().err
    assert "Dataset file not found" in err
