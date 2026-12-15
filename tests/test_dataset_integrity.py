import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read_lines(path: Path):
    raw = path.read_bytes()
    assert not raw.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf")), (
        f"{path.name} must be UTF-8 without BOM"
    )
    return raw.decode("utf-8").splitlines()


def test_jsonl_files_are_valid_json():
    jsonl_files = list(ROOT.rglob("*.jsonl"))
    assert len(jsonl_files) > 0, "Expected at least one .jsonl dataset file"

    for path in jsonl_files:
        line_count = 0
        for idx, raw_line in enumerate(_read_lines(path), start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            assert isinstance(record, dict), f"{path.name}:{idx} must be a JSON object"
            line_count += 1
        if path.name == "nerCombined.jsonl" or "datasets" in path.parts:
            assert line_count > 0, f"{path.name} should not be empty"


def test_combined_dataset_exists():
    combined = ROOT / "nerCombined.jsonl"
    assert combined.is_file(), "nerCombined.jsonl must exist at repository root"
