import json
import pyarrow as pa, pyarrow.parquet as pq
from splitcensus.cli import main, detect_entities

def _write(tmp_path, name, speakers):
    p = tmp_path / name
    pq.write_table(pa.table({"speaker_id": speakers, "text": [f"utt {i}" for i in range(len(speakers))]}), p)
    return str(p)

def test_detect_entities():
    names = [n for n, _ in detect_entities([("speaker_id", "VARCHAR"), ("text", "VARCHAR"), ("label", "BIGINT")])]
    assert names == ["speaker_id"]

def test_check_fails_on_overlap(tmp_path, capsys):
    tr = _write(tmp_path, "train.parquet", [f"s{i % 10}" for i in range(100)])
    te = _write(tmp_path, "test.parquet", ["s1", "s2", "x1", "x2"] * 5)
    out = tmp_path / "r.json"
    code = main(["check", "--train", tr, "--eval", te, "--json", str(out)])
    assert code == 1
    r = json.loads(out.read_text())["results"][0]
    assert r["n_overlap_entities"] == 2 and r["n_test_rows_leaked"] == 10
    assert "RESULT: FAIL" in capsys.readouterr().out

def test_check_passes_when_disjoint(tmp_path):
    tr = _write(tmp_path, "train.parquet", [f"s{i % 10}" for i in range(100)])
    te = _write(tmp_path, "test.parquet", [f"t{i % 5}" for i in range(20)])
    assert main(["check", "--train", tr, "--eval", te, "--entity", "speaker_id"]) == 0

def test_threshold(tmp_path):
    tr = _write(tmp_path, "train.parquet", [f"s{i % 10}" for i in range(100)])
    te = _write(tmp_path, "test.parquet", ["s1"] + [f"t{i % 5}" for i in range(19)])
    assert main(["check", "--train", tr, "--eval", te, "--max-rows-leaked", "0.1"]) == 0
    assert main(["check", "--train", tr, "--eval", te]) == 1

def test_missing_entity_column(tmp_path):
    tr = _write(tmp_path, "train.parquet", ["a"] * 10)
    assert main(["check", "--train", tr, "--eval", tr, "--entity", "nope"]) == 2
