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



def test_explicit_entity_enforced_despite_low_cardinality(tmp_path):
    tr = _write(tmp_path, "train.parquet", [f"s{i % 4}" for i in range(40)])
    te = _write(tmp_path, "test.parquet", ["s0", "s1"] * 5)
    assert main(["check", "--train", tr, "--eval", te, "--entity", "speaker_id"]) == 1

def test_explicit_entity_enforced_when_row_unique(tmp_path):
    tr = _write(tmp_path, "train.parquet", [f"s{i}" for i in range(200)])
    te = _write(tmp_path, "test.parquet", [f"s{i}" for i in range(10)])
    assert main(["check", "--train", tr, "--eval", te, "--entity", "speaker_id"]) == 1

def test_autodetected_low_cardinality_is_skipped(tmp_path):
    tr = _write(tmp_path, "train.parquet", [f"s{i % 4}" for i in range(40)])
    te = _write(tmp_path, "test.parquet", ["s0", "s1"] * 5)
    assert main(["check", "--train", tr, "--eval", te]) == 0

def test_eval_missing_entity_column_is_error(tmp_path):
    tr = _write(tmp_path, "train.parquet", [f"s{i % 10}" for i in range(100)])
    te = tmp_path / "te.parquet"; pq.write_table(pa.table({"other": ["a", "b"]}), te)
    assert main(["check", "--train", tr, "--eval", str(te), "--entity", "speaker_id"]) == 2
    assert main(["check", "--train", tr, "--eval", str(te)]) == 2

def test_unreadable_file_is_error_not_fail(tmp_path):
    te = _write(tmp_path, "test.parquet", ["s1"] * 5)
    assert main(["check", "--train", str(tmp_path / "missing.parquet"), "--eval", te, "--entity", "speaker_id"]) == 2

def test_no_entity_column_is_error(tmp_path):
    p = tmp_path / "t.parquet"; pq.write_table(pa.table({"text": ["a", "b"]}), p)
    assert main(["check", "--train", str(p), "--eval", str(p)]) == 2

def test_dictionary_encoded_entity_is_detected(tmp_path):
    tr = tmp_path / "tr.parquet"; te = tmp_path / "te.parquet"
    pq.write_table(pa.table({"speaker_id": pa.array([f"s{i % 10}" for i in range(100)]).dictionary_encode()}), tr)
    pq.write_table(pa.table({"speaker_id": pa.array(["s1", "s2"] * 5).dictionary_encode()}), te)
    assert main(["check", "--train", str(tr), "--eval", str(te)]) == 1

def test_threshold_out_of_range_is_error(tmp_path):
    tr = _write(tmp_path, "train.parquet", [f"s{i % 10}" for i in range(100)])
    assert main(["check", "--train", tr, "--eval", tr, "--max-rows-leaked", "5"]) == 2

def test_cli_never_uses_column_cache(tmp_path, monkeypatch):
    from splitcensus import scan
    seen = []
    real = scan.overlap_stats

    def spy(*a, **k):
        seen.append(k.get("cache_dir", "default"))
        return real(*a, **k)

    monkeypatch.setattr(scan, "overlap_stats", spy)
    tr = _write(tmp_path, "train.parquet", [f"s{i % 10}" for i in range(100)])
    te = _write(tmp_path, "test.parquet", ["s1", "s2"] * 5)
    assert main(["check", "--train", tr, "--eval", te, "--entity", "speaker_id"]) == 1
    assert seen == [None]
