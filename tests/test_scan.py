"""End-to-end overlap computation on local synthetic parquet files with known answers."""
import pyarrow as pa, pyarrow.parquet as pq
import pytest
from splitcensus.scan import connect, overlap_stats, pick_content_col, schema

@pytest.fixture()
def files(tmp_path):
    tr = pa.table({"speaker_id": ["a", "a", "a", "b", "b", "c"], "text": ["x1", "x2", "x3", "y1", "y2", "z1"]})
    te = pa.table({"speaker_id": ["a", " a ", "d", "d", None, ""], "text": ["x1", "new", "w1", "w2", "q", "r"]})
    tr2 = pa.table({"speaker_id": ["d"], "text": ["w9"]})
    p1, p2, p3 = tmp_path / "train0.parquet", tmp_path / "test.parquet", tmp_path / "train1.parquet"
    pq.write_table(tr, p1); pq.write_table(te, p2); pq.write_table(tr2, p3)
    return str(p1), str(p2), str(p3)

def test_overlap_exact(files):
    tr, te, _ = files
    c = connect(threads=1, remote=False)
    s = overlap_stats(c, [tr], [te], "speaker_id", "text")
    assert s["n_train_rows"] == 6 and s["n_test_rows"] == 6
    assert s["n_test_null"] == 2
    assert s["n_train_entities"] == 3 and s["n_test_entities"] == 2
    assert s["n_overlap_entities"] == 1
    assert s["pct_test_entities_leaked"] == 0.5
    assert s["n_test_rows_leaked"] == 2
    assert s["pct_test_rows_leaked"] == 0.5
    assert s["n_test_rows_exact_dup_same_entity"] == 1
    assert s["n_test_rows_leaked_novel_content"] == 1
    assert s["pct_leaked_rows_explained_by_exact_dup"] == 0.5
    assert s["mean_rows_per_entity_train"] == 2.0

def test_multi_shard_train(files):
    tr, te, tr2 = files
    c = connect(threads=1, remote=False)
    s = overlap_stats(c, [tr, tr2], [te], "speaker_id")
    assert s["n_overlap_entities"] == 2 and s["pct_test_rows_leaked"] == 1.0
    assert "n_test_rows_exact_dup_same_entity" not in s

def test_schema_and_content(files):
    tr, _, _ = files
    c = connect(threads=1, remote=False)
    cols = schema(c, tr)
    assert [n for n, _ in cols] == ["speaker_id", "text"]
    assert pick_content_col(cols, "speaker_id") == "text"
    assert pick_content_col([("speaker_id", "VARCHAR")], "speaker_id") is None

def test_disjoint_is_zero(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pq.write_table(pa.table({"u": [1, 1, 2]}), a); pq.write_table(pa.table({"u": [3, 4]}), b)
    s = overlap_stats(connect(threads=1, remote=False), [str(a)], [str(b)], "u")
    assert s["n_overlap_entities"] == 0 and s["pct_test_rows_leaked"] == 0.0

def test_column_cache_dir_is_explicit(tmp_path, monkeypatch):
    import io, fsspec
    from splitcensus import scan
    assert not hasattr(scan, "CACHE_DIR")
    src = tmp_path / "remote.parquet"
    pq.write_table(pa.table({"speaker_id": ["a", "b", "a"]}), src)
    served = src.read_bytes()
    reads = []

    def fake_open(url, *a, **k):
        reads.append(url)
        return io.BytesIO(served)

    monkeypatch.setattr(fsspec, "open", fake_open)
    url = "https://example.invalid/data.parquet"
    cache = tmp_path / "cache"

    first = scan.load_columns([url], ["speaker_id"], cache_dir=cache)
    assert len(reads) == 1 and len(list(cache.glob("*.parquet"))) == 1
    scan.load_columns([url], ["speaker_id"], cache_dir=cache)
    assert len(reads) == 1

    pq.write_table(pa.table({"speaker_id": ["z"]}), src)
    served = src.read_bytes()
    fresh_dir = tmp_path / "unused"
    fresh = scan.load_columns([url], ["speaker_id"], cache_dir=None)
    assert len(reads) == 2 and not fresh_dir.exists()
    assert fresh.to_pylist() == [{"speaker_id": scan._hash_table(pq.read_table(src), ["speaker_id"])["speaker_id"][0].as_py()}]
    cached = scan.load_columns([url], ["speaker_id"], cache_dir=cache)
    assert len(reads) == 2 and cached.equals(first)
