"""DuckDB-based schema inspection and exact entity-overlap computation over remote parquet."""
from __future__ import annotations
import threading, time
from pathlib import Path
import duckdb

import pathlib
DEFAULT_CACHE_DIR: Path | None = Path(__file__).resolve().parents[2] / "data" / "cache" / "columns"
EXT = Path(__file__).resolve().parents[2] / ".duckdb_ext" / "httpfs.duckdb_extension"
CONTENT_PREFS = ("text", "sentence", "transcription", "transcript", "normalized_text", "raw_transcription",
                 "content", "review", "review_body", "review_text", "utterance", "question", "prompt",
                 "instruction", "input", "body", "abstract", "document", "code", "func_code_string",
                 "context", "comment", "message", "query", "premise", "dialogue", "article", "caption")

def connect(threads: int = 4, remote: bool = True) -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    if remote:
        try:
            c.execute("LOAD httpfs")
        except Exception:
            c.execute(f"INSTALL '{EXT}'; LOAD httpfs;")
        c.execute("SET http_retries=6; SET http_retry_wait_ms=2000; SET http_retry_backoff=2; SET http_timeout=120000;")
        c.execute("SET enable_http_metadata_cache=true")
    c.execute(f"SET threads={threads}")
    c.execute("SET memory_limit='2GB'")
    return c

def _lit(urls: list[str]) -> str:
    return "[" + ", ".join("'" + u.replace("'", "''") + "'" for u in urls) + "]"

def schema(c, url: str) -> list[tuple[str, str]]:
    """Column names and types, read from the parquet footer only."""
    return [(r[0], r[1]) for r in c.execute(f"DESCRIBE SELECT * FROM read_parquet({_lit([url])})").fetchall()]

def pick_content_col(cols: list[tuple[str, str]], entity_col: str) -> str | None:
    strs = {n.lower(): n for n, t in cols if t.upper().startswith("VARCHAR") and n != entity_col}
    for p in CONTENT_PREFS:
        if p in strs:
            return strs[p]
    return None

class Timeout(Exception):
    pass

def run_with_timeout(c, sql: str, seconds: float):
    timer = threading.Timer(seconds, c.interrupt)
    timer.start()
    try:
        return c.execute(sql).fetchall()
    except duckdb.InterruptException as e:
        raise Timeout(f"query exceeded {seconds}s") from e
    finally:
        timer.cancel()

def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'

def _aiohttp_timeout():
    import aiohttp
    return aiohttp.ClientTimeout(total=60, sock_read=30)

def _hash_table(t, cols):
    """Replace every value by md5(trimmed string) (NULL/'' -> NULL) right after reading one shard, so
    long text used as an entity (e.g. passages) or as content never sits in memory. Exact-match
    semantics are preserved up to md5 collisions."""
    con = duckdb.connect()
    con.register("t", t)
    sel = ", ".join(f"md5(NULLIF(trim(CAST({q(cn)} AS VARCHAR)), '')) AS {q(cn)}" for cn in cols)
    rel = con.sql(f"SELECT {sel} FROM t")
    out = rel.to_arrow_table() if hasattr(rel, "to_arrow_table") else rel.arrow()
    con.close()
    return out.read_all() if hasattr(out, "read_all") else out

def load_columns(urls: list[str], cols: list[str], workers: int = 4, deadline: float | None = None,
                 cache_dir: Path | None = DEFAULT_CACHE_DIR):
    """Read only the given columns from local or remote parquet files with pyarrow range reads.
    (DuckDB httpfs was ~25x slower on HF parquet with large audio/image columns in our tests.)"""
    import fsspec, pyarrow as pa, pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor
    def one(u):
        if deadline and time.time() > deadline:
            raise Timeout("deadline exceeded")
        last = None
        cf = None
        if not u.startswith("http"):
            return _hash_table(pq.read_table(u, columns=cols), cols)
        if cache_dir is not None:
            import hashlib
            cf = cache_dir / (hashlib.sha1((u + "|" + "|".join(cols) + "|md5v1").encode()).hexdigest() + ".parquet")
            if cf.exists():
                return pq.read_table(cf)
        for attempt in range(5):
            try:
                # cache_type="none": exact range reads only (fsspec's default 1 MB read-ahead per seek
                # downloaded ~25 MB per file of neighbouring audio/image bytes in our tests).
                with fsspec.open(u, "rb", block_size=2 ** 16, cache_type="none", client_kwargs={"timeout": _aiohttp_timeout()}) as f:
                    t = pq.ParquetFile(f).read(columns=cols)
                t = _hash_table(t, cols)
                if cf is not None:
                    cf.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(t, str(cf) + ".tmp"); pathlib.Path(str(cf) + ".tmp").rename(cf)
                return t
            except Timeout:
                raise
            except Exception as e:  # transient HTTP errors, 429s
                last = e
                if deadline and time.time() + 3 * 2 ** attempt > deadline:
                    raise Timeout('deadline exceeded during retries') from e
                time.sleep(min(60, 3 * 2 ** attempt))
        raise last
    with ThreadPoolExecutor(workers) as ex:
        tables = list(ex.map(one, urls))
    tables = [t.cast(pa.schema([pa.field(n, pa.string()) for n in t.column_names])) if t.num_rows else t for t in tables]
    return pa.concat_tables([t for t in tables], promote_options="permissive") if tables else None

def overlap_stats(c, train_urls: list[str], eval_urls: list[str], entity_col: str,
                  content_col: str | None = None, timeout: float = 900,
                  cache_dir: Path | None = DEFAULT_CACHE_DIR) -> dict:
    """Exact overlap of non-null, non-empty entity values between a train split and an eval split.
    Entities are compared as trimmed strings. If content_col is given, also counts eval rows whose
    exact (entity, content) pair also occurs in train (verbatim duplicates)."""
    t0 = time.time()
    deadline = t0 + timeout
    cols = [entity_col] + ([content_col] if content_col else [])
    tr_raw = load_columns(train_urls, cols, deadline=deadline, cache_dir=cache_dir)
    te_raw = load_columns(eval_urls, cols, deadline=deadline, cache_dir=cache_dir)
    c.register("tr_raw", tr_raw); c.register("te_raw", te_raw)
    e = q(entity_col)
    cc = f", {q(content_col)} AS h" if content_col else ", NULL::VARCHAR AS h"
    c.execute(f"CREATE OR REPLACE TEMP TABLE tr AS SELECT NULLIF(trim(CAST({e} AS VARCHAR)), '') AS e{cc} FROM tr_raw")
    c.execute(f"CREATE OR REPLACE TEMP TABLE te AS SELECT NULLIF(trim(CAST({e} AS VARCHAR)), '') AS e{cc} FROM te_raw")
    c.unregister("tr_raw"); c.unregister("te_raw")
    del tr_raw, te_raw
    row = c.execute("""
      WITH trg AS (SELECT e, count(*) n FROM tr WHERE e IS NOT NULL GROUP BY e),
           teg AS (SELECT e, count(*) n FROM te WHERE e IS NOT NULL GROUP BY e),
           ov AS (SELECT teg.e, teg.n FROM teg JOIN trg USING (e))
      SELECT (SELECT count(*) FROM tr), (SELECT count(*) FROM te),
             (SELECT count(*) FROM tr WHERE e IS NULL), (SELECT count(*) FROM te WHERE e IS NULL),
             (SELECT count(*) FROM trg), (SELECT count(*) FROM teg),
             (SELECT count(*) FROM ov), (SELECT coalesce(sum(n),0) FROM ov),
             (SELECT max(n) FROM trg), (SELECT max(n) FROM teg)
    """).fetchone()
    out = dict(n_train_rows=row[0], n_test_rows=row[1], n_train_null=row[2], n_test_null=row[3],
               n_train_entities=row[4], n_test_entities=row[5], n_overlap_entities=row[6],
               n_test_rows_leaked=int(row[7]), max_rows_per_entity_train=row[8], max_rows_per_entity_test=row[9])
    nt_nonnull = out["n_test_rows"] - out["n_test_null"]
    out["pct_test_entities_leaked"] = out["n_overlap_entities"] / out["n_test_entities"] if out["n_test_entities"] else None
    out["pct_test_rows_leaked"] = out["n_test_rows_leaked"] / nt_nonnull if nt_nonnull else None
    out["mean_rows_per_entity_train"] = (out["n_train_rows"] - out["n_train_null"]) / out["n_train_entities"] if out["n_train_entities"] else None
    out["mean_rows_per_entity_test"] = nt_nonnull / out["n_test_entities"] if out["n_test_entities"] else None
    if content_col:
        d = c.execute("""
          WITH trp AS (SELECT DISTINCT e, h FROM tr WHERE e IS NOT NULL AND h IS NOT NULL),
               trh AS (SELECT DISTINCT h FROM tr WHERE h IS NOT NULL),
               tre AS (SELECT DISTINCT e FROM tr WHERE e IS NOT NULL)
          SELECT (SELECT count(*) FROM te JOIN trp USING (e, h)),
                 (SELECT count(*) FROM te WHERE h IN (SELECT h FROM trh)),
                 (SELECT count(*) FROM te t WHERE t.e IN (SELECT e FROM tre) AND (t.h IS NULL OR t.h NOT IN (SELECT h FROM trh)))
        """).fetchone()
        out["n_test_rows_exact_dup_same_entity"] = d[0]
        out["n_test_rows_content_in_train"] = d[1]
        out["n_test_rows_leaked_novel_content"] = d[2]
        out["pct_leaked_rows_explained_by_exact_dup"] = d[0] / out["n_test_rows_leaked"] if out["n_test_rows_leaked"] else None
    out["content_col"] = content_col
    out["seconds"] = round(time.time() - t0, 1)
    c.execute("DROP TABLE IF EXISTS tr; DROP TABLE IF EXISTS te;")
    return out

def sample_values(c, url: str, cols: list[str], n: int = 5) -> list[tuple]:
    sel = ", ".join(f"CAST({q(x)} AS VARCHAR)" for x in cols)
    return c.execute(f"SELECT {sel} FROM read_parquet({_lit([url])}) LIMIT {n}").fetchall()
