"""splitcensus command line: check a train/eval split for entity overlap.

  splitcensus check --train train.parquet --eval test.parquet --entity speaker_id
  splitcensus check --hf facebook/voxpopuli --config cs            # entity columns auto-detected
  splitcensus check --hf OpenAssistant/oasst1 --entity user_id --max-rows-leaked 0.05

Exit codes: 0 = no overlap above threshold, 1 = overlap above threshold, 2 = usage/data error
(including: no entity column found, an entity column missing from an eval file, unreadable files).

Columns passed with --entity are always enforced. Auto-detected columns are skipped (reported, never
failed) when the training split has fewer than 5 distinct values or is almost row-unique, because such
columns are usually categories or row ids rather than entities."""
from __future__ import annotations
import argparse, json, sys
from .rules import entity_match, split_role, cardinality_verdict

def _arrow_type_to_sql(t) -> str:
    import pyarrow as pa
    if pa.types.is_dictionary(t):  # pandas categoricals / dictionary-encoded columns
        t = t.value_type
    if pa.types.is_string(t) or pa.types.is_large_string(t) or getattr(pa.types, "is_string_view", lambda _: False)(t): return "VARCHAR"
    if pa.types.is_string(t) or pa.types.is_large_string(t): return "VARCHAR"
    if pa.types.is_integer(t): return "BIGINT"
    if pa.types.is_floating(t): return "DOUBLE"
    if pa.types.is_boolean(t): return "BOOLEAN"
    return str(t).upper()

def read_schema(path: str) -> list[tuple[str, str]]:
    import fsspec, pyarrow.parquet as pq
    if path.startswith("http"):
        with fsspec.open(path, "rb", block_size=2 ** 16, cache_type="none") as f:
            s = pq.ParquetFile(f).schema_arrow
    else:
        s = pq.read_schema(path)
    return [(f.name, _arrow_type_to_sql(f.type)) for f in s]

def detect_entities(cols: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out = []
    for name, t in cols:
        m = entity_match(name, t)
        if m: out.append((name, m[1]))
    return out

def _spaced(xs, k):
    if k <= 0 or len(xs) <= k: return list(xs)
    return [xs[round(i * (len(xs) - 1) / (k - 1))] for i in range(k)]

def hf_split_urls(dataset: str, config: str | None, max_files: int) -> tuple[str, dict[str, list[str]]]:
    from .http import Client
    from .dsserver import parquet_index
    idx = parquet_index(dataset, Client())
    if idx["status"] != 200:
        raise SystemExit(f"datasets-server returned {idx['status']}: {idx.get('error')}")
    files = idx["parquet_files"]
    configs = sorted({f["config"] for f in files})
    cfg = config or ("default" if "default" in configs else configs[0])
    if cfg not in configs:
        raise SystemExit(f"config {cfg!r} not found; available: {configs[:20]}")
    by: dict[str, list[str]] = {}
    for f in files:
        if f["config"] == cfg:
            by.setdefault(f["split"], []).append(f["url"])
    return cfg, {k: _spaced(sorted(v), max_files) for k, v in by.items()}

def check(train: list[str], evals: dict[str, list[str]], entities: list[str] | None, threshold: float) -> dict:
    from . import scan
    from .scan import connect, overlap_stats
    scan.CACHE_DIR = None  # the column cache is for the census scripts; the CLI never writes to disk
    cols = read_schema(train[0])
    names = {n for n, _ in cols}
    if entities:
        missing = [e for e in entities if e not in names]
        if missing: raise SystemExit(f"entity column(s) not in train schema: {missing}")
        ents = [(e, "explicit") for e in entities]
    else:
        ents = detect_entities(cols)
    if not ents:
        raise SystemExit("no entity-like columns detected; pass --entity")
    for split, urls in evals.items():
        enames = {n for n, _ in read_schema(urls[0])}
        missing = [e for e, _ in ents if e not in enames]
        if missing: raise SystemExit(f"entity column(s) not in {split} schema: {missing}")
    report = dict(entities_checked=[e for e, _ in ents], threshold_rows_leaked=threshold, results=[], failed=False)
    c = connect(remote=False)
    for e, tier in ents:
        for split, urls in evals.items():
            st = overlap_stats(c, train, urls, e)
            verdict = cardinality_verdict(st["n_train_rows"] - st["n_train_null"], st["n_train_entities"])
            pr = st["pct_test_rows_leaked"] or 0.0
            enforced = tier == "explicit" or verdict == "ok"
            fail = enforced and pr > threshold
            report["results"].append(dict(entity=e, tier=tier, eval_split=split, cardinality=verdict, enforced=enforced, failed=fail,
                                          **{k: st[k] for k in ("n_test_entities", "n_overlap_entities", "pct_test_entities_leaked",
                                                                "n_test_rows", "n_test_rows_leaked", "pct_test_rows_leaked")}))
            report["failed"] |= fail
    return report

def _print(report: dict, out=None):
    out = out or sys.stdout
    for r in report["results"]:
        pe = r["pct_test_entities_leaked"]; pr = r["pct_test_rows_leaked"]
        flag = "FAIL" if r["failed"] else ("ok" if r.get("enforced", r["cardinality"] == "ok") else "skip")
        print(f"[{flag}] {r['entity']:<20} train vs {r['eval_split']:<12} entities leaked "
              f"{r['n_overlap_entities']}/{r['n_test_entities']} ({(pe or 0):.1%}), rows leaked "
              f"{r['n_test_rows_leaked']}/{r['n_test_rows']} ({(pr or 0):.1%})"
              + ("" if r["cardinality"] == "ok" else f"  [{r['cardinality']}: " + ("enforced because passed with --entity]" if r.get("enforced") else "skipped, likely not an entity id]")), file=out)
    if report.get("note"): print(report["note"], file=out)
    print("RESULT:", "FAIL" if report["failed"] else "PASS", file=out)

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="splitcensus", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ck = sub.add_parser("check", help="check train vs eval splits for shared entities")
    src = ck.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", metavar="DATASET_ID", help="Hugging Face dataset id (uses the datasets-server parquet export)")
    src.add_argument("--train", nargs="+", metavar="PARQUET", help="local or https parquet file(s) for the train split")
    ck.add_argument("--eval", nargs="+", metavar="PARQUET", help="parquet file(s) for the eval split (with --train)")
    ck.add_argument("--config", help="dataset config (with --hf)")
    ck.add_argument("--entity", action="append", help="entity column to check (repeatable); default: auto-detect")
    ck.add_argument("--max-files", type=int, default=24, help="evenly spaced shards per split with --hf (0 = all); train sampling gives a lower bound")
    ck.add_argument("--max-rows-leaked", type=float, default=0.0, help="fail if more than this fraction of eval rows share an entity with train")
    ck.add_argument("--json", metavar="PATH", help="also write the report as JSON")
    a = ap.parse_args(argv)
    if not 0.0 <= a.max_rows_leaked <= 1.0:
        print("--max-rows-leaked must be a fraction between 0 and 1", file=sys.stderr); return 2
    try:
        if a.hf:
            cfg, splits = hf_split_urls(a.hf, a.config, a.max_files)
            train = [u for s, us in splits.items() if split_role(s) == "train" for u in us]
            evals = {s: us for s, us in splits.items() if split_role(s) in ("validation", "test")}
            if not train or not evals:
                print(f"need a train and an eval split; found {sorted(splits)}", file=sys.stderr); return 2
            print(f"{a.hf} [{cfg}] splits: {', '.join(f'{s}({len(u)} files)' for s, u in splits.items())}")
        else:
            if not a.eval: ap.error("--eval is required with --train")
            train, evals = a.train, {"eval": a.eval}
        report = check(train, evals, a.entity, a.max_rows_leaked)
    except SystemExit as e:
        if isinstance(e.code, str): print(e.code, file=sys.stderr); return 2
        raise
    except Exception as e:  # unreadable file, schema mismatch, network error: never report as exit 1 (overlap)
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr); return 2
    _print(report)
    if a.json:
        with open(a.json, "w") as f: json.dump(report, f, indent=1, default=float)
    return 1 if report["failed"] else 0

if __name__ == "__main__":
    sys.exit(main())
