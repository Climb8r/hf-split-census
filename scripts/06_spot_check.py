"""Stage 6: dump raw sample rows for manual review of every overlapping (dataset, config, entity_col).
For each, reads small columns of the first eval shard and the first train shard (range reads), and shows
an entity value present in both with its eval and train rows. Output: data/spot_checks.jsonl"""
import json, sys
from pathlib import Path
import fsspec, pyarrow.parquet as pq, pandas as pd
root = Path(__file__).resolve().parents[1]
df = pd.read_parquet(root / "data/census_results.parquet")
sch = {(s["dataset_id"], s["config"]): s for s in map(json.loads, (root / "data/checkpoints/schema_scan.jsonl").read_text().splitlines())}
ov = df[df.auto_class == "overlap"].sort_values("downloads", ascending=False).drop_duplicates(["dataset_id", "entity_col"])
def small_cols(schema, ent):
    keep = [n for n, t in schema if (t.upper().startswith("VARCHAR") or t.upper() in ("BIGINT", "INTEGER", "SMALLINT", "TINYINT", "BOOLEAN", "DOUBLE", "FLOAT"))]
    return [ent] + [c for c in keep if c != ent][:6]
def read(u, cols, n):
    with fsspec.open(u, "rb", block_size=2 ** 16, cache_type="none") as f:
        pf = pq.ParquetFile(f)
        return pf.read_row_group(0, columns=cols).slice(0, n).to_pandas()
out = open(root / "data/spot_checks.jsonl", "w")
for _, r in ov.iterrows():
    s = sch[(r.dataset_id, r.config)]
    cols = small_cols(s["schema"], r.entity_col)
    ev = s["split_urls"][r.eval_split][0]
    tr_keys = [k for k in s["split_urls"] if k.startswith("train|")]
    try:
        te = read(ev, cols, 2000)
        tr = read(s["split_urls"][tr_keys[0]][0], cols, 20000)
        common = set(te[r.entity_col].astype(str)) & set(tr[r.entity_col].astype(str))
        val = sorted(common)[0] if common else None
        def rows(d):
            x = d[d[r.entity_col].astype(str) == val].head(2) if val is not None else d.head(2)
            return [{k: (str(v)[:160]) for k, v in rec.items()} for rec in x.to_dict("records")]
        rec = dict(dataset_id=r.dataset_id, config=r.config, entity_col=r.entity_col, cols=cols, shared_value=val,
                   n_unique_in_eval_sample=int(te[r.entity_col].nunique()), eval_rows=rows(te), train_rows=rows(tr))
    except Exception as e:
        rec = dict(dataset_id=r.dataset_id, config=r.config, entity_col=r.entity_col, error=repr(e)[:300])
    out.write(json.dumps(rec, default=str) + "\n"); out.flush()
    print(json.dumps(rec, default=str)[:1500]); print()
