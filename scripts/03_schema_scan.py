"""Stage 3: eligible (dataset, config) pairs -> parquet schema -> entity-column candidates (resumable)."""
import argparse, json, sys, threading, traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splitcensus.rules import split_role, entity_match
from splitcensus.scan import connect, schema

ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max-configs", type=int, default=3)
a = ap.parse_args()
root = Path(__file__).resolve().parents[1]
idx = {}
for line in (root / "data/checkpoints/parquet_index.jsonl").read_text().splitlines():
    d = json.loads(line); idx[d["dataset_id"]] = d  # last write wins

def eligible_configs(d):
    by = defaultdict(lambda: defaultdict(list))
    for f in d.get("parquet_files", []):
        role = split_role(f["split"])
        if role:
            by[f["config"]][(role, f["split"])].append(f)
    out = []
    for cfg, splits in by.items():
        roles = {r for r, _ in splits}
        if "train" in roles and roles & {"test", "validation"}:
            out.append((cfg, {f"{r}|{s}": [x["url"] for x in v] for (r, s), v in splits.items()},
                        {f"{r}|{s}": sum(x["size"] or 0 for x in v) for (r, s), v in splits.items()}))
    out.sort(key=lambda x: (x[0] != "default", x[0]))
    return out

out_f = root / "data/checkpoints/schema_scan.jsonl"
done = set()
if out_f.exists():
    for line in out_f.read_text().splitlines():
        r = json.loads(line); done.add((r["dataset_id"], r["config"]))
jobs = []
elig_summary = {}
for ds, d in idx.items():
    if d["status"] != 200:
        continue
    ec = eligible_configs(d)
    elig_summary[ds] = len(ec)
    for cfg, urls, sizes in ec[: a.max_configs]:
        if (ds, cfg) not in done:
            jobs.append((ds, cfg, urls, sizes, len(ec), d.get("partial", False)))
(root / "data/checkpoints/eligible_configs.json").write_text(json.dumps(elig_summary))
print("datasets with >=1 eligible config:", sum(1 for v in elig_summary.values() if v), "jobs:", len(jobs), flush=True)
local = threading.local(); lock = threading.Lock()
def work(j):
    ds, cfg, urls, sizes, n_elig, partial = j
    if not hasattr(local, "c"):
        local.c = connect(threads=2)
    train_key = sorted(k for k in urls if k.startswith("train|"))[0]
    rec = dict(dataset_id=ds, config=cfg, n_eligible_configs=n_elig, partial=partial, split_urls=urls, split_bytes=sizes)
    try:
        cols = schema(local.c, urls[train_key][0])
        rec["schema"] = cols
        rec["candidates"] = [dict(col=n, dtype=t, word=m[0], tier=m[1]) for n, t in cols if (m := entity_match(n, t))]
        rec["ok"] = True
    except Exception as e:
        rec["ok"] = False; rec["error"] = repr(e)[:400]
    return rec
n = 0
with ThreadPoolExecutor(a.workers) as ex, out_f.open("a") as fh:
    for fut in as_completed([ex.submit(work, j) for j in jobs]):
        r = fut.result()
        with lock:
            fh.write(json.dumps(r) + "\n"); fh.flush(); n += 1
            if n % 100 == 0:
                print("scanned", n, flush=True)
print("done", n)
