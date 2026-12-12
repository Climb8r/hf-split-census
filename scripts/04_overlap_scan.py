"""Stage 4: exact entity overlap (train vs each eval split) for every candidate column (resumable)."""
import argparse, json, sys, threading, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splitcensus.scan import connect, overlap_stats, pick_content_col, Timeout

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max-files", type=int, default=24)
ap.add_argument("--timeout", type=float, default=60); ap.add_argument("--retry-timeouts", action="store_true")
a = ap.parse_args()
root = Path(__file__).resolve().parents[1]
out_f = root / "data/checkpoints/overlap_scan.jsonl"
done = set()
if out_f.exists():
    for line in out_f.read_text().splitlines():
        r = json.loads(line)
        if r.get("ok") or (r.get("final_error") and not (a.retry_timeouts and r.get("error") == "timeout")):
            done.add((r["dataset_id"], r["config"], r["entity_col"], r["eval_split"]))
jobs = []
for line in (root / "data/checkpoints/schema_scan.jsonl").read_text().splitlines():
    s = json.loads(line)
    if not s.get("ok") or not s["candidates"]:
        continue
    urls = s["split_urls"]
    train = [u for k, v in sorted(urls.items()) if k.startswith("train|") for u in v]
    for cand in s["candidates"]:
        content = pick_content_col([tuple(x) for x in s["schema"]], cand["col"])
        for k, v in sorted(urls.items()):
            if k.startswith(("test|", "validation|")):
                key = (s["dataset_id"], s["config"], cand["col"], k)
                if key not in done:
                    jobs.append(dict(dataset_id=s["dataset_id"], config=s["config"], entity_col=cand["col"],
                                     entity_word=cand["word"], tier=cand["tier"], eval_split=k,
                                     train_urls=train, eval_urls=v, content_col=content,
                                     train_splits=[k2 for k2 in urls if k2.startswith("train|")]))
print("jobs", len(jobs), flush=True)
def spaced(urls, k):
    """Deterministic, evenly spaced shard sample (all shards if <= k). Sampling train shards makes
    overlap a LOWER BOUND; sampling eval shards estimates eval-row percentages on a subset."""
    if len(urls) <= k:
        return urls
    return [urls[round(i * (len(urls) - 1) / (k - 1))] for i in range(k)]
local = threading.local(); lock = threading.Lock()
def work(j):
    if not hasattr(local, "c"):
        local.c = connect(threads=3)
    rec = {k: j[k] for k in ("dataset_id", "config", "entity_col", "entity_word", "tier", "eval_split", "content_col", "train_splits")}
    rec["n_train_files"], rec["n_eval_files"] = len(j["train_urls"]), len(j["eval_urls"])
    tr, ev = spaced(j["train_urls"], a.max_files), spaced(j["eval_urls"], a.max_files)
    rec["n_train_files_used"], rec["n_eval_files_used"] = len(tr), len(ev)
    rec["files_truncated"] = len(tr) < len(j["train_urls"]) or len(ev) < len(j["eval_urls"])
    for attempt in range(2):
        try:
            rec.update(overlap_stats(local.c, tr, ev, j["entity_col"], j["content_col"] if attempt == 0 else None, timeout=a.timeout))
            rec["ok"] = True
            if attempt == 1:
                rec["note"] = "content dup check skipped after failure"
            return rec
        except Timeout as e:
            rec["ok"] = False; rec["error"] = "timeout"; rec["final_error"] = True
            return rec
            try:
                local.c.close()
            except Exception:
                pass
            local.c = connect(threads=3)
        except Exception as e:
            rec["ok"] = False; rec["error"] = repr(e)[:500]
    rec["final_error"] = True
    return rec
n = 0
with ThreadPoolExecutor(a.workers) as ex, out_f.open("a") as fh:
    for fut in as_completed([ex.submit(work, j) for j in jobs]):
        r = fut.result()
        with lock:
            fh.write(json.dumps(r, default=str) + "\n"); fh.flush(); n += 1
            print(n, r["dataset_id"], r["entity_col"], r["eval_split"], "ok" if r["ok"] else r.get("error", "")[:120], r.get("seconds"), flush=True)
print("done", n)
