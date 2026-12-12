"""Stage 2: query the dataset viewer for auto-converted parquet files (resumable, concurrent)."""
from __future__ import annotations
import json, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote
from .http import Client

DS = "https://datasets-server.huggingface.co"

def parquet_index(dataset_id: str, client: Client) -> dict:
    r = client.get(f"{DS}/parquet?dataset={quote(dataset_id, safe='/')}")
    out = {"dataset_id": dataset_id, "status": r.status_code}
    if r.status_code == 200:
        j = r.json()
        out["parquet_files"] = [
            {k: f.get(k) for k in ("config", "split", "url", "size")} for f in j.get("parquet_files", [])
        ]
        out["pending"] = j.get("pending", [])
        out["failed"] = j.get("failed", [])
        out["partial"] = j.get("partial", False)
    else:
        try:
            out["error"] = r.json().get("error")
        except Exception:
            out["error"] = r.text[:300]
    return out

def fetch_all(ids: list[str], out_jsonl: Path, workers: int = 4) -> dict[str, dict]:
    """Append one JSON line per dataset; already-fetched ids (with non-429/5xx status) are skipped."""
    done: dict[str, dict] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            d = json.loads(line)
            if d["status"] not in (429, 500, 502, 503, 504):
                done[d["dataset_id"]] = d
    todo = [i for i in ids if i not in done]
    lock = threading.Lock()
    local = threading.local()
    def work(i):
        if not hasattr(local, "c"):
            local.c = Client()
        return parquet_index(i, local.c)
    with ThreadPoolExecutor(workers) as ex, out_jsonl.open("a") as fh:
        for fut in as_completed([ex.submit(work, i) for i in todo]):
            d = fut.result()
            with lock:
                fh.write(json.dumps(d) + "\n"); fh.flush()
                done[d["dataset_id"]] = d
    return done
