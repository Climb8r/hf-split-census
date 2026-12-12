"""Stage 2: dataset-viewer parquet listings for every non-gated dataset (resumable)."""
import argparse, json, logging, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splitcensus.dsserver import fetch_all

ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
logging.basicConfig(level=logging.WARNING)
root = Path(__file__).resolve().parents[1]
df = pd.read_parquet(root / "data/raw/hub_top.parquet")
ids = df[(df.gated.astype(str) == "False") & (~df.disabled)].id.tolist()
t = time.time()
res = fetch_all(ids, root / "data/checkpoints/parquet_index.jsonl", workers=a.workers)
from collections import Counter
print("queried", len(ids), "in %.0fs" % (time.time() - t), Counter(d["status"] for d in res.values()))
