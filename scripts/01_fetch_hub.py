"""Stage 1: top-N most-downloaded Hub datasets -> data/raw/hub_top.parquet (resumable)."""
import argparse, json, logging, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splitcensus.hub import fetch_top

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=2500)
a = ap.parse_args()
logging.basicConfig(level=logging.INFO)
root = Path(__file__).resolve().parents[1]
rows = fetch_top(a.n, root / "data/checkpoints/hub_pages")
df = pd.DataFrame(rows)
df["rank"] = range(1, len(df) + 1)
df["tags"] = df["tags"].apply(lambda t: list(t or []))
df["gated"] = df["gated"].astype(str)
df["disabled"] = df["disabled"].fillna(False).astype(bool)
df.to_parquet(root / "data/raw/hub_top.parquet", index=False)
print(len(df), "datasets; downloads range", df.downloads.min(), "-", df.downloads.max())
print("gated:", (df.gated != "False").sum(), "disabled:", df.disabled.sum())
