"""Run the Phase 2 inflation harness on every prepared dataset in data/phase2/ (resumable)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splitcensus.experiments import run

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "data/phase2"; OUT = P2 / "results.jsonl"
done = {json.loads(l)["dataset"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
names = sys.argv[1:] or sorted(p.stem for p in P2.glob("*.parquet"))
for name in names:
    if name in done: print("skip", name); continue
    d = pd.read_parquet(P2 / f"{name}.parquet"); meta = json.loads((P2 / f"{name}.meta.json").read_text())
    if "x" in d.columns:
        kind, X = "text", d.x.astype(str).tolist()
    else:
        kind, X = "dense", d[[c for c in d.columns if c.startswith("f") and c[1:].isdigit()]].to_numpy(np.float32)
    mirror = bool(meta.get("mirror"))
    t = time.time()
    r = run(name, kind, X, d.y.to_numpy(), d.group.to_numpy(), d.is_eval.to_numpy(), official_is_disjoint=mirror,
            meta=dict(meta=meta, role="mirror" if mirror else "leaky"))
    with OUT.open("a") as f: f.write(json.dumps(r, default=float) + "\n")
    print(f"{name}: official {r['official']:.4f} [leak {r['official_leak_rows']:.2f}] group {r['group_mean']:.4f}±{r['group_std']:.4f} "
          f"random {r['random_mean']:.4f}±{r['random_std']:.4f}  d1 {r['delta_official_vs_group']:+.4f} p={r['p_official_vs_group']:.2g} "
          f"d2 {r['delta_random_vs_group']:+.4f} p={r['p_random_vs_group_paired']:.2g}  {time.time()-t:.0f}s", flush=True)
