"""Re-run selected Phase 2 datasets with more seeds and replace their rows in data/phase2/results.jsonl.
Usage: python scripts/07b_rerun_seeds.py 20 voxpopuli_cs voxpopuli_de ami_ihm"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splitcensus.experiments import run

ROOT = Path(__file__).resolve().parents[1]; P2 = ROOT / "data/phase2"; OUT = P2 / "results.jsonl"
n_seeds, names = int(sys.argv[1]), sys.argv[2:]
rows = {json.loads(l)["dataset"]: l for l in OUT.read_text().splitlines()}
for name in names:
    d = pd.read_parquet(P2 / f"{name}.parquet"); meta = json.loads((P2 / f"{name}.meta.json").read_text())
    X = d[[c for c in d.columns if c.startswith("f") and c[1:].isdigit()]].to_numpy(np.float32)
    r = run(name, "dense", X, d.y.to_numpy(), d.group.to_numpy(), d.is_eval.to_numpy(), seeds=tuple(range(n_seeds)),
            official_is_disjoint=bool(meta.get("mirror")), meta=dict(meta=meta, role="mirror" if meta.get("mirror") else "leaky"))
    rows[name] = json.dumps(r, default=float)
    print(f"{name}: n_seeds={n_seeds} group {r['group_mean']:.4f}±{r['group_std']:.4f} random {r['random_mean']:.4f}±{r['random_std']:.4f} "
          f"d1 {r['delta_official_vs_group']:+.4f} p={r['p_official_vs_group']:.3g} d2 {r['delta_random_vs_group']:+.4f} "
          f"CI {r['delta_random_vs_group_ci95']} p={r['p_random_vs_group_paired']:.3g}", flush=True)
OUT.write_text("\n".join(rows.values()) + "\n")
