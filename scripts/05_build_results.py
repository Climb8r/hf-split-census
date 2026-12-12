"""Stage 5: merge scans + Hub metadata + dataset-viewer /info (ClassLabel features) + manual review
-> data/census_results.parquet / .csv and data/funnel.json."""
import json, sys
from collections import Counter
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splitcensus.rules import cardinality_verdict, domain_bucket, closed_set_hint
from splitcensus.http import Client

root = Path(__file__).resolve().parents[1]
ck = root / "data/checkpoints"
hub = pd.read_parquet(root / "data/raw/hub_top.parquet").set_index("id")
idx = {}
for l in (ck / "parquet_index.jsonl").read_text().splitlines():
    d = json.loads(l); idx[d["dataset_id"]] = d
schema = [json.loads(l) for l in (ck / "schema_scan.jsonl").read_text().splitlines()]
last = {}
for l in (ck / "overlap_scan.jsonl").read_text().splitlines():
    r = json.loads(l); last[(r["dataset_id"], r["config"], r["entity_col"], r["eval_split"])] = r
elig = json.loads((ck / "eligible_configs.json").read_text())

# ClassLabel features per (dataset, config), cached
info_f = ck / "info.json"
info = json.loads(info_f.read_text()) if info_f.exists() else {}
cl = Client()
for ds in sorted({k[0] for k in last}):
    if ds in info:
        continue
    r = cl.get(f"https://datasets-server.huggingface.co/info?dataset={ds}")
    feats = {}
    if r.status_code == 200:
        for cfg, di in r.json().get("dataset_info", {}).items():
            feats[cfg] = [n for n, f in (di.get("features") or {}).items() if isinstance(f, dict) and f.get("_type") == "ClassLabel"]
    info[ds] = feats
    info_f.write_text(json.dumps(info))
review_f = root / "data/manual_review.json"
review = json.loads(review_f.read_text()) if review_f.exists() else {}

rows = []
for (ds, cfg, col, ev), r in last.items():
    h = hub.loc[ds]
    tags = list(h["tags"])
    rec = dict(dataset_id=ds, config=cfg, downloads=int(h["downloads"]), likes=int(h["likes"]), hub_rank=int(h["rank"]),
               entity_col=col, entity_word=r["entity_word"], tier=r["tier"], eval_split=ev,
               train_splits="+".join(x.split("|", 1)[1] for x in r.get("train_splits", [])),
               domain=domain_bucket(tags, r["entity_word"]),
               modality_tags="|".join(t for t in tags if t.startswith(("modality:", "task_categories:", "task_ids:"))),
               scan_status="ok" if r["ok"] else r.get("error", "error"),
               partial_parquet=bool(idx[ds].get("partial")), n_train_files=r.get("n_train_files"),
               n_train_files_used=r.get("n_train_files_used", r.get("n_train_files")),
               n_eval_files=r.get("n_eval_files"), n_eval_files_used=r.get("n_eval_files_used", r.get("n_eval_files")),
               files_truncated=bool(r.get("files_truncated")), content_col=r.get("content_col"))
    for k in ("n_train_rows", "n_test_rows", "n_train_null", "n_test_null", "n_train_entities", "n_test_entities",
              "n_overlap_entities", "n_test_rows_leaked", "pct_test_entities_leaked", "pct_test_rows_leaked",
              "mean_rows_per_entity_train", "mean_rows_per_entity_test", "max_rows_per_entity_train",
              "n_test_rows_exact_dup_same_entity", "n_test_rows_content_in_train", "n_test_rows_leaked_novel_content",
              "pct_leaked_rows_explained_by_exact_dup", "seconds"):
        rec[k] = r.get(k)
    if r["ok"]:
        rec["cardinality_verdict"] = cardinality_verdict(r["n_train_rows"] - r["n_train_null"], r["n_train_entities"])
    else:
        rec["cardinality_verdict"] = None
    label_cols = info.get(ds, {}).get(cfg, [])
    rec["entity_is_classlabel"] = col in label_cols
    rec["closed_set_hint"] = closed_set_hint(tags, col, label_cols)
    if not r["ok"]:
        cls = "not_scanned"
    elif rec["cardinality_verdict"] != "ok":
        cls = "excluded_" + rec["cardinality_verdict"]
    elif not r["n_overlap_entities"]:
        cls = "clean_on_sampled_shards" if r.get("files_truncated") else "clean"
    else:
        cls = "overlap"
    rec["auto_class"] = cls
    mr = review.get(f"{ds}::{col}")
    rec["manual_verdict"] = mr["verdict"] if mr else None
    rec["manual_note"] = mr["note"] if mr else None
    rec["task_type"] = mr.get("task") if mr else None
    rows.append(rec)
df = pd.DataFrame(rows).sort_values(["auto_class", "downloads"], ascending=[True, False])
df.to_parquet(root / "data/census_results.parquet", index=False)
df.to_csv(root / "data/census_results.csv", index=False)

n_hub = len(hub)
gated = int((hub.gated != "False").sum())
st = Counter(d["status"] for d in idx.values())
ds_ok = df[df.scan_status == "ok"]
def nds(x): return int(x.dataset_id.nunique())
funnel = {
    "hub_top_n": n_hub, "gated_excluded": gated, "queried_dataset_viewer": len(idx),
    "viewer_status": dict(st),
    "with_parquet_files": sum(1 for d in idx.values() if d["status"] == 200 and d.get("parquet_files")),
    "with_train_and_eval_split": sum(1 for v in elig.values() if v),
    "configs_schema_scanned": len(schema),
    "datasets_with_entity_candidate": len({s["dataset_id"] for s in schema if s.get("candidates")}),
    "candidate_rows (dataset,config,col,eval_split)": len(df),
    "datasets_scanned_ok_any": nds(ds_ok),
    "datasets_not_scanned_any_timeout": nds(df[df.scan_status != "ok"]) ,
    "datasets_passing_cardinality": nds(ds_ok[ds_ok.cardinality_verdict == "ok"]),
    "datasets_with_overlap": nds(df[df.auto_class == "overlap"]),
    "datasets_all_clean": nds(ds_ok[ds_ok.cardinality_verdict == "ok"]) - nds(df[df.auto_class == "overlap"]),
}
(root / "data/funnel.json").write_text(json.dumps(funnel, indent=1))
print(json.dumps(funnel, indent=1))
print(df.auto_class.value_counts().to_dict())
