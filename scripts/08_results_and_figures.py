"""Assemble Phase 2 results (CSV/JSON) and draw fig1 (census overview) and fig2 (inflation deltas)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D, FIG = ROOT / "data", ROOT / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj

# ---------------- results table ----------------
import sys; sys.path.insert(0, str(ROOT / "src"))
from splitcensus.experiments import corrected_paired_t

def _corrected(r):
    """Nadeau-Bengio corrected resampled t for Delta 2 (recomputed from the per-seed scores)."""
    d = np.array(r["random"]) - np.array(r["group"])
    n_test = float(np.mean(r["group_eval_sizes"] + r["random_eval_sizes"]))
    _, ci, p = corrected_paired_t(d, r["n_rows"] - n_test, n_test)
    return dict(d2c_ci_lo=ci[0], d2c_ci_hi=ci[1], p_d2_corrected=p,
                disjoint_eval_size_min=min(r["group_eval_sizes"]), disjoint_eval_size_max=max(r["group_eval_sizes"]),
                disjoint_eval_class_l1_max=float(np.max(r["group_eval_class_l1"])))

R = [json.loads(l) for l in (D / "phase2/results.jsonl").read_text().splitlines()]
rows = []
for r in R:
    m = r["meta"]
    rows.append(dict(dataset=r["dataset"], role=r["role"], hf_id=m["dataset"], modality=m["modality"], task=m["task"], entity=m["group"],
                     metric=r["metric"], n_seeds=len(r["seeds"]), n_rows=r["n_rows"], n_eval=r["n_eval_official"], n_entities=r["n_groups"], n_classes=r["n_classes"],
                     official_eval_rows_leaked=r["official_leak_rows"],
                     official=r["official"], official_ci_lo=r["official_ci95"][0], official_ci_hi=r["official_ci95"][1],
                     disjoint_mean=r["group_mean"], disjoint_std=r["group_std"],
                     random_mean=r["random_mean"], random_std=r["random_std"],
                     random_eval_rows_leaked=float(np.mean(r["random_leak_rows"])),
                     delta_official_minus_disjoint=r["delta_official_vs_group"],
                     d1_ci_lo=r["delta_official_vs_group_ci95"][0], d1_ci_hi=r["delta_official_vs_group_ci95"][1],
                     p_d1_one_sample_t=r["p_official_vs_group"],
                     delta_random_minus_disjoint=r["delta_random_vs_group"],
                     d2_ci_lo=r["delta_random_vs_group_ci95"][0], d2_ci_hi=r["delta_random_vs_group_ci95"][1],
                     p_d2_paired_t=r["p_random_vs_group_paired"],
                     **_corrected(r),
                     disjoint_eval_class_l1=float(np.mean(r["group_eval_class_l1"])),
                     sampling=json.dumps(m.get("sampling")) if m.get("sampling") else "full splits"))
T = pd.DataFrame(rows)
lk = T.role == "leaky"
T.loc[lk, "p_d2_holm"] = holm(T.loc[lk, "p_d2_paired_t"]); T.loc[lk, "p_d2c_holm"] = holm(T.loc[lk, "p_d2_corrected"]); T.loc[lk, "p_d1_holm"] = holm(T.loc[lk, "p_d1_one_sample_t"])
order = ["boolq", "freesound", "voxpopuli_cs", "voxpopuli_de", "ami_ihm", "oasst1", "oasst2", "new_york_smells", "squad_v2_mirror", "common_voice_ar_mirror"]
T["o"] = T.dataset.map({k: i for i, k in enumerate(order)}); T = T.sort_values("o").drop(columns="o")
T.to_csv(D / "phase2_inflation_results.csv", index=False)
(D / "phase2_inflation_results.json").write_text(json.dumps(dict(
    design=dict(seeds="0..4 (5 seeds); 0..19 (20 seeds) for voxpopuli_cs, voxpopuli_de, ami_ihm", model_text="TF-IDF(1-2gram, min_df=2, 200k) + LogisticRegression(C=2, balanced)",
                model_dense="StandardScaler + LogisticRegression(C=1, balanced)", metric="macro-F1",
                disjoint="seeded greedy entity-disjoint holdout of the pooled official train+eval rows, target size and class mix from the official eval split (achieved sizes and L1 are reported per dataset)",
                random="stratified random holdout of the same size (leaky by construction)",
                delta1="official - disjoint mean; 95% CI combines bootstrap SE of the official score and t-SE of the disjoint mean; one-sample t-test",
                delta2="random - disjoint, paired by seed; t 95% CI; paired t-test; Holm correction across the 8 leaky datasets",
                delta2_corrected="same differences; Nadeau-Bengio corrected resampled t (variance x (1/J + n_test/n_train)); 95% CI; Holm across the 8 leaky datasets. Primary test in the paper.",
                preprocessing="vectorizer/scaler fitted on the training part of every split only"),
    results=T.to_dict("records"), raw=R), indent=1, default=float))
print(T[["dataset", "official", "disjoint_mean", "disjoint_std", "random_mean", "delta_official_minus_disjoint", "p_d1_one_sample_t",
         "delta_random_minus_disjoint", "p_d2_paired_t", "p_d2_holm"]].round(4).to_string())

# ---------------- fig1 ----------------
F = json.loads((D / "funnel.json").read_text())
C = pd.read_parquet(D / "census_results.parquet")
V = C[C.manual_verdict.fillna("").str.startswith("genuine")].copy()
V["ds_short"] = V.dataset_id.str.split("/").str[-1]
V.loc[V.dataset_id.str.startswith("super_glue"), "ds_short"] = "super_glue/boolq"
best = V.sort_values("pct_test_rows_leaked", ascending=False).groupby("dataset_id").head(1).sort_values("pct_test_rows_leaked")
fig, ax = plt.subplots(1, 3, figsize=(7.6, 3.2), gridspec_kw=dict(width_ratios=[1.25, 0.8, 1.3]))
steps = [("Top-downloaded datasets", F["hub_top_n"]), ("Not gated", F["queried_dataset_viewer"]), ("Parquet export", F["with_parquet_files"]),
         ("Train + eval split", F["with_train_and_eval_split"]), ("Entity-like column", F["datasets_with_entity_candidate"]),
         ("Passes cardinality", F["datasets_passing_cardinality"]), ("Any overlap", F["datasets_with_overlap"]), ("Verified genuine", best.dataset_id.nunique())]
y = np.arange(len(steps))[::-1]
ax[0].barh(y, [s[1] for s in steps], color=["#9bb7d4"] * 6 + ["#e8a33d", "#c0392b"]); ax[0].set_xscale("log")
ax[0].set_yticks(y, [s[0] for s in steps]); ax[0].set_xlabel("datasets (log)")
for yi, s in zip(y, steps): ax[0].text(s[1] * 1.08, yi, str(s[1]), va="center", fontsize=7)
ax[0].set_xlim(1, 2500 * 6); ax[0].set_title("a  Census funnel", loc="left", fontweight="bold")
dom = best.assign(kind=best.tier.map({"A": "person", "B": "source"}).fillna(best.tier)).groupby(["domain", "kind"]).size().unstack(fill_value=0)
dom.plot.barh(stacked=True, ax=ax[1], color={"person": "#c0392b", "source": "#e8a33d"}, width=0.6, legend=True)
ax[1].set_xlabel("verified datasets"); ax[1].set_ylabel(""); ax[1].legend(frameon=False, fontsize=7, title="entity", title_fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax[1].set_title("b  Domain", loc="left", fontweight="bold")
yy = np.arange(len(best))
ax[2].barh(yy - 0.2, best.pct_test_entities_leaked * 100, 0.4, color="#7f8c8d", label="% eval entities in train")
ax[2].barh(yy + 0.2, best.pct_test_rows_leaked * 100, 0.4, color="#c0392b", label="% eval rows from those entities")
ax[2].set_yticks(yy, [f"{a} [{c}] ({e})" if c != "default" else f"{a} ({e})" for a, c, e in zip(best.ds_short, best.config, best.entity_col)], fontsize=6.5)
ax[2].set_xlim(0, 105); ax[2].set_xlabel("%"); ax[2].legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=1)
ax[2].set_title("c  Severity (worst config per dataset)", loc="left", fontweight="bold")
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(FIG / f"fig1_census_overview.{ext}", dpi=300, bbox_inches="tight")
fig.savefig(ROOT / "paper" / "figures" / "fig1_census_overview.pdf", bbox_inches="tight")  # copy the paper includes

# ---------------- fig2 ----------------
labels = {"boolq": "BoolQ (passage)", "freesound": "Freesound (uploader)*", "voxpopuli_cs": "VoxPopuli cs (speaker)", "voxpopuli_de": "VoxPopuli de (speaker)",
          "ami_ihm": "AMI ihm (speaker)", "oasst1": "OASST1 (author)", "oasst2": "OASST2 (author)", "new_york_smells": "NY Smells (session)\u2020",
          "squad_v2_mirror": "SQuAD v2 (article) - mirror", "common_voice_ar_mirror": "Common Voice ar (speaker) - mirror"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
yy = np.arange(len(T))[::-1]
for j, (col, lo, hi, p, title) in enumerate([
        ("delta_official_minus_disjoint", "d1_ci_lo", "d1_ci_hi", "p_d1_one_sample_t", "a  Official split \u2212 entity-disjoint"),
        ("delta_random_minus_disjoint", "d2c_ci_lo", "d2c_ci_hi", "p_d2c_holm", "b  Random (leaky) \u2212 entity-disjoint, same pool")]):
    a = ax[j]
    for yi, (_, r) in zip(yy, T.iterrows()):
        c = "#2c3e50" if r.role == "mirror" else ("#c0392b" if r[lo] > 0 else "#7f8c8d")
        a.errorbar(r[col] * 100, yi, xerr=[[100 * (r[col] - r[lo])], [100 * (r[hi] - r[col])]], fmt="o" if r.role == "leaky" else "D", color=c, ms=4, capsize=2, lw=1)
        pv = r["p_d2_corrected"] if pd.isna(r[p]) else r[p]  # mirrors are outside the Holm family
        star = "" if j == 0 else "***" if pv < 1e-3 else "**" if pv < 1e-2 else "*" if pv < 0.05 else "n.s."  # Delta 1 is descriptive
        a.text(max(r[hi] * 100, r[col] * 100) + 1.5, yi, f"{r[col]*100:+.1f} {star}", va="center", fontsize=6.5)
    a.axvline(0, color="k", lw=0.6); a.set_xlabel("\u0394 macro-F1 (points)"); a.set_title(title, loc="left", fontweight="bold", fontsize=8)
    a.axhline(yy[len(T[T.role == 'leaky']) - 1] - 0.5, color="#bbb", lw=0.6, ls="--")
    a.set_xlim(-25, 60)
ax[0].set_yticks(yy, [labels[d] for d in T.dataset])
fig.text(0.01, -0.04, "Mean over 5 seeds (20 for VoxPopuli and AMI). 95% CI: (a) bootstrap + t; (b) corrected resampled t (Nadeau & Bengio 2003). Diamonds: mirrors whose official split is already entity-disjoint.\n"
         "* label is uploader-confounded (36 uploaders hold all positives).  \u2020 near-chance task (31 classes); uninformative.  (a) is descriptive (no test). Stars in (b): corrected resampled t, Holm-adjusted (mirrors unadjusted).", fontsize=6.3)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(FIG / f"fig2_inflation_delta.{ext}", dpi=300, bbox_inches="tight")
fig.savefig(ROOT / "paper" / "figures" / "fig2_inflation_delta.pdf", bbox_inches="tight")  # copy the paper includes
print("figures written")
