"""Phase 2 data preparation: one parquet per experiment in data/phase2/ with columns
x (text) or f0..fN (features), y, group, is_eval. Deterministic sampling (evenly spaced shards/row groups)."""
import io, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, fsspec

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/phase2"; OUT.mkdir(parents=True, exist_ok=True)
S = {}
for l in (ROOT / "data/checkpoints/schema_scan.jsonl").read_text().splitlines():
    s = json.loads(l); S[(s["dataset_id"], s["config"])] = s

def urls(ds, cfg, role):
    return [u for k, v in sorted(S[(ds, cfg)]["split_urls"].items()) if k.startswith(role + "|") for u in v]

def spaced(xs, k):
    if len(xs) <= k: return list(xs)
    return [xs[round(i * (len(xs) - 1) / (k - 1))] for i in range(k)]

def read(u, cols, row_groups=None):
    with fsspec.open(u, "rb", block_size=2 ** 16, cache_type="none") as f:
        pf = pq.ParquetFile(f)
        if row_groups is None:
            return pf.read(columns=cols).to_pandas()
        return pf.read_row_groups(row_groups, columns=cols).to_pandas()

def read_sampled(us, cols, target_rows):
    """Evenly spaced row groups across all shards until ~target_rows (deterministic)."""
    metas = []
    for u in us:
        with fsspec.open(u, "rb", block_size=2 ** 16, cache_type="none") as f:
            md = pq.ParquetFile(f).metadata
        metas += [(u, i, md.row_group(i).num_rows) for i in range(md.num_row_groups)]
    avg = np.mean([m[2] for m in metas])
    k = int(min(len(metas), max(1, np.ceil(target_rows / avg))))
    pick = spaced(metas, k)
    by = {}
    for u, i, _ in pick: by.setdefault(u, []).append(i)
    return pd.concat([read(u, cols, rgs) for u, rgs in by.items()], ignore_index=True), len(pick), len(metas)

def save(name, df, meta):
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    (OUT / f"{name}.meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(name, len(df), "eval", int(df.is_eval.sum()), "groups", df.group.nunique(), "classes", df.y.value_counts().to_dict() if df.y.nunique() < 12 else df.y.nunique(), flush=True)

# ---------------- text ----------------
def oasst(ds, name):
    cols = ["text", "role", "user_id", "labels", "lang"]
    tr = pd.concat([read(u, cols) for u in urls(ds, "default", "train")]); tr["is_eval"] = False
    va = pd.concat([read(u, cols) for u in urls(ds, "default", "validation")]); va["is_eval"] = True
    d = pd.concat([tr, va], ignore_index=True)
    d = d[d.role == "assistant"].copy()
    def q(l):
        try:
            names = list(l["name"]); return float(l["value"][names.index("quality")])
        except Exception: return np.nan
    d["quality"] = d["labels"].apply(q)
    d = d[d.quality.notna() & d.user_id.notna()]
    thr = float(d[~d.is_eval].quality.median())
    d["y"] = (d.quality > thr).astype(int)
    out = pd.DataFrame(dict(x=d.text.values, y=d.y.values, group=d.user_id.values, is_eval=d.is_eval.values))
    save(name, out, dict(dataset=ds, task=f"assistant-reply quality > train median ({thr:.3f}), from reply text", group="user_id", modality="text"))

def boolq():
    ds = "google/boolq"
    tr = read(urls(ds, "default", "train")[0], ["question", "passage", "answer"]); tr["is_eval"] = False
    va = read(urls(ds, "default", "validation")[0], ["question", "passage", "answer"]); va["is_eval"] = True
    d = pd.concat([tr, va], ignore_index=True)
    out = pd.DataFrame(dict(x=(d.question + " || " + d.passage).values, y=d.answer.astype(int).values, group=d.passage.values, is_eval=d.is_eval.values))
    save("boolq", out, dict(dataset=ds, task="yes/no answer from question+passage", group="passage", modality="text"))

def squad_v2():
    ds = "rajpurkar/squad_v2"
    cols = ["title", "context", "question", "answers"]
    tr = pd.concat([read(u, cols) for u in urls(ds, "squad_v2", "train")]); tr["is_eval"] = False
    va = pd.concat([read(u, cols) for u in urls(ds, "squad_v2", "validation")]); va["is_eval"] = True
    d = pd.concat([tr, va], ignore_index=True)
    y = d.answers.apply(lambda a: int(len(a["text"]) > 0))
    out = pd.DataFrame(dict(x=(d.question + " || " + d.context).values, y=y.values, group=d.title.values, is_eval=d.is_eval.values))
    save("squad_v2_mirror", out, dict(dataset=ds, task="answerable vs unanswerable from question+context", group="title", modality="text", mirror=True))

def freesound():
    ds = "benjamin-paine/freesound-laion-640k"
    cols = ["title", "description", "tags", "username"]
    tr = pd.concat([read(u, cols) for u in spaced(urls(ds, "default", "train"), 40)]); tr["is_eval"] = False
    te = pd.concat([read(u, cols) for u in spaced(urls(ds, "default", "test"), 12)]); te["is_eval"] = True
    d = pd.concat([tr, te], ignore_index=True)
    d = d[d.username.notna()]
    from collections import Counter
    top = Counter(t for ts in d[~d.is_eval].tags for t in ts).most_common(1)[0][0]
    y = d.tags.apply(lambda ts: int(top in list(ts)))
    out = pd.DataFrame(dict(x=(d.title.fillna("") + " || " + d.description.fillna("")).values, y=y.values, group=d.username.values, is_eval=d.is_eval.values))
    save("freesound", out, dict(dataset=ds, task=f"has tag '{top}' from title+description", group="username", modality="audio metadata (text)",
                               sampling="40/1352 train shards, 12/123 test shards, evenly spaced"))

def nys():
    ds = "cvlab/new-york-smells"
    cols = ["smellprint_vector", "material_label", "session", "split_objectlevel"]
    tr = read(urls(ds, "olfaction", "train")[0], cols); tr["is_eval"] = False
    te = read(urls(ds, "olfaction", "test")[0], cols); te["is_eval"] = True
    d = pd.concat([tr, te], ignore_index=True)
    d = d[d.material_label.notna() & (d.material_label != "") & d.smellprint_vector.notna()]
    vc = d.material_label.value_counts()
    d = d[d.material_label.isin(vc[vc >= 30].index)]
    F = np.stack(d.smellprint_vector.apply(np.asarray).values)
    out = pd.DataFrame(F, columns=[f"f{i}" for i in range(F.shape[1])])
    out["y"] = d.material_label.values; out["group"] = d.session.values; out["is_eval"] = d.is_eval.values
    save("new_york_smells", out, dict(dataset=ds, task="material label (classes with >=30 samples) from 32-d smellprint vector", group="session",
                                      modality="olfaction sensor", note="official split = paper's object-level split"))

# ---------------- audio ----------------
def feat(args):
    b, path = args
    import soundfile as sf, librosa
    try:
        try:
            wav, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
        except Exception:
            wav, sr = librosa.load(io.BytesIO(b), sr=None, mono=True)
        if wav.ndim > 1: wav = wav.mean(1)
        if sr != 16000: wav = librosa.resample(wav, orig_sr=sr, target_sr=16000); sr = 16000
        wav = wav[: 8 * sr]
        if len(wav) < sr // 2: return None
        m = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=20)
        dm = librosa.feature.delta(m)
        return np.concatenate([m.mean(1), m.std(1), dm.mean(1), dm.std(1)]).astype(np.float32)
    except Exception:
        return None

def audio(name, ds, cfg, eval_role, label_fn, group_col, cols, n_train, n_eval, task, extra=None):
    parts, info = [], {}
    for role, n, flag in (("train", n_train, False), (eval_role, n_eval, True)):
        d, k, tot = read_sampled(urls(ds, cfg, role), cols, n)
        d["is_eval"] = flag; parts.append(d); info[role] = f"{k}/{tot} row groups"
    d = pd.concat(parts, ignore_index=True)
    d["y"] = d.apply(label_fn, axis=1)
    d = d[d.y.notna() & d[group_col].notna()]
    t = time.time()
    with ProcessPoolExecutor(8) as ex:
        F = list(ex.map(feat, [(a["bytes"], a.get("path")) for a in d.audio], chunksize=16))
    keep = [f is not None for f in F]
    d = d[keep]; F = np.stack([f for f in F if f is not None])
    out = pd.DataFrame(F, columns=[f"f{i}" for i in range(F.shape[1])])
    out["y"] = d.y.values; out["group"] = d[group_col].astype(str).values; out["is_eval"] = d.is_eval.values
    save(name, out, dict(dataset=ds, config=cfg, task=task, group=group_col, modality="audio", features="MFCC-20 mean/std + delta mean/std (first 8 s, 16 kHz)",
                         sampling=info, eval_split=eval_role, feature_seconds=round(time.time() - t), **(extra or {})))

def vox(lang):
    audio(f"voxpopuli_{lang}", "facebook/voxpopuli", lang, "test",
          lambda r: r["gender"] if r["gender"] in ("male", "female") else None, "speaker_id",
          ["audio", "gender", "speaker_id"], 4000, 2500, "speaker gender from MFCC statistics")

def ami():
    audio("ami_ihm", "edinburghcstr/ami", "ihm", "validation",
          lambda r: {"F": "female", "M": "male"}.get(str(r["speaker_id"])[:1]), "speaker_id",
          ["audio", "speaker_id"], 4000, 3000, "speaker gender (from AMI speaker-id prefix F/M) from MFCC statistics")

def cv():
    audio("common_voice_ar_mirror", "fixie-ai/common_voice_17_0", "ar", "test",
          lambda r: {"male_masculine": "male", "female_feminine": "female"}.get(r["gender"]), "client_id",
          ["audio", "gender", "client_id"], 6000, 2000, "speaker gender from MFCC statistics", extra=dict(mirror=True))

JOBS = dict(oasst1=lambda: oasst("OpenAssistant/oasst1", "oasst1"), oasst2=lambda: oasst("OpenAssistant/oasst2", "oasst2"),
            boolq=boolq, squad_v2_mirror=squad_v2, freesound=freesound, new_york_smells=nys,
            voxpopuli_cs=lambda: vox("cs"), voxpopuli_de=lambda: vox("de"), ami_ihm=ami, common_voice_ar_mirror=cv)
if __name__ == "__main__":
    for j in (sys.argv[1:] or JOBS):
        if (OUT / f"{j}.parquet").exists():
            print("skip", j); continue
        t = time.time(); JOBS[j](); print(j, "done in", round(time.time() - t), "s", flush=True)
