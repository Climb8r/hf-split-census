"""Phase 2 harness: score under the official split vs entity-disjoint vs random (leaky) re-splits.

Every condition fits its feature transform (TF-IDF vocabulary, scaler) inside the training part only.
Entity-disjoint and random re-splits pool the official train+eval rows and hold out the same fraction
of rows as the official eval split, stratified by label (StratifiedGroupKFold / StratifiedKFold,
first fold), over several seeds."""
from __future__ import annotations
import json, time
import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def make_model(kind: str, seed: int = 0):
    if kind == "text":
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True, dtype=np.float32),
            LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", random_state=seed))
    if kind == "dense":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=seed))
    raise ValueError(kind)

def _take(X, idx):
    return [X[i] for i in idx] if isinstance(X, list) else X[idx]

def fit_score(kind, X, y, tr, te, seed=0):
    m = make_model(kind, seed)
    m.fit(_take(X, tr), y[tr])
    p = m.predict(_take(X, te))
    return dict(macro_f1=f1_score(y[te], p, average="macro"), accuracy=accuracy_score(y[te], p)), p

def boot_ci(y, p, metric, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    f = (lambda a, b: f1_score(a, b, average="macro")) if metric == "macro_f1" else accuracy_score
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(f(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def leak_frac(groups, tr, te):
    s = set(groups[tr])
    return float(np.mean([g in s for g in groups[te]]))

def group_holdout(y, groups, n_target, seed):
    """Entity-disjoint holdout of ~n_target rows whose class mix matches the pooled data.

    Groups are visited in a seeded random order; a group joins the eval side only if it reduces the L1 distance
    between the eval side's per-class counts and the target per-class counts (target = pooled class mix x n_target).
    sklearn's StratifiedGroupKFold was not used because with label-pure groups its fold assignment is
    deterministic regardless of random_state (it sorts groups by class-count spread), giving zero seed variance."""
    rng = np.random.default_rng(seed)
    classes, y_idx = np.unique(y, return_inverse=True)
    target = np.bincount(y_idx, minlength=len(classes)) / len(y) * n_target
    ug, g_idx = np.unique(groups, return_inverse=True)
    counts = np.zeros((len(ug), len(classes)))
    np.add.at(counts, (g_idx, y_idx), 1)
    cur = np.zeros(len(classes)); chosen = np.zeros(len(ug), bool)
    for g in rng.permutation(len(ug)):
        if np.abs(target - cur - counts[g]).sum() < np.abs(target - cur).sum():
            cur += counts[g]; chosen[g] = True
    te = np.where(chosen[g_idx])[0]; tr = np.where(~chosen[g_idx])[0]
    return tr, te

def random_holdout(y, n_target, seed):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=n_target, stratify=y, random_state=seed)
    return np.sort(tr), np.sort(te)

def first_fold(splitter, X_len, y, groups=None):
    tr, te = next(iter(splitter.split(np.zeros(X_len), y, groups)))
    return tr, te

def corrected_paired_t(diffs, n_train: float, n_test: float, alpha: float = 0.05):
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for per-seed paired differences.

    Repeated random holdouts of one pool share most training rows, so per-seed scores are correlated and
    the plain paired t-test understates the variance. The correction inflates the variance of the mean
    from s^2/J to (1/J + n_test/n_train) * s^2. Returns (mean, (ci_lo, ci_hi), two-sided p)."""
    d = np.asarray(diffs, float); J = len(d)
    se = np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1))
    if se == 0:
        return float(d.mean()), (float(d.mean()), float(d.mean())), (0.0 if d.mean() != 0 else 1.0)
    half = stats.t.ppf(1 - alpha / 2, J - 1) * se
    p = 2 * stats.t.sf(abs(d.mean()) / se, J - 1)
    return float(d.mean()), (float(d.mean() - half), float(d.mean() + half)), float(p)

def run(name, kind, X, y, groups, is_eval, seeds=(0, 1, 2, 3, 4), metric="macro_f1", official_is_disjoint=False, meta=None):
    y = np.asarray(y); groups = np.asarray(groups).astype(str); is_eval = np.asarray(is_eval, bool)
    n, n_te = len(y), int(is_eval.sum())
    n_splits = max(2, int(round(n / n_te)))
    t0 = time.time()
    tr_o, te_o = np.where(~is_eval)[0], np.where(is_eval)[0]
    off, p_o = fit_score(kind, X, y, tr_o, te_o)
    lo, hi = boot_ci(y[te_o], p_o, metric)
    res = dict(dataset=name, kind=kind, metric=metric, n_rows=n, n_eval_official=n_te, n_groups=int(len(set(groups))),
               n_classes=int(len(set(y))), official=off[metric], official_accuracy=off["accuracy"],
               official_ci95=[lo, hi], official_leak_rows=leak_frac(groups, tr_o, te_o),
               official_is_disjoint=official_is_disjoint, n_splits=n_splits, seeds=list(seeds))
    for cond in ("group", "random"):
        sc, acc, leaks, sizes, l1s = [], [], [], [], []
        classes = np.unique(y); pool_mix = np.array([np.mean(y == c) for c in classes])
        for s in seeds:
            if cond == "group":
                tr, te = group_holdout(y, groups, n_te, s)
                assert not (set(groups[tr]) & set(groups[te])), "group split leaked"
            else:
                tr, te = random_holdout(y, n_te, s)
            r, _ = fit_score(kind, X, y, tr, te, s)
            sc.append(r[metric]); acc.append(r["accuracy"]); leaks.append(leak_frac(groups, tr, te)); sizes.append(len(te))
            l1s.append(float(np.abs(np.array([np.mean(y[te] == c) for c in classes]) - pool_mix).sum()))
        res[cond] = sc; res[cond + "_accuracy"] = acc; res[cond + "_leak_rows"] = leaks; res[cond + "_eval_sizes"] = sizes
        res[cond + "_eval_class_l1"] = l1s
        res[cond + "_mean"] = float(np.mean(sc)); res[cond + "_std"] = float(np.std(sc, ddof=1))
    g, rnd = np.array(res["group"]), np.array(res["random"])
    # Delta 1: official minus entity-disjoint (one-sample t-test of the 5 disjoint scores against the official score)
    res["delta_official_vs_group"] = float(res["official"] - g.mean())
    res["p_official_vs_group"] = float(stats.ttest_1samp(g, res["official"]).pvalue)
    # 95% CI for Delta 1: combine seed variability of the disjoint mean (t) with the official score's bootstrap SE
    se_g = g.std(ddof=1) / np.sqrt(len(g)); se_o = (hi - lo) / 3.92
    half1 = 1.96 * np.sqrt(se_g ** 2 + se_o ** 2)
    res["delta_official_vs_group_ci95"] = [float(res["delta_official_vs_group"] - half1), float(res["delta_official_vs_group"] + half1)]
    # Delta 2: random (leaky) minus entity-disjoint on the same pooled rows, paired by seed
    d = rnd - g
    res["delta_random_vs_group"] = float(d.mean())
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    res["delta_random_vs_group_ci95"] = [float(d.mean() - half), float(d.mean() + half)]
    res["p_random_vs_group_paired"] = float(stats.ttest_rel(rnd, g).pvalue)
    n_test = float(np.mean(res["group_eval_sizes"] + res["random_eval_sizes"]))
    _, ci_c, p_c = corrected_paired_t(d, n - n_test, n_test)
    res["delta_random_vs_group_ci95_corrected"] = list(ci_c)
    res["p_random_vs_group_corrected"] = p_c
    res["seconds"] = round(time.time() - t0, 1)
    if meta:
        res.update(meta)
    return res
