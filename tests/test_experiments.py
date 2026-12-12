import numpy as np
from splitcensus.experiments import run, leak_frac

def _synthetic(seed=0, n_groups=40, per=20, dim=60):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), per)
    gmean = rng.normal(0, 3, (n_groups, dim))      # strong per-entity signature
    glabel = rng.integers(0, 2, n_groups)         # label is a property of the entity
    X = gmean[groups] + rng.normal(0, 1, (len(groups), dim))
    y = glabel[groups]
    return X, y, groups

def test_leak_frac():
    g = np.array(["a", "a", "b", "c"])
    assert leak_frac(g, np.array([0, 2]), np.array([1, 3])) == 0.5

def test_random_split_inflates_on_entity_shortcut():
    X, y, groups = _synthetic()
    is_eval = np.zeros(len(y), bool); is_eval[::5] = True     # official split = leaky random rows
    r = run("synthetic", "dense", X, y, groups, is_eval, seeds=(0, 1, 2))
    assert max(r["group_leak_rows"]) == 0.0
    assert min(r["random_leak_rows"]) > 0.9
    assert r["random_mean"] > r["group_mean"] + 0.1
    assert r["delta_official_vs_group"] > 0.1

def test_text_kind_runs():
    rng = np.random.default_rng(1)
    words = ["alpha", "beta", "gamma", "delta"]
    X = [" ".join(rng.choice(words, 6)) + (" good" if i % 2 else " bad") for i in range(200)]
    y = np.arange(200) % 2; groups = np.arange(200) // 4; is_eval = np.arange(200) % 5 == 0
    r = run("t", "text", X, y, groups, is_eval, seeds=(0, 1))
    assert r["official"] > 0.9 and r["n_rows"] == 200

def test_group_holdout_matches_size_and_classes():
    from splitcensus.experiments import group_holdout
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 500, 5000)
    y = (rng.random(5000) < 0.12).astype(int)
    tr, te = group_holdout(y, groups, 1000, 3)
    assert not set(groups[tr]) & set(groups[te])
    assert abs(len(te) - 1000) < 60
    assert abs(y[te].mean() - y.mean()) < 0.02


def test_corrected_paired_t_reduces_to_paired_t_and_widens():
    from scipy import stats
    from splitcensus.experiments import corrected_paired_t
    d = np.array([0.05, 0.03, 0.06, 0.02, 0.04, 0.07, 0.01, 0.05])
    m, ci, p = corrected_paired_t(d, n_train=1e12, n_test=1.0)   # ratio -> 0: plain paired t
    assert abs(p - stats.ttest_1samp(d, 0).pvalue) < 1e-9
    m2, ci2, p2 = corrected_paired_t(d, n_train=4000, n_test=1000)
    assert m2 == m and p2 > p and (ci2[1] - ci2[0]) > (ci[1] - ci[0])
    # width grows by sqrt(1 + J * n_test / n_train)
    assert abs((ci2[1] - ci2[0]) / (ci[1] - ci[0]) - np.sqrt(1 + len(d) * 0.25)) < 1e-9
