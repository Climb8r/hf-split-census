"""Every row of the paper's inflation table (Table 2) must match data/phase2_inflation_results.csv
after rounding. Regenerate the CSV with scripts/08_results_and_figures.py."""
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "phase2_inflation_results.csv"
PAPERS = [ROOT / "paper" / "main.tex", ROOT / "paper" / "main_anonymous.tex"]

def _pts(x): return f"{x * 100:.1f}"
def _signed(x): return ("$+" if x >= 0 else "$-") + f"{abs(x) * 100:.1f}$"
def _ci(x): return _pts(x) if x >= 0 else f"$-{abs(x) * 100:.1f}$"
def _p(p):
    if pd.isna(p): return "--"
    if p < 0.001: return "$<$0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"

def expected_row(r) -> str:
    pm = "$" + "\\pm$"
    return " & ".join([str(r.n_seeds), _pts(r.official), _pts(r.disjoint_mean) + pm + _pts(r.disjoint_std),
                       _pts(r.random_mean) + pm + _pts(r.random_std), _signed(r.delta_official_minus_disjoint),
                       _signed(r.delta_random_minus_disjoint) + f" [{_ci(r.d2c_ci_lo)}, {_ci(r.d2c_ci_hi)}]",
                       _p(r.p_d2c_holm)]) + r" \\"

@pytest.mark.parametrize("paper", PAPERS, ids=lambda p: p.name)
def test_inflation_table_matches_csv(paper):
    tex = paper.read_text()
    rows = pd.read_csv(CSV)
    missing = [(r.dataset, expected_row(r)) for r in rows.itertuples() if expected_row(r) not in tex]
    assert not missing, missing

def test_anonymous_tex_in_sync_with_named():
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_anonymous", ROOT / "paper" / "make_anonymous.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected = mod.anonymise((ROOT / "paper" / "main.tex").read_text())
    assert (ROOT / "paper" / "main_anonymous.tex").read_text() == expected, \
        "paper/main_anonymous.tex is stale; regenerate with python paper/make_anonymous.py"
