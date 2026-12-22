"""Physics and algorithm checks (8x8 array, no dataset needed).  Run:  python -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo import core  # noqa: E402  (selects the 8x8 configuration)
from array_model import mirror_index, taylor_weights  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return core.Env()


def test_taylor_taper_is_symmetric():
    t = taylor_weights().ravel()
    assert np.allclose(t, t[::-1]) and t.max() <= 1.2 and t.min() > 0


def test_mirror_ambiguity_without_phase_diversity(env):
    """Amplitude of a real taper with one dead element equals that of the point-mirrored fault: the 'twin'."""
    m = mirror_index()
    k = 5
    a, b = np.ones(env.N), np.ones(env.N)
    a[k], b[m[k]] = 0, 0
    ea, eb = np.abs(env.A @ a), np.abs(env.A @ b)
    assert m[k] != k and np.allclose(ea, eb, atol=1e-9 * ea.max())


def test_robust_ls_finds_dead_elements(env):
    hits = 0
    for seed in range(20):
        arr = core.make_array(env, 3, "dead only", seed)
        found, _ = core.robust_ls(env, arr)
        hits += core.scores(found, (arr["ftype"] > 0).astype(int))["exact"]
    assert hits >= 18


def test_network_finds_dead_elements(env):
    ok = 0
    for seed in range(20):
        arr = core.make_array(env, 2, "dead only", seed)
        prob, _ = core.diagnose(env, arr)
        ok += core.scores(np.ravel(prob) > 0.5, (arr["ftype"] > 0).astype(int))["exact"]
    assert ok >= 14


def test_readme_numbers_match_results():
    w4 = json.loads((ROOT / "results/w4_summary.json").read_text())["results"]
    w8 = json.loads((ROOT / "results/w8_summary.json").read_text())["diagnosis"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for v in (w4["ml_K3"]["exact"], w8["robust_ls_K3"]["exact"]):
        assert f"{100 * v:.1f}%" in readme
