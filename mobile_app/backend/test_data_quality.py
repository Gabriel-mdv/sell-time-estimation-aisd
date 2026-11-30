"""Unit tests for src/data_quality.py and the Phase 3d feature decision."""

import numpy as np
import pandas as pd

from mobile_app.backend import advisor
from src.data_quality import cramers_v, generalized_esd, high_correlation_pairs, little_mcar_test, prune_by_vif, vif_table
from src.modeling import SHORTCUT_FEATURES


def _mvn(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal([0, 0, 0], [[1, .5, .3], [.5, 1, .4], [.3, .4, 1]], n)
    return rng, pd.DataFrame(X, columns=list("abc"))


def test_little_accepts_mcar_and_rejects_mar():
    rng, df = _mvn()
    mcar = df.copy()
    mcar.loc[rng.random(len(df)) < .3, "b"] = np.nan
    assert little_mcar_test(mcar)["p"] > 0.01
    mar = df.copy()
    mar.loc[df.a > 0.5, "b"] = np.nan          # missingness depends on an observed variable
    r = little_mcar_test(mar)
    assert r["p"] < 1e-6 and r["dof"] == 2 and r["n_patterns"] == 2


def test_cramers_v_bounds():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 3, 3000)
    assert cramers_v(x, rng.integers(0, 2, 3000))["v"] < 0.05
    assert cramers_v(x, x)["v"] > 0.99


def test_generalized_esd_finds_planted_outliers_only():
    x = np.random.default_rng(2).normal(size=500)
    x[[3, 77]] = [8, -7]
    assert sorted(generalized_esd(x, 10)) == [3, 77]


def test_vif_and_pruning_remove_the_redundant_column():
    rng, df = _mvn()
    df["d"] = df.a + df.b + rng.normal(0, .05, len(df))
    assert vif_table(df)["d"] > 100
    kept, dropped = prune_by_vif(df, 10, keep=("a",))
    assert "a" in kept and dropped and vif_table(df[kept]).max() <= 10
    assert set(high_correlation_pairs(df, 0.85)[["feature_a", "feature_b"]].stack()) >= {"d"}


def test_learned_model_excludes_shortcut_features():
    assert not set(advisor.NUMERIC) & set(SHORTCUT_FEATURES)
    assert len(advisor.NUMERIC) == 10
