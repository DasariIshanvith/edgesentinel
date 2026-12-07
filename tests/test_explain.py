import numpy as np
import xgboost as xgb

from edgesentinel.explain.shap_tools import (
    deletion_fidelity, expected_calibration_error, stability, top_reasons, tree_shap,
)
from tests.conftest import FEATS


def test_tree_shap_sums_to_margin(toy, toy_detector):
    X = toy[0][:50]
    booster = toy_detector.binary.get_booster()
    contrib, bias = tree_shap(booster, X, FEATS)
    margin = booster.predict(xgb.DMatrix(X, feature_names=FEATS), output_margin=True)
    assert np.allclose(contrib.sum(1) + bias, margin, atol=1e-4)


def test_top_reasons_only_push_toward_attack(toy, toy_detector):
    X, y = toy[0], toy[1]
    i = int(np.flatnonzero(y == 1)[0])
    c, _ = tree_shap(toy_detector.binary.get_booster(), X[i:i + 1], FEATS)
    reasons = top_reasons(c[0], X[i], FEATS, toy_detector.reference["cam1"], k=3)
    assert reasons and all(r["contribution"] > 0 for r in reasons)
    assert reasons[0]["direction"] in {"higher", "lower", "equal"}


def test_stability_and_fidelity_shapes(toy, toy_detector):
    X, y = toy[0], toy[1]
    booster = toy_detector.binary.get_booster()
    s = stability(booster, X[y == 1][:40], FEATS, noise=0.01, repeats=2)
    assert 0 <= s["topk_overlap_mean"] <= 1 and 0 <= s["prediction_flip_rate"] <= 1
    base = np.median(X[y == 0], axis=0)
    f = deletion_fidelity(booster, X[y == 1][:40], FEATS, base, k=3)
    assert f["drop_top_k"] >= f["drop_random_k"] - 1e-6


def test_ece_perfect_and_bad():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, y.astype(float)) == 0
    assert expected_calibration_error(y, np.array([1.0, 1.0, 0.0, 0.0])) == 1
