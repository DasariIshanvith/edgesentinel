import numpy as np
import pandas as pd
import pytest

from edgesentinel.config import CLASSES, META_COLUMNS
from edgesentinel.data import checks
from edgesentinel.data.loader import encode_labels, feature_columns
from edgesentinel.evaluation.metrics import detection_rates, evaluate
from edgesentinel.models.baselines import SignedLog1p


def test_detection_rates_collapse_multiclass_to_alerts():
    y_true = np.array([0, 0, 0, 0, 3, 3, 5, 5])
    y_pred = np.array([0, 0, 0, 7, 3, 5, 0, 5])  # 1 false alert, 1 miss, 1 wrong attack type
    r = detection_rates(y_true, y_pred)
    assert r["fpr"] == pytest.approx(0.25)
    assert r["fnr"] == pytest.approx(0.25)
    assert r["false_alerts"] == 1 and r["missed_attacks"] == 1


def test_evaluate_macro_ignores_absent_classes():
    y = np.array([0, 0, 1, 1])
    r = evaluate(y, y, list(CLASSES))
    assert r["macro_f1"] == 1.0


def test_labels_use_fixed_class_order():
    s = pd.Series(["mirai_syn", "benign", "gafgyt_combo"])
    assert encode_labels(s, "binary").tolist() == [1, 0, 1]
    assert encode_labels(s, "multiclass").tolist() == [CLASSES.index("mirai_syn"), 0, 1]
    with pytest.raises(ValueError):
        encode_labels(pd.Series(["nope"]), "multiclass")


def test_feature_columns_exclude_metadata():
    df = pd.DataFrame({c: [0] for c in (*META_COLUMNS, "MI_dir_L5_weight")})
    assert feature_columns(df) == ["MI_dir_L5_weight"]


def test_duplicate_and_overlap_checks():
    X = pd.DataFrame({"a": [1.0, 1.0, 2.0, 3.0], "b": [0.0, 0.0, 1.0, 1.0]})
    rep = checks.duplicate_report(X, pd.Series(["benign", "mirai_syn", "benign", "benign"]))
    assert rep["duplicate_rows"] == 2
    assert rep["feature_vectors_with_conflicting_labels"] == 1
    ov = checks.cross_split_overlap(X.iloc[:2], X.iloc[1:])
    assert ov["test_rows_seen_in_train"] == 1


def test_signed_log1p_is_monotonic_and_sign_preserving():
    x = np.array([[-100.0, -1.0, 0.0, 1.0, 1e9]])
    y = SignedLog1p().fit_transform(x)[0]
    assert np.all(np.diff(y) > 0)
    assert y[2] == 0 and y[0] < 0 and y[-1] > 0
