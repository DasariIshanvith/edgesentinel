import numpy as np
import pandas as pd
import pytest

from edgesentinel.config import ARTIFACT_FEATURES, META_COLUMNS
from edgesentinel.data.loader import feature_columns
from edgesentinel.explain.features import describe
from edgesentinel.models.anomaly import DeviceProfiles


def test_describe_parses_feature_names():
    f = describe("HH_jit_L0.1_weight")
    assert (f.stream, f.window, f.stat) == ("HH_jit", "10 s", "weight")
    assert "packet rate" in f.description
    assert describe("HpHp_L5_pcc").window == "100 ms"
    assert describe("something_else").stream == "other"


def test_artifact_features_are_dropped_by_default():
    cols = list(META_COLUMNS) + list(ARTIFACT_FEATURES) + ["HH_jit_L5_weight", "H_L1_mean"]
    df = pd.DataFrame({c: [0] for c in cols})
    assert feature_columns(df) == ["HH_jit_L5_weight", "H_L1_mean"]
    assert len(feature_columns(df, drop_artifacts=False)) == len(ARTIFACT_FEATURES) + 2
    assert len(ARTIFACT_FEATURES) == 10


def test_profiles_threshold_and_fallback(toy):
    X, y, _, dev, typ = toy
    benign = y == 0
    half = np.arange(len(X)) % 2 == 0
    prof = DeviceProfiles.fit(X[benign & half], dev[benign & half], typ[benign & half],
                              X[benign & ~half], dev[benign & ~half], typ[benign & ~half], target_fpr=0.05, seed=0)
    # calibration FPR is close to target by construction
    cal = benign & ~half
    assert prof.is_anomalous(X[cal], dev[cal]).mean() == pytest.approx(0.05, abs=0.02)
    # attacks look anomalous to the device's own profile
    assert prof.is_anomalous(X[~benign], dev[~benign]).mean() > 0.9
    # fallback: unknown device -> its type -> global
    assert prof.profile_for("cam1")[0] == "device"
    assert prof.profile_for("new-cam", "camera")[0] == "type"
    assert prof.profile_for("new-thing", "toaster")[0] == "global"
