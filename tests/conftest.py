import numpy as np
import pytest

from edgesentinel.config import CLASSES

N_FEATS = 6
FEATS = [f"H_L{lam}_weight" for lam in ("5", "3", "1", "0.1", "0.01")] + ["MI_dir_L5_mean"]


@pytest.fixture(scope="session")
def toy():
    """Two devices; attacks have larger feature values. Small enough to train in a second."""
    rng = np.random.default_rng(0)
    rows, y, y_multi, dev, typ = [], [], [], [], []
    for d, t, shift in (("cam1", "camera", 0.0), ("bell1", "doorbell", 3.0)):
        for cls in range(len(CLASSES)):
            n = 400 if cls == 0 else 60
            rows.append(rng.normal(shift + (0 if cls == 0 else 4 + cls), 1.0, size=(n, N_FEATS)))
            y += [int(cls != 0)] * n
            y_multi += [cls] * n
            dev += [d] * n
            typ += [t] * n
    X = np.vstack(rows).astype(np.float32)
    return X, np.array(y), np.array(y_multi), np.array(dev), np.array(typ)


@pytest.fixture(scope="session")
def toy_detector(toy):
    from xgboost import XGBClassifier

    from edgesentinel.models.anomaly import DeviceProfiles
    from edgesentinel.serving.detector import Detector

    X, y, y_multi, dev, typ = toy
    binary = XGBClassifier(n_estimators=30, max_depth=3).fit(X, y)
    multi = XGBClassifier(n_estimators=30, max_depth=3).fit(X, y_multi)
    benign = y == 0
    half = np.arange(len(X)) % 2 == 0
    profiles = DeviceProfiles.fit(X[benign & half], dev[benign & half], typ[benign & half],
                                  X[benign & ~half], dev[benign & ~half], typ[benign & ~half],
                                  target_fpr=0.02, seed=0)
    reference = {d: dict(zip(FEATS, np.median(X[benign & (dev == d)], axis=0).tolist())) for d in ("cam1", "bell1")}
    reference["__global__"] = dict(zip(FEATS, np.median(X[benign], axis=0).tolist()))
    return Detector(FEATS, binary, None, multi, profiles, reference)
