"""Per-device behavioural baselines (Phase 2).

Each device gets an Isolation Forest fitted on its own *benign* traffic only, so it
needs no attack labels. Its alert threshold is set on later benign traffic from the
same device to hit a target false-positive rate. A device with no profile falls back
to its device type, then to a global profile.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from edgesentinel.models.baselines import SignedLog1p

GLOBAL = "__global__"


@dataclass
class Profile:
    model: Pipeline
    threshold: float
    n_fit: int
    n_calibration: int

    def score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score: higher means less like this device's normal traffic."""
        return -self.model.score_samples(X)


def fit_profile(X_fit: np.ndarray, X_cal: np.ndarray, target_fpr: float, seed: int,
                n_estimators: int = 200) -> Profile:
    if len(X_fit) < 50 or len(X_cal) < 50:
        raise ValueError(f"too little benign data (fit={len(X_fit)}, calibration={len(X_cal)})")
    model = Pipeline([
        ("log", SignedLog1p()),
        ("scale", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=n_estimators, max_samples=min(1024, len(X_fit)),
                                    random_state=seed, n_jobs=-1)),
    ]).fit(X_fit)
    cal_scores = -model.score_samples(X_cal)
    threshold = float(np.quantile(cal_scores, 1.0 - target_fpr))
    return Profile(model, threshold, len(X_fit), len(X_cal))


@dataclass
class DeviceProfiles:
    target_fpr: float
    by_device: dict[str, Profile] = field(default_factory=dict)
    by_type: dict[str, Profile] = field(default_factory=dict)
    device_types: dict[str, str] = field(default_factory=dict)

    @classmethod
    def fit(cls, X_fit, devices_fit, types_fit, X_cal, devices_cal, types_cal,
            target_fpr: float = 0.005, seed: int = 42, levels=("device", "type", "global")):
        """Fit profiles from benign rows. `*_fit` and `*_cal` must be benign-only and disjoint in time."""
        self = cls(target_fpr=target_fpr)
        devices_fit, devices_cal = np.asarray(devices_fit), np.asarray(devices_cal)
        types_fit, types_cal = np.asarray(types_fit), np.asarray(types_cal)
        self.device_types = dict(zip(devices_fit.tolist(), types_fit.tolist()))
        if "device" in levels:
            for d in np.unique(devices_fit):
                self.by_device[str(d)] = fit_profile(X_fit[devices_fit == d], X_cal[devices_cal == d], target_fpr, seed)
        if "type" in levels:
            for t in np.unique(types_fit):
                self.by_type[str(t)] = fit_profile(X_fit[types_fit == t], X_cal[types_cal == t], target_fpr, seed)
        if "global" in levels:
            self.by_type[GLOBAL] = fit_profile(X_fit, X_cal, target_fpr, seed)
        return self

    def profile_for(self, device: str, device_type: str | None = None) -> tuple[str, Profile]:
        if device in self.by_device:
            return "device", self.by_device[device]
        t = device_type or self.device_types.get(device)
        if t in self.by_type:
            return "type", self.by_type[t]
        if GLOBAL in self.by_type:
            return "global", self.by_type[GLOBAL]
        raise KeyError(f"no profile for device {device!r} (type {t!r})")

    def score(self, X: np.ndarray, devices, device_types=None) -> tuple[np.ndarray, np.ndarray]:
        """Returns (anomaly score, score / device threshold). Ratio > 1 means anomalous."""
        devices = np.asarray(devices).astype(str)
        types = (np.asarray(device_types).astype(str) if device_types is not None
                 else np.full(len(devices), ""))
        scores, ratios = np.empty(len(X)), np.empty(len(X))
        for dev, typ in set(zip(devices.tolist(), types.tolist())):
            m = (devices == dev) & (types == typ)
            _, prof = self.profile_for(dev, typ or None)
            s = prof.score(X[m])
            scores[m] = s
            ratios[m] = s / prof.threshold if prof.threshold > 0 else s
        return scores, ratios

    def is_anomalous(self, X, devices, device_types=None) -> np.ndarray:
        return self.score(X, devices, device_types)[1] > 1.0
