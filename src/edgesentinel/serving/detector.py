"""The deployable detector: every trained artefact behind one `score()` call.

Decision per flow:
  classifier alert  calibrated P(attack) from XGBoost >= threshold
  anomaly alert     score from the device's Isolation Forest above its threshold
  severity          high = both, medium = classifier only, low = anomaly only
Alerts also get a likely attack type (multiclass XGBoost) and the top SHAP reasons.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from edgesentinel.config import CLASSES, MODELS_DIR
from edgesentinel.explain.shap_tools import top_reasons, tree_shap


@dataclass
class Detector:
    feature_names: list[str]
    binary: object                      # XGBClassifier
    calibrator: object | None = None    # CalibratedClassifierCV around `binary`
    multiclass: object | None = None    # XGBClassifier over CLASSES
    profiles: object | None = None      # DeviceProfiles
    reference: dict = field(default_factory=dict)  # benign medians per device
    threshold: float = 0.5
    use_anomaly: bool = True

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR, **kw) -> "Detector":
        from xgboost import XGBClassifier

        models_dir = Path(models_dir)
        binary = XGBClassifier()
        binary.load_model(models_dir / "xgboost_binary.json")
        reference = json.loads((models_dir / "benign_reference.json").read_text())
        names_file = models_dir / "feature_names.json"
        names = (json.loads(names_file.read_text()) if names_file.exists()
                 else list(reference["__global__"].keys()))
        multiclass = None
        if (models_dir / "xgboost_multiclass.json").exists():
            multiclass = XGBClassifier()
            multiclass.load_model(models_dir / "xgboost_multiclass.json")
        calibrator = (joblib.load(models_dir / "calibrator_binary.joblib")
                      if (models_dir / "calibrator_binary.joblib").exists() else None)
        profiles = (joblib.load(models_dir / "device_profiles.joblib")
                    if (models_dir / "device_profiles.joblib").exists() else None)
        return cls(names, binary, calibrator, multiclass, profiles, reference, **kw)

    # ------------------------------------------------------------------ input
    def to_matrix(self, features: list) -> np.ndarray:
        """Accepts rows as lists (in `feature_names` order) or dicts keyed by feature name."""
        rows = []
        for f in features:
            if isinstance(f, dict):
                missing = [n for n in self.feature_names if n not in f]
                if missing:
                    raise ValueError(f"missing {len(missing)} features, e.g. {missing[:3]}")
                rows.append([f[n] for n in self.feature_names])
            else:
                if len(f) != len(self.feature_names):
                    raise ValueError(f"expected {len(self.feature_names)} features, got {len(f)}")
                rows.append(f)
        X = np.asarray(rows, dtype=np.float32)
        if not np.isfinite(X).all():
            raise ValueError("features contain NaN or inf")
        return X

    # ------------------------------------------------------------------ scoring
    def score(self, devices: list[str], X: np.ndarray, device_types: list[str] | None = None,
              explain: bool = True, top_k: int = 3) -> list[dict]:
        devices = [str(d) for d in devices]
        model = self.calibrator if self.calibrator is not None else self.binary
        p_attack = model.predict_proba(X)[:, 1]
        clf_alert = p_attack >= self.threshold

        anomaly_ratio = np.zeros(len(X))
        if self.use_anomaly and self.profiles is not None:
            _, anomaly_ratio = self.profiles.score(X, devices, device_types)
        anom_alert = anomaly_ratio > 1.0
        alert = clf_alert | anom_alert

        attack_type, type_conf = [None] * len(X), [None] * len(X)
        idx = np.flatnonzero(alert)
        if self.multiclass is not None and len(idx):
            proba = self.multiclass.predict_proba(X[idx])
            proba[:, 0] = -1  # benign excluded: we only name the most likely attack
            best = proba.argmax(1)
            for j, i in enumerate(idx):
                attack_type[i], type_conf[i] = CLASSES[best[j]], float(proba[j, best[j]])

        reasons = [[] for _ in range(len(X))]
        if explain and len(idx):
            contrib, _ = tree_shap(self.binary.get_booster(), X[idx], self.feature_names)
            for j, i in enumerate(idx):
                ref = self.reference.get(devices[i], self.reference.get("__global__"))
                reasons[i] = top_reasons(contrib[j], X[i], self.feature_names, ref, k=top_k)

        out = []
        for i in range(len(X)):
            sev = ("high" if clf_alert[i] and anom_alert[i] else "medium" if clf_alert[i]
                   else "low" if anom_alert[i] else None)
            out.append({
                "device": devices[i],
                "alert": bool(alert[i]),
                "severity": sev,
                "p_attack": float(p_attack[i]),
                "anomaly_ratio": float(anomaly_ratio[i]),
                "attack_type": attack_type[i],
                "type_confidence": type_conf[i],
                "reasons": reasons[i],
            })
        return out
