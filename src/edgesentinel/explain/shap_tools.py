"""SHAP explanations for the XGBoost detector, and tests of whether to trust them.

SHAP values come from XGBoost's built-in TreeSHAP (`pred_contribs=True`). This is the
exact algorithm the `shap` package's TreeExplainer uses, without the extra dependency.
For the binary model, values are contributions to the log-odds of "attack".
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from edgesentinel.explain.features import describe


def tree_shap(booster, X: np.ndarray, feature_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Returns (contributions [n, f], base value [n]) for a binary XGBoost booster."""
    import xgboost as xgb

    dm = xgb.DMatrix(np.asarray(X, dtype=np.float32), feature_names=feature_names)
    contrib = booster.predict(dm, pred_contribs=True)
    return contrib[:, :-1], contrib[:, -1]


def top_reasons(contrib_row: np.ndarray, x_row: np.ndarray, feature_names: list[str],
                reference: dict[str, float] | None = None, k: int = 3) -> list[dict]:
    """The k features that pushed this prediction most toward "attack", in plain English."""
    order = np.argsort(-contrib_row)[:k]
    out = []
    for i in order:
        if contrib_row[i] <= 0:
            break
        info = describe(feature_names[i])
        ref = None if reference is None else reference.get(feature_names[i])
        direction = None
        if ref is not None:
            direction = "higher" if x_row[i] > ref else "lower" if x_row[i] < ref else "equal"
        out.append({
            "feature": feature_names[i],
            "description": info.description,
            "value": float(x_row[i]),
            "typical_benign": None if ref is None else float(ref),
            "direction": direction,
            "contribution": float(contrib_row[i]),
        })
    return out


def global_importance(contrib: np.ndarray, feature_names: list[str]) -> list[dict]:
    mean_abs = np.abs(contrib).mean(axis=0)
    order = np.argsort(-mean_abs)
    return [{"feature": feature_names[i], "mean_abs_shap": float(mean_abs[i]),
             "description": describe(feature_names[i]).description} for i in order]


def grouped_importance(contrib: np.ndarray, feature_names: list[str], by: str) -> dict[str, float]:
    """Share of total |SHAP| per stream ("stream") or per time window ("window")."""
    mean_abs = np.abs(contrib).mean(axis=0)
    total = mean_abs.sum()
    groups: dict[str, float] = {}
    for name, v in zip(feature_names, mean_abs):
        key = getattr(describe(name), by) or "other"
        groups[key] = groups.get(key, 0.0) + float(v / total if total else 0.0)
    return dict(sorted(groups.items(), key=lambda kv: -kv[1]))


def stability(booster, X: np.ndarray, feature_names: list[str], noise: float = 0.01,
              repeats: int = 5, k: int = 3, seed: int = 0) -> dict:
    """Do explanations survive tiny input changes?

    Each feature is multiplied by (1 + N(0, noise)). Reports top-k overlap (share of the
    original top-k features still in the top-k), Spearman rank correlation of |SHAP|,
    and how often the prediction itself flips.
    """
    rng = np.random.default_rng(seed)
    base, b0 = tree_shap(booster, X, feature_names)
    base_pred = (base.sum(1) + b0) > 0
    base_top = np.argsort(-np.abs(base), axis=1)[:, :k]
    overlaps, rhos, flips = [], [], []
    for _ in range(repeats):
        Xn = X * (1 + rng.normal(0, noise, size=X.shape)).astype(np.float32)
        c, b = tree_shap(booster, Xn, feature_names)
        top = np.argsort(-np.abs(c), axis=1)[:, :k]
        overlaps.append([len(set(a) & set(bb)) / k for a, bb in zip(base_top, top)])
        rhos.append([spearmanr(np.abs(a), np.abs(bb)).statistic for a, bb in zip(base, c)])
        flips.append(((c.sum(1) + b) > 0) != base_pred)
    overlaps, rhos, flips = np.array(overlaps), np.array(rhos), np.array(flips)
    return {"noise": noise, "repeats": repeats, "k": k, "rows": int(len(X)),
            "topk_overlap_mean": float(np.nanmean(overlaps)),
            "topk_overlap_p10": float(np.nanpercentile(overlaps.mean(0), 10)),
            "spearman_abs_shap_mean": float(np.nanmean(rhos)),
            "prediction_flip_rate": float(flips.mean())}


def deletion_fidelity(booster, X: np.ndarray, feature_names: list[str], baseline: np.ndarray,
                      k: int = 5, seed: int = 0) -> dict:
    """Are the top-SHAP features really what drives the alert?

    Replace the top-k features (by SHAP toward attack) with typical benign values and
    measure the drop in attack probability. Compare with replacing k random features.
    Faithful explanations should give a much larger drop.
    """
    import xgboost as xgb

    rng = np.random.default_rng(seed)

    def prob(A):
        return booster.predict(xgb.DMatrix(A.astype(np.float32), feature_names=feature_names))

    c, _ = tree_shap(booster, X, feature_names)
    p0 = prob(X)
    X_top, X_rand = X.copy(), X.copy()
    top = np.argsort(-c, axis=1)[:, :k]
    for i in range(len(X)):
        base_i = baseline[i] if baseline.ndim == 2 else baseline  # per-row (e.g. per-device) baseline
        X_top[i, top[i]] = base_i[top[i]]
        r = rng.choice(X.shape[1], size=k, replace=False)
        X_rand[i, r] = base_i[r]
    p_top, p_rand = prob(X_top), prob(X_rand)
    return {"k": k, "rows": int(len(X)), "mean_p_attack": float(p0.mean()),
            "drop_top_k": float((p0 - p_top).mean()), "drop_random_k": float((p0 - p_rand).mean()),
            "alerts_cleared_top_k": float(((p0 >= 0.5) & (p_top < 0.5)).mean()),
            "alerts_cleared_random_k": float(((p0 >= 0.5) & (p_rand < 0.5)).mean())}


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)
