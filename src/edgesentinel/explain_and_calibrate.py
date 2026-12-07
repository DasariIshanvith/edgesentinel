"""Phase 3: explanations you can check, and probabilities you can trust.

- Global SHAP importance, grouped by traffic stream and by time window.
- Per-alert explanations in plain English, against the device's typical benign values.
- Stability: do the top reasons survive 1% input noise?
- Faithfulness: does removing the top-SHAP features clear the alert (vs random features)?
- Calibration: isotonic calibration on the validation split; ECE and Brier score on test.

Run:  python -m edgesentinel.explain_and_calibrate     (needs models/xgboost_binary.json from Phase 1)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss
from xgboost import XGBClassifier

from edgesentinel.config import DATASET_PATH, MODELS_DIR, REPORTS_DIR, SEED
from edgesentinel.data.loader import encode_labels, feature_columns, load_dataset
from edgesentinel.data.splits import TEST, TRAIN, VAL, temporal_split
from edgesentinel.explain.shap_tools import (
    deletion_fidelity, expected_calibration_error, global_importance, grouped_importance,
    stability, top_reasons, tree_shap,
)

OUT = REPORTS_DIR / "phase3"


def benign_reference(df, feats, mask) -> dict[str, dict[str, float]]:
    """Median benign value of every feature, per device and overall (training data only)."""
    ref = {"__global__": df.loc[mask, feats].median().astype(float).to_dict()}
    for dev, g in df.loc[mask].groupby("device", observed=True):
        ref[str(dev)] = g[feats].median().astype(float).to_dict()
    return ref


def artifact_comparison(df, y, split, n_alerts: int, rng) -> dict | None:
    """Re-run the stability test on the model trained WITH the timestamp-artifact features."""
    from edgesentinel.config import ARTIFACT_FEATURES

    path = MODELS_DIR / "xgboost_binary_with_artifacts.json"
    if not path.exists():
        return None
    feats = feature_columns(df, drop_artifacts=False)
    X = df[feats].to_numpy(dtype=np.float32)
    model = XGBClassifier()
    model.load_model(path)
    booster = model.get_booster()
    booster.feature_names = feats
    te_idx = np.flatnonzero(split == TEST)
    p = model.predict_proba(X[te_idx])[:, 1]
    alerts = rng.choice(te_idx[p >= 0.5], size=min(n_alerts, int((p >= 0.5).sum())), replace=False)
    stab = stability(booster, X[alerts], feats, noise=0.01, seed=SEED)

    contrib, _ = tree_shap(booster, X[alerts], feats)
    art = [feats.index(f) for f in ARTIFACT_FEATURES]
    share = float(np.abs(contrib[:, art]).sum() / np.abs(contrib).sum())

    # Which single feature, when perturbed alone by 1%, flips an alert?
    noise_rng = np.random.default_rng(SEED)
    Xa = X[alerts]
    Xn = Xa * (1 + noise_rng.normal(0, 0.01, size=Xa.shape)).astype(np.float32)
    flipped = np.flatnonzero(model.predict_proba(Xn)[:, 1] < 0.5)[:300]
    culprits = {}
    for j, f in enumerate(feats):
        Xs = Xa[flipped].copy()
        Xs[:, j] = Xn[flipped, j]
        k = int((model.predict_proba(Xs)[:, 1] < 0.5).sum()) if len(flipped) else 0
        if k:
            culprits[f] = k / len(flipped)
    attack = df["attack"].astype(str).to_numpy()[alerts]
    flipped_all = model.predict_proba(Xn)[:, 1] < 0.5
    by_class = pd.Series(attack[flipped_all]).value_counts().to_dict()
    return {"stability_noise_1pct": stab, "artifact_share_of_attribution": share,
            "single_feature_culprits": dict(sorted(culprits.items(), key=lambda kv: -kv[1])[:5]),
            "flipped_alerts_by_class": by_class}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-explain", type=int, default=5000, help="test rows for global importance")
    p.add_argument("--n-alerts", type=int, default=2000, help="alerts for stability/fidelity tests")
    args = p.parse_args(argv)
    rng = np.random.default_rng(SEED)

    df = load_dataset(DATASET_PATH)
    feats = feature_columns(df)
    X = df[feats].to_numpy(dtype=np.float32)
    y = encode_labels(df["attack"], "binary")
    split = temporal_split(df).to_numpy()
    tr, va, te = split == TRAIN, split == VAL, split == TEST
    devices = df["device"].astype(str).to_numpy()

    model = XGBClassifier()
    model.load_model(MODELS_DIR / "xgboost_binary.json")
    booster = model.get_booster()
    booster.feature_names = feats

    ref = benign_reference(df, feats, tr & (y == 0))
    (MODELS_DIR / "benign_reference.json").write_text(json.dumps(ref))
    (MODELS_DIR / "feature_names.json").write_text(json.dumps(feats))
    ref_matrix = {d: np.array([v[f] for f in feats], dtype=np.float32) for d, v in ref.items()}

    # ---- global importance
    te_idx = np.flatnonzero(te)
    sample = rng.choice(te_idx, size=min(args.n_explain, len(te_idx)), replace=False)
    contrib, _ = tree_shap(booster, X[sample], feats)
    importance = global_importance(contrib, feats)
    by_stream = grouped_importance(contrib, feats, "stream")
    by_window = grouped_importance(contrib, feats, "window")
    print("top features:", [d["feature"] for d in importance[:5]])

    # ---- alerts: stability + faithfulness
    p_test = model.predict_proba(X[te])[:, 1]
    alert_idx = te_idx[p_test >= 0.5]
    alerts = rng.choice(alert_idx, size=min(args.n_alerts, len(alert_idx)), replace=False)
    stab = {f"noise_{n}": stability(booster, X[alerts], feats, noise=n, seed=SEED) for n in (0.01, 0.05)}
    print("stability:", {k: round(v["topk_overlap_mean"], 3) for k, v in stab.items()})
    baseline = np.stack([ref_matrix[devices[i]] for i in alerts])
    fid = {f"k_{k}": deletion_fidelity(booster, X[alerts], feats, baseline, k=k, seed=SEED) for k in (1, 3, 5, 10)}
    print("fidelity:", {k: (round(v["drop_top_k"], 3), round(v["drop_random_k"], 3)) for k, v in fid.items()})

    # ---- example explanations, one per attack family
    examples = []
    attack = df["attack"].astype(str).to_numpy()
    for fam in ("gafgyt", "mirai"):
        cand = [i for i in alerts if attack[i].startswith(fam)]
        if cand:
            i = cand[0]
            c, _ = tree_shap(booster, X[i:i + 1], feats)
            examples.append({"device": devices[i], "true_class": attack[i],
                             "p_attack": float(model.predict_proba(X[i:i + 1])[0, 1]),
                             "reasons": top_reasons(c[0], X[i], feats, ref[devices[i]])})

    # ---- calibration
    calib = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic").fit(X[va], y[va])
    p_cal = calib.predict_proba(X[te])[:, 1]
    calibration = {
        "raw": {"ece": expected_calibration_error(y[te], p_test), "brier": float(brier_score_loss(y[te], p_test))},
        "isotonic": {"ece": expected_calibration_error(y[te], p_cal), "brier": float(brier_score_loss(y[te], p_cal))},
    }
    joblib.dump(calib, MODELS_DIR / "calibrator_binary.joblib", compress=3)
    print("calibration:", calibration)

    before = artifact_comparison(df, y, split, args.n_alerts, rng)
    if before:
        print("before fix:", before["stability_noise_1pct"]["prediction_flip_rate"], before["single_feature_culprits"])

    OUT.mkdir(parents=True, exist_ok=True)
    result = {"before_artifact_fix": before,"global_importance": importance[:20], "importance_by_stream": by_stream,
              "importance_by_window": by_window, "stability": stab, "fidelity": fid,
              "examples": examples, "calibration": calibration}
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2))
    write_report(OUT, result)
    print(f"report: {OUT / 'results.md'}")


def write_report(out: Path, r: dict) -> None:
    pct = lambda x: f"{x * 100:.1f}%"  # noqa: E731
    lines = ["# Phase 3: Explainability and calibration", "",
             "_Generated by `python -m edgesentinel.explain_and_calibrate`._", "",
             "SHAP values come from XGBoost's built-in exact TreeSHAP on the binary detector (log-odds of attack).", "",
             "## What the detector relies on", "", "| # | Feature | Meaning | Mean \\|SHAP\\| |", "|---|---|---|---|"]
    for i, d in enumerate(r["global_importance"][:10], 1):
        lines.append(f"| {i} | `{d['feature']}` | {d['description']} | {d['mean_abs_shap']:.3f} |")
    lines += ["", "Share of total attribution by traffic stream and by time window:", "",
              "| Stream | Share |", "|---|---|", *[f"| {k} | {pct(v)} |" for k, v in r["importance_by_stream"].items()], "",
              "| Window | Share |", "|---|---|", *[f"| {k} | {pct(v)} |" for k, v in r["importance_by_window"].items()], "",
              "## Are the explanations stable?", "",
              "Each alert's features are multiplied by (1 + Gaussian noise); top-3 overlap is the share of the "
              "original top-3 reasons that stay in the top 3.", "",
              "| Noise | Top-3 overlap (mean) | Top-3 overlap (worst 10% of alerts) | Spearman of \\|SHAP\\| | Prediction flips |",
              "|---|---|---|---|---|"]
    for k, s in r["stability"].items():
        lines.append(f"| {s['noise']:.0%} | {pct(s['topk_overlap_mean'])} | {pct(s['topk_overlap_p10'])} | "
                     f"{s['spearman_abs_shap_mean']:.3f} | {pct(s['prediction_flip_rate'])} |")
    lines += ["", "## Are the explanations faithful?", "",
              "For each alert, the top-k SHAP features are reset to the device's typical benign values, compared with "
              "resetting k random features.", "",
              "| k | Drop in P(attack), top-k | Drop, random k | Alerts cleared, top-k | Alerts cleared, random k |",
              "|---|---|---|---|---|"]
    for f in r["fidelity"].values():
        lines.append(f"| {f['k']} | {f['drop_top_k']:.3f} | {f['drop_random_k']:.3f} | "
                     f"{pct(f['alerts_cleared_top_k'])} | {pct(f['alerts_cleared_random_k'])} |")
    lines.append("")
    b = r.get("before_artifact_fix")
    if b:
        s1, bs = r["stability"]["noise_0.01"], b["stability_noise_1pct"]
        lines += ["## Finding: the first model had learned capture timestamps", "",
                  "In N-BaIoT the jitter mean and variance of a brand-new host-to-host channel are computed from "
                  "timestamp 0, so they hold the absolute capture time (~1.5e9 s, Sept 2017). A model trained on all "
                  f"115 features gave {pct(b['artifact_share_of_attribution'])} of its SHAP attribution to these 10 features.", "",
                  "The stability test exposed it: multiplying an alert's features by (1 + 1% noise) flipped "
                  f"**{pct(bs['prediction_flip_rate'])}** of alerts to benign, although they were scored at P(attack) ≈ 1. "
                  "Perturbing one feature at a time shows which feature does it:", "",
                  "| Feature perturbed alone | Share of flipped alerts it flips |", "|---|---|",
                  *[f"| `{f}` | {pct(v)} |" for f, v in b["single_feature_culprits"].items()], "",
                  "Flipped alerts by true class: "
                  + ", ".join(f"{k} {v}" for k, v in b["flipped_alerts_by_class"].items()) + ".", "",
                  "A 1% change to a timestamp moves it by months: the model was recognising *when* those attacks were "
                  "recorded. **Fix:** the 10 features are dropped (`config.ARTIFACT_FEATURES`); every model here uses "
                  "the remaining 105.", "",
                  "| Model | Prediction flips at 1% noise | Top-3 reason overlap |", "|---|---|---|",
                  f"| with artifact features (115) | {pct(bs['prediction_flip_rate'])} | {pct(bs['topk_overlap_mean'])} |",
                  f"| artifact features dropped (105) | {pct(s1['prediction_flip_rate'])} | {pct(s1['topk_overlap_mean'])} |", "",
                  "The flips that remain are all Gafgyt TCP/UDP alerts, and no single feature causes them. Those two "
                  "classes collapse to one repeated feature vector (a single-packet 60-byte stream, packet count exactly "
                  "1.0; see `reports/phase1/novel_rows.md`), and the model separates it from benign with a split just "
                  "above 1.0. Scaling such a row by 1.005 crosses that split. That is a property of the dataset's "
                  "duplicates rather than of real traffic, but it means confidence on those two classes is not evidence "
                  "of robustness.", ""]
    lines += ["## Example alerts", ""]
    for e in r["examples"]:
        lines += [f"**{e['device']}**, true class `{e['true_class']}`, P(attack) = {e['p_attack']:.3f}", ""]
        for x in e["reasons"]:
            lines.append(f"- {x['description']}: {x['value']:.4g} (typical benign {x['typical_benign']:.4g}, "
                         f"{x['direction']}), +{x['contribution']:.2f} log-odds")
        lines.append("")
    c = r["calibration"]
    lines += ["## Calibration (test set)", "", "| Probabilities | ECE | Brier |", "|---|---|---|",
              f"| raw XGBoost | {c['raw']['ece']:.5f} | {c['raw']['brier']:.5f} |",
              f"| isotonic (fitted on validation) | {c['isotonic']['ece']:.5f} | {c['isotonic']['brier']:.5f} |", ""]
    (out / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
