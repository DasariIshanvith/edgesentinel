"""Phase 2: device-aware hybrid detection.

Two experiments:

A. Known devices (temporal split, every device seen in training)
   global XGBoost vs per-device Isolation Forest vs hybrid (alert if either fires).

B. Leave-one-device-out ("a new device joins the network")
   XGBoost is trained on the other 8 devices. The new device contributes only
   *benign* onboarding traffic (the first 85% of its benign capture, no attack labels):
   - xgb@0.5         global model, default threshold
   - xgb+calibrated  same model, threshold set on the new device's onboarding traffic
   - iforest         per-device profile learned from onboarding traffic only
   - hybrid          xgb+calibrated OR iforest
   Everything is scored on the last 15% of that device's capture.

Run:  python -m edgesentinel.train_device_aware
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from edgesentinel.config import DATASET_PATH, MODELS_DIR, REPORTS_DIR, SEED
from edgesentinel.data.loader import encode_labels, feature_columns, load_dataset
from edgesentinel.data.splits import TEST, TRAIN, VAL, temporal_split
from edgesentinel.evaluation.metrics import detection_rates
from edgesentinel.models.anomaly import DeviceProfiles
from edgesentinel.models.baselines import build_model, fit_model

OUT = REPORTS_DIR / "phase2"
TARGET_FPR = 0.005


def binary_scores(y_true: np.ndarray, alert: np.ndarray) -> dict:
    r = detection_rates(y_true, alert.astype(int))
    p, rec = r["attack_precision"], r["attack_recall"]
    r["f1"] = 2 * p * rec / (p + rec) if p + rec else 0.0
    return {k: r[k] for k in ("fpr", "attack_recall", "attack_precision", "f1", "false_alerts", "missed_attacks")}


def threshold_for_fpr(benign_scores: np.ndarray, target_fpr: float) -> float:
    return float(np.quantile(benign_scores, 1.0 - target_fpr))


def train_xgb(X, y, tr, va):
    model = build_model("xgboost", 2, SEED)
    return fit_model("xgboost", model, X[tr], y[tr], X[va], y[va])


def known_devices(df, X, y, split, target_fpr, reuse_xgb: bool = True) -> tuple[dict, DeviceProfiles]:
    tr, va, te = (split == s for s in (TRAIN, VAL, TEST))
    benign = y == 0
    dev, typ = df["device"].astype(str).to_numpy(), df["device_type"].astype(str).to_numpy()

    xgb_path = MODELS_DIR / "xgboost_binary.json"
    if reuse_xgb and xgb_path.exists():  # the Phase 1 model was trained on this same split
        from xgboost import XGBClassifier
        xgb = XGBClassifier()
        xgb.load_model(xgb_path)
    else:
        xgb = train_xgb(X, y, tr, va)
    p_attack = xgb.predict_proba(X[te])[:, 1]

    fit_m, cal_m = tr & benign, va & benign
    profiles = DeviceProfiles.fit(X[fit_m], dev[fit_m], typ[fit_m], X[cal_m], dev[cal_m], typ[cal_m],
                                  target_fpr=target_fpr, seed=SEED)
    per_device = profiles.is_anomalous(X[te], dev[te])
    _, global_ratio = DeviceProfiles(
        target_fpr, by_type={"__global__": profiles.by_type["__global__"]}).score(X[te], np.full(te.sum(), "?"))
    global_if = global_ratio > 1.0

    xgb_alert = p_attack >= 0.5
    res = {
        "xgboost": binary_scores(y[te], xgb_alert),
        "iforest_global": binary_scores(y[te], global_if),
        "iforest_per_device": binary_scores(y[te], per_device),
        "hybrid_xgb_or_iforest": binary_scores(y[te], xgb_alert | per_device),
        "per_device_iforest_fpr": {
            d: float(per_device[(dev[te] == d) & (y[te] == 0)].mean()) for d in sorted(set(dev[te]))
        },
    }
    return res, profiles


def lodo(df, X, y, split, target_fpr) -> list[dict]:
    dev, typ = df["device"].astype(str).to_numpy(), df["device_type"].astype(str).to_numpy()
    family = df["family"].astype(str).to_numpy()
    tr, va, te = (split == s for s in (TRAIN, VAL, TEST))
    benign = y == 0
    rows = []
    for held in sorted(set(dev)):
        t0 = time.perf_counter()
        is_held = dev == held
        xgb = train_xgb(X, y, tr & ~is_held, va & ~is_held)

        onboard_fit, onboard_cal = is_held & tr & benign, is_held & va & benign
        test = is_held & te
        p_test = xgb.predict_proba(X[test])[:, 1]
        p_cal = xgb.predict_proba(X[onboard_cal])[:, 1]
        t_cal = threshold_for_fpr(p_cal, target_fpr)

        prof = DeviceProfiles.fit(X[onboard_fit], dev[onboard_fit], typ[onboard_fit],
                                  X[onboard_cal], dev[onboard_cal], typ[onboard_cal],
                                  target_fpr=target_fpr, seed=SEED, levels=("device",))
        if_alert = prof.is_anomalous(X[test], dev[test])

        alerts = {
            "xgb@0.5": p_test >= 0.5,
            "xgb+calibrated": p_test > t_cal,
            "iforest": if_alert,
            "hybrid": (p_test > t_cal) | if_alert,
        }
        yt = y[test]
        for name, a in alerts.items():
            r = binary_scores(yt, a)
            for fam in ("gafgyt", "mirai"):
                m = family[test] == fam
                r[f"recall_{fam}"] = float(a[m].mean()) if m.any() else None
            rows.append({"held_out": held, "method": name, **r,
                         "calibrated_threshold": t_cal if name.startswith("xgb+") or name == "hybrid" else None})
        print(f"  {held:<42} xgb@0.5 FPR={binary_scores(yt, alerts['xgb@0.5'])['fpr']:.3%} "
              f"recall={binary_scores(yt, alerts['xgb@0.5'])['attack_recall']:.3%} | "
              f"hybrid FPR={binary_scores(yt, alerts['hybrid'])['fpr']:.3%} "
              f"recall={binary_scores(yt, alerts['hybrid'])['attack_recall']:.3%} "
              f"({time.perf_counter() - t0:.0f}s)")
    return rows


def write_report(out: Path, known: dict, lodo_rows: list[dict], target_fpr: float) -> None:
    def pct(x):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"

    lines = ["# Phase 2: Device-aware hybrid detection", "",
             "_Generated by `python -m edgesentinel.train_device_aware`._", "",
             f"Isolation Forest thresholds target a {target_fpr:.1%} false-positive rate on benign calibration traffic.", "",
             "## A. Known devices (temporal split)", "",
             "| Method | FPR | Attack recall | Attack precision | F1 | False alerts | Missed attacks |",
             "|---|---|---|---|---|---|---|"]
    for name in ("xgboost", "iforest_global", "iforest_per_device", "hybrid_xgb_or_iforest"):
        r = known[name]
        lines.append(f"| {name} | {pct(r['fpr'])} | {pct(r['attack_recall'])} | {pct(r['attack_precision'])} | "
                     f"{r['f1']:.4f} | {r['false_alerts']:,} | {r['missed_attacks']:,} |")
    lines += ["", "Isolation Forest needs **no attack labels**. Its recall shows how much an unsupervised, "
              "per-device baseline catches alone.", "",
              "## B. Leave-one-device-out (new device, benign onboarding only)", "",
              "XGBoost never saw the held-out device. The device contributes only benign onboarding traffic, "
              "used for the per-device threshold and Isolation Forest.", ""]
    df = pd.DataFrame(lodo_rows)
    summary = df.groupby("method", sort=False)[["fpr", "attack_recall", "f1"]].agg(["mean", "min", "max"])
    lines += ["### Mean over the 9 held-out devices (min–max)", "",
              "| Method | FPR | Attack recall | F1 |", "|---|---|---|---|"]
    for m, r in summary.iterrows():
        lines.append(f"| {m} | {pct(r[('fpr', 'mean')])} ({pct(r[('fpr', 'min')])}–{pct(r[('fpr', 'max')])}) | "
                     f"{pct(r[('attack_recall', 'mean')])} ({pct(r[('attack_recall', 'min')])}–{pct(r[('attack_recall', 'max')])}) | "
                     f"{r[('f1', 'mean')]:.4f} |")
    lines += ["", "### Per held-out device", "",
              "| Held-out device | Method | FPR | Recall | Recall Gafgyt | Recall Mirai | F1 |",
              "|---|---|---|---|---|---|---|"]
    for r in lodo_rows:
        lines.append(f"| {r['held_out']} | {r['method']} | {pct(r['fpr'])} | {pct(r['attack_recall'])} | "
                     f"{pct(r['recall_gafgyt'])} | {pct(r['recall_mirai'])} | {r['f1']:.4f} |")
    lines.append("")
    (out / "results.md").write_text("\n".join(lines))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATASET_PATH)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--target-fpr", type=float, default=TARGET_FPR)
    p.add_argument("--skip-lodo", action="store_true")
    args = p.parse_args(argv)

    df = load_dataset(args.data)
    feats = feature_columns(df)
    X = df[feats].to_numpy(dtype=np.float32)
    y = encode_labels(df["attack"], "binary")
    split = temporal_split(df).to_numpy()
    args.out.mkdir(parents=True, exist_ok=True)

    print("A. known devices")
    known, profiles = known_devices(df, X, y, split, args.target_fpr, reuse_xgb=args.data == DATASET_PATH)
    for k in ("xgboost", "iforest_global", "iforest_per_device", "hybrid_xgb_or_iforest"):
        print(f"  {k:<24} FPR={known[k]['fpr']:.3%} recall={known[k]['attack_recall']:.3%}")
    MODELS_DIR.mkdir(exist_ok=True)
    if args.data == DATASET_PATH:
        joblib.dump(profiles, MODELS_DIR / "device_profiles.joblib", compress=3)

    lodo_rows = []
    if not args.skip_lodo:
        print("B. leave-one-device-out")
        lodo_rows = lodo(df, X, y, split, args.target_fpr)
    (args.out / "metrics.json").write_text(json.dumps(
        {"target_fpr": args.target_fpr, "known_devices": known, "leave_one_device_out": lodo_rows}, indent=2))
    if lodo_rows:
        write_report(args.out, known, lodo_rows, args.target_fpr)
    print(f"report: {args.out / 'results.md'}")


if __name__ == "__main__":
    main()
