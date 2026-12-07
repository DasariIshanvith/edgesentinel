"""Phase 1: leakage checks + baseline models on N-BaIoT.

Run:  python -m edgesentinel.train_baselines
Writes reports/phase1/{checks.json, metrics.json, results.md} and models/xgboost_*.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from edgesentinel.config import DATASET_PATH, MODELS_DIR, REPORTS_DIR, SEED
from edgesentinel.data import checks
from edgesentinel.data.loader import class_names, encode_labels, feature_columns, load_dataset
from edgesentinel.data.splits import TEST, TRAIN, VAL, random_split, temporal_split
from edgesentinel.evaluation.metrics import evaluate, fpr_by_group
from edgesentinel.models.baselines import MODELS, build_model, fit_model

OUT = REPORTS_DIR / "phase1"


def run_checks(df: pd.DataFrame, feats: list[str], split: pd.Series) -> dict:
    X = df[feats]
    tr, te = split == TRAIN, split == TEST
    res = {
        "non_finite": checks.non_finite_report(X),
        "duplicates": checks.duplicate_report(X, df["attack"]),
        "temporal_test_rows_seen_in_train": checks.cross_split_overlap(X[tr], X[te]),
        "constant_features_in_train": checks.constant_features(X[tr]),
        "top_single_feature_auc": checks.single_feature_separability(
            X[tr], encode_labels(df.loc[tr, "attack"], "binary")),
        "metadata_excluded_from_features": True,
    }
    rnd = random_split(df, df["attack"].astype(str), SEED)
    res["random_test_rows_seen_in_train"] = checks.cross_split_overlap(X[rnd == TRAIN], X[rnd == TEST])
    return res


def run_one(df, feats, split, protocol, task, model_name, suffix: str = "") -> dict:
    names = class_names(task)
    y = encode_labels(df["attack"], task)
    X = df[feats].to_numpy(dtype=np.float32)
    tr, va, te = (split == TRAIN).to_numpy(), (split == VAL).to_numpy(), (split == TEST).to_numpy()

    model = build_model(model_name, len(names), SEED)
    t0 = time.perf_counter()
    fit_model(model_name, model, X[tr], y[tr], X[va], y[va])
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    proba = model.predict_proba(X[te])
    pred_s = time.perf_counter() - t0
    y_pred = proba.argmax(axis=1)

    res = evaluate(y[te], y_pred, names, y_score=proba)
    res.update({
        "protocol": protocol, "task": task, "model": model_name,
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
        "fit_seconds": round(fit_s, 2),
        "predict_us_per_row_batch": round(pred_s / te.sum() * 1e6, 3),
        "fpr_by_device": fpr_by_group(y[te], y_pred, df.loc[te, "device"].astype(str).to_numpy()),
    })
    if model_name == "xgboost":
        res["best_iteration"] = int(model.best_iteration)
        if protocol == "temporal":
            MODELS_DIR.mkdir(exist_ok=True)
            path = MODELS_DIR / f"xgboost_{task}{suffix}.json"
            model.save_model(path)
            res["model_file"] = path.name
            res["model_kb"] = round(path.stat().st_size / 1024, 1)
    print(f"  {protocol:<8} {task:<10} {model_name:<13} macroF1={res['macro_f1']:.4f} "
          f"FPR={res['fpr']:.4%} FNR={res['fnr']:.4%} fit={fit_s:.1f}s")
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--random-models", nargs="*", default=["xgboost"], choices=MODELS,
                   help="models also run on the (leaky) random split, for comparison")
    p.add_argument("--data", type=Path, default=DATASET_PATH, help="sampled dataset parquet")
    p.add_argument("--out", type=Path, default=None, help="report directory")
    p.add_argument("--keep-artifacts", action="store_true",
                   help="keep the capture-timestamp jitter features (reproduces the pre-fix models)")
    args = p.parse_args(argv)
    suffix = "_with_artifacts" if args.keep_artifacts else ""
    out = args.out or REPORTS_DIR / f"phase1{suffix}"

    df = load_dataset(args.data)
    feats = feature_columns(df, drop_artifacts=not args.keep_artifacts)
    print(f"{len(df):,} rows, {len(feats)} features, {df['device'].nunique()} devices")

    temporal = temporal_split(df)
    out.mkdir(parents=True, exist_ok=True)
    print("running data checks...")
    chk = run_checks(df, feats, temporal)
    (out / "checks.json").write_text(json.dumps(chk, indent=2))

    random = random_split(df, df["attack"].astype(str), SEED)
    results = []
    for task in ("binary", "multiclass"):
        for m in args.models:
            results.append(run_one(df, feats, temporal, "temporal", task, m, suffix))
        for m in args.random_models:
            results.append(run_one(df, feats, random, "random", task, m, suffix))

    meta = {"seed": SEED, "rows": len(df), "features": len(feats), "artifact_features_dropped": not args.keep_artifacts,
            "python": platform.python_version(), "machine": platform.machine()}
    (out / "metrics.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    from edgesentinel.evaluation.report import write_phase1_report
    write_phase1_report(out, chk, results, meta, df, temporal)
    print(f"\nreport: {out / 'results.md'}")


if __name__ == "__main__":
    main()
