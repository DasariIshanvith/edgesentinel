import numpy as np
import pandas as pd
import pytest

from edgesentinel.data.splits import GAP, TEST, TRAIN, VAL, leave_one_device_out, temporal_split


def _toy(n_per_file=1000):
    parts = []
    for dev in ("a", "b"):
        for attack in ("benign", "mirai_syn"):
            idx = np.arange(n_per_file) * 3  # stride-sampled positions
            parts.append(pd.DataFrame({"device": dev, "attack": attack, "row_idx": idx}))
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=0)  # shuffled on purpose


def test_temporal_split_is_ordered_within_every_file():
    df = _toy()
    split = temporal_split(df, 0.7, 0.15, 0.02)
    for _, g in df.assign(split=split).groupby(["device", "attack"]):
        tr = g.loc[g.split == TRAIN, "row_idx"]
        va = g.loc[g.split == VAL, "row_idx"]
        te = g.loc[g.split == TEST, "row_idx"]
        assert tr.max() < va.min() and va.max() < te.min()
        # embargo: rows between train and val are dropped
        assert ((g.row_idx > tr.max()) & (g.row_idx < va.min())).sum() > 0
        assert set(g.loc[(g.row_idx > tr.max()) & (g.row_idx < va.min()), "split"]) == {GAP}


def test_temporal_split_fractions():
    df = _toy(n_per_file=10_000)
    c = temporal_split(df, 0.7, 0.15, 0.02).value_counts(normalize=True)
    assert c[TRAIN] == pytest.approx(0.70, abs=0.005)
    assert c[VAL] == pytest.approx(0.13, abs=0.005)
    assert c[TEST] == pytest.approx(0.13, abs=0.005)
    assert c[GAP] == pytest.approx(0.04, abs=0.005)


def test_temporal_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        temporal_split(_toy(), 0.9, 0.15, 0.0)


def test_leave_one_device_out_partitions_devices():
    df = _toy()
    folds = list(leave_one_device_out(df))
    assert [d for d, *_ in folds] == ["a", "b"]
    for dev, tr, te in folds:
        assert (df.loc[te, "device"] == dev).all()
        assert (df.loc[tr, "device"] != dev).all()
        assert (tr ^ te).all()
