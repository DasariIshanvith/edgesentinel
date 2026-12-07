import numpy as np
import pandas as pd

from edgesentinel.stream.replay import build_timeline


def test_timeline_keeps_rows_and_makes_contiguous_attack_episodes():
    parts = []
    for dev in ("a", "b"):
        parts.append(pd.DataFrame({"device": dev, "attack": "benign", "row_idx": np.arange(100)}))
        for att in ("mirai_syn", "gafgyt_udp"):
            parts.append(pd.DataFrame({"device": dev, "attack": att, "row_idx": np.arange(20)}))
    df = pd.concat(parts, ignore_index=True)
    t = build_timeline(df, seed=0, attack_rows=20)
    assert len(t) == len(df)
    for dev, g in t.groupby("device"):
        seq = g["attack"].tolist()
        # each attack appears as one contiguous run
        for att in ("mirai_syn", "gafgyt_udp"):
            idx = [i for i, a in enumerate(seq) if a == att]
            assert idx == list(range(idx[0], idx[0] + 20))
        assert seq[0] == "benign"
