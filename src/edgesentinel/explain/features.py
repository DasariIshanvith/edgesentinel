"""Plain-English descriptions of the 115 N-BaIoT features.

Names look like  <stream>_L<lambda>_<statistic>, e.g. HH_jit_L0.1_mean.
Each statistic is computed over a damped time window; lambda sets its length
(Meidan et al., 2018): L5≈100 ms, L3≈500 ms, L1≈1.5 s, L0.1≈10 s, L0.01≈1 min.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_PATTERN = re.compile(r"^(MI_dir|HH_jit|HpHp|HH|H)_L([\d.]+)_(\w+)$")

WINDOWS = {"5": "100 ms", "3": "500 ms", "1": "1.5 s", "0.1": "10 s", "0.01": "1 min"}

STREAMS = {
    "MI_dir": "traffic sent by the device (same MAC and IP)",
    "H": "traffic sent from the device's IP",
    "HH": "traffic between the device and one destination host",
    "HH_jit": "traffic between the device and one destination host",
    "HpHp": "traffic on a single connection (IP:port to IP:port)",
}

STATS = {
    "weight": "packet rate",
    "mean": "average packet size",
    "variance": "variation in packet size",
    "std": "variation in packet size",
    "magnitude": "combined packet size in both directions",
    "radius": "combined size variation in both directions",
    "covariance": "size covariance between directions",
    "pcc": "size correlation between directions",
}
JITTER_STATS = {"weight": "packet rate", "mean": "average gap between packets",
                "variance": "variation in gaps between packets"}


@dataclass(frozen=True)
class FeatureInfo:
    name: str
    stream: str
    window: str
    stat: str
    description: str


def describe(name: str) -> FeatureInfo:
    m = _PATTERN.match(name)
    if not m:
        return FeatureInfo(name, "other", "", "", name)
    stream, lam, stat = m.groups()
    stat_text = (JITTER_STATS if stream == "HH_jit" else STATS).get(stat, stat)
    window = WINDOWS.get(lam, f"λ={lam}")
    return FeatureInfo(name, stream, window, stat,
                       f"{stat_text} of {STREAMS[stream]}, over the last ~{window}")
