"""Replay held-out N-BaIoT traffic over MQTT, like a fleet of live devices.

Only test-split rows are used (the last 15% of every capture), so the detector never
saw them in training. For each device, benign traffic is cut into segments and attack
episodes are placed between them, then all devices are interleaved in time.

Run:  python -m edgesentinel.stream.replay --host localhost --rate 500 --limit 20000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from edgesentinel.config import DATASET_PATH, MODELS_DIR, SEED
from edgesentinel.data.loader import feature_columns, load_dataset
from edgesentinel.data.splits import TEST, temporal_split
from edgesentinel.serving.mqtt_consumer import FLOW_TOPIC, encode_flow


def build_timeline(df: pd.DataFrame, seed: int = SEED, attack_rows: int = 300) -> pd.DataFrame:
    """Order test rows into per-device episodes (benign, attack, benign, ...), then interleave devices."""
    rng = np.random.default_rng(seed)
    per_device = []
    for dev, g in df.groupby("device", observed=True):
        benign = g[g["attack"] == "benign"].sort_values("row_idx")
        attacks = [a.sort_values("row_idx").head(attack_rows)
                   for _, a in g[g["attack"] != "benign"].groupby("attack", observed=True)]
        rng.shuffle(attacks)
        cuts = np.linspace(0, len(benign), len(attacks) + 2).astype(int)
        pieces = [benign.iloc[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        parts = []
        for i, piece in enumerate(pieces):
            parts.append(piece)
            if i < len(attacks):
                parts.append(attacks[i])
        seq = pd.concat(parts)
        seq = seq.assign(_t=np.linspace(0, 1, len(seq), endpoint=False))  # position in this device's timeline
        per_device.append(seq)
    return pd.concat(per_device).sort_values("_t", kind="stable").drop(columns="_t")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--rate", type=float, default=500, help="flows per second (0 = as fast as possible)")
    p.add_argument("--limit", type=int, default=20_000, help="stop after this many flows")
    p.add_argument("--data", type=Path, default=DATASET_PATH)
    p.add_argument("--loop", action="store_true", help="start over when the timeline ends")
    args = p.parse_args(argv)

    import paho.mqtt.client as mqtt

    df = load_dataset(args.data)
    names_file = MODELS_DIR / "feature_names.json"
    feats = json.loads(names_file.read_text()) if names_file.exists() else feature_columns(df)
    df = df[temporal_split(df).to_numpy() == TEST]
    timeline = build_timeline(df)
    X = timeline[feats].to_numpy(dtype=np.float32)
    dev = timeline["device"].astype(str).to_numpy()
    typ = timeline["device_type"].astype(str).to_numpy()
    lab = timeline["attack"].astype(str).to_numpy()
    print(f"timeline: {len(timeline):,} test flows from {len(set(dev))} devices; sending {args.limit:,} "
          f"at {args.rate or 'max'} flows/s to {args.host}:{args.port}")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"edgesentinel-replay-{int(time.time())}")
    client.connect(args.host, args.port, keepalive=30)
    client.loop_start()
    t0, sent = time.time(), 0
    try:
        while sent < args.limit:
            i = sent % len(timeline)
            if i == 0 and sent and not args.loop:
                break
            client.publish(f"{FLOW_TOPIC}/{dev[i]}",
                           encode_flow(dev[i], X[i].tolist(), typ[i], lab[i], seq=sent), qos=0)
            sent += 1
            if args.rate:
                ahead = sent / args.rate - (time.time() - t0)
                if ahead > 0:
                    time.sleep(ahead)
            if sent % 5000 == 0:
                print(f"  sent {sent:,} ({sent / (time.time() - t0):.0f} flows/s)")
    finally:
        time.sleep(0.5)
        client.loop_stop()
        client.disconnect()
    print(f"done: {sent:,} flows in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
