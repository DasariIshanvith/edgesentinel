"""MQTT consumer: flow features in, alerts out.

Subscribes to  edgesentinel/flows/<device>  (JSON messages, see `encode_flow`), scores them
in micro-batches, stores the results, and publishes alerts to  edgesentinel/alerts/<device>.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque

import numpy as np

FLOW_TOPIC = "edgesentinel/flows"
ALERT_TOPIC = "edgesentinel/alerts"


def encode_flow(device: str, features: list[float], device_type: str | None = None,
                label: str | None = None, seq: int | None = None) -> bytes:
    """Message schema. `label` is ground truth and is only set by the dataset replayer;
    the detector never reads it (it is stored to measure precision during demos)."""
    return json.dumps({"device": device, "device_type": device_type, "features": features,
                       "label": label, "seq": seq, "sent_ts": time.time()}).encode()


class MqttScorer:
    def __init__(self, detector, store, host: str, port: int = 1883,
                 batch_size: int = 256, max_wait_s: float = 0.05):
        import paho.mqtt.client as mqtt

        self.detector, self.store = detector, store
        self.host, self.port = host, port
        self.batch_size, self.max_wait_s = batch_size, max_wait_s
        self.inbox: queue.Queue = queue.Queue(maxsize=100_000)
        self.latency_ms: deque = deque(maxlen=20_000)  # publish -> scored, per flow
        self.scored = 0
        self.errors = 0
        self.connected = False
        self._stop = threading.Event()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="edgesentinel-api")
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = lambda *a, **k: setattr(self, "connected", False)
        self.client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        self.connected = not reason_code.is_failure
        client.subscribe(f"{FLOW_TOPIC}/#", qos=0)

    def _on_message(self, client, userdata, msg):
        try:
            self.inbox.put_nowait(json.loads(msg.payload))
        except (queue.Full, ValueError):
            self.errors += 1

    def start(self) -> None:
        self.client.connect_async(self.host, self.port, keepalive=30)
        self.client.loop_start()
        threading.Thread(target=self._worker, name="mqtt-scorer", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self.client.loop_stop()
        self.client.disconnect()

    def _worker(self) -> None:
        while not self._stop.is_set():
            batch, deadline = [], time.time() + self.max_wait_s
            while len(batch) < self.batch_size and time.time() < deadline:
                try:
                    batch.append(self.inbox.get(timeout=max(0.0, deadline - time.time())))
                except queue.Empty:
                    break
            if batch:
                try:
                    self._score(batch)
                except Exception:  # keep consuming; a bad message must not kill the service
                    self.errors += len(batch)

    def _score(self, batch: list[dict]) -> None:
        X = self.detector.to_matrix([m["features"] for m in batch])
        devices = [m["device"] for m in batch]
        types = [m.get("device_type") or "" for m in batch]
        results = self.detector.score(devices, X, types)
        now = time.time()
        self.store.record(results, labels=[m.get("label") for m in batch], ts=now)
        for m, r in zip(batch, results):
            if "sent_ts" in m:
                self.latency_ms.append((now - m["sent_ts"]) * 1000)
            if r["alert"]:
                self.client.publish(f"{ALERT_TOPIC}/{r['device']}", json.dumps({**r, "seq": m.get("seq")}))
        self.scored += len(batch)

    def status(self) -> dict:
        lat = np.array(self.latency_ms) if self.latency_ms else None
        return {
            "broker": f"{self.host}:{self.port}", "connected": self.connected,
            "flows_scored": self.scored, "queue_depth": self.inbox.qsize(), "errors": self.errors,
            "latency_ms_p50": None if lat is None else float(np.percentile(lat, 50)),
            "latency_ms_p95": None if lat is None else float(np.percentile(lat, 95)),
        }
