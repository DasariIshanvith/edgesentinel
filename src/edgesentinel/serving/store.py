"""SQLite store for alerts, per-device counters and analyst feedback."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

FEEDBACK = ("true_positive", "false_positive")

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    device TEXT NOT NULL,
    severity TEXT NOT NULL,
    p_attack REAL NOT NULL,
    anomaly_ratio REAL NOT NULL,
    attack_type TEXT,
    type_confidence REAL,
    reasons TEXT NOT NULL,
    replay_label TEXT,          -- ground truth, only present for dataset replays
    feedback TEXT,
    feedback_ts REAL
);
CREATE INDEX IF NOT EXISTS alerts_device ON alerts(device, ts);
CREATE TABLE IF NOT EXISTS devices (
    device TEXT PRIMARY KEY,
    flows INTEGER NOT NULL DEFAULT 0,
    alerts INTEGER NOT NULL DEFAULT 0,
    last_seen REAL
);
"""


class AlertStore:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)

    def record(self, results: list[dict], labels: list[str | None] | None = None,
               ts: float | None = None) -> list[int]:
        """Store scored flows: counts every flow, inserts a row per alert. Returns alert ids."""
        ts = time.time() if ts is None else ts
        labels = labels or [None] * len(results)
        ids, per_device = [], {}
        with self._lock, self._db:
            for r, lab in zip(results, labels):
                c = per_device.setdefault(r["device"], [0, 0])
                c[0] += 1
                if r["alert"]:
                    c[1] += 1
                    cur = self._db.execute(
                        "INSERT INTO alerts (ts, device, severity, p_attack, anomaly_ratio, attack_type,"
                        " type_confidence, reasons, replay_label) VALUES (?,?,?,?,?,?,?,?,?)",
                        (ts, r["device"], r["severity"], r["p_attack"], r["anomaly_ratio"], r["attack_type"],
                         r["type_confidence"], json.dumps(r["reasons"]), lab))
                    ids.append(cur.lastrowid)
            for dev, (n, a) in per_device.items():
                self._db.execute(
                    "INSERT INTO devices (device, flows, alerts, last_seen) VALUES (?,?,?,?) "
                    "ON CONFLICT(device) DO UPDATE SET flows = flows + excluded.flows, "
                    "alerts = alerts + excluded.alerts, last_seen = excluded.last_seen", (dev, n, a, ts))
        return ids

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["reasons"] = json.loads(d["reasons"])
        return d

    def alerts(self, limit: int = 100, device: str | None = None, severity: str | None = None,
               since_id: int = 0) -> list[dict]:
        q, args = "SELECT * FROM alerts WHERE id > ?", [since_id]
        if device:
            q, args = q + " AND device = ?", args + [device]
        if severity:
            q, args = q + " AND severity = ?", args + [severity]
        q += " ORDER BY id DESC LIMIT ?"
        with self._lock:
            return [self._row(r) for r in self._db.execute(q, args + [limit])]

    def alert(self, alert_id: int) -> dict | None:
        with self._lock:
            r = self._db.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        return self._row(r) if r else None

    def set_feedback(self, alert_id: int, label: str) -> bool:
        if label not in FEEDBACK:
            raise ValueError(f"feedback must be one of {FEEDBACK}")
        with self._lock, self._db:
            cur = self._db.execute("UPDATE alerts SET feedback = ?, feedback_ts = ? WHERE id = ?",
                                   (label, time.time(), alert_id))
        return cur.rowcount == 1

    def devices(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT d.*, "
                " (SELECT COUNT(*) FROM alerts a WHERE a.device = d.device AND a.severity = 'high') AS high,"
                " (SELECT COUNT(*) FROM alerts a WHERE a.device = d.device AND a.feedback = 'false_positive') AS marked_fp"
                " FROM devices d ORDER BY d.device").fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self._lock:
            one = lambda q: self._db.execute(q).fetchone()[0]  # noqa: E731
            flows = one("SELECT COALESCE(SUM(flows), 0) FROM devices")
            alerts = one("SELECT COUNT(*) FROM alerts")
            by_sev = dict(self._db.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity").fetchall())
            fb = dict(self._db.execute(
                "SELECT feedback, COUNT(*) FROM alerts WHERE feedback IS NOT NULL GROUP BY feedback").fetchall())
            labelled = self._db.execute(
                "SELECT severity, SUM(replay_label != 'benign'), COUNT(*) FROM alerts "
                "WHERE replay_label IS NOT NULL GROUP BY severity").fetchall()
        return {
            "flows": flows, "alerts": alerts, "alerts_by_severity": by_sev, "feedback": fb,
            # Precision against dataset ground truth: only meaningful during a replay.
            "replay_precision_by_severity": {s: (tp / n if n else None) for s, tp, n in labelled},
        }
