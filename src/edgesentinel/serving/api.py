"""EdgeSentinel HTTP API.

Run:  uvicorn edgesentinel.serving.api:app --port 8000
Environment:
  EDGESENTINEL_MODELS     model directory (default: ./models)
  EDGESENTINEL_DB         SQLite file (default: ./data/edgesentinel.db)
  EDGESENTINEL_MQTT_HOST  if set, consume flows from this MQTT broker
  EDGESENTINEL_MQTT_PORT  default 1883
  EDGESENTINEL_ANOMALY    off (default) | on: per-device Isolation Forest layer. On known
                          devices it added false positives without extra recall and ~9x latency
                          (reports/phase2, reports/phase4); turn it on for unlabeled new devices.
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from edgesentinel.config import DATA_DIR, MODELS_DIR
from edgesentinel.serving.detector import Detector
from edgesentinel.serving.store import AlertStore


class Flow(BaseModel):
    device: str = Field(..., description="device identifier")
    device_type: str | None = Field(None, description="used when the device has no profile of its own")
    features: list[float] | dict[str, float]


class ScoreRequest(BaseModel):
    flows: list[Flow] = Field(..., min_length=1, max_length=10_000)
    explain: bool = True
    store: bool = True


class Feedback(BaseModel):
    label: Literal["true_positive", "false_positive"]


def create_app(detector: Detector | None = None, store: AlertStore | None = None,
               mqtt_host: str | None = None, mqtt_port: int = 1883) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["detector"] = detector or Detector.load(
            Path(os.environ.get("EDGESENTINEL_MODELS", MODELS_DIR)),
            use_anomaly=os.environ.get("EDGESENTINEL_ANOMALY", "off").lower() in ("on", "1", "true"))
        state["store"] = store or AlertStore(os.environ.get("EDGESENTINEL_DB", DATA_DIR / "edgesentinel.db"))
        state["started"] = time.time()
        host = mqtt_host or os.environ.get("EDGESENTINEL_MQTT_HOST")
        if host:
            from edgesentinel.serving.mqtt_consumer import MqttScorer

            port = int(os.environ.get("EDGESENTINEL_MQTT_PORT", mqtt_port))
            state["mqtt"] = MqttScorer(state["detector"], state["store"], host, port)
            state["mqtt"].start()
        yield
        if "mqtt" in state:
            state["mqtt"].stop()

    app = FastAPI(title="EdgeSentinel", version="0.1.0", lifespan=lifespan,
                  description="Device-aware, explainable IoT intrusion detection.")

    @app.get("/health")
    def health():
        d: Detector = state["detector"]
        return {"status": "ok", "uptime_s": round(time.time() - state["started"], 1),
                "features": len(d.feature_names), "calibrated": d.calibrator is not None,
                "attack_typing": d.multiclass is not None,
                "anomaly_layer": d.use_anomaly and d.profiles is not None,
                "device_profiles": sorted(d.profiles.by_device) if d.profiles else [],
                "mqtt": state["mqtt"].status() if "mqtt" in state else None}

    @app.get("/features")
    def features():
        return state["detector"].feature_names

    @app.post("/score")
    def score(req: ScoreRequest):
        d: Detector = state["detector"]
        try:
            X = d.to_matrix([f.features for f in req.flows])
        except ValueError as e:
            raise HTTPException(422, str(e))
        t0 = time.perf_counter()
        results = d.score([f.device for f in req.flows], X, [f.device_type or "" for f in req.flows],
                          explain=req.explain)
        ms = (time.perf_counter() - t0) * 1000
        ids = state["store"].record(results) if req.store else []
        it = iter(ids)
        for r in results:
            r["alert_id"] = next(it) if r["alert"] and req.store else None
        return {"results": results, "scoring_ms": round(ms, 3)}

    @app.get("/alerts")
    def alerts(limit: int = Query(100, le=1000), device: str | None = None,
               severity: Literal["high", "medium", "low"] | None = None, since_id: int = 0):
        return state["store"].alerts(limit, device, severity, since_id)

    @app.get("/alerts/{alert_id}")
    def alert(alert_id: int):
        a = state["store"].alert(alert_id)
        if not a:
            raise HTTPException(404, "alert not found")
        return a

    @app.post("/alerts/{alert_id}/feedback")
    def feedback(alert_id: int, body: Feedback):
        if not state["store"].set_feedback(alert_id, body.label):
            raise HTTPException(404, "alert not found")
        return {"id": alert_id, "feedback": body.label}

    @app.get("/devices")
    def devices():
        return state["store"].devices()

    @app.get("/stats")
    def stats():
        s = state["store"].stats()
        s["mqtt"] = state["mqtt"].status() if "mqtt" in state else None
        return s

    return app


app = create_app()
