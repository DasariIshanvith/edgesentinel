import numpy as np
import pytest
from fastapi.testclient import TestClient

from edgesentinel.serving.api import create_app
from edgesentinel.serving.store import AlertStore
from tests.conftest import FEATS


@pytest.fixture()
def client(toy_detector):
    with TestClient(create_app(detector=toy_detector, store=AlertStore(":memory:"))) as c:
        yield c


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["features"] == len(FEATS)
    assert h["device_profiles"] == ["bell1", "cam1"]


def test_score_alert_feedback_roundtrip(client, toy):
    X, y = toy[0], toy[1]
    benign = X[np.flatnonzero(y == 0)[0]].tolist()
    attack = X[np.flatnonzero(y == 1)[0]].tolist()
    r = client.post("/score", json={"flows": [
        {"device": "cam1", "features": benign},
        {"device": "cam1", "features": dict(zip(FEATS, attack))},
    ]}).json()
    benign_r, attack_r = r["results"]
    assert attack_r["alert"] and attack_r["severity"] in {"high", "medium"}
    assert attack_r["attack_type"] and attack_r["reasons"]
    assert attack_r["alert_id"] is not None

    aid = attack_r["alert_id"]
    assert client.get(f"/alerts/{aid}").json()["device"] == "cam1"
    assert client.post(f"/alerts/{aid}/feedback", json={"label": "false_positive"}).status_code == 200
    assert client.get(f"/alerts/{aid}").json()["feedback"] == "false_positive"
    stats = client.get("/stats").json()
    assert stats["flows"] == 2 and stats["feedback"] == {"false_positive": 1}
    assert client.get("/devices").json()[0]["flows"] == 2


def test_score_rejects_bad_input(client):
    assert client.post("/score", json={"flows": [{"device": "x", "features": [1.0, 2.0]}]}).status_code == 422
    assert client.post("/score", json={"flows": [{"device": "x", "features": {"nope": 1.0}}]}).status_code == 422
    assert client.post("/alerts/999/feedback", json={"label": "false_positive"}).status_code == 404
    assert client.post("/alerts/1/feedback", json={"label": "maybe"}).status_code == 422


def test_unknown_device_uses_type_profile(client, toy):
    X = toy[0]
    r = client.post("/score", json={"flows": [{"device": "new-cam", "device_type": "camera",
                                               "features": X[0].tolist()}]})
    assert r.status_code == 200
