"""End-to-end checks against the committed model files. Needs nothing in data/."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Set before importing the app, so tests never touch the real history.
os.environ["SBET_DB"] = os.path.join(tempfile.mkdtemp(prefix="sbet-test-"), "test.db")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="module")
def pair(client):
    body = client.get("/api/ufc/fighters").json()
    assert body["count"] > 500
    by_div = {}
    for f in body["fighters"]:
        mates = by_div.setdefault(f["div_ordinal"], [])
        mates.append(f["id"])
        if len(mates) == 2:
            return mates
    raise AssertionError("no two fighters share a division")


def predict(client, a, b, **extra):
    r = client.post("/api/ufc/predict", json={"a_id": a, "b_id": b, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def test_health(client):
    assert client.get("/health").json()["ok"] is True


def test_only_ufc(client):
    assert [s["id"] for s in client.get("/api/sports").json()] == ["ufc"]


def test_corners_are_symmetric(client, pair):
    a, b = pair
    p = predict(client, a, b, save=False)["result"]["prob_a"]
    q = predict(client, b, a, save=False)["result"]["prob_a"]
    assert 0 < p < 1
    # prob_a may be rounded for display, so allow for one rounding step per side
    assert p + q == pytest.approx(1, abs=2e-4)


@pytest.mark.parametrize("path", ["model", "reliability", "importance", "market",
                                  "method", "duration", "audit"])
def test_reports_load(client, path):
    assert client.get(f"/api/ufc/{path}").status_code == 200


def test_history_round_trip(client, pair):
    saved = predict(client, *pair)["id"]
    assert client.get(f"/api/analyses/{saved}").status_code == 200
    assert client.delete(f"/api/analyses/{saved}").status_code == 200
    assert client.get(f"/api/analyses/{saved}").status_code == 404


@pytest.mark.parametrize("limit", [-1, 0, 201])
def test_history_limit_is_bounded(client, limit):
    assert client.get(f"/api/analyses?limit={limit}").status_code == 422


def test_bad_fighters_rejected(client, pair):
    a = pair[0]
    assert client.post("/api/ufc/predict", json={"a_id": a, "b_id": "nope"}).status_code == 404
    assert client.post("/api/ufc/predict", json={"a_id": a, "b_id": a}).status_code == 400
