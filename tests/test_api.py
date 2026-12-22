import pytest
from fastapi.testclient import TestClient

from tennis_wp.api import app
from tennis_wp.replay import INDEX_PATH

pytestmark = pytest.mark.skipif(not INDEX_PATH.exists(), reason="run tennis_wp.replay first")
client = TestClient(app)


def test_list_puts_featured_first():
    matches = client.get("/api/matches").json()
    assert len(matches) > 100
    assert matches[0]["featured"]
    assert matches[0]["id"] == "20250608-M-Roland_Garros-F-Jannik_Sinner-Carlos_Alcaraz"


def test_replay_has_every_point():
    match_id = client.get("/api/matches").json()[0]["id"]
    replay = client.get(f"/api/matches/{match_id}").json()
    assert replay["match"]["id"] == match_id
    assert {"prob", "drivers", "shap", "what_if"} <= set(replay["points"][0])


@pytest.mark.parametrize("bad", ["nope", "..%2F..%2Fmatches.parquet", "..%2Findex"])
def test_unknown_ids_are_rejected(bad):
    assert client.get(f"/api/matches/{bad}").status_code == 404


def test_pages_are_served():
    story = client.get("/")
    assert story.status_code == 200
    assert "Tennis match story" in story.text
    analyst = client.get("/analyst.html")
    assert analyst.status_code == 200
    assert "analyst view" in analyst.text
    for asset in ("story.js", "court.js", "vendor/three.module.min.js", "vendor/OrbitControls.js"):
        assert client.get(f"/{asset}").status_code == 200
