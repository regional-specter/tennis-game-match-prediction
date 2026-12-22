"""Serve precomputed replays and the demo page.

    uv run uvicorn tennis_wp.api:app --reload
then open http://127.0.0.1:8000
"""

import json
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from tennis_wp.download import ROOT
from tennis_wp.replay import INDEX_PATH, REPLAYS

WEB = ROOT / "web"

app = FastAPI(title="Tennis win probability", docs_url="/api/docs", openapi_url="/api/openapi.json")


@lru_cache(maxsize=1)
def match_index() -> dict[str, dict]:
    if not INDEX_PATH.exists():
        raise HTTPException(503, "No replays yet. Run: uv run python -m tennis_wp.replay")
    return {m["id"]: m for m in json.loads(INDEX_PATH.read_text())}


@app.get("/api/matches")
def list_matches() -> list[dict]:
    """Every replayable match, featured ones first."""
    return list(match_index().values())


@app.get("/api/matches/{match_id}")
def get_replay(match_id: str) -> FileResponse:
    """One match, point by point: probability, drivers, SHAP and what-ifs."""
    # Only ids from the index are allowed, so a path can never escape the folder.
    if match_id not in match_index():
        raise HTTPException(404, "Unknown match")
    return FileResponse(REPLAYS / f"{match_id}.json", media_type="application/json")


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
