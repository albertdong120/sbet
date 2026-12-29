"""
sbet API -- now serving a real trained model.

    uvicorn main:app --reload --port 8717
    docs: http://127.0.0.1:8717/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import model as ufc_model
import store


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    store.init()
    ufc_model.fighters()          # warm the model into memory
    yield


app = FastAPI(title="sbet API", version="2.0.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)


class Context(BaseModel):
    """The bout setup.

    div_ordinal is the weight class the fight happens AT, which is independent
    of where either fighter usually competes -- that gap is what drives the
    division-move features.

    sched_rounds changes how the fight ENDS, not who wins: over five rounds the
    decision rate falls from 49% to 40% and knockouts rise from 32% to 43%. The
    win probability barely moves, and that is measured, not an omission -- the
    calibration slope is 1.054 over three rounds and 0.895 over five, intervals
    overlapping.

    `is_title` and `altitude_m` were REMOVED in v2.5. Neither survived feature
    selection in either model, so both were controls that could not change the
    answer. Extra fields are ignored, so an older client that still sends them
    keeps working.
    """
    div_ordinal: Optional[float] = Field(None, description="1=strawweight .. 9=heavyweight")
    sched_rounds: int = Field(3, ge=1, le=5,
                              description="3 or 5; drives the method breakdown")
    is_catchweight: bool = False


class PredictRequest(BaseModel):
    a_id: str
    b_id: str
    save: bool = True
    context: Optional[Context] = None


@app.get("/health")
def health() -> Dict[str, Any]:
    info = ufc_model.model_info()
    return {"ok": True, "model": info["version"], "placeholder": False,
            "data_through": info["data_through"]}


@app.get("/api/sports")
def sports() -> List[Dict[str, str]]:
    return [
        {"id": "ufc", "name": "UFC / MMA", "status": "live",
         "note": "Trained on every UFC bout since 2010. Head-to-head, two outcomes, "
                 "round-by-round box scores."},
    ]


@app.get("/api/ufc/fighters")
def fighters(q: Optional[str] = None, division: Optional[float] = None) -> Dict[str, Any]:
    rows = ufc_model.fighters()
    if division is not None:
        rows = [f for f in rows if f.get("div_ordinal") == division]
    if q:
        needle = q.lower()
        rows = [f for f in rows if needle in f["name"].lower()]
    return {
        "divisions": ufc_model.divisions(),
        "data_through": ufc_model.data_through(),
        "count": len(rows),
        "fighters": rows,
    }


@app.get("/api/ufc/fighters/{fighter_id}")
def fighter(fighter_id: str) -> Dict[str, Any]:
    f = ufc_model.fighter(fighter_id)
    if not f:
        raise HTTPException(404, f"unknown fighter: {fighter_id}")
    return f


@app.post("/api/ufc/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    a, b = ufc_model.fighter(req.a_id), ufc_model.fighter(req.b_id)
    if not a or not b:
        raise HTTPException(404, "unknown fighter id")
    if req.a_id == req.b_id:
        raise HTTPException(400, "pick two different fighters")

    ctx = req.context.model_dump() if req.context else {}
    result = ufc_model.predict(req.a_id, req.b_id, ctx)
    saved = store.save("ufc", a, b, result) if req.save else None
    return {
        "id": saved["id"] if saved else None,
        "created_at": saved["created_at"] if saved else None,
        "a": a, "b": b, "result": result,
    }


@app.get("/api/ufc/model")
def model_meta() -> Dict[str, Any]:
    return ufc_model.model_info()


@app.get("/api/ufc/reliability")
def reliability() -> Dict[str, Any]:
    return ufc_model.reliability_curve()


@app.get("/api/ufc/market")
def market() -> Dict[str, Any]:
    """How the model stacks up against the betting market, and what flat betting
    it would actually have returned. Odds are never model inputs."""
    info = ufc_model.model_info()
    meth = ufc_model.method_info()
    props = {"available": bool(meth.get("available"))}
    if meth.get("available"):
        props.update({"log_loss": meth["log_loss"], "roi": meth["prop_roi"],
                      "years": meth["years"], "excluded_years": meth["excluded_years"],
                      "data_quality": meth["data_quality"], "verdict": meth["verdict"]})
    return {"comparison": info["market"], "betting_roi": info["betting_roi"],
            "price_bands": info["price_bands"], "by_year": info["by_year"],
            "props": props}


@app.get("/api/ufc/duration")
def duration() -> Dict[str, Any]:
    """Measured performance of the duration model, for the panel header."""
    m = ufc_model.duration_meta()
    if not m:
        raise HTTPException(status_code=404, detail="duration model not built")
    return m


@app.get("/api/ufc/method")
def method() -> Dict[str, Any]:
    """The method-of-victory model: how it calibrates on KO / submission /
    decision, how it scores against the prop market, and which seasons of prop
    prices are unusable. A prediction feature, not a betting signal."""
    return ufc_model.method_info()


@app.get("/api/ufc/importance")
def importance() -> Dict[str, Any]:
    return ufc_model.importance()


@app.get("/api/ufc/audit")
def audit() -> Dict[str, Any]:
    """Per-feature weighting audit: is each feature weighted correctly, as
    opposed to merely being important. See docs/FEATURE_AUDIT.md."""
    return ufc_model.audit()


@app.get("/api/analyses")
def analyses(sport: Optional[str] = None,
             limit: int = Query(50, ge=1, le=200)) -> Dict[str, Any]:
    return {"analyses": store.list_recent(sport=sport, limit=limit)}


@app.get("/api/analyses/{analysis_id}")
def analysis(analysis_id: str) -> Dict[str, Any]:
    rec = store.get(analysis_id)
    if not rec:
        raise HTTPException(404, "no such analysis")
    return rec


@app.delete("/api/analyses/{analysis_id}")
def delete_analysis(analysis_id: str) -> Dict[str, bool]:
    if not store.delete(analysis_id):
        raise HTTPException(404, "no such analysis")
    return {"deleted": True}
