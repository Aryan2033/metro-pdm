"""FastAPI service: send 1-minute sensor readings, get anomaly scores and alarms back.

Run from the project root:
    uvicorn pdm.api:app --reload --port 8000
Docs and a test page:  http://127.0.0.1:8000/docs
"""
import os
from pathlib import Path
import json
from contextlib import asynccontextmanager
from datetime import datetime

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pdm import config, serving

STATE = {}   # filled once at startup: the model bundle and its info


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once: load the model at startup (before yield), clean up at shutdown (after).

    The model files can be changed with environment variables
    (used by tests and later by Docker); default = the files in models/.
    """
    bundle_path = os.environ.get("PDM_MODEL_BUNDLE", str(config.MODEL_BUNDLE))
    info_path = os.environ.get("PDM_MODEL_INFO", str(config.MODEL_INFO))

    STATE["bundle"] = serving.load_bundle(bundle_path)
    STATE["info"] = json.loads(Path(info_path).read_text())
    yield
    STATE.clear()


app = FastAPI(title="MetroPT-3 air leak detection", version="0.1.0", lifespan=lifespan)


# ---------- request and response shapes ----------

class MinuteReading(BaseModel):
    """One minute of 1-minute-averaged sensor data."""
    timestamp: datetime
    COMP: float
    Motor_current: float
    Reservoirs: float
    Oil_temperature: float


class ScoreRequest(BaseModel):
    readings: list[MinuteReading] = Field(min_length=1)

class FeatureContribution(BaseModel):
    feature: str
    share: float      # this feature's share of the score (0..1)
    value: float      # its value in this minute
    normal: float     # its average in training

class MinuteResult(BaseModel):
    timestamp: datetime
    score: float
    above_threshold: bool
    alarm: bool
    top_features: list[FeatureContribution] | None = None   # only for alarm minutes


class ScoreResponse(BaseModel):
    model: str
    threshold: float
    minutes_received: int
    minutes_scored: int
    latest_alarm: bool
    results: list[MinuteResult]


# ---------- endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "bundle" in STATE}


@app.get("/model-info")
def model_info():
    bundle = STATE["bundle"]
    return {**STATE["info"],
            "threshold": bundle["threshold"],
            "feature_columns": bundle["feature_columns"]}


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest):
    # JSON readings -> a 1-minute table with time as the index, like in the pipeline
    minute = pd.DataFrame([r.model_dump() for r in request.readings])
    minute = minute.set_index("timestamp").sort_index()
    minute = minute[~minute.index.duplicated(keep="last")]

    result = serving.score_minutes(STATE["bundle"], minute)   # the ONE scoring path

    if result.empty:
        raise HTTPException(
            status_code=422,
            detail="Not enough history to compute features. "
                   "Send at least the last 60 minutes of 1-minute readings.")

        # explanations only when there is an alarm, and only if the model supports them
    explanations = None
    if result["alarm"].any():
        try:
            explanations = serving.explain_minutes(STATE["bundle"], minute)
        except TypeError:          # e.g. an Isolation Forest bundle: score without explanations
            explanations = None

    results = [
        MinuteResult(
            timestamp=ts, score=row.score,
            above_threshold=row.above_threshold, alarm=row.alarm,
            top_features=explanations[ts] if (explanations is not None and row.alarm) else None,
        )
        for ts, row in zip(result.index, result.itertuples())
    ]
    return ScoreResponse(
        model=STATE["info"]["model"],
        threshold=STATE["bundle"]["threshold"],
        minutes_received=len(request.readings),
        minutes_scored=len(result),
        latest_alarm=bool(result["alarm"].iloc[-1]),
        results=results,
    )