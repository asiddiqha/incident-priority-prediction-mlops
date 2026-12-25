"""FastAPI service: high-priority ticket triage + weekly volume forecast.

Endpoints
  GET  /health        liveness and whether the model is loaded
  GET  /model-info    selected model, threshold, validation/test metrics, registry version
  POST /predict       score one raw ticket (fields known at intake); returns probability, flag,
                      risk band and the top feature contributions behind the score
  POST /predict/batch score up to 1,000 tickets
  GET  /forecast      next 4 weeks of ticket volume with 80% intervals
Every prediction is appended to artifacts/predictions.log for monitoring.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
INPUT_COLS = ["CI_Name", "CI_Cat", "CI_Subcat", "WBS", "Category", "Open_Time"]
app = FastAPI(title="Incident Priority Prediction", version="1.0",
              description="Flags tickets likely to become Priority 1/2 using only fields known at intake.")
_state = {"model": None, "metrics": None}
_lock = Lock()


class Ticket(BaseModel):
    CI_Name: str = Field(..., examples=["SUB000456"])
    CI_Cat: Optional[str] = Field(None, examples=["application"])
    CI_Subcat: Optional[str] = Field(None, examples=["Server Based Application"])
    WBS: Optional[str] = Field(None, examples=["WBS000073"])
    Category: Optional[str] = Field("incident", examples=["incident"])
    Open_Time: str = Field(..., description="'dd-mm-YYYY HH:MM' or ISO 8601", examples=["20-03-2014 09:15"])


class Batch(BaseModel):
    tickets: List[Ticket] = Field(..., min_length=1, max_length=1000)


def _load():
    if _state["model"] is None:
        with _lock:
            model_path, metrics_path = ARTIFACTS / "best_model.pkl", ARTIFACTS / "metrics.json"
            if model_path.exists() and metrics_path.exists():
                _state["model"] = joblib.load(model_path)
                _state["metrics"] = json.loads(metrics_path.read_text())
    return _state["model"], _state["metrics"]


def _band(p, thr):
    if p >= max(thr * 3, 0.5):
        return "high"
    if p >= thr:
        return "elevated"
    return "low"


def _contributions(model, frame, top=5):
    """Per-feature contributions (LightGBM/XGBoost native SHAP values) for the first row."""
    try:
        pre = model.named_steps["preprocessor"]
        X = pre.transform(frame)
        if "select" in model.named_steps:
            X = model.named_steps["select"].transform(X)
        clf = model.named_steps["classifier"]
        if clf.__class__.__name__ == "LGBMClassifier":
            contrib = clf.predict(X, pred_contrib=True)[0][:-1]
        elif clf.__class__.__name__ == "XGBClassifier":
            import xgboost as xgb
            contrib = clf.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
        else:
            return []
        order = np.argsort(-np.abs(contrib))[:top]
        return [{"feature": X.columns[i], "value": float(X.iloc[0, i]), "contribution_log_odds": round(float(contrib[i]), 4)}
                for i in order]
    except Exception:
        return []


def _log(rows):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS / "predictions.log").open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _score(tickets: List[Ticket], explain=False):
    model, metrics = _load()
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifacts not available; run training first")
    frame = pd.DataFrame([t.model_dump() for t in tickets])[INPUT_COLS]
    if pd.to_datetime(frame["Open_Time"], format="%d-%m-%Y %H:%M", errors="coerce").isna().any() and \
            pd.to_datetime(frame["Open_Time"], errors="coerce").isna().any():
        raise HTTPException(status_code=422, detail="Open_Time must be 'dd-mm-YYYY HH:MM' or ISO 8601")
    thr = float(metrics["decision_threshold"])
    probs = model.predict_proba(frame)[:, 1]
    now = datetime.now(timezone.utc).isoformat()
    out = []
    for t, p in zip(tickets, probs):
        out.append({"high_priority_probability": round(float(p), 4), "flag_for_review": bool(p >= thr),
                    "risk_band": _band(float(p), thr), "threshold": thr})
    if explain:
        out[0]["top_factors"] = _contributions(model, frame.iloc[[0]])
    _log([{"timestamp": now, **t.model_dump(), **{k: v for k, v in o.items() if k != "top_factors"}}
          for t, o in zip(tickets, out)])
    return out


@app.get("/health")
def health():
    model, _ = _load()
    return {"status": "ok" if model is not None else "model_unavailable", "model_loaded": model is not None}


@app.get("/model-info")
def model_info():
    _, metrics = _load()
    if metrics is None:
        raise HTTPException(status_code=503, detail="Model artifacts not available")
    keys = ["selected_model", "decision_threshold", "threshold_policy", "validation", "test",
            "test_pr_auc_95ci", "test_confusion", "temporal_check", "registered_version", "production_alias_version"]
    return {k: metrics.get(k) for k in keys}


@app.post("/predict")
def predict(ticket: Ticket):
    return _score([ticket], explain=True)[0]


@app.post("/predict/batch")
def predict_batch(batch: Batch):
    return {"predictions": _score(batch.tickets)}


@app.get("/forecast")
def forecast():
    path = ARTIFACTS / "forecast.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="Forecast not available; run src.forecast")
    f = json.loads(path.read_text())
    return {k: f[k] for k in ("selected_model", "selection", "forecast", "interval_method")} | \
        {"recent_history": f["history"][-12:]}
