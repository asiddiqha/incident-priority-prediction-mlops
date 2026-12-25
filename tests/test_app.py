"""CI tests: API contract, feature engineering correctness (no leakage), and statistics helpers."""
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app as app_module
from src.anomaly import iqr_flags, modified_zscore_flags
from src.evaluate import choose_threshold
from src.features import FrequencyEncoder, IntakeTimeFeatures, RecentLoadFeatures
from src.monitoring import population_stability_index

client = TestClient(app_module.app)
TICKET = {"CI_Name": "SUB000456", "CI_Cat": "application", "CI_Subcat": "Server Based Application",
          "WBS": "WBS000073", "Category": "incident", "Open_Time": "20-03-2014 09:15"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_single_ticket():
    r = client.post("/predict", json=TICKET)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["high_priority_probability"] <= 1.0
    assert isinstance(body["flag_for_review"], bool)
    assert body["risk_band"] in {"low", "elevated", "high"}


def test_predict_accepts_iso_time_and_unseen_ci():
    t = dict(TICKET, CI_Name="NEVER_SEEN_CI", Open_Time="2014-03-20T09:15:00")
    assert client.post("/predict", json=t).status_code == 200


def test_predict_rejects_bad_payload():
    assert client.post("/predict", json={"CI_Name": "X"}).status_code == 422
    assert client.post("/predict", json=dict(TICKET, Open_Time="not a date")).status_code == 422


def test_batch_and_forecast():
    r = client.post("/predict/batch", json={"tickets": [TICKET, TICKET]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2
    f = client.get("/forecast")
    assert f.status_code == 200 and len(f.json()["forecast"]) == 4


def test_frequency_encoder_unseen_is_zero():
    enc = FrequencyEncoder().fit(pd.DataFrame({"CI_Name": ["a", "a", "b"]}))
    out = enc.transform(pd.DataFrame({"CI_Name": ["a", "z"]}))
    assert out[0, 0] == 2 and out[1, 0] == 0


def test_recent_load_counts_only_strictly_earlier_tickets():
    hist = pd.DataFrame({"CI_Name": ["c1", "c1", "c1"],
                         "Open_Time": ["01-01-2014 08:00", "01-01-2014 09:00", "03-01-2014 09:00"]})
    rl = RecentLoadFeatures(history=hist).fit(hist)
    out = rl.transform(pd.DataFrame({"CI_Name": ["c1"], "Open_Time": ["01-01-2014 09:00"]}))
    assert out[0, 0] == 1          # the 08:00 ticket, not itself
    assert out[0, 1] == 1


def test_time_features_cyclical():
    out = IntakeTimeFeatures().transform(pd.DataFrame({"Open_Time": ["06-01-2014 00:00"]}))
    names = list(IntakeTimeFeatures().get_feature_names_out())
    assert out[0, names.index("hour_cos")] == 1.0 and out[0, names.index("is_weekend")] == 0.0


def test_threshold_meets_recall_target():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(950), np.ones(50)].astype(int)
    p = np.clip(y * 0.4 + rng.random(1000) * 0.6, 0, 1)
    thr, _ = choose_threshold(y, p, 0.8)
    assert ((p >= thr) & (y == 1)).sum() / y.sum() >= 0.8


def test_outlier_rules_and_psi():
    x = pd.Series(list(np.random.default_rng(1).normal(0, 1, 500)) + [25.0])
    assert iqr_flags(x).iloc[-1] and modified_zscore_flags(x).iloc[-1]
    assert population_stability_index(np.arange(1000), np.arange(1000)) < 0.01
