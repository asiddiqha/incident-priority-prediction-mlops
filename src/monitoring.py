"""Drift monitoring: prediction PSI, per-feature PSI / chi-square, and an Evidently report.

Reference = a sample of the training tickets. Current = a production batch.
Features are compared in the engineered space the model actually sees, plus the raw
categorical inputs, so both "what came in" and "what the model received" are checked.
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats

import config as cfg

warnings.filterwarnings("ignore")


def population_stability_index(reference, current, bins=10):
    ref = np.asarray(reference, dtype=float); cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if not len(ref) or not len(cur):
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        lo, hi = float(ref.min()), float(ref.max())
        edges = np.linspace(lo - 0.5, hi + 0.5, 3) if lo == hi else np.linspace(lo, hi, 3)
    edges[0], edges[-1] = -np.inf, np.inf
    rh, _ = np.histogram(ref, bins=edges); ch, _ = np.histogram(cur, bins=edges)
    rp, cp = np.maximum(rh / len(ref), 1e-6), np.maximum(ch / len(cur), 1e-6)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def categorical_drift(ref, cur, col, top=25):
    levels = ref[col].astype(str).value_counts().index[:top]
    r = ref[col].astype(str).where(ref[col].astype(str).isin(levels), "other").value_counts()
    c = cur[col].astype(str).where(cur[col].astype(str).isin(levels), "other").value_counts()
    table = pd.concat([r, c], axis=1).fillna(0)
    chi2, p, _, _ = stats.chi2_contingency(table.values + 0.5)
    rp, cp = table.iloc[:, 0] / table.iloc[:, 0].sum(), table.iloc[:, 1] / table.iloc[:, 1].sum()
    psi = float(np.sum((np.maximum(cp, 1e-6) - np.maximum(rp, 1e-6)) * np.log(np.maximum(cp, 1e-6) / np.maximum(rp, 1e-6))))
    return {"feature": col, "type": "categorical", "psi": round(psi, 4), "chi2_p": float(p)}


def _evidently(reference, current):
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        result = Report([DataDriftPreset()]).run(reference_data=reference, current_data=current)
        result.save_html(str(cfg.ARTIFACT_DIR / "drift_report.html"))
        summary = result.dict() if hasattr(result, "dict") else json.loads(result.json())
        for item in summary.get("metrics", []):
            if "DriftedColumnsCount" in item.get("metric_name", ""):
                v = item.get("value", {})
                return int(v.get("count", 0)), float(v.get("share", 0.0))
    except Exception as exc:   # Evidently is optional for the decision; PSI tests are the source of truth
        print("Evidently report skipped:", exc)
    return None, None


# Calendar position always differs between a one-month batch and a multi-month reference, so
# these are reported but do not count towards the drift decision.
CALENDAR_FEATURES = {"open_month", "open_day", "is_month_end"}


def refresh_ticket_history(model, history):
    """Point the recent-load features at the live ticket history (in production: the ITSM database)."""
    from src.features import RecentLoadFeatures
    pre = model.named_steps["preprocessor"]
    for name, trans, cols in pre.transformers_:
        steps = getattr(trans, "steps", [])
        for _, step in steps:
            if isinstance(step, RecentLoadFeatures):
                step.history = history
                step.fit(None)
    return model


def run_monitoring(batch_file="current_batch.csv"):
    from src.synthetic import load_extended
    ref = pd.read_csv(cfg.ARTIFACT_DIR / "reference_sample.csv")
    cur = pd.read_csv(cfg.ARTIFACT_DIR / batch_file)
    model = joblib.load(cfg.ARTIFACT_DIR / "best_model.pkl")
    model = refresh_ticket_history(model, load_extended()[["CI_Name", "Open_Time"]])
    cols = cfg.RAW_INPUT_COLS
    ref_score, cur_score = model.predict_proba(ref[cols])[:, 1], model.predict_proba(cur[cols])[:, 1]
    pre = model.named_steps["preprocessor"]
    ref_feat, cur_feat = pre.transform(ref[cols]), pre.transform(cur[cols])

    rows = []
    for c in ref_feat.columns:
        if ref_feat[c].nunique() > 2:   # numeric engineered features
            ks = stats.ks_2samp(ref_feat[c], cur_feat[c])
            rows.append({"feature": c, "type": "numeric", "psi": round(population_stability_index(ref_feat[c], cur_feat[c]), 4),
                         "ks_p": float(ks.pvalue)})
    for c in cfg.LOW_CARD_CATEGORICAL:
        rows.append(categorical_drift(ref, cur, c))
    feat = pd.DataFrame(rows)
    feat["calendar"] = feat["feature"].isin(CALENDAR_FEATURES)
    feat["drifted"] = (feat["psi"] > 0.20) & ~feat["calendar"]
    feat.to_csv(cfg.ARTIFACT_DIR / "feature_drift.csv", index=False)
    ev_count, ev_share = _evidently(ref_feat, cur_feat)

    summary = {"batch": batch_file, "prediction_psi": round(population_stability_index(ref_score, cur_score), 4),
               "mean_score_reference": round(float(ref_score.mean()), 4),
               "mean_score_current": round(float(cur_score.mean()), 4),
               "flag_rate_reference": round(float((ref_score >= _threshold()).mean()), 4),
               "flag_rate_current": round(float((cur_score >= _threshold()).mean()), 4),
               "features_checked": int((~feat["calendar"]).sum()), "features_drifted": int(feat["drifted"].sum()),
               "share_drifted": round(float(feat.loc[~feat["calendar"], "drifted"].mean()), 4),
               "top_drifted": feat[~feat["calendar"]].sort_values("psi", ascending=False).head(5)[["feature", "psi"]].to_dict("records"),
               "evidently_drifted_columns": ev_count, "evidently_share": ev_share,
               "reference_rows": len(ref), "current_rows": len(cur),
               "interpretation": "PSI < 0.10 stable, 0.10-0.20 moderate, > 0.20 significant shift."}
    (cfg.ARTIFACT_DIR / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _threshold():
    p = cfg.ARTIFACT_DIR / "metrics.json"
    return json.loads(p.read_text())["decision_threshold"] if p.exists() else 0.5


if __name__ == "__main__":
    print(json.dumps(run_monitoring(), indent=2))
