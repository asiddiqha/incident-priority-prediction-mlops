"""Train candidates, track in MLflow, choose by validation PR-AUC, set the threshold, test once, register.

Candidates (all full sklearn Pipelines: raw ticket fields -> features -> model):
  logreg_baseline             internship features, scaled, class-balanced logistic regression
  lightgbm_baseline           internship features + LightGBM defaults (reproduces the notebook)
  logreg_engineered           engineered features, scaled logistic regression
  random_forest_engineered    engineered features, balanced random forest
  lightgbm_engineered         engineered features, LightGBM defaults
  lightgbm_tuned              engineered features, Optuna-tuned LightGBM
  xgboost_tuned               engineered features, Optuna-tuned XGBoost
  lightgbm_tuned_selected     tuned LightGBM on the consensus-selected feature subset

Selection: validation PR-AUC. Decision threshold: chosen on validation (max precision with
recall >= MIN_RECALL). Test split: used once, with bootstrap CIs and a McNemar test against
the internship baseline. A chronological split checks the model still works on newer tickets.
"""
import json

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, recall_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config as cfg
from src import data_prep as dp
from src import stats_analysis as sa
from src.evaluate import choose_threshold, compute_metrics, confusion
from src.features import ColumnSubset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LGBM_DEFAULTS = dict(n_estimators=200, random_state=cfg.RANDOM_STATE, n_jobs=2, verbose=-1)


def _load_tuned():
    path = cfg.ARTIFACT_DIR / "best_params.json"
    if path.exists():
        p = json.loads(path.read_text())
        return p["lightgbm"]["best_params"], p["xgboost"]["best_params"]
    return (dict(n_estimators=400, learning_rate=0.05, num_leaves=31),
            dict(n_estimators=400, learning_rate=0.05, max_depth=6))


def _selected_features():
    path = cfg.ARTIFACT_DIR / "feature_selection" / "summary.json"
    if path.exists():
        s = json.loads(path.read_text())
        if s["selected_count"] < s["n_engineered_features"]:
            return s["selected_features"]
    return None


def build_candidates(spw, history):
    lgb_p, xgb_p = _load_tuned()
    pre = lambda fs="engineered", scale=False: dp.build_preprocessor(fs, scale=scale, history=history)  # noqa: E731
    cands = {
        "logreg_baseline": Pipeline([("preprocessor", pre("baseline", True)),
                                     ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000))]),
        "lightgbm_baseline": Pipeline([("preprocessor", pre("baseline")),
                                       ("classifier", LGBMClassifier(scale_pos_weight=spw, **LGBM_DEFAULTS))]),
        "logreg_engineered": Pipeline([("preprocessor", pre("engineered", True)),
                                       ("classifier", LogisticRegression(class_weight="balanced", max_iter=3000))]),
        "random_forest_engineered": Pipeline([("preprocessor", pre()),
                                              ("classifier", RandomForestClassifier(
                                                  n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                                  random_state=cfg.RANDOM_STATE, n_jobs=2))]),
        "lightgbm_engineered": Pipeline([("preprocessor", pre()),
                                         ("classifier", LGBMClassifier(scale_pos_weight=spw, **LGBM_DEFAULTS))]),
        "lightgbm_tuned": Pipeline([("preprocessor", pre()),
                                    ("classifier", LGBMClassifier(scale_pos_weight=spw, random_state=cfg.RANDOM_STATE,
                                                                  n_jobs=2, verbose=-1, **lgb_p))]),
        "xgboost_tuned": Pipeline([("preprocessor", pre()),
                                   ("classifier", XGBClassifier(scale_pos_weight=spw, random_state=cfg.RANDOM_STATE,
                                                                n_jobs=2, tree_method="hist", eval_metric="aucpr",
                                                                **xgb_p))]),
    }
    selected = _selected_features()
    if selected:
        cands["lightgbm_tuned_selected"] = Pipeline([
            ("preprocessor", pre()), ("select", ColumnSubset(selected)),
            ("classifier", LGBMClassifier(scale_pos_weight=spw, random_state=cfg.RANDOM_STATE, n_jobs=2,
                                          verbose=-1, **lgb_p))])
    return cands, lgb_p, xgb_p, selected


def _pr_figure(y_true, prob, title):
    p, r, _ = precision_recall_curve(y_true, prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(r, p)
    ax.axhline(np.mean(y_true), ls="--", c="grey", label="base rate")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title); ax.legend()
    fig.tight_layout()
    return fig


def train_and_log():
    X_train, X_val, X_test, y_train, y_val, y_test = dp.get_splits()
    history = dp.ticket_history()
    spw = (len(y_train) - y_train.sum()) / y_train.sum()
    cands, lgb_p, xgb_p, selected = build_candidates(spw, history)

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT)
    results = {}
    for name, model in cands.items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(X_train, y_train)
            val_prob = model.predict_proba(X_val)[:, 1]
            val = compute_metrics(y_val, val_prob)
            params = {"model": name, "feature_set": "baseline" if "baseline" in name else "engineered",
                      "train_rows": len(X_train), "scale_pos_weight": round(spw, 3),
                      "n_selected_features": len(selected) if name.endswith("selected") else "all"}
            if "lightgbm_tuned" in name:
                params.update({f"lgbm_{k}": v for k, v in lgb_p.items()})
            if name == "xgboost_tuned":
                params.update({f"xgb_{k}": v for k, v in xgb_p.items()})
            mlflow.log_params(params)
            mlflow.log_metrics({f"val_{k}": v for k, v in val.items()})
            mlflow.log_metric("val_brier", float(brier_score_loss(y_val, val_prob)))
            fig = _pr_figure(y_val, val_prob, f"{name}: validation PR curve")
            mlflow.log_figure(fig, "pr_curve_validation.png"); plt.close(fig)
            info = mlflow.sklearn.log_model(model, name="model", input_example=X_train.head(3))
            results[name] = {"model": model, "val": val, "val_prob": val_prob,
                             "run_id": run.info.run_id, "model_uri": info.model_uri}
        print(f"{name:28s} val PR-AUC {val['pr_auc']:.4f}  ROC-AUC {val['roc_auc']:.4f}")

    comparison = pd.DataFrame([{"model": n, **r["val"]} for n, r in results.items()]) \
        .sort_values("pr_auc", ascending=False).reset_index(drop=True)
    best_name = comparison.iloc[0]["model"]
    best = results[best_name]

    # ---- threshold policy on validation only
    threshold, policy = choose_threshold(y_val, best["val_prob"], cfg.MIN_RECALL)
    val_at_thr = compute_metrics(y_val, best["val_prob"], threshold)
    frac_pos, mean_pred = calibration_curve(y_val, best["val_prob"], n_bins=10, strategy="quantile")

    # ---- test, once
    test_prob = best["model"].predict_proba(X_test)[:, 1]
    test = compute_metrics(y_test, test_prob, threshold)
    test_cm = confusion(y_test, test_prob, threshold)
    pr_auc_ci = sa.bootstrap_ci(average_precision_score, y_test, test_prob, n_boot=1000)
    recall_ci = sa.bootstrap_ci(lambda yt, p: recall_score(yt, (p >= threshold).astype(int)),
                                y_test, test_prob, n_boot=1000)
    base = results["lightgbm_baseline"]
    base_thr, _ = choose_threshold(y_val, base["val_prob"], cfg.MIN_RECALL)
    base_test_prob = base["model"].predict_proba(X_test)[:, 1]
    base_test = compute_metrics(y_test, base_test_prob, base_thr)
    mcn = sa.mcnemar_test(y_test, (test_prob >= threshold).astype(int), (base_test_prob >= base_thr).astype(int))

    # ---- temporal robustness (same configuration, chronological split)
    Xtr_t, Xte_t, ytr_t, yte_t, cut_date = dp.get_temporal_split()
    temporal_model = clone(cands[best_name]).fit(Xtr_t, ytr_t)
    t_prob = temporal_model.predict_proba(Xte_t)[:, 1]
    temporal = compute_metrics(yte_t, t_prob, threshold)
    temporal["test_period_starts"] = str(cut_date.date())

    # ---- registry with promotion gate on validation PR-AUC
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
        mlflow.log_metrics({"test_pr_auc_ci_low": pr_auc_ci[1], "test_pr_auc_ci_high": pr_auc_ci[2],
                            "decision_threshold": threshold, "temporal_pr_auc": temporal["pr_auc"]})
        fig = _pr_figure(y_test, test_prob, f"{best_name}: test PR curve")
        mlflow.log_figure(fig, "pr_curve_test.png"); plt.close(fig)
        mlflow.set_tag("selected_for_registry", "true")
    model_version = mlflow.register_model(best["model_uri"], cfg.REGISTERED_MODEL)
    client = MlflowClient()
    promoted, previous = True, None
    try:
        current = client.get_model_version_by_alias(cfg.REGISTERED_MODEL, "production")
        previous = current.version
        promoted = not (best["val"]["pr_auc"] < float(current.tags.get("val_pr_auc", "nan")))
    except Exception:
        pass
    if promoted:
        client.set_registered_model_alias(cfg.REGISTERED_MODEL, "production", model_version.version)
    client.update_model_version(
        cfg.REGISTERED_MODEL, model_version.version,
        description=(f"{best_name} selected by validation PR-AUC {best['val']['pr_auc']:.4f}; threshold "
                     f"{threshold:.3f} ({policy}); test PR-AUC {test['pr_auc']:.4f}, recall {test['recall']:.3f}."))
    for k, v in {"model_type": best_name, "val_pr_auc": best["val"]["pr_auc"], "test_pr_auc": test["pr_auc"],
                 "test_recall": test["recall"], "decision_threshold": round(threshold, 4),
                 "promoted_to_production": promoted, "previous_production_version": previous,
                 "source_run_id": best["run_id"]}.items():
        client.set_model_version_tag(cfg.REGISTERED_MODEL, model_version.version, k, str(v))

    # ---- artifacts the API, monitoring, tests and notebooks use
    if promoted:
        joblib.dump(best["model"], cfg.ARTIFACT_DIR / "best_model.pkl", compress=3)
    (cfg.ARTIFACT_DIR / "input_columns.json").write_text(json.dumps(cfg.RAW_INPUT_COLS, indent=2))
    comparison.to_csv(cfg.ARTIFACT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame({"y_true": y_test.values, "prob_selected": test_prob, "prob_baseline": base_test_prob}) \
        .to_csv(cfg.ARTIFACT_DIR / "test_predictions.csv", index=False)
    X_train.sample(min(3000, len(X_train)), random_state=cfg.RANDOM_STATE) \
        .to_csv(cfg.ARTIFACT_DIR / "reference_sample.csv", index=False)
    metrics = {
        "selected_model": best_name, "selection_metric": "validation PR-AUC",
        "decision_threshold": round(threshold, 4), "threshold_policy": policy,
        "validation": best["val"], "validation_at_threshold": val_at_thr,
        "validation_brier": round(float(brier_score_loss(y_val, best["val_prob"])), 5),
        "calibration_curve": {"mean_predicted": mean_pred.round(4).tolist(), "fraction_positive": frac_pos.round(4).tolist()},
        "test": test, "test_confusion": test_cm,
        "test_pr_auc_95ci": [round(pr_auc_ci[1], 4), round(pr_auc_ci[2], 4)],
        "test_recall_95ci": [round(recall_ci[1], 4), round(recall_ci[2], 4)],
        "baseline_internship_test": base_test, "mcnemar_vs_baseline": mcn,
        "temporal_check": temporal,
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "positive_rate": round(float(y_train.mean()), 5),
        "registry_model": cfg.REGISTERED_MODEL, "registered_version": str(model_version.version),
        "promoted_to_production": promoted,
        "production_alias_version": str(model_version.version if promoted else previous),
    }
    (cfg.ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return best_name, test


if __name__ == "__main__":
    print(train_and_log())
