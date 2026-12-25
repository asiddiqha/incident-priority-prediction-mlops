"""Hyperparameter tuning with Optuna, cross-validated on the training split only.

Each candidate configuration is scored by mean PR-AUC over stratified K folds, so the
validation and test splits never influence the search. Every trial is logged to MLflow
as a nested run under one parent run per model family.
"""
import json

import mlflow
import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config as cfg
from src import data_prep as dp

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _lgbm(params, scale_pos_weight):
    return LGBMClassifier(objective="binary", scale_pos_weight=scale_pos_weight,
                          random_state=cfg.RANDOM_STATE, n_jobs=2, verbose=-1, **params)


def _xgb(params, scale_pos_weight):
    return XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=cfg.RANDOM_STATE,
                         n_jobs=2, tree_method="hist", eval_metric="aucpr", **params)


SEARCH_SPACES = {
    "lightgbm": lambda t: dict(
        n_estimators=t.suggest_int("n_estimators", 150, 700, step=50),
        learning_rate=t.suggest_float("learning_rate", 0.01, 0.15, log=True),
        num_leaves=t.suggest_int("num_leaves", 8, 96, log=True),
        min_child_samples=t.suggest_int("min_child_samples", 10, 120, log=True),
        subsample=t.suggest_float("subsample", 0.6, 1.0),
        subsample_freq=1,
        colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
    ),
    "xgboost": lambda t: dict(
        n_estimators=t.suggest_int("n_estimators", 150, 700, step=50),
        learning_rate=t.suggest_float("learning_rate", 0.01, 0.15, log=True),
        max_depth=t.suggest_int("max_depth", 3, 9),
        min_child_weight=t.suggest_float("min_child_weight", 1.0, 20.0, log=True),
        subsample=t.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
    ),
}
BUILDERS = {"lightgbm": _lgbm, "xgboost": _xgb}


def tune(family, X_train, y_train, n_trials=None, history=None):
    n_trials = n_trials or cfg.TUNING_TRIALS[family]
    pos = int(y_train.sum())
    spw = (len(y_train) - pos) / max(pos, 1)
    cv = StratifiedKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_STATE)

    def objective(trial):
        params = SEARCH_SPACES[family](trial)
        pipe = Pipeline([("preprocessor", dp.build_preprocessor("engineered", history=history)),
                         ("classifier", BUILDERS[family](params, spw))])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=cfg.TUNING_METRIC, n_jobs=1)
        with mlflow.start_run(run_name=f"{family}_trial_{trial.number:03d}", nested=True):
            mlflow.log_params({**params, "trial": trial.number})
            mlflow.log_metrics({"cv_pr_auc_mean": float(scores.mean()), "cv_pr_auc_std": float(scores.std())})
        trial.set_user_attr("cv_std", float(scores.std()))
        return float(scores.mean())

    sampler = optuna.samplers.TPESampler(seed=cfg.RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=f"{family}_tuning")
    with mlflow.start_run(run_name=f"{family}_optuna_search"):
        mlflow.log_params({"family": family, "n_trials": n_trials, "cv_folds": cfg.CV_FOLDS,
                           "metric": cfg.TUNING_METRIC, "sampler": "TPE"})
        study.optimize(objective, n_trials=n_trials)
        best = dict(study.best_params)
        if family == "lightgbm":
            best["subsample_freq"] = 1
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_cv_pr_auc", study.best_value)
        history = [{"trial": t.number, "cv_pr_auc": t.value, **t.params} for t in study.trials]
        mlflow.log_dict({"trials": history}, f"{family}_trials.json")
    return best, float(study.best_value), float(study.best_trial.user_attrs["cv_std"]), history


def run_all():
    X_train, X_val, X_test, y_train, y_val, y_test = dp.get_splits()
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT)
    out, hist = {}, dp.ticket_history()
    for family in ("lightgbm", "xgboost"):
        best, score, std, history = tune(family, X_train, y_train, history=hist)
        out[family] = {"best_params": best, "cv_pr_auc": round(score, 4), "cv_std": round(std, 4),
                       "n_trials": len(history)}
        print(f"{family}: best CV PR-AUC {score:.4f} (+/- {std:.4f})")
    (cfg.ARTIFACT_DIR / "best_params.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_all()
