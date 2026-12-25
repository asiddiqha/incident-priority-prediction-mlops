"""Feature selection, done four ways and then tested by ablation.

All selectors run on the *training* matrix produced by the fitted engineered preprocessor
(so target encodings are out-of-fold and nothing from validation/test is seen):

  Filter     variance threshold, high-correlation pairs, chi-square, ANOVA F, mutual information
  Wrapper    RFECV (recursive feature elimination with cross-validated PR-AUC)
  Embedded   L1-regularised logistic regression (Lasso), LightGBM gain importance
  Model-agnostic  permutation importance on the validation split (drop in PR-AUC)
  Projection PCA: how many components carry the variance, and does a model on them compete?

Each method produces a rank per feature; the consensus rank is the mean rank. The ablation
then trains the same model on the top-k consensus features for several k and compares
cross-validated PR-AUC, so the final feature set is chosen by evidence, not by one method.
"""
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import (RFECV, VarianceThreshold, chi2, f_classif,
                                       mutual_info_classif)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import config as cfg
from src import data_prep as dp
from src.features import ColumnSubset

OUT_DIR = cfg.ARTIFACT_DIR / "feature_selection"


def _lgbm(spw, **kw):
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, random_state=cfg.RANDOM_STATE, n_jobs=2, verbose=-1)
    params.update(kw)
    return LGBMClassifier(scale_pos_weight=spw, **params)


def transformed_splits(history=None):
    X_train, X_val, X_test, y_train, y_val, y_test = dp.get_splits()
    pre = dp.build_preprocessor("engineered", history=history)
    Xt = pre.fit_transform(X_train, y_train)
    Xv = pre.transform(X_val)
    return pre, Xt, Xv, y_train, y_val, X_train, X_val


def filter_methods(Xt, y):
    vt = VarianceThreshold(threshold=1e-4).fit(Xt)
    low_var = list(Xt.columns[~vt.get_support()])
    corr = Xt.corr(method="spearman").abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = (upper.stack().loc[lambda s: s > 0.90].sort_values(ascending=False)
             .reset_index().rename(columns={"level_0": "feature_a", "level_1": "feature_b", 0: "spearman"}))
    Xmm = MinMaxScaler().fit_transform(Xt)
    chi_stat, chi_p = chi2(Xmm, y)
    f_stat, f_p = f_classif(Xt, y)
    mi = mutual_info_classif(Xt, y, random_state=cfg.RANDOM_STATE, n_neighbors=5)
    table = pd.DataFrame({"chi2": chi_stat, "chi2_p": chi_p, "anova_F": f_stat, "anova_p": f_p,
                          "mutual_info": mi}, index=Xt.columns)
    return table, low_var, pairs


def wrapper_rfecv(Xt, y, spw):
    est = _lgbm(spw, n_estimators=150, learning_rate=0.08)
    rfe = RFECV(est, step=4, min_features_to_select=5, scoring="average_precision", n_jobs=1,
                cv=StratifiedKFold(3, shuffle=True, random_state=cfg.RANDOM_STATE))
    rfe.fit(Xt, y)
    scores = rfe.cv_results_["mean_test_score"]
    n_feats = rfe.cv_results_["n_features"]
    return pd.Series(rfe.ranking_, index=Xt.columns, name="rfecv_rank"), int(rfe.n_features_), \
        pd.DataFrame({"n_features": n_feats, "cv_pr_auc": scores})


def embedded_lasso(Xt, y):
    Xs = StandardScaler().fit_transform(Xt)
    path = []
    for C in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5]:
        m = LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced", max_iter=2000)
        m.fit(Xs, y)
        path.append({"C": C, "non_zero": int((m.coef_ != 0).sum())})
    chosen_C = 0.02
    lasso = LogisticRegression(penalty="l1", solver="liblinear", C=chosen_C, class_weight="balanced",
                               max_iter=2000).fit(Xs, y)
    coefs = pd.Series(lasso.coef_[0], index=Xt.columns, name="lasso_coef")
    return coefs, pd.DataFrame(path), chosen_C


def embedded_tree(Xt, y, spw):
    m = _lgbm(spw, importance_type="gain").fit(Xt, y)
    return pd.Series(m.feature_importances_, index=Xt.columns, name="lgbm_gain"), m


def permutation(model, Xv, yv):
    r = permutation_importance(model, Xv, yv, scoring="average_precision", n_repeats=5,
                               random_state=cfg.RANDOM_STATE, n_jobs=1)
    return pd.DataFrame({"perm_importance": r.importances_mean, "perm_std": r.importances_std},
                        index=Xv.columns)


def pca_analysis(Xt, Xv, y, yv, spw):
    scaler = StandardScaler().fit(Xt)
    pca = PCA(random_state=cfg.RANDOM_STATE).fit(scaler.transform(Xt))
    cum = np.cumsum(pca.explained_variance_ratio_)
    n90, n95 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)
    loadings = pd.DataFrame(pca.components_[:3].T, index=Xt.columns, columns=["PC1", "PC2", "PC3"])
    cv = StratifiedKFold(5, shuffle=True, random_state=cfg.RANDOM_STATE)
    pca_pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=n95, random_state=cfg.RANDOM_STATE)),
                         ("clf", _lgbm(spw))])
    raw_pipe = Pipeline([("clf", _lgbm(spw))])
    pca_score = cross_val_score(pca_pipe, Xt, y, cv=cv, scoring="average_precision").mean()
    raw_score = cross_val_score(raw_pipe, Xt, y, cv=cv, scoring="average_precision").mean()
    return {"explained_variance_ratio": pca.explained_variance_ratio_.round(5).tolist(),
            "cumulative": cum.round(5).tolist(), "n_components_90": n90, "n_components_95": n95,
            "n_features": Xt.shape[1], "cv_pr_auc_pca95": round(float(pca_score), 4),
            "cv_pr_auc_original": round(float(raw_score), 4)}, loadings


def consensus(table):
    ranks = pd.DataFrame(index=table.index)
    ranks["chi2"] = table["chi2"].rank(ascending=False)
    ranks["anova_F"] = table["anova_F"].rank(ascending=False)
    ranks["mutual_info"] = table["mutual_info"].rank(ascending=False)
    ranks["rfecv"] = table["rfecv_rank"].rank(ascending=True)
    ranks["lasso"] = table["lasso_coef"].abs().rank(ascending=False)
    ranks["lgbm_gain"] = table["lgbm_gain"].rank(ascending=False)
    ranks["permutation"] = table["perm_importance"].rank(ascending=False)
    ranks["mean_rank"] = ranks.mean(axis=1)
    ranks["votes_top20"] = (ranks.drop(columns="mean_rank") <= 20).sum(axis=1)
    return ranks.sort_values("mean_rank")


def ablation(X_train, y_train, ordered_features, history, ks=(10, 15, 20, 30, 45, None)):
    spw = (len(y_train) - y_train.sum()) / y_train.sum()
    cv = StratifiedKFold(5, shuffle=True, random_state=cfg.RANDOM_STATE)
    rows = []
    for fs in ("baseline",):
        pipe = Pipeline([("pre", dp.build_preprocessor(fs, history=history)), ("clf", _lgbm(spw))])
        s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision")
        rows.append({"feature_set": "baseline (internship notebook)", "k": None,
                     "cv_pr_auc": s.mean(), "cv_std": s.std()})
    for k in ks:
        cols = None if k is None else list(ordered_features[:k])
        pipe = Pipeline([("pre", dp.build_preprocessor("engineered", history=history)),
                         ("select", ColumnSubset(cols)), ("clf", _lgbm(spw))])
        s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision")
        rows.append({"feature_set": "engineered, all" if k is None else f"engineered, top {k} consensus",
                     "k": k if k else len(ordered_features), "cv_pr_auc": s.mean(), "cv_std": s.std()})
    return pd.DataFrame(rows).round(4)


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    history = dp.ticket_history()
    pre, Xt, Xv, y, yv, X_train, X_val = transformed_splits(history)
    spw = (len(y) - y.sum()) / y.sum()
    table, low_var, pairs = filter_methods(Xt, y)
    rfe_rank, rfe_n, rfe_curve = wrapper_rfecv(Xt, y, spw)
    lasso, lasso_path, chosen_C = embedded_lasso(Xt, y)
    gain, tree_model = embedded_tree(Xt, y, spw)
    perm = permutation(tree_model, Xv, yv)
    table = table.join(rfe_rank).join(lasso).join(gain).join(perm)
    ranks = consensus(table)
    pca_summary, loadings = pca_analysis(Xt, Xv, y, yv, spw)
    abl = ablation(X_train, y, list(ranks.index), history)
    best_row = abl.loc[abl["cv_pr_auc"].idxmax()]
    selected = list(ranks.index) if pd.isna(best_row["k"]) or best_row["feature_set"].endswith("all") \
        else list(ranks.index[: int(best_row["k"])])

    table.to_csv(OUT_DIR / "method_scores.csv")
    ranks.to_csv(OUT_DIR / "consensus_ranks.csv")
    rfe_curve.to_csv(OUT_DIR / "rfecv_curve.csv", index=False)
    lasso_path.to_csv(OUT_DIR / "lasso_path.csv", index=False)
    pairs.to_csv(OUT_DIR / "high_correlation_pairs.csv", index=False)
    loadings.to_csv(OUT_DIR / "pca_loadings.csv")
    abl.to_csv(OUT_DIR / "ablation.csv", index=False)
    summary = {"n_engineered_features": int(Xt.shape[1]), "low_variance_features": low_var,
               "high_correlation_pairs": len(pairs), "rfecv_optimal_n": rfe_n, "lasso_C": chosen_C,
               "lasso_non_zero": int((lasso != 0).sum()), "pca": pca_summary,
               "ablation_best": best_row.to_dict(), "selected_features": selected,
               "selected_count": len(selected)}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    s = run()
    print(json.dumps({k: v for k, v in s.items() if k not in ("selected_features", "pca")}, indent=2, default=str))
