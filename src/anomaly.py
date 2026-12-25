"""Univariate and multivariate anomaly detection, and how much the methods agree.

Univariate:   z-score (|z| > 3), modified z-score on the median/MAD (|z*| > 3.5, robust to the
              very outliers it is looking for), Tukey IQR fences (Q1 - 1.5 IQR, Q3 + 1.5 IQR).
Multivariate: Isolation Forest and Local Outlier Factor on several operational fields at once.
Time series:  daily volume residuals after removing the weekday profile, flagged by robust z.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler


def zscore_flags(x, threshold=3.0):
    x = pd.Series(x, dtype=float)
    z = (x - x.mean()) / x.std()
    return z.abs() > threshold


def modified_zscore_flags(x, threshold=3.5):
    x = pd.Series(x, dtype=float)
    med = x.median()
    mad = (x - med).abs().median()
    if mad == 0:
        mad = (x - med).abs().mean() * 1.2533 or 1e-9   # fall back to mean absolute deviation
    z = 0.6745 * (x - med) / mad
    return z.abs() > threshold


def iqr_flags(x, k=1.5):
    x = pd.Series(x, dtype=float)
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)


def univariate_report(df, cols, log=False):
    rows, flags = [], {}
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        x = np.log1p(x.clip(lower=0)) if log else x
        f = {"zscore": zscore_flags(x), "modified_z": modified_zscore_flags(x), "iqr": iqr_flags(x)}
        flags[c] = f
        row = {"feature": c, "n": len(x)}
        for name, s in f.items():
            row[f"{name}_count"] = int(s.sum())
            row[f"{name}_%"] = round(100 * s.mean(), 2)
        rows.append(row)
    return pd.DataFrame(rows).set_index("feature"), flags


def multivariate_flags(df, cols, contamination=0.01, seed=42):
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    Xs = RobustScaler().fit_transform(np.log1p(X.clip(lower=0)))
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed, n_jobs=1).fit(Xs)
    lof = LocalOutlierFactor(n_neighbors=35, contamination=contamination)
    out = pd.DataFrame(index=df.index)
    out["iforest_score"] = -iso.score_samples(Xs)            # higher = more anomalous
    out["iforest_flag"] = iso.predict(Xs) == -1
    out["lof_flag"] = lof.fit_predict(Xs) == -1
    out["lof_score"] = -lof.negative_outlier_factor_
    return out


def jaccard(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def agreement_matrix(flag_dict):
    names = list(flag_dict)
    m = pd.DataFrame(index=names, columns=names, dtype=float)
    for i in names:
        for j in names:
            m.loc[i, j] = jaccard(flag_dict[i], flag_dict[j])
    return m.round(3)


def daily_volume_anomalies(daily, threshold=3.5):
    """Remove the weekday profile, then flag days whose residual has |robust z| > threshold."""
    daily = daily.astype(float)
    weekday_median = daily.groupby(daily.index.dayofweek).transform("median")
    resid = daily - weekday_median
    flags = modified_zscore_flags(resid, threshold)
    return pd.DataFrame({"tickets": daily, "expected_weekday_median": weekday_median,
                         "residual": resid, "anomaly": flags.values})
