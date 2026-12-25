"""Feature engineering as scikit-learn transformers, so every step lives inside the fitted pipeline.

Why transformers instead of notebook cells:
  * anything learned from data (frequency maps, target encodings, rare-category groups)
    is fitted on the training rows only, so validation/test never leak into features;
  * the API accepts a raw ticket and scores it with exactly the training transformations.

Feature families (all available at the moment a ticket is opened):
  1. Time        hour, weekday, month, day, weekend, business hours, shift, month-end,
                 cyclical sin/cos encodings of hour and weekday
  2. CI context  CI category, subcategory, their combination, ticket category
  3. Identity    frequency encoding of CI_Name and WBS (how often this CI/WBS is ticketed)
  4. Risk prior  out-of-fold target encoding of CI_Name / WBS / CI_Subcat (sklearn TargetEncoder,
                 internal cross-fitting so a row never sees its own label)
  5. Recent load tickets raised on the same CI in the previous 24h and 7 days, and on the whole
                 service desk in the previous hour; computed from open timestamps only (no labels),
                 strictly before the ticket's own open time.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import TargetEncoder

DATE_FORMAT = "%d-%m-%Y %H:%M"


def parse_open_time(values, date_format=DATE_FORMAT):
    s = pd.Series(values).reset_index(drop=True)
    parsed = pd.to_datetime(s, format=date_format, errors="coerce")
    retry = parsed.isna() & s.notna()
    if retry.any():   # API callers may send ISO timestamps
        parsed[retry] = pd.to_datetime(s[retry], errors="coerce")
    return parsed


class IntakeTimeFeatures(BaseEstimator, TransformerMixin):
    """Calendar and cyclical features from Open_Time."""

    def __init__(self, column="Open_Time", extended=True):
        self.column = column
        self.extended = extended

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        ts = parse_open_time(X[self.column].values)
        out = pd.DataFrame(index=range(len(X)))
        out["open_hour"] = ts.dt.hour
        out["open_dayofweek"] = ts.dt.dayofweek
        out["open_month"] = ts.dt.month
        if self.extended:
            hour = ts.dt.hour + ts.dt.minute / 60
            out["open_day"] = ts.dt.day
            out["is_weekend"] = (ts.dt.dayofweek >= 5).astype(float)
            out["is_business_hours"] = ((hour >= 8) & (hour < 17) & (ts.dt.dayofweek < 5)).astype(float)
            out["is_month_end"] = (ts.dt.day >= 26).astype(float)
            out["shift_night"] = ((hour < 7) | (hour >= 19)).astype(float)
            out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
            out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
            out["dow_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
            out["dow_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)
        return out.astype(float).values

    def get_feature_names_out(self, input_features=None):
        base = ["open_hour", "open_dayofweek", "open_month"]
        ext = ["open_day", "is_weekend", "is_business_hours", "is_month_end", "shift_night",
               "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
        return np.array(base + (ext if self.extended else []))


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace a high-cardinality ID by its training-set frequency (unseen IDs -> 0)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = [str(c) for c in X.columns]
        self.maps_ = {c: X[c].astype(str).value_counts().to_dict() for c in X.columns}
        self.keys_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.keys_)
        cols = [X[c].astype(str).map(self.maps_[c]).fillna(0).astype(float).values for c in self.keys_]
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.columns_])


class CICombination(BaseEstimator, TransformerMixin):
    """CI_Cat | CI_Subcat as one categorical (the hierarchy carries more signal than either alone)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        combo = X.iloc[:, 0].astype(str) + "|" + X.iloc[:, 1].astype(str)
        return combo.to_frame("ci_cat_subcat").values

    def get_feature_names_out(self, input_features=None):
        return np.array(["ci_cat_subcat"])


class RecentLoadFeatures(BaseEstimator, TransformerMixin):
    """Count earlier tickets on the same CI (24h, 7d) and on the whole desk (1h), before Open_Time.

    `history` is a DataFrame of (CI_Name, Open_Time) for every known ticket, labelled or not.
    Only open timestamps are used, never labels or outcomes, and a ticket is never counted in
    its own window (strictly earlier timestamps), so the feature is available at intake.
    In production the history would be read from the ITSM database at scoring time; here a
    snapshot is stored inside the fitted pipeline.
    """

    def __init__(self, history=None):
        self.history = history

    def fit(self, X, y=None):
        hist = self.history if self.history is not None else pd.DataFrame(X)[["CI_Name", "Open_Time"]]
        if hist is None:
            raise ValueError("RecentLoadFeatures needs a ticket history")
        ts = parse_open_time(hist["Open_Time"].values)
        h = pd.DataFrame({"ci": hist["CI_Name"].astype(str).values, "t": ts.values}).dropna()
        self.ci_times_ = {ci: np.sort(g["t"].values.astype("datetime64[m]").astype(np.int64))
                          for ci, g in h.groupby("ci")}
        self.all_times_ = np.sort(h["t"].values.astype("datetime64[m]").astype(np.int64))
        self.history = None          # keep the pickled pipeline small
        return self

    @staticmethod
    def _count_before(times, t, window_min):
        return np.searchsorted(times, t, side="left") - np.searchsorted(times, t - window_min, side="left")

    def transform(self, X):
        X = pd.DataFrame(X)
        t = parse_open_time(X["Open_Time"].values).values.astype("datetime64[m]").astype(np.int64)
        ci = X["CI_Name"].astype(str).values
        out = np.zeros((len(X), 3))
        empty = np.array([], dtype=np.int64)
        for i in range(len(X)):
            times = self.ci_times_.get(ci[i], empty)
            out[i, 0] = self._count_before(times, t[i], 24 * 60)
            out[i, 1] = self._count_before(times, t[i], 7 * 24 * 60)
        out[:, 2] = (np.searchsorted(self.all_times_, t, side="left")
                     - np.searchsorted(self.all_times_, t - 60, side="left"))
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(["ci_tickets_prev_24h", "ci_tickets_prev_7d", "desk_tickets_prev_1h"])


class NamedTargetEncoder(TargetEncoder):
    """sklearn TargetEncoder (out-of-fold during fit) with readable output names."""

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_target_enc" for c in super().get_feature_names_out(input_features)])


class ColumnSubset(BaseEstimator, TransformerMixin):
    """Keep a named subset of engineered features (used for the feature-selection ablation)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X if self.columns is None else X[list(self.columns)]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns if self.columns is not None else input_features)
