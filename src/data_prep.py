"""Load, validate and clean the ITSM incidents; build the target, splits and preprocessor."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

import config as cfg
from src.features import (CICombination, FrequencyEncoder, IntakeTimeFeatures, NamedTargetEncoder,
                          RecentLoadFeatures)


def load_raw(path=cfg.RAW_CSV):
    return pd.read_csv(path, low_memory=False)


def validate(df):
    """Fail fast on schema problems before anything is trained."""
    required = set(cfg.RAW_INPUT_COLS) | {"Priority", "Impact", "Urgency"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    ts = pd.to_datetime(df["Open_Time"], format=cfg.DATE_FORMAT, errors="coerce")
    if ts.isna().mean() > 0.01:
        raise ValueError("More than 1% of Open_Time values are unparseable")
    return True


def clean(df):
    """Same cleaning decisions as the exploration notebook, made reusable."""
    validate(df)
    out = df.copy()
    out["Priority"] = pd.to_numeric(out["Priority"], errors="coerce")
    # Impact == 'NS' rows are exactly the 1,380 never-triaged tickets: no label to learn from.
    out = out.dropna(subset=["Priority"]).copy()
    out["Urgency"] = pd.to_numeric(out["Urgency"].replace("5 - Very Low", "5"), errors="coerce")
    out["Impact"] = pd.to_numeric(out["Impact"], errors="coerce")
    out["Open_Time_ts"] = pd.to_datetime(out["Open_Time"], format=cfg.DATE_FORMAT, errors="coerce")
    for col in cfg.LOW_CARD_CATEGORICAL + cfg.HIGH_CARD_CATEGORICAL:
        out[col] = out[col].fillna("Unknown").astype(str)
    out[cfg.TARGET] = out["Priority"].isin([1, 2]).astype(int)
    return out.reset_index(drop=True)


def get_labelled():
    return clean(load_raw())


def get_splits(df=None):
    """Stratified 60/20/20 split on the real labelled tickets.

    Train is used for fitting and cross-validated tuning, validation for model
    selection and the decision threshold, and test exactly once at the end.
    """
    df = get_labelled() if df is None else df
    X, y = df[cfg.RAW_INPUT_COLS], df[cfg.TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=cfg.TEST_SIZE, stratify=y, random_state=cfg.RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=cfg.VAL_SIZE, stratify=y_tmp, random_state=cfg.RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_temporal_split(df=None, test_share=0.20):
    """Chronological split: train on older tickets, test on the newest ones.

    Used as a robustness check, because in production the model always scores
    tickets that arrive after its training data.
    """
    df = get_labelled() if df is None else df
    df = df.sort_values("Open_Time_ts")
    cut = int(len(df) * (1 - test_share))
    tr, te = df.iloc[:cut], df.iloc[cut:]
    return (tr[cfg.RAW_INPUT_COLS], te[cfg.RAW_INPUT_COLS], tr[cfg.TARGET], te[cfg.TARGET],
            te["Open_Time_ts"].min())


def ticket_history(raw=None):
    """Open timestamps of every real ticket (labelled or not) per CI, for the recent-load features."""
    raw = load_raw() if raw is None else raw
    return raw[["CI_Name", "Open_Time"]].copy()


def build_preprocessor(feature_set="engineered", scale=False, history=None):
    """Raw ticket fields in, model-ready matrix out.

    feature_set="baseline"   the internship notebook's features: hour/weekday/month,
                             one-hot CI_Cat/CI_Subcat/Category, frequency-encoded CI_Name/WBS.
    feature_set="engineered" baseline + extended calendar/cyclical features, CI hierarchy combo,
                             rare-category grouping, out-of-fold target encoding and recent-load counts.
    """
    num_tail = [("scale", StandardScaler())] if scale else []
    extended = feature_set == "engineered"
    rare = 20 if extended else 5
    onehot = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                       ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist" if extended else "ignore",
                                                min_frequency=rare, sparse_output=False))])
    blocks = [
        ("time", Pipeline([("extract", IntakeTimeFeatures(extended=extended)),
                           ("impute", SimpleImputer(strategy="median"))] + num_tail), ["Open_Time"]),
        ("freq", Pipeline([("encode", FrequencyEncoder())] + num_tail), cfg.HIGH_CARD_CATEGORICAL),
        ("onehot", onehot, cfg.LOW_CARD_CATEGORICAL),
    ]
    if extended:
        blocks += [
            ("ci_combo", Pipeline([("combine", CICombination()),
                                   ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                            min_frequency=rare, sparse_output=False))]),
             ["CI_Cat", "CI_Subcat"]),
            ("target_enc", Pipeline([("encode", NamedTargetEncoder(target_type="binary", smooth="auto", cv=5,
                                                               random_state=cfg.RANDOM_STATE))] + num_tail),
             ["CI_Name", "WBS", "CI_Subcat"]),
            ("recent_load", Pipeline([("count", RecentLoadFeatures(history=history if history is not None
                                                                   else ticket_history()))] + num_tail),
             ["CI_Name", "Open_Time"]),
        ]
    return ColumnTransformer(blocks, verbose_feature_names_out=False).set_output(transform="pandas")


def weekly_volume(df=None, start=cfg.FORECAST_START):
    """Weekly count of opened tickets in the stable, fully-adopted period (all tickets, labelled or not)."""
    raw = load_raw() if df is None else df
    ts = pd.to_datetime(raw["Open_Time"], format=cfg.DATE_FORMAT, errors="coerce")
    daily = ts[ts >= start].dt.floor("D").value_counts().sort_index()
    weekly = daily.resample("W").sum()
    last_full_week_end = ts.max().normalize()
    if weekly.index[-1] > last_full_week_end:   # drop the trailing partial week
        weekly = weekly.iloc[:-1]
    weekly.name = "tickets"
    return weekly


def daily_volume(df=None, start=cfg.FORECAST_START):
    raw = load_raw() if df is None else df
    ts = pd.to_datetime(raw["Open_Time"], format=cfg.DATE_FORMAT, errors="coerce")
    daily = ts[ts >= start].dt.floor("D").value_counts().sort_index()
    daily = daily.asfreq("D", fill_value=0)
    daily.name = "tickets"
    return daily
