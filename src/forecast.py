"""Weekly incident-volume forecasting: diagnostics, eight models, rolling-origin backtest, MLflow.

Data: the real stable period (Oct 2013 to Mar 2014, 26 weeks) continued by the synthetic
two-year extension (see src/synthetic.py), giving 130 weekly points, enough for yearly
seasonality. The real-only 26-week holdout from the internship notebook is reproduced too.

Diagnostics: STL decomposition, ADF and KPSS stationarity tests, ACF/PACF, Ljung-Box on residuals.
Models: naive, seasonal naive, 4-week moving average, linear trend, Holt (damped trend),
Holt-Winters (additive yearly season), SARIMAX with Fourier terms and holiday dummy,
and LightGBM on lag / calendar features (recursive multi-step).
Evaluation: rolling origin, expanding window, 4-week horizon, 8 origins -> 32 forecast points.
"""
import json
import warnings

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

import config as cfg
from src import data_prep as dp
from src.synthetic import load_extended

warnings.filterwarnings("ignore")
SEASON = 52
ORIGINS = 8


# ------------------------------------------------------------------ data
def weekly_series(extended=True):
    raw = load_extended() if extended else dp.load_raw()
    return dp.weekly_volume(raw).astype(float)


def holiday_weeks(index):
    """1 for weeks that contain 24 Dec - 2 Jan (the clear low-volume weeks in the data)."""
    out = []
    for end in index:
        days = pd.date_range(end - pd.Timedelta(days=6), end)
        out.append(int(any(((d.month == 12) and (d.day >= 24)) or ((d.month == 1) and (d.day <= 2)) for d in days)))
    return np.array(out)


def fourier(index, K=3, period=52.18):
    t = np.asarray((index - pd.Timestamp("2013-01-06")).days / 7.0)
    cols = {}
    for k in range(1, K + 1):
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * t / period)
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * t / period)
    return pd.DataFrame(cols, index=index)


def exog(index):
    X = fourier(index)
    X["holiday"] = holiday_weeks(index)
    return X


# ------------------------------------------------------------------ diagnostics
def diagnostics(y):
    stl = STL(y, period=SEASON, robust=True).fit()
    adf = adfuller(y, autolag="AIC")
    kp = kpss(y, regression="c", nlags="auto")
    d1 = y.diff().dropna()
    adf_d = adfuller(d1, autolag="AIC")
    strength_trend = max(0, 1 - np.var(stl.resid) / np.var(stl.trend + stl.resid))
    strength_season = max(0, 1 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))
    return {
        "n_weeks": len(y), "start": str(y.index.min().date()), "end": str(y.index.max().date()),
        "adf_stat": round(adf[0], 3), "adf_p": round(adf[1], 4),
        "kpss_stat": round(kp[0], 3), "kpss_p": round(kp[1], 4),
        "adf_p_after_differencing": round(adf_d[1], 4),
        "trend_strength": round(float(strength_trend), 3), "seasonal_strength": round(float(strength_season), 3),
        "acf": acf(y, nlags=26).round(3).tolist(), "pacf": pacf(y, nlags=26).round(3).tolist(),
    }, stl


# ------------------------------------------------------------------ models (fit on y, forecast h)
def m_naive(y, h):
    return np.repeat(y.iloc[-1], h)


def m_seasonal_naive(y, h):
    return y.iloc[-SEASON:-SEASON + h].values if len(y) >= SEASON else m_naive(y, h)


def m_moving_avg(y, h):
    return np.repeat(y.iloc[-4:].mean(), h)


def m_linear(y, h):
    t = np.arange(len(y))
    b, a = np.polyfit(t, y.values, 1)
    return a + b * np.arange(len(y), len(y) + h)


def m_holt(y, h):
    return ExponentialSmoothing(y, trend="add", damped_trend=True).fit().forecast(h).values


def m_holt_winters(y, h):
    if len(y) < 2 * SEASON:
        return m_holt(y, h)
    return ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                seasonal_periods=SEASON).fit().forecast(h).values


def m_sarimax(y, h):
    future = pd.date_range(y.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="W-SUN")
    res = SARIMAX(y, exog=exog(y.index), order=(1, 1, 1), trend="n",
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return res.forecast(h, exog=exog(future)).values


def _lag_frame(y):
    df = pd.DataFrame({"y": y})
    for lag in (1, 2, 3, 4, 52):
        df[f"lag{lag}"] = df["y"].shift(lag)
    df["roll4"] = df["y"].shift(1).rolling(4).mean()
    df["weekofyear"] = df.index.isocalendar().week.astype(int).values
    df["holiday"] = holiday_weeks(df.index)
    return df


def m_lgbm(y, h):
    hist = y.copy()
    preds = []
    for _ in range(h):
        nxt = hist.index[-1] + pd.Timedelta(weeks=1)
        ext = pd.concat([hist, pd.Series([np.nan], index=[nxt])])
        frame = _lag_frame(ext)
        train = frame.iloc[:-1].dropna(subset=["lag1", "lag2", "lag3", "lag4", "roll4"])
        X, Y = train.drop(columns="y"), train["y"]
        model = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=5,
                              subsample=0.9, subsample_freq=1, random_state=cfg.RANDOM_STATE, verbose=-1)
        model.fit(X, Y)
        p = float(model.predict(frame.iloc[[-1]].drop(columns="y"))[0])
        preds.append(p)
        hist = pd.concat([hist, pd.Series([p], index=[nxt])])
    return np.array(preds)


MODELS = {"naive": m_naive, "seasonal_naive": m_seasonal_naive, "moving_avg_4w": m_moving_avg,
          "linear_trend": m_linear, "holt_damped": m_holt, "holt_winters": m_holt_winters,
          "sarimax_fourier": m_sarimax, "lightgbm_lags": m_lgbm}


# ------------------------------------------------------------------ evaluation
def _metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = pred - actual
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mape": float(np.mean(np.abs(err) / np.maximum(actual, 1))),
            "smape": float(np.mean(2 * np.abs(err) / np.maximum(np.abs(actual) + np.abs(pred), 1))),
            "bias": float(np.mean(err))}


def backtest(y, h=cfg.FORECAST_HORIZON, origins=ORIGINS):
    rows, preds = [], []
    cut_points = [len(y) - h - i * h for i in range(origins)][::-1]
    for name, fn in MODELS.items():
        actual_all, pred_all = [], []
        for cut in cut_points:
            train, test = y.iloc[:cut], y.iloc[cut:cut + h]
            p = fn(train, h)
            actual_all += list(test.values)
            pred_all += list(p)
            preds += [{"model": name, "origin": str(train.index[-1].date()), "week": str(d.date()),
                       "actual": a, "forecast": float(f)} for d, a, f in zip(test.index, test.values, p)]
        rows.append({"model": name, **_metrics(actual_all, pred_all)})
    table = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    return table, pd.DataFrame(preds)


def real_only_holdout(holdout=6):
    """The internship notebook's setup: 26 real weeks, last 6 held out."""
    y = weekly_series(extended=False)
    train, test = y.iloc[:-holdout], y.iloc[-holdout:]
    rows = []
    for name in ("naive", "moving_avg_4w", "linear_trend", "holt_damped"):
        rows.append({"model": name, **_metrics(test.values, MODELS[name](train, holdout))})
    arima = ARIMA(train, order=(2, 1, 1)).fit().forecast(holdout).values
    rows.append({"model": "arima_2_1_1", **_metrics(test.values, arima)})
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def residual_check(y, model_name):
    """Ljung-Box on the in-sample residuals of the chosen statistical model (white noise?)."""
    if model_name == "sarimax_fourier":
        res = SARIMAX(y, exog=exog(y.index), order=(1, 1, 1), trend="n",
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False).resid
    elif model_name in ("holt_winters", "holt_damped"):
        res = y - (ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                        seasonal_periods=SEASON).fit().fittedvalues
                   if model_name == "holt_winters" else
                   ExponentialSmoothing(y, trend="add", damped_trend=True).fit().fittedvalues)
    else:
        res = y.diff().dropna()
    lb = acorr_ljungbox(res.iloc[1:], lags=[4, 8, 13], return_df=True)
    return {f"lag{int(k)}_p": round(float(v), 4) for k, v in lb["lb_pvalue"].items()}


def run():
    y = weekly_series(extended=True)
    diag, stl = diagnostics(y)
    table, preds = backtest(y)
    real = real_only_holdout()
    best = table.iloc[0]["model"]
    errors = preds[preds["model"] == best].eval("forecast - actual")
    lo_q, hi_q = np.quantile(errors, [0.10, 0.90])
    h = cfg.FORECAST_HORIZON
    future = pd.date_range(y.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="W-SUN")
    point = MODELS[best](y, h)
    lb = residual_check(y, best)

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_FORECAST_EXPERIMENT)
    for _, r in table.iterrows():
        with mlflow.start_run(run_name=r["model"]):
            mlflow.log_params({"model": r["model"], "horizon_weeks": h, "origins": ORIGINS,
                               "series_weeks": len(y), "data": "real Oct-2013..Mar-2014 + synthetic extension"})
            mlflow.log_metrics({k: float(r[k]) for k in ("mae", "rmse", "mape", "smape", "bias")})
            if r["model"] == best:
                mlflow.set_tag("selected", "true")
                mlflow.log_dict({"ljung_box": lb, "diagnostics": {k: v for k, v in diag.items()
                                                                  if k not in ("acf", "pacf")}}, "diagnostics.json")

    out = {"selected_model": best, "selection": "lowest backtest MAE (8 origins x 4 weeks)",
           "backtest": table.round(3).to_dict(orient="records"),
           "real_only_holdout": real.round(3).to_dict(orient="records"),
           "diagnostics": diag, "ljung_box_selected": lb,
           "history": [{"week": str(d.date()), "tickets": float(v)} for d, v in y.items()],
           "forecast": [{"week": str(d.date()), "forecast": round(float(p), 1),
                         "lower_80": round(float(p + lo_q), 1), "upper_80": round(float(p + hi_q), 1)}
                        for d, p in zip(future, point)],
           "interval_method": "empirical 10th/90th percentile of backtest errors"}
    (cfg.ARTIFACT_DIR / "forecast.json").write_text(json.dumps(out, indent=2))
    preds.to_csv(cfg.ARTIFACT_DIR / "forecast_backtest_predictions.csv", index=False)
    stl_df = pd.DataFrame({"observed": y, "trend": stl.trend, "seasonal": stl.seasonal, "resid": stl.resid})
    stl_df.to_csv(cfg.ARTIFACT_DIR / "forecast_stl.csv")
    return out


if __name__ == "__main__":
    o = run()
    print(pd.DataFrame(o["backtest"]))
    print(pd.DataFrame(o["real_only_holdout"]))
    print(o["forecast"], o["ljung_box_selected"])
