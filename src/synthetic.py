"""Generate synthetic ITSM tickets that continue the real data for two more years.

Why: the real data has only 26 stable weeks (Oct 2013 to Mar 2014), which is too short
for seasonal forecasting models or for a realistic drift / retraining simulation.

How (everything is learned from the real stable period, then extended):
  * Daily volume = level x weekday profile x yearly seasonality x holiday effect x trend,
    with negative-binomial noise whose dispersion is estimated from the real days,
    plus rare outage spikes.
  * Each synthetic ticket copies the joint attributes (CI, category, WBS, Impact, Urgency,
    Priority, closure fields) of a randomly drawn real ticket, so the relationships between
    columns stay realistic. Open_Time gets a real-looking hour/minute; the other timestamps
    keep the original ticket's durations.
  * Gradual evolution so monitoring has something to find: new configuration items appear
    over time and application-related tickets slowly grow as a share.

Output: data/synthetic/itsm_incidents_synthetic.csv.gz (same columns as the real CSV).
"""
import numpy as np
import pandas as pd

import config as cfg
from src import data_prep as dp

SYN_DIR = cfg.DATA_DIR / "synthetic"
SYN_CSV = SYN_DIR / "itsm_incidents_synthetic.csv.gz"
SYN_START = "2014-03-31"   # first Monday after the real data ends
SYN_WEEKS = 104
TIME_COLS = ["Reopen_Time", "Resolved_Time", "Close_Time"]


def _holiday_factor(dates):
    f = np.ones(len(dates))
    md = dates.strftime("%m-%d")
    xmas = ((dates.month == 12) & (dates.day >= 24)) | ((dates.month == 1) & (dates.day <= 2))
    f[xmas] = 0.55   # real 2013-14 holiday weeks ran at roughly half volume
    f[np.isin(md, ["05-01", "04-27", "05-05"])] = 0.4          # spring public holidays
    summer = dates.month.isin([7, 8])
    f[summer] *= 0.90                                           # holiday season dip
    return f


def _estimate_dispersion(daily, dow_profile, level):
    weekdays = daily[daily.index.dayofweek < 5]
    mu = level * dow_profile[weekdays.index.dayofweek]
    resid_var = np.var(weekdays.values - mu)
    excess = max(resid_var - mu.mean(), 1.0)
    return float(mu.mean() ** 2 / excess)   # NB "r": var = mu + mu^2 / r


def simulate_daily(real_daily, seed=cfg.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    clean = real_daily[(real_daily.index < "2013-12-20") | (real_daily.index > "2014-01-06")]
    overall = clean.mean()
    dow_profile = (clean.groupby(clean.index.dayofweek).mean() / overall).reindex(range(7)).values
    # Anchor the continuation to the most recent 8 weeks so there is no jump at the seam.
    level = clean[clean.index >= clean.index.max() - pd.Timedelta(days=55)].mean()
    r = _estimate_dispersion(clean, dow_profile, level)

    dates = pd.date_range(SYN_START, periods=SYN_WEEKS * 7, freq="D")
    t_years = (dates - dates[0]).days / 365.25
    trend = 1 + 0.04 * t_years                                   # ~4% growth per year
    yearly = 1 + 0.07 * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365.25)
    month_end = np.where(dates.day >= 26, 1.06, 1.0)             # month-end change freeze / reporting load
    mu = level * dow_profile[dates.dayofweek] * trend * yearly * month_end * _holiday_factor(dates)
    spikes = rng.random(len(dates)) < 0.015                      # rare major-outage days
    mu = np.where(spikes & (dates.dayofweek < 5), mu * rng.uniform(1.4, 1.9, len(dates)), mu)
    p = r / (r + mu)
    counts = rng.negative_binomial(r, p)
    return pd.Series(counts, index=dates, name="tickets"), {"level": float(level), "nb_r": r,
                                                           "dow_profile": dow_profile.round(4).tolist()}


def simulate_tickets(raw, daily_counts, seed=cfg.RANDOM_STATE):
    rng = np.random.default_rng(seed + 1)
    ts = pd.to_datetime(raw["Open_Time"], format=cfg.DATE_FORMAT, errors="coerce")
    pool = raw[ts >= cfg.FORECAST_START].copy()
    pool_open = ts[ts >= cfg.FORECAST_START]
    durations = {c: pd.to_datetime(pool[c], format=cfg.DATE_FORMAT, errors="coerce") - pool_open
                 for c in TIME_COLS}
    minutes_of_day = (pool_open.dt.hour * 60 + pool_open.dt.minute).values
    is_app = pool["CI_Cat"].isin(["application", "subapplication"]).values

    n_total = int(daily_counts.sum())
    day_index = np.repeat(np.arange(len(daily_counts)), daily_counts.values)
    progress = day_index / len(daily_counts)                     # 0 -> 1 over the two years

    # Gradual mix shift: application tickets drawn with weight rising from 1.0 to 1.35.
    weights = np.where(is_app, 1.0, 1.0)
    picks = np.empty(n_total, dtype=int)
    for q in range(4):                                           # four half-year blocks
        mask = (progress >= q / 4) & (progress < (q + 1) / 4)
        w = np.where(is_app, 1.0 + 0.12 * q, 1.0)
        picks[mask] = rng.choice(len(pool), size=mask.sum(), p=w / w.sum())

    syn = pool.iloc[picks].reset_index(drop=True)
    dates = daily_counts.index[day_index]
    mins = rng.choice(minutes_of_day, size=n_total)
    open_ts = pd.to_datetime(dates) + pd.to_timedelta(mins, unit="m")
    syn["Open_Time"] = open_ts.strftime(cfg.DATE_FORMAT)
    for c in TIME_COLS:
        shifted = open_ts + durations[c].iloc[picks].values
        syn[c] = pd.Series(shifted).dt.strftime(cfg.DATE_FORMAT).where(pd.notna(shifted), None)

    # New configuration items appear over time (CMDB growth): up to ~8% of tickets by the end.
    new_ci = rng.random(n_total) < 0.08 * progress
    syn.loc[new_ci, "CI_Name"] = ["NEW" + str(i).zfill(6) for i in rng.integers(0, 600, new_ci.sum())]

    start_id = int(raw["Incident_ID"].str[2:].astype(int).max()) + 1
    syn["Incident_ID"] = ["IM" + str(start_id + i).zfill(7) for i in range(n_total)]
    return syn.sort_values("Open_Time", key=lambda s: pd.to_datetime(s, format=cfg.DATE_FORMAT)).reset_index(drop=True)


def generate(seed=cfg.RANDOM_STATE):
    raw = dp.load_raw()
    daily, params = simulate_daily(dp.daily_volume(raw), seed)
    syn = simulate_tickets(raw, daily, seed)
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    syn.to_csv(SYN_CSV, index=False)
    return {"rows": len(syn), "start": str(daily.index.min().date()),
            "end": str(daily.index.max().date()), **params}


def load_extended():
    """Real tickets followed by the synthetic continuation (generated on first use)."""
    if not SYN_CSV.exists():
        generate()
    return pd.concat([dp.load_raw(), pd.read_csv(SYN_CSV, low_memory=False)], ignore_index=True)


if __name__ == "__main__":
    print(generate())
