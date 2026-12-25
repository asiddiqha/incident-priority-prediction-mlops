"""Build a 'current' production batch for monitoring from the synthetic continuation.

Two batches are produced so the retraining logic can be shown both ways:
  current_batch_stable.csv  a recent synthetic month as it was generated (mild, organic change)
  current_batch.csv         the last synthetic quarter with an injected incident pattern shift:
                            a storage/network outage period (more night-time tickets on a few CIs),
                            which is the kind of change that should trigger a model review.
"""
import numpy as np
import pandas as pd

import config as cfg
from src.synthetic import SYN_CSV, generate


def _load_synthetic():
    if not SYN_CSV.exists():
        generate()
    syn = pd.read_csv(SYN_CSV, low_memory=False)
    syn["_ts"] = pd.to_datetime(syn["Open_Time"], format=cfg.DATE_FORMAT)
    return syn


def build(seed=cfg.RANDOM_STATE, n_rows=3000):
    rng = np.random.default_rng(seed)
    syn = _load_synthetic()
    stable = syn[syn["_ts"] >= syn["_ts"].max() - pd.Timedelta(days=30)].sample(n_rows, random_state=seed)

    shifted = syn[syn["_ts"] >= syn["_ts"].max() - pd.Timedelta(days=90)].sample(n_rows, random_state=seed + 1).copy()
    outage = rng.random(len(shifted)) < 0.35
    hot_cis = shifted.loc[shifted["CI_Cat"].isin(["storage", "networkcomponents"]), "CI_Name"].unique()[:8]
    if len(hot_cis):
        shifted.loc[outage, "CI_Name"] = rng.choice(hot_cis, outage.sum())
        shifted.loc[outage, "CI_Cat"] = "storage"
        shifted.loc[outage, "CI_Subcat"] = "SAN"
    night = outage & (rng.random(len(shifted)) < 0.6)
    ts = shifted["_ts"].copy()
    ts[night] = ts[night].dt.normalize() + pd.to_timedelta(rng.integers(19 * 60, 23 * 60 + 59, night.sum()), unit="m")
    shifted["Open_Time"] = ts.dt.strftime(cfg.DATE_FORMAT)

    cols = cfg.RAW_INPUT_COLS + ["Priority"]
    stable[cols].to_csv(cfg.ARTIFACT_DIR / "current_batch_stable.csv", index=False)
    shifted[cols].to_csv(cfg.ARTIFACT_DIR / "current_batch.csv", index=False)
    return {"stable_rows": len(stable), "shifted_rows": len(shifted), "outage_share": float(outage.mean())}


if __name__ == "__main__":
    print(build())
