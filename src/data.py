"""Raw data loading and per-case tensors. No work happens at import time.

A case starts at 00:00 UTC on day d and covers 168 hours. For every case we collect
    P      (168,)       hourly day-ahead price, resampled to hourly
    INF    (168, 18)    hourly inflow per reservoir/river (INFLOW_COLS order)
    VOL    (8, 17)      storage at the start of day d, d+1, ..., d+7 (RES order)
    WV     (8, 17)      water value at the start of day d, ..., d+7 (RES order)
    MINF   (168, 6)     minimum flow constraints
    MINV   (168, 3)     minimum volume constraints
VOL[0] and WV[0] are the start state, WV[7] is the end-of-horizon water value.
VOL[1:] is realised storage inside the week ("future volume", flagged uses_future_volume).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

UNITS = ["Hogga_G1", "Tokke_G1", "Tokke_G2", "Tokke_G3", "Tokke_G4", "Lio_G1", "Byrte_G1",
         "Vinje_G1", "Vinje_G2", "Vinje_G3", "Haukeli_G1", "Songa_G1", "Kjela_G1", "Vesle Kjela_G1"]
H = 168
RES = ["Kjelavatn", "Staavatn", "Langesae", "Foersvatn", "Venemo", "Botnedalsvatn", "Bitdalsvatn",
       "Vaamarvatn", "Langeidvatn", "Totak", "Songavatn", "Vinjevatn", "Bandak", "Bordalsvatn",
       "Byrtevatn", "Hyljelihyl", "Vatjern"]
INFLOW_COLS = RES + ["r_Vest_Vassdraget"]
MINF_COLS = ["b_Kjelavatn", "b_Hyljelihyl", "b_Vinjevatn", "b_Byrtevatn", "b_Bandak", "r_Vest_Vassdraget"]
MINV_COLS = ["Totak", "Byrtevatn", "Staavatn"]

# plant -> (intake reservoir, outlet reservoir or None), from Tokke_Vinje_topology.yaml
INTAKE = {"Hogga": "Bandak", "Tokke": "Vinjevatn", "Lio": "Byrtevatn", "Byrte": "Botnedalsvatn",
          "Vinje": "Vaamarvatn", "Haukeli": "Vatjern", "Songa": "Songavatn", "Kjela": "Foersvatn",
          "Vesle Kjela": "Kjelavatn"}
# Lio discharges into the river r_Vest_Vassdraget, which flows into Bandak; Hogga goes to the sea.
OUTLET = {"Hogga": None, "Tokke": "Bandak", "Lio": "Bandak", "Byrte": "Byrtevatn", "Vinje": "Vinjevatn",
          "Haukeli": "Vinjevatn", "Songa": "Totak", "Kjela": "Hyljelihyl", "Vesle Kjela": "Foersvatn"}


def plant_of(unit):
    return unit.rsplit("_", 1)[0]


def load_raw(data_dir):
    d = Path(data_dir)

    def rd(p):
        df = pd.read_csv(d / p)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return df.set_index("date")

    raw = {
        "price": rd("kernel/Historical_day_ahead_price_2015_2025.csv").iloc[:, 0].resample("h").mean(),
        "inflow": rd("kernel/Historical_inflow_1958_2025.csv").loc["2014-12-01":],
        "volume": rd("kernel/Historical_volume_2015_2024.csv"),
        "wv": rd("kernel/Synthetic_water_value_2015_2024.csv"),
        "min_flow": rd("extended/Constraint_min_flow.csv"),
        "min_vol": rd("extended/Constraint_min_volume.csv"),
        "topology": yaml.safe_load((d / "extended/Tokke_Vinje_topology.yaml").read_text()),
    }
    uc = pd.read_csv(d / "kernel/Unit_commitment_decisions.csv")
    uc["starttime"] = pd.to_datetime(uc["starttime"], utc=True)
    test = pd.read_csv(d / "prediction_mapping.csv")
    test["starttime"] = pd.to_datetime(test["starttime"], utc=True)
    raw["train_cases"] = uc[["Run No", "starttime"]].reset_index(drop=True)
    label_cols = [c for c in uc.columns if c.startswith("result_committed_")]
    raw["label_cols"] = label_cols
    raw["Y"] = uc[label_cols].to_numpy(np.int8).reshape(len(uc), len(UNITS), H)
    raw["test_cases"] = test[["Run No", "starttime"]].reset_index(drop=True)
    raw["sample_cols"] = list(pd.read_csv(d / "sample_submission.csv", nrows=1).columns)
    assert raw["sample_cols"][1:] == label_cols
    return raw


def _hourly(series_or_df, starts):
    st = pd.DatetimeIndex(starts)
    idx = st.repeat(H) + pd.to_timedelta(np.tile(np.arange(H), len(st)), unit="h")
    return series_or_df.reindex(idx).to_numpy()


def _daily(df, starts, ndays=8):
    st = pd.DatetimeIndex(starts)
    idx = st.repeat(ndays) + pd.to_timedelta(np.tile(np.arange(ndays), len(st)), unit="D")
    return df.reindex(idx).to_numpy()


def case_tensors(raw, starts):
    """starts: Series of tz-aware UTC case start times. Returns dict of float32 arrays."""
    starts = pd.Series(pd.DatetimeIndex(starts)).reset_index(drop=True)
    n = len(starts)
    t = {
        "P": _hourly(raw["price"], starts).reshape(n, H),
        "INF": _hourly(raw["inflow"][INFLOW_COLS], starts).reshape(n, H, len(INFLOW_COLS)),
        "VOL": _daily(raw["volume"][RES], starts).reshape(n, 8, len(RES)),
        "WV": _daily(raw["wv"][RES], starts).reshape(n, 8, len(RES)),
        "MINF": _hourly(raw["min_flow"][MINF_COLS], starts).reshape(n, H, len(MINF_COLS)),
        "MINV": _hourly(raw["min_vol"][MINV_COLS], starts).reshape(n, H, len(MINV_COLS)),
    }
    # price of the 24 hours before the case start (past data; missing before 2015-01-01 -> NaN)
    t["PPREV"] = _hourly(raw["price"], starts - pd.Timedelta(hours=24)).reshape(n, H)[:, :24]
    for k, v in t.items():
        if k != "PPREV":
            assert not np.isnan(v).any(), f"missing values in {k}"
        t[k] = v.astype(np.float32)
    t["start"] = starts
    return t
