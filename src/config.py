from pathlib import Path

import pandas as pd
import yaml

DATA = Path(__file__).resolve().parent.parent / "data"

# ---------------- Split settings ----------------
# 
TEST_YEARS = [2022]                 
VAL_YEARS = [2019, 2020, 2021]   
GAP_DAYS = 7            

#---------------- Data ----------------
df_historical_price = pd.read_csv(DATA / "kernel/Historical_day_ahead_price_2015_2025.csv", parse_dates=["date"])
df_historical_inflow = pd.read_csv(DATA / "kernel/Historical_inflow_1958_2025.csv", parse_dates=["date"])
df_historical_volume = pd.read_csv(DATA / "kernel/Historical_volume_2015_2024.csv", parse_dates=["date"])
df_water_value = pd.read_csv(DATA / "kernel/Synthetic_water_value_2015_2024.csv", parse_dates=["date"])
df_min_volume = pd.read_csv(DATA / "extended/Constraint_min_volume.csv", parse_dates=["date"])
df_min_flow = pd.read_csv(DATA / "extended/Constraint_min_flow.csv", parse_dates=["date"])
topology = yaml.safe_load((DATA / "extended/Tokke_Vinje_topology.yaml").read_text())

# ---------------- Cases ----------------
df_uc = pd.read_csv(DATA / "kernel/Unit_commitment_decisions.csv")   
df_uc["starttime"] = pd.to_datetime(df_uc["starttime"], utc=True)

df_prediction_mapping = pd.read_csv(DATA / "prediction_mapping.csv")        
df_prediction_mapping["starttime"] = pd.to_datetime(df_prediction_mapping["starttime"], utc=True)

df_sample_submission = pd.read_csv(DATA / "sample_submission.csv")


