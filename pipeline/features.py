
import pandas as pd


BASE_FEATURES = [
    "stock",
    "daily_demand",
    "inbound_qty",
    "lead_time_days",
    "safety_stock"
]

TARGET = "stockout_risk"

FEATURE_VERSION = "v2"


def add_features(df):
    df = df.copy()

    df["days_of_coverage"] = (
        df["stock"] / df["daily_demand"]
    )

    df["coverage_gap"] = (
        df["days_of_coverage"]
        - (df["lead_time_days"] - 1)
    )

    inbound_within_horizon = df["inbound_qty"].where(
        df["lead_time_days"] <= 14,
        0
    )

    df["projected_stock_14d"] = (
        df["stock"]
        + inbound_within_horizon
        - 14 * df["daily_demand"]
    )

    df["inbound_coverage"] = (
        df["inbound_qty"] / df["daily_demand"]
    )

    return df
