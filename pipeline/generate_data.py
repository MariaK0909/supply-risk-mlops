
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
N_SAMPLES = 2000
HORIZON = 14

ROOT = Path(__file__).resolve().parents[1]


def generate_data():
    rng = np.random.default_rng(SEED)

    records = []

    for i in range(N_SAMPLES):

        # Generate planning inputs
        daily_demand = int(rng.integers(50, 301))

        stock = int(
            daily_demand * rng.uniform(2, 22)
        )

        inbound_qty = int(
            daily_demand * rng.uniform(0, 15)
        )

        lead_time_days = int(rng.integers(1, 22))

        safety_stock = daily_demand * 3

        # Simulate actual demand and supply
        actual_lead_time = max(
            1,
            lead_time_days + int(rng.integers(-1, 3))
        )

        inventory = stock
        stockout_risk = 0

        for day in range(1, HORIZON + 1):

            if day == actual_lead_time:
                inventory += inbound_qty

            actual_demand = max(
                0,
                int(rng.normal(
                    daily_demand,
                    daily_demand * 0.15
                ))
            )

            if actual_demand > inventory:
                stockout_risk = 1

            inventory = max(
                0,
                inventory - actual_demand
            )

        records.append({
            "sku_id": f"SKU_{i + 1:04d}",
            "stock": stock,
            "daily_demand": daily_demand,
            "inbound_qty": inbound_qty,
            "lead_time_days": lead_time_days,
            "safety_stock": safety_stock,
            "stockout_risk": stockout_risk
        })

    df = pd.DataFrame(records)

    output_path = ROOT / "data" / "train_v1.csv"

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_path, index=False)

    print("Dataset generated successfully")
    print(f"Dataset shape: {df.shape}")
    print(f"Saved to: {output_path}")

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nTarget distribution:")
    print(df["stockout_risk"].value_counts())

    print("\nTarget distribution (%):")
    print(
        df["stockout_risk"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )


if __name__ == "__main__":
    generate_data()
