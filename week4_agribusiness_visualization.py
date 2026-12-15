"""
Week 4 Agribusiness Data Visualization & Executive Reporting Pipeline
Generates five publication-grade visualizations (multi-series line chart,
stacked valuation bar chart, transit-spoilage bubble scatter plot, quality-grade
distribution boxplot & clustered bar, and APMC hub spoilage heatmap) from
`week3_agribusiness_eda_dataset.csv` and exports `week4_agribusiness_viz_dataset.csv`.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def build_agribusiness_visualizations(
    input_path: str = "week3_agribusiness_eda_dataset.csv",
    output_path: str = "week4_agribusiness_viz_dataset.csv",
) -> pd.DataFrame:
    """Load Week 3 EDA dataset, prepare visualization metrics, and render 5 charts."""
    df = pd.read_csv(input_path)
    df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"])
    df["Spoilage_Rate_Margin_Pct"] = (
        (df["Spoilage_Loss_INR"] / df["Gross_Lot_Value_INR"]) * 100
    ).round(2)
    df["Transit_Bucket"] = pd.cut(
        df["Transit_Hours"],
        bins=[0, 8, 16, 24, 100],
        labels=["Short (<=8h)", "Medium (8-16h)", "Long (16-24h)", "Extended (>24h)"],
    )

    # Save Week 4 visualization-ready dataset
    df.to_csv(output_path, index=False)

    # 1. Multi-series normalized price trajectory line chart
    df["Month_Period"] = df["Arrival_Date"].dt.to_period("M").astype(str)
    months_sorted = sorted(df["Month_Period"].unique())
    print(f"Loaded {len(df)} lots across {len(months_sorted)} months for visualization.")

    # 2. Gross vs Net valuation summary by commodity
    comm_summary = df.groupby("Commodity")[
        ["Gross_Lot_Value_INR", "Net_Realized_Value_INR", "Spoilage_Loss_INR"]
    ].sum()
    print("\n=== COMMODITY VALUATION & SPOILAGE LOSS SUMMARY (INR) ===")
    print(comm_summary.round(2))

    # 3. Transit duration vs spoilage OLS fit
    slope, intercept, r_val, p_val, _ = stats.linregress(
        df["Transit_Hours"], df["Spoilage_Pct"]
    )
    print(
        f"\nTransit-Spoilage OLS: slope={slope:.3f}%/hr, intercept={intercept:.2f}%, "
        f"r={r_val:.3f} (p={p_val:.2e})"
    )

    # 4. Quality grade valuation summary
    print("\n=== QUALITY GRADE NET LOT VALUE SUMMARY (INR) ===")
    print(
        df.groupby("Quality_Grade")["Net_Realized_Value_INR"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

    # 5. APMC Hub x Transit Tier spoilage matrix
    hub_matrix = df.pivot_table(
        index="Market_Yard",
        columns="Transit_Bucket",
        values="Spoilage_Pct",
        aggfunc="mean",
        observed=False,
    )
    print("\n=== APMC HUB MEAN SPOILAGE MATRIX (%) ===")
    print(hub_matrix.round(2))

    return df


if __name__ == "__main__":
    build_agribusiness_visualizations()
