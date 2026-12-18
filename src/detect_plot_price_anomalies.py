import pandas as pd
import numpy as np

df = pd.read_json("data/raw/price.json")

df["location_clean"] = df["location"].str.strip().str.lower()

plots = df[
    df["bedrooms"] == "Residential Plot"
].copy()

plots["price_per_area"] = plots["price"] / plots["area"]

# Calculate median price per area for each location and area
group_stats = plots.groupby(
    ["location_clean", "area"]
)["price_per_area"].transform("median")

plots["group_median"] = group_stats

# Calculate how many times a record differs from its group median
plots["anomaly_ratio"] = (
    plots["price_per_area"] / plots["group_median"]
)

# Select groups with at least 3 records
group_counts = plots.groupby(
    ["location_clean", "area"]
)["price"].transform("count")

# Flag records that differ by more than 3 times
anomalies = plots[
    (group_counts >= 3) &
    (
        (plots["anomaly_ratio"] >= 3) |
        (plots["anomaly_ratio"] <= 1/3)
    )
].copy()

anomalies = anomalies.sort_values(
    "anomaly_ratio",
    ascending=False
)

print("\nSUSPICIOUS PLOT PRICE RECORDS")

print(
    anomalies[
        [
            "index",
            "location",
            "area",
            "price",
            "price_per_area",
            "group_median",
            "anomaly_ratio"
        ]
    ].round(4).to_string(index=False)
)

print("\nSUMMARY")
print("Total plot records:", len(plots))
print("Suspicious records:", len(anomalies))
print(
    "Percentage:",
    round(len(anomalies) / len(plots) * 100, 2),
    "%"
)

# Save investigation results separately
anomalies.to_csv(
    "data/processed/suspicious_plot_records.csv",
    index=False
)

print("\nSaved to data/processed/suspicious_plot_records.csv")
