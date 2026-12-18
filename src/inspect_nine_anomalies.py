import pandas as pd

raw = pd.read_json("data/raw/price.json")

anomalies = pd.read_csv(
    "data/processed/suspicious_plot_records.csv"
)

print("\nDETAILED ANOMALY INVESTIGATION")

for _, row in anomalies.iterrows():

    location = row["location"]
    area = row["area"]

    print("\n" + "=" * 60)
    print("LOCATION:", location)
    print("AREA:", area)
    print("SUSPICIOUS INDEX:", row["index"])

    nearby = raw[
        (raw["location"].str.lower() == location.lower()) &
        (raw["area"] == area)
    ]

    print(
        nearby[
            ["index", "bedrooms", "location", "area", "price"]
        ].sort_values("price").to_string(index=False)
    )

    print("\nSame location and area records:", len(nearby))
    print("Unique prices:", nearby["price"].nunique())
