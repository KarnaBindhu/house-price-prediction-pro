import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

plots = df[
    df["property_type"] == "Residential Plot"
].copy()

groups = plots.groupby(
    ["location_clean", "area"]
)["price"].agg(
    Records="count",
    Unique_Prices="nunique",
    Minimum="min",
    Maximum="max"
).reset_index()

groups["Price_Range"] = groups["Maximum"] - groups["Minimum"]

top_groups = groups[
    (groups["Records"] >= 3) &
    (groups["Unique_Prices"] > 1)
].nlargest(5, "Price_Range")

print("\nTOP 5 EXTREME PLOT GROUPS")

for _, row in top_groups.iterrows():

    location = row["location_clean"]
    area = row["area"]

    print("\n" + "=" * 60)
    print("LOCATION:", location)
    print("AREA:", area)
    print("PRICE RANGE:", round(row["Price_Range"], 2))

    records = plots[
        (plots["location_clean"] == location) &
        (plots["area"] == area)
    ]

    print(
        records[
            ["area", "location_clean", "price"]
        ].sort_values("price").to_string(index=False)
    )
