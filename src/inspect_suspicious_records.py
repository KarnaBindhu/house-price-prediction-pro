import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

locations = ["kadtal", "kadthal", "sadasivpet", "sadashivpet"]

for location in locations:
    subset = df[df["location_clean"] == location].copy()

    print("\n" + "=" * 65)
    print("LOCATION:", location)
    print("TOTAL RECORDS:", len(subset))

    if subset.empty:
        continue

    subset["price_per_area"] = subset["price"] / subset["area"]

    print(
        subset[
            ["area", "bhk", "property_type", "price",
             "price_per_area"]
        ].sort_values("price").to_string(index=False)
    )

