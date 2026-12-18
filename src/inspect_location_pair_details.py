import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

pairs = [
    ("meerkhanpet", "mirkhanpet"),
    ("ameenpur", "aminpur"),
    ("kadthal", "kadtal"),
    ("sadashivpet", "sadasivpet"),
]

for first, second in pairs:
    print("\n" + "=" * 65)
    print(f"COMPARISON: {first} vs {second}")

    for location in [first, second]:
        subset = df[df["location_clean"] == location]

        print(f"\nLOCATION: {location}")
        print("Total records:", len(subset))

        if subset.empty:
            continue

        print("\nProperty type distribution:")
        print(subset["property_type"].value_counts())

        print("\nMedian price and area by property type:")
        summary = subset.groupby("property_type").agg(
            Records=("price", "count"),
            Median_Price=("price", "median"),
            Median_Area=("area", "median")
        ).round(2)

        print(summary)

        print("\nSample records:")
        print(
            subset[
                ["area", "bhk", "property_type", "price"]
            ].head(5).to_string(index=False)
        )
