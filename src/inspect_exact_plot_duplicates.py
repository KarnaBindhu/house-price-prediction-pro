import pandas as pd

df = pd.read_json("data/raw/price.json")

plots = df[
    df["bedrooms"] == "Residential Plot"
].copy()

features = ["bedrooms", "location", "price", "area"]

groups = (
    plots.groupby(features)
    .agg(
        occurrences=("index", "count"),
        original_indexes=("index", lambda x: list(x))
    )
    .reset_index()
)

repeated = groups[
    groups["occurrences"] >= 5
].sort_values("occurrences", ascending=False)

print("\nORIGINAL RECORD INDEX INVESTIGATION")

for _, row in repeated.head(10).iterrows():
    print("\n" + "=" * 55)
    print("Location:", row["location"])
    print("Area:", row["area"])
    print("Price:", row["price"])
    print("Occurrences:", row["occurrences"])
    print("Original indexes:", row["original_indexes"])
