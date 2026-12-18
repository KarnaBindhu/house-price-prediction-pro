import pandas as pd

df = pd.read_json("data/raw/price.json")

plots = df[
    df["bedrooms"] == "Residential Plot"
].copy()

# Index is only a record identifier.
# Exclude it when checking duplicate listings.
features = [
    "bedrooms",
    "location",
    "price",
    "area"
]

duplicates = plots[
    plots.duplicated(subset=features, keep=False)
].copy()

print("\nRESIDENTIAL PLOT DUPLICATE ANALYSIS")

print("Total plot records:", len(plots))

print(
    "Unique plot listings:",
    len(plots.drop_duplicates(subset=features))
)

print("Records involved in duplicates:", len(duplicates))

print(
    "Extra duplicate records:",
    plots.duplicated(subset=features).sum()
)

print("\nMOST REPEATED PLOT LISTINGS")

summary = duplicates.groupby(features).size().reset_index(
    name="Occurrences"
)

print(
    summary.sort_values(
        "Occurrences",
        ascending=False
    ).head(20).to_string(index=False)
)
