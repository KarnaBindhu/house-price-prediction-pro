import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/processed/cleaned_houses.csv")

X = df[["area", "bhk", "property_type", "location_clean"]]
y = df["price"]

groups = pd.util.hash_pandas_object(X, index=False)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

for name, data in [("TRAINING DATA", train), ("TEST DATA", test)]:
    print(f"\n{name}")
    print("=" * 60)

    summary = data.groupby("property_type").agg(
        Records=("price", "size"),
        Median_Price=("price", "median"),
        Maximum_Price=("price", "max"),
        Minimum_Price=("price", "min")
    ).round(2)

    print(summary)

print("\nEXPENSIVE PROPERTY RECORDS IN TRAINING DATA")
print("=" * 60)

expensive = train[
    (train["property_type"].isin(["Villa", "Independent House"]))
    & (train["price"] > 500)
]

print(expensive[
    ["area", "bhk", "property_type", "location_clean", "price"]
].sort_values("price", ascending=False).head(20).to_string(index=False))
