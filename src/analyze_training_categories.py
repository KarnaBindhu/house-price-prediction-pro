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

summary = train.groupby("property_type").agg(
    records=("price", "size"),
    median_price=("price", "median"),
    maximum_price=("price", "max"),
    properties_above_500=("price", lambda x: (x > 500).sum()),
    properties_above_1000=("price", lambda x: (x > 1000).sum())
).round(2)

print("\nTRAINING DATA DISTRIBUTION")
print(summary.to_string())

