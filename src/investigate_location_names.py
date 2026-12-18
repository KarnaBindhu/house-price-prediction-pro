import pandas as pd
from difflib import SequenceMatcher

df = pd.read_csv("data/processed/cleaned_houses.csv")

locations = sorted(df["location_clean"].dropna().unique())

print("TOTAL UNIQUE LOCATIONS:", len(locations))

print("\nPOSSIBLE SIMILAR LOCATION NAMES")

matches = []

for i, location1 in enumerate(locations):
    for location2 in locations[i + 1:]:
        similarity = SequenceMatcher(
            None, location1, location2
        ).ratio()

        if similarity >= 0.80:
            matches.append(
                (location1, location2, round(similarity, 2))
            )

for first, second, score in sorted(
    matches, key=lambda x: x[2], reverse=True
):
    print(f"{first:30} {second:30} Similarity: {score}")

