import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

candidate_pairs = [
    ("ramachandra puram", "ramachandrapuram"),
    ("himayat nagar", "himayatnagar"),
    ("meerkhanpet", "mirkhanpet"),
    ("sadashivpet", "sadasivpet"),
    ("kadtal", "kadthal"),
    ("lingampally", "linghampally"),
    ("madeenaguda", "madinaguda"),
    ("ameenpur", "aminpur"),
]

for first, second in candidate_pairs:
    print(f"\n{'=' * 55}")
    print(f"LOCATION PAIR: {first} / {second}")

    for location in [first, second]:
        subset = df[df["location_clean"] == location]

        if len(subset) == 0:
            print(f"{location}: No records")
            continue

        print(
            f"{location}: "
            f"Records={len(subset)}, "
            f"Median price={subset['price'].median():.2f}, "
            f"Average area={subset['area'].mean():.2f}"
        )

