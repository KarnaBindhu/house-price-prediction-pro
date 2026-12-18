import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_json("data/raw/price.json")

# Filter only for visualization
normal_area = df[df["area"] <= 5000]

plt.figure(figsize=(10, 5))

plt.scatter(normal_area["area"], normal_area["price"], alpha=0.5)

plt.title("House Price vs Area (Area <= 5000)")
plt.xlabel("Area (original dataset units)")
plt.ylabel("Price (original dataset units)")

plt.tight_layout()
plt.savefig("reports/figures/price_vs_area_filtered.png")

plt.show()
