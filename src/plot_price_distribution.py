import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_json("data/raw/price.json")

# Create histogram
plt.figure(figsize=(10, 5))

plt.hist(df["price"], bins=40)

# Add title and labels
plt.title("House Price Distribution")
plt.xlabel("Price (original dataset units)")
plt.ylabel("Number of Properties")

# Save graph
plt.tight_layout()
plt.savefig("reports/figures/price_distribution.png")

# Display graph
plt.show()
