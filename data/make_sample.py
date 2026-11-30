"""Generate a deliberately messy housing dataset for demos and tests."""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 300

suburbs = ["Belconnen", "Braddon", "Kingston", "Tuggeranong", "Gungahlin"]
messy_suburbs = suburbs + ["belconnen ", "BRADDON", "Kingston."]

df = pd.DataFrame({
    "listing_id": np.arange(1000, 1000 + n),
    "suburb": rng.choice(messy_suburbs, n),
    "bedrooms": rng.integers(1, 6, n).astype(float),
    "land_size_m2": rng.lognormal(6, 0.6, n).round(1),
    "price": [f"${int(p):,}" for p in rng.normal(750_000, 200_000, n).clip(250_000)],
    "listed_date": pd.date_range("2025-01-01", periods=n, freq="D").strftime("%d/%m/%Y"),
    "property_type": rng.choice(["House", "Unit", "Townhouse"], n),
})

# inject problems
df.loc[rng.choice(n, 30, replace=False), "bedrooms"] = np.nan
df.loc[rng.choice(n, 15, replace=False), "land_size_m2"] = np.nan
df.loc[rng.choice(n, 5, replace=False), "land_size_m2"] = 99999.0   # outliers
df = pd.concat([df, df.sample(10, random_state=1)], ignore_index=True)  # duplicates

df.to_csv("data/sample_housing.csv", index=False)
print(f"Wrote data/sample_housing.csv with {len(df)} rows")
