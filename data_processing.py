# ---------------------------------
# DATA PROCESSING - FINAL VERSION
# Google Play Store Dataset
# ---------------------------------

import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv("datasets/processed_googleplaystore.csv")
print("Original Data Shape:", df.shape)

# 2. Remove apps with no rating
df = df[df["Rating"] > 0].copy()

# 3. Clean Installs column
df["Installs"] = (
    df["Installs"]
    .str.replace(",", "", regex=False)
    .str.replace("+", "", regex=False)
    .astype(int)
)

# 4. Clean Size column (convert M → numeric)
df["Size"] = df["Size"].str.replace("M", "", regex=False)
df["Size"] = pd.to_numeric(df["Size"], errors="coerce")

# ✅ FIXED LINE (NO inplace WARNING)
df["Size"] = df["Size"].fillna(df["Size"].median())

# 5. Convert TRUE/FALSE columns to 1/0
df["Free"] = df["Free"].map({"TRUE": 1, "FALSE": 0})
df["Ad Supported"] = df["Ad Supported"].map({"TRUE": 1, "FALSE": 0})
df["In App Purchases"] = df["In App Purchases"].map({"TRUE": 1, "FALSE": 0})

# 6. Select important features
df = df[
    [
        "Category",
        "Rating",
        "Rating Count",
        "Installs",
        "Size",
        "Free",
        "Ad Supported",
        "In App Purchases",
    ]
]

# 7. Encode categorical column (Category)
df = pd.get_dummies(df, columns=["Category"], drop_first=True)

# 8. Create target column (Success)
# Rating >= 4.5 → Successful (1)
df["Success"] = np.where(df["Rating"] >= 4.5, 1, 0)

# 9. Save processed datasets
df.to_csv("processed_googleplaystore.csv", index=False)

print("Data Processing Completed Successfully!")
print("Processed Data Shape:", df.shape)