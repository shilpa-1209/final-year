import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------
FILE_PATH = "processed_googleplaystore.csv"

df = pd.read_csv(FILE_PATH)
print("Dataset Loaded")
print("Initial Shape:", df.shape)

# --------------------------------------------------
# 2. SELECT REQUIRED COLUMNS
# --------------------------------------------------
df = df[
    [
        "Rating",
        "Rating Count",
        "Installs",
        "Free",
        "Ad Supported",
        "In App Purchases",
        "Success"
    ]
]

# --------------------------------------------------
# 3. HANDLE MISSING VALUES (SAFE WAY)
# --------------------------------------------------
df["Rating"] = df["Rating"].fillna(df["Rating"].median())
df["Rating Count"] = df["Rating Count"].fillna(0)
df["Installs"] = df["Installs"].fillna(0)

df["Free"] = df["Free"].fillna(0)
df["Ad Supported"] = df["Ad Supported"].fillna(0)
df["In App Purchases"] = df["In App Purchases"].fillna(0)

df["Success"] = df["Success"].fillna(0)

print("After Cleaning Shape:", df.shape)

# --------------------------------------------------
# 4. CONVERT BOOLEAN COLUMNS
# --------------------------------------------------
df["Free"] = df["Free"].astype(int)
df["Ad Supported"] = df["Ad Supported"].astype(int)
df["In App Purchases"] = df["In App Purchases"].astype(int)
df["Success"] = df["Success"].astype(int)

# --------------------------------------------------
# 5. FEATURE–TARGET SPLIT
# --------------------------------------------------
X = df.drop(["Success", "Rating"], axis=1)
y = df["Success"]

# --------------------------------------------------
# 6. TRAIN–TEST SPLIT
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# 7. TRAIN MODEL
# --------------------------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# --------------------------------------------------
# 8. EVALUATION
# --------------------------------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --------------------------------------------------
# 9. SAVE MODEL
# --------------------------------------------------
joblib.dump(model, "app_success_logistic_model.pkl")

print("\n✅ MODEL TRAINING COMPLETED SUCCESSFULLY")