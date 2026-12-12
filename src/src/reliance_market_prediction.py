
import csv
import numpy as np
from pathlib import Path

from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Step 1: Locate prepared Reliance dataset
base_path = Path(__file__).parent.parent
file_path = base_path / "data" / "reliance_prepared.csv"

with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    required_columns = [
        "Open", "High", "Low", "Close", "Volume", "Target"
    ]

    if not reader.fieldnames or not all(
        col in reader.fieldnames for col in required_columns
    ):
        raise ValueError("Required columns are missing.")

    rows = list(reader)

if len(rows) < 8:
    raise ValueError("Not enough historical records.")

# Step 2: Prepare input features
X = np.array([
    [float(row[col]) for col in
     ["Open", "High", "Low", "Close", "Volume"]]
    for row in rows
], dtype=np.float32)

# Step 3: Prepare target labels
labels = [row["Target"].strip() for row in rows]

if any(not label for label in labels):
    raise ValueError("Empty target labels found.")

# Step 4: Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(labels)

print("Market classes:", list(encoder.classes_))

# Step 5: Chronological 80/20 split
split_index = int(len(X) * 0.80)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

print("\nDataset Split")
print("-------------")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

# Check training classes
if not np.array_equal(
    np.unique(y_train),
    np.arange(len(encoder.classes_))
):
    raise ValueError("Some classes are missing in training data.")

# Step 6: Create XGBoost model
model = XGBClassifier(
    n_estimators=50,
    max_depth=3,
    learning_rate=0.1,
    objective="multi:softprob",
    num_class=len(encoder.classes_),
    eval_metric="mlogloss",
    random_state=42
)

# Step 7: Train model
model.fit(X_train, y_train)

print("\nXGBoost training completed!")

# Step 8: Make predictions
predictions = model.predict(X_test)

# Step 9: Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nReliance Market Prediction Results")
print("----------------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report")
print("---------------------")
print(classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=[str(c) for c in encoder.classes_],
    zero_division=0
))

print("\nConfusion Matrix")
print("----------------")
print(confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_))
))
