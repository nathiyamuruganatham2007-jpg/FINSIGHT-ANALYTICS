
import csv
import numpy as np
from pathlib import Path

base_path = Path(__file__).parent.parent
file_path = base_path / "data" / "reliance_prepared.csv"

features = []
labels = []

label_mapping = {
    "Down": 0,
    "Neutral": 1,
    "Up": 2
}

with open(file_path, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        values = [
            float(row["Open"]),
            float(row["High"]),
            float(row["Low"]),
            float(row["Close"]),
            float(row["Volume"])
        ]

        features.append(values)
        labels.append(label_mapping[row["Target"]])

X = np.array(features, dtype=np.float32)
y = np.array(labels, dtype=np.int32)

print("Feature preparation completed!")
print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nFirst 5 feature rows:")
print(X[:5])

print("\nFirst 5 labels:")
print(y[:5])


# Split historical data chronologically

split_index = int(len(X) * 0.80)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

print("\nTrain-Test Split Completed!")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
