
import csv
import numpy as np
import joblib
from pathlib import Path

from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Step 1: Load market dataset using Python CSV
BASE_DIR = Path(__file__).resolve().parent.parent

with open(BASE_DIR / "data" / "market_data.csv",
          "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    required_columns = ["Open", "High", "Low", "Close", "Volume", "Market_Movement"]

    if not reader.fieldnames or not all(
        column in reader.fieldnames for column in required_columns
    ):
        raise ValueError("Market dataset is missing required columns.")

    rows = list(reader)


if len(rows) < 8:
    raise ValueError("Not enough market records for a train-test split.")


# Step 2: Select input features
X = np.array([
    [float(row[column]) for column in
     ["Open", "High", "Low", "Close", "Volume"]]
    for row in rows
], dtype=np.float32)


# Step 3: Select target column
labels = [row["Market_Movement"].strip() for row in rows]

if any(not label for label in labels):
    raise ValueError("Market_Movement contains empty labels.")


# Step 4: Convert text labels into numbers
encoder = LabelEncoder()
y = encoder.fit_transform(labels)


# Step 5: Split chronologically
# Dataset must be arranged from oldest to newest.
split_index = int(len(X) * 0.75)

X_train = X[:split_index]
X_test = X[split_index:]
y_train = y[:split_index]
y_test = y[split_index:]


# Check that all classes occur in training data
if not np.array_equal(
    np.unique(y_train), np.arange(len(encoder.classes_))
):
    raise ValueError(
        "Some market movement classes are missing from training data. "
        "Check your dataset and class distribution."
    )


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


# Step 7: Train XGBoost model
model.fit(X_train, y_train)

print("\nXGBoost model trained successfully!")

# Step 8: Save trained model and encoder
model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(model, model_dir / "market_model.pkl")
joblib.dump(encoder, model_dir / "market_label_encoder.pkl")

print("Model and encoder saved successfully!")

# Step 9: Make predictions
predictions = model.predict(X_test)

# Step 10: Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nXGBoost Market Prediction Results")
print("---------------------------------")
print("Market classes:", list(encoder.classes_))
print("Actual:", encoder.inverse_transform(y_test))
print("Predicted:", encoder.inverse_transform(predictions))
print("Accuracy:", round(accuracy * 100, 2), "%")

# Step 10: Detailed model evaluation

print("\nClassification Report")
print("----------------------")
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
