
import csv
from pathlib import Path

import joblib
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# Find the main project folder
CURRENT_DIR = Path(__file__).resolve().parent

if (CURRENT_DIR / "data" / "reliance_prepared.csv").exists():
    BASE_DIR = CURRENT_DIR
else:
    BASE_DIR = CURRENT_DIR.parent

DATA_FILE = BASE_DIR / "data" / "reliance_prepared_v2.csv"
MODEL_DIR = BASE_DIR / "models"

FEATURES = ["Open", "High", "Low", "Close", "Volume"]
TARGET = "Target"


def main():

    print("FINSIGHT ANALYTICS")
    print("Improved XGBoost Market Training")
    print("----------------------------------")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    # Read dataset without Pandas
    feature_rows = []
    target_rows = []

    with open(DATA_FILE, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required_columns = FEATURES + [TARGET]
        missing = [
            column for column in required_columns
            if column not in (reader.fieldnames or [])
        ]

        if missing:
            raise ValueError(
                f"Missing dataset columns: {missing}"
            )

        for row in reader:
            values = [float(row[column]) for column in FEATURES]
            label = row[TARGET].strip()

            if not np.all(np.isfinite(values)):
                raise ValueError("Invalid numeric value found.")

            if label not in ["Up", "Down", "Neutral"]:
                raise ValueError(f"Unexpected target label: {label}")

            feature_rows.append(values)
            target_rows.append(label)

    X = np.asarray(feature_rows, dtype=np.float32)
    y = np.asarray(target_rows)

    print(f"\nTotal records: {len(X)}")
    print(f"Features: {FEATURES}")

    # Encode target labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    print("\nClass distribution:")
    for label in encoder.classes_:
        print(f"{label}: {np.sum(y == label)}")

    # Chronological 80/20 split
    split_index = int(len(X) * 0.80)

    X_train = X[:split_index]
    X_test = X[split_index:]

    y_train = y_encoded[:split_index]
    y_test = y_encoded[split_index:]

    if len(np.unique(y_train)) != len(encoder.classes_):
        raise ValueError(
            "The training section does not contain every class."
        )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    # Train XGBoost
    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(encoder.classes_),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=2
    )

    print("\nTraining XGBoost model...")
    model.fit(X_train, y_train)

    # Evaluate on later chronological records
    predictions = model.predict(X_test)

    print("\nMODEL EVALUATION")
    print("----------------")
    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )
    print(
        "Balanced accuracy:",
        round(balanced_accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=np.arange(len(encoder.classes_)),
            target_names=encoder.classes_,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=np.arange(len(encoder.classes_))
        )
    )

    # Save using new filenames
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "market_model_improved.pkl"
    encoder_path = MODEL_DIR / "market_label_encoder_improved.pkl"

    joblib.dump(model, model_path)
    joblib.dump(encoder, encoder_path)

    print("\nModel saved successfully!")
    print(model_path)
    print(encoder_path)

    print("\nOriginal website model files were not changed.")


if __name__ == "__main__":
    main()
