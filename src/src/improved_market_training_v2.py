
import csv
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# FINSIGHT ANALYTICS
# EXPERIMENTAL MARKET MODEL V2
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "reliance_prepared_v2.csv"

MODEL_FILE = BASE_DIR / "models" / "market_model_v2.pkl"
ENCODER_FILE = BASE_DIR / "models" / "market_label_encoder_v2.pkl"

FEATURE_NAMES = [
    "Previous_Return",
    "Opening_Gap",
    "Intraday_Return",
    "Daily_Range",
    "Close_Position",
    "Volume_Change"
]


def load_data():

    rows = []

    with open(DATA_FILE, "r", newline="", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        for row in reader:

            rows.append({
                "Date": row["Date"],
                "Open": float(row["Open"]),
                "High": float(row["High"]),
                "Low": float(row["Low"]),
                "Close": float(row["Close"]),
                "Volume": float(row["Volume"]),
                "Target": row["Target"]
            })

    rows.sort(key=lambda item: item["Date"])

    return rows


def build_features(rows):

    features = []
    targets = []
    dates = []

    for i in range(1, len(rows)):

        current = rows[i]
        previous = rows[i - 1]

        open_price = current["Open"]
        high = current["High"]
        low = current["Low"]
        close = current["Close"]
        previous_close = previous["Close"]

        volume = current["Volume"]
        previous_volume = previous["Volume"]

        if min(open_price, high, low, close, previous_close) <= 0:
            continue

        if previous_volume <= 0:
            continue

        daily_range = high - low

        previous_return = (
            (previous_close - rows[i - 1]["Open"])
            / rows[i - 1]["Open"]
        )

        opening_gap = (
            (open_price - previous_close)
            / previous_close
        )

        intraday_return = (
            (close - open_price) / open_price
        )

        daily_range_pct = daily_range / close

        close_position = (
            (close - low) / daily_range
            if daily_range > 0 else 0.5
        )

        volume_change = (
            (volume - previous_volume)
            / previous_volume
        )

        values = [
            previous_return,
            opening_gap,
            intraday_return,
            daily_range_pct,
            close_position,
            volume_change
        ]

        if not np.all(np.isfinite(values)):
            continue

        features.append(values)
        targets.append(current["Target"])
        dates.append(current["Date"])

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(targets),
        dates
    )


def main():

    print("\nFINSIGHT ANALYTICS")
    print("EXPERIMENTAL MARKET TRAINING V2")
    print("=" * 45)

    rows = load_data()

    print("Total records:", len(rows))

    X, y, dates = build_features(rows)

    print("Usable records:", len(X))
    print("Features:", FEATURE_NAMES)

    print("\nClass distribution:")

    for label in ["Down", "Neutral", "Up"]:
        print(f"{label}: {np.sum(y == label)}")

    split = int(len(X) * 0.80)

    X_train = X[:split]
    X_test = X[split:]

    y_train = y[:split]
    y_test = y[split:]

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    encoder = LabelEncoder()

    y_train_encoded = encoder.fit_transform(y_train)

    model = XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(encoder.classes_),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=1
    )

    print("\nTraining XGBoost model...")

    model.fit(X_train, y_train_encoded)

    predictions_encoded = model.predict(X_test).astype(int)

    predictions = encoder.inverse_transform(predictions_encoded)

    print("\nMODEL EVALUATION")
    print("-" * 45)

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
            labels=encoder.classes_,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=encoder.classes_))

    BASE_DIR.joinpath("models").mkdir(exist_ok=True)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(encoder, ENCODER_FILE)

    print("\nExperimental model saved successfully!")
    print("Model:", MODEL_FILE.name)
    print("Encoder:", ENCODER_FILE.name)

    print("\nOriginal website model remains unchanged.")


if __name__ == "__main__":
    main()
