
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

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "reliance_prepared_v2.csv"
MODEL_FILE = BASE_DIR / "models" / "market_model_v3.pkl"
ENCODER_FILE = BASE_DIR / "models" / "market_label_encoder_v3.pkl"

FEATURE_NAMES = [
    "Close_to_Close_Return",
    "Previous_Close_Return",
    "Opening_Gap",
    "Intraday_Return",
    "Daily_Range_Pct",
    "Close_Position",
    "Volume_Change",
    "Five_Day_Momentum",
    "Ten_Day_Volatility",
    "Volume_Ratio_5D"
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

    for i in range(10, len(rows)):
        current = rows[i]
        previous = rows[i - 1]
        previous_two = rows[i - 2]

        open_price = current["Open"]
        high = current["High"]
        low = current["Low"]
        close = current["Close"]
        volume = current["Volume"]

        previous_close = previous["Close"]
        previous_volume = previous["Volume"]
        previous_two_close = previous_two["Close"]

        if min(open_price, high, low, close,
               previous_close, previous_two_close) <= 0:
            continue

        if previous_volume <= 0 or volume <= 0:
            continue

        if high < low:
            continue

        daily_range = high - low

        close_to_close_return = (
            (close - previous_close) / previous_close
        )

        previous_close_return = (
            (previous_close - previous_two_close)
            / previous_two_close
        )

        opening_gap = (
            (open_price - previous_close) / previous_close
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
            (volume - previous_volume) / previous_volume
        )

        five_day_momentum = (
            (close - rows[i - 5]["Close"])
            / rows[i - 5]["Close"]
        )

        recent_returns = []

        for j in range(i - 9, i + 1):
            earlier_close = rows[j - 1]["Close"]
            later_close = rows[j]["Close"]

            recent_returns.append(
                (later_close - earlier_close) / earlier_close
            )

        ten_day_volatility = float(np.std(recent_returns))

        recent_volumes = [
            rows[j]["Volume"] for j in range(i - 4, i + 1)
        ]

        average_volume = float(np.mean(recent_volumes))

        if average_volume <= 0:
            continue

        volume_ratio_5d = volume / average_volume

        values = [
            close_to_close_return,
            previous_close_return,
            opening_gap,
            intraday_return,
            daily_range_pct,
            close_position,
            volume_change,
            five_day_momentum,
            ten_day_volatility,
            volume_ratio_5d
        ]

        if not np.all(np.isfinite(values)):
            continue

        features.append(values)
        targets.append(current["Target"])

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(targets)
    )


def main():
    print("\nFINSIGHT ANALYTICS")
    print("FINAL EXPERIMENTAL MARKET TRAINING V3")
    print("=" * 45)

    rows = load_data()

    print("Total records:", len(rows))

    X, y = build_features(rows)

    print("Usable records:", len(X))
    print("Features:", FEATURE_NAMES)

    classes, counts = np.unique(y, return_counts=True)

    print("\nClass distribution:")

    for name, count in zip(classes, counts):
        print(f"{name}: {count}")

    split = int(len(X) * 0.80)

    X_train = X[:split]
    X_test = X[split:]

    y_train = y[:split]
    y_test = y[split:]

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    encoder = LabelEncoder()

    y_train_encoded = encoder.fit_transform(y_train)
    y_test_encoded = encoder.transform(y_test)

    # Balance training sample weights by class.
    train_classes, train_counts = np.unique(
        y_train_encoded, return_counts=True
    )

    class_weights = {
        class_id: len(y_train_encoded) /
        (len(train_classes) * count)
        for class_id, count in zip(train_classes, train_counts)
    }

    sample_weights = np.asarray([
        class_weights[class_id]
        for class_id in y_train_encoded
    ])

    print("\nTraining XGBoost model...")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=2,
        objective="multi:softprob",
        num_class=len(encoder.classes_),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=1
    )

    model.fit(
        X_train,
        y_train_encoded,
        sample_weight=sample_weights
    )

    predictions_encoded = model.predict(X_test).astype(int)

    predictions = encoder.inverse_transform(
        predictions_encoded
    )

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    print("\nMODEL EVALUATION")
    print("-" * 45)

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy * 100:.2f}%"
    )

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        labels=encoder.classes_,
        zero_division=0
    ))

    print("Confusion Matrix:")

    print(confusion_matrix(
        y_test,
        predictions,
        labels=encoder.classes_
    ))

    joblib.dump(model, MODEL_FILE)
    joblib.dump(encoder, ENCODER_FILE)

    print("\nV3 experimental model saved successfully!")
    print("Model:", MODEL_FILE.name)
    print("Encoder:", ENCODER_FILE.name)

    print("\nOriginal website model remains unchanged.")


if __name__ == "__main__":
    main()
