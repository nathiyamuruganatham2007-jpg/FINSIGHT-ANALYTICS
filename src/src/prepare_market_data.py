

import csv
from pathlib import Path
from datetime import datetime

base_path = Path(__file__).parent.parent

input_file = base_path / "data" / "reliance.csv"
output_file = base_path / "data" / "reliance_prepared.csv"

records = []

# Read historical data
with open(input_file, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        try:
            date = datetime.strptime(row["Date"], "%Y-%m-%d")

            records.append({
                "Date": date,
                "Open": float(row["Open"]),
                "High": float(row["High"]),
                "Low": float(row["Low"]),
                "Close": float(row["Close"]),
                "Volume": float(row["Volume"])
            })

        except (ValueError, TypeError):
            continue

# Sort records by date
records.sort(key=lambda x: x["Date"])

# Create movement labels
prepared_data = []

for i in range(len(records) - 1):

    current = records[i]
    next_day = records[i + 1]

    if next_day["Close"] > current["Close"]:
        target = "Up"
    elif next_day["Close"] < current["Close"]:
        target = "Down"
    else:
        target = "Neutral"

    prepared_data.append({
        "Date": current["Date"].strftime("%Y-%m-%d"),
        "Open": current["Open"],
        "High": current["High"],
        "Low": current["Low"],
        "Close": current["Close"],
        "Volume": current["Volume"],
        "Target": target
    })

# Save prepared dataset
columns = [
    "Date", "Open", "High", "Low",
    "Close", "Volume", "Target"
]

with open(output_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()
    writer.writerows(prepared_data)

print("Historical dataset preparation completed!")
print("Original records:", len(records))
print("Prepared records:", len(prepared_data))
print("Output file:", output_file)


# Check target distribution

target_counts = {
    "Up": 0,
    "Down": 0,
    "Neutral": 0
}

for row in prepared_data:
    target_counts[row["Target"]] += 1

print("\nTarget Distribution")
print("-------------------")

for label, count in target_counts.items():
    print(label, ":", count)
