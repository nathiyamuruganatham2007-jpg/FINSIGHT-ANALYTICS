
import csv
from collections import Counter

file_path = "data/reliance_prepared.csv"

with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    print("COLUMNS:", reader.fieldnames)

    rows = list(reader)

print("\nTOTAL RECORDS:", len(rows))

required_columns = [
    "Date", "Open", "High", "Low",
    "Close", "Volume", "Target"
]

if not all(column in rows[0] for column in required_columns):
    raise ValueError("Required columns are missing.")

print("\nFIRST RECORD:")
print(rows[0])

print("\nLAST RECORD:")
print(rows[-1])

print("\nCLASS DISTRIBUTION:")
counts = Counter(row["Target"].strip() for row in rows)

for label in ["Down", "Neutral", "Up"]:
    print(label, ":", counts.get(label, 0))

print("\nCHECK EMPTY VALUES:")

for column in required_columns:
    empty = sum(
        1 for row in rows
        if not row[column].strip()
    )
    print(column, ":", empty)

print("\nDATASET VERIFICATION COMPLETED")
