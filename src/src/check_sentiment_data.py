
import csv
from collections import Counter

# Open the financial news dataset
with open("financial_news.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    rows = list(reader)

# Count total records
print("Total News Records:", len(rows))

# Count each sentiment
counts = Counter(row["Sentiment"] for row in rows)

print("\nSentiment Distribution:")

print("Positive:", counts["Positive"])
print("Negative:", counts["Negative"])
print("Neutral:", counts["Neutral"])

# Check whether dataset is balanced
if (
    len(rows) == 300
    and counts["Positive"] == 100
    and counts["Negative"] == 100
    and counts["Neutral"] == 100
):
    print("\nDataset is balanced successfully!")
else:
    print("\nDataset needs correction.")
