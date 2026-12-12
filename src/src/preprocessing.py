

import csv
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Read the financial news dataset
with open("data/financial_news.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    print("CLEANED FINANCIAL NEWS")
    print("----------------------")

    for row in reader:
        cleaned = clean_text(row["News"])

        print("Original:", row["News"])
        print("Cleaned:", cleaned)
        print("Sentiment:", row["Sentiment"])
        print("----------------------")
