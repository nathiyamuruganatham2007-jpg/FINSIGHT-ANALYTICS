
import csv

file_path = "data/financial_news.csv"

with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    print("HEADERS:", reader.fieldnames)

    rows = list(reader)

    print("TOTAL RECORDS:", len(rows))

    print("FIRST RECORD:", rows[0] if rows else "No records found")

