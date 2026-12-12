

import csv

with open("data/financial_news.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    print("FINANCIAL NEWS DATASET")

    for row in reader:
        print("News:", row["News"])
        print("Sentiment:", row["Sentiment"])
        print("--------------------")
