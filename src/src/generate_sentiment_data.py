
import csv
import random

positive_news = [
    "Company reports strong quarterly profit growth",
    "Stock prices rise after positive earnings report",
    "Company announces successful product launch",
    "Revenue increases due to strong customer demand",
    "Investors welcome positive business outlook",
    "Company expands operations into new markets",
    "Strong sales improve company performance",
    "Business reports record annual revenue",
    "Company reduces debt and improves financial position",
    "Stock gains following positive market sentiment",
]

negative_news = [
    "Company reports significant quarterly loss",
    "Stock prices fall after weak earnings report",
    "Company faces declining customer demand",
    "Revenue drops due to poor business performance",
    "Investors express concern over company outlook",
    "Company announces major workforce reduction",
    "Weak sales affect company profitability",
    "Business reports declining annual revenue",
    "Company struggles with increasing debt",
    "Stock falls following negative market sentiment",
]

neutral_news = [
    "Company schedules its annual shareholder meeting",
    "Stock remains unchanged during today's trading",
    "Company announces its board meeting date",
    "Business releases its monthly operational update",
    "Company publishes its annual financial statement",
    "Stock trading volume remains at average levels",
    "Company confirms its upcoming investor conference",
    "Market activity remains stable during the session",
    "Company announces a routine management change",
    "Business reports its regular monthly operations",
]

# Expand each category to 100 headlines
positive = [
    f"{positive_news[i % 10]} - Report {i + 1}"
    for i in range(100)
]

negative = [
    f"{negative_news[i % 10]} - Report {i + 1}"
    for i in range(100)
]

neutral = [
    f"{neutral_news[i % 10]} - Report {i + 1}"
    for i in range(100)
]

# Combine all records
all_news = []

for news in positive:
    all_news.append([news, "Positive"])

for news in negative:
    all_news.append([news, "Negative"])

for news in neutral:
    all_news.append([news, "Neutral"])

# Shuffle records
random.seed(42)
random.shuffle(all_news)

# Save CSV
with open("financial_news.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow(["News", "Sentiment"])
    writer.writerows(all_news)

print("Dataset created successfully!")
print("Total records:", len(all_news))
print("Positive:", len(positive))
print("Negative:", len(negative))
print("Neutral:", len(neutral))
