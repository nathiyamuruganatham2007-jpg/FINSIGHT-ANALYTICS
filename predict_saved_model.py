
import joblib

# Load the saved TF-IDF vectorizer
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Load the trained Logistic Regression model
model = joblib.load("sentiment_model.pkl")

print("Financial News Sentiment Prediction System")
print("------------------------------------------")

while True:
    news = input("\nEnter financial news (or type 'exit' to stop): ")

    if news.lower() == "exit":
        print("Program stopped.")
        break

    # Convert news into TF-IDF features
    news_vector = vectorizer.transform([news])

    # Predict sentiment
    prediction = model.predict(news_vector)

    print("Predicted Sentiment:", prediction[0])
