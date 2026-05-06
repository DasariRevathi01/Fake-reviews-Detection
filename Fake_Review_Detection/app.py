from flask import Flask, render_template, request
import pickle
import re
import numpy as np
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)

# 🔥 Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# NLP setup
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""

    if request.method == "POST":
        # 📥 Get form data safely
        user_id = request.form.get("user_id")
        product_id = request.form.get("product_id")
        rating = request.form.get("rating")
        date = request.form.get("date")
        review = request.form.get("review")

        # ⚠️ Validation
        if not user_id or not product_id or not rating or not date or not review:
            return render_template("index.html", prediction="⚠️ Please fill all fields")

        try:
            rating = float(rating)

            # 🧠 Text processing
            cleaned = clean_text(review)
            X_text = vectorizer.transform([cleaned]).toarray()

            # 📏 Feature engineering
            length = len(review)

            date = pd.to_datetime(date)
            review_day = date.day
            review_month = date.month

            # ⚠️ Approximation (no DB in this project)
            user_review_count = 1
            product_review_count = 1

            # 🔗 Combine features
            X_extra = np.array([[rating, length, user_review_count,
                                 product_review_count, review_day, review_month]])

            X = np.hstack((X_text, X_extra))

            # 🤖 Prediction
            result = model.predict(X)

            prediction = "✅ Genuine Review" if result[0] == 1 else "❌ Fake Review"

        except Exception as e:
            prediction = "⚠️ Error: " + str(e)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)