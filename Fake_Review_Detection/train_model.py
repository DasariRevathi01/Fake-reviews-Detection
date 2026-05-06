import pandas as pd
import re
import pickle
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.utils import resample
from sklearn.ensemble import RandomForestClassifier

# 📥 Load dataset (use limited rows for speed)
data = pd.read_csv("dataset/Labelled Yelp Dataset.csv", nrows=15000)

# 🎯 Convert labels (-1 → 0, 1 → 1)
data['Label'] = data['Label'].map({-1: 0, 1: 1})

# 🚨 BALANCE DATASET (VERY IMPORTANT)
genuine = data[data['Label'] == 1]
fake = data[data['Label'] == 0]

genuine_downsampled = resample(genuine,
                              replace=False,
                              n_samples=len(fake),
                              random_state=42)

data = pd.concat([genuine_downsampled, fake])

print("Balanced Data:\n", data['Label'].value_counts())

# 🧠 Feature Engineering
data['user_review_count'] = data.groupby('User_id')['Review'].transform('count')
data['product_review_count'] = data.groupby('Product_id')['Review'].transform('count')

data['length'] = data['Review'].apply(len)

# 📅 Date features
data['Date'] = pd.to_datetime(data['Date'])
data['review_day'] = data['Date'].dt.day
data['review_month'] = data['Date'].dt.month

# 🧠 NLP Processing
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

data['cleaned'] = data['Review'].apply(clean_text)

# 🔥 TF-IDF (Improved)
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_text = tfidf.fit_transform(data['cleaned']).toarray()

# 🔢 Extra features
X_extra = data[['Rating', 'length', 'user_review_count',
                'product_review_count', 'review_day', 'review_month']].values

# 🔗 Combine features
X = np.hstack((X_text, X_extra))
y = data['Label']

print("Final Feature Shape:", X.shape)

# 🔀 Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 🌳 Better Model (Random Forest)
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 📊 Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# 💾 Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))

print("✅ FINAL MODEL TRAINED SUCCESSFULLY 🔥")