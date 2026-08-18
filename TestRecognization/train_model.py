import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("test.txt", sep=";", names=["text", "emotion"])

# -----------------------------
# Data Cleaning
# -----------------------------
data.dropna(inplace=True)
data["text"] = data["text"].str.strip().str.lower()
data["emotion"] = data["emotion"].str.strip()

# Optional: remove special characters
data["text"] = data["text"].str.replace(r"[^a-zA-Z ]", "", regex=True)

# -----------------------------
# Feature Extraction (TF-IDF)
# -----------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["text"])

# -----------------------------
# Encode Labels
# -----------------------------
encoder = LabelEncoder()
y = encoder.fit_transform(data["emotion"])

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# -----------------------------
# Accuracy
# -----------------------------
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# -----------------------------
# Save Model & Tools
# -----------------------------
pickle.dump(model, open("ml_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(encoder, open("label_encoder.pkl", "wb"))

print("Model Saved Successfully!")