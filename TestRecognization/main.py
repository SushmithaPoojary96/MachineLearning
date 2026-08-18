from flask import Flask, render_template, request
import pickle

# -----------------------------
# Initialize Flask App
# -----------------------------
app = Flask(__name__)

# -----------------------------
# Load ML Model
# -----------------------------
model = pickle.load(open("ml_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

# -----------------------------
# YouTube Suggestions
# -----------------------------
video_links = {
    "sadness": [
        "https://www.youtube.com/watch?v=ZXsQAXx_ao0",
        "https://www.youtube.com/watch?v=mgmVOuLgFB0"
    ],
    "joy": [
        "https://www.youtube.com/watch?v=ZbZSe6N_BXs"
    ],
    "anger": [
        "https://www.youtube.com/watch?v=2OEL4P1Rz04"
    ],
    "fear": [
        "https://www.youtube.com/watch?v=lFcSrYw-ARY"
    ],
    "love": [
        "https://www.youtube.com/watch?v=450p7goxZqg"
    ]
}

# -----------------------------
# Home Route
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -----------------------------
# Prediction Route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    text = request.form["text"]

    # Convert text → vector
    vector = vectorizer.transform([text])

    # Predict emotion
    prediction = model.predict(vector)
    emotion = label_encoder.inverse_transform(prediction)[0]

    # Get videos
    videos = video_links.get(emotion, [])

    return render_template("index.html",
                           prediction=emotion,
                           videos=videos)

# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)