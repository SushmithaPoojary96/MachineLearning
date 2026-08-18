from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

gender_encoder = pickle.load(open("gender_encoder.pkl", "rb"))

goal_encoder = pickle.load(open("goal_encoder.pkl", "rb"))

diet_encoder = pickle.load(open("diet_encoder.pkl", "rb"))

medical_encoder = pickle.load(open("medical_encoder.pkl", "rb"))

membership_encoder = pickle.load(open("membership_encoder.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    age = int(request.form["age"])
    gender = request.form["gender"]
    weight = float(request.form["weight"])
    height = float(request.form["height"])
    goal = request.form["goal"]
    workout = int(request.form["workout"])
    diet = request.form["diet"]
    medical = request.form["medical"]

    gender = gender_encoder.transform([gender])[0]
    goal = goal_encoder.transform([goal])[0]
    diet = diet_encoder.transform([diet])[0]
    medical = medical_encoder.transform([medical])[0]

    data = [[age, gender, weight, height, goal, workout, diet, medical]]

    prediction = model.predict(data)

    result = membership_encoder.inverse_transform(prediction)

    return render_template("result.html", result=result[0])

if __name__ == "__main__":
    app.run(debug=True)