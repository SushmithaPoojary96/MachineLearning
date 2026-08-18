from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    weight = float(request.form["weight"])
    sweetness = float(request.form["sweetness"])

    data = scaler.transform([[weight, sweetness]])

    prediction = model.predict(data)

    if prediction[0] == 0:
        result = "Apple"
    else:
        result = "Orange"

    return render_template("result.html", result=result)


if __name__ == "__main__":
    app.run(debug=True,port=5001)