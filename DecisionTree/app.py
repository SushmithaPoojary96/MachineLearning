from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    age = float(request.form["age"])
    income = float(request.form["income"])
    credit = float(request.form["credit"])

    prediction = model.predict([[age, income, credit]])

    return render_template(
        "result.html",
        result=prediction[0]
    )

if __name__ == "__main__":
    app.run(debug=True)
