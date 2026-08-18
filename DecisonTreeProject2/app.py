from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
le_day = joblib.load("le_day.pkl")
le_meal = joblib.load("le_meal.pkl")
le_weather = joblib.load("le_weather.pkl")
le_customer = joblib.load("le_customer.pkl")
le_target = joblib.load("le_target.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    day = request.form["day_of_week"]
    meal = request.form["meal_time"]
    weather = request.form["weather"]
    customer = request.form["customer_type"]
    previous = float(request.form["previous_reservations"])
    discount = float(request.form["discount"])

    day = le_day.transform([day])[0]
    meal = le_meal.transform([meal])[0]
    weather = le_weather.transform([weather])[0]
    customer = le_customer.transform([customer])[0]

    input_data = pd.DataFrame([[day, meal, weather, customer, previous, discount]], columns=["day_of_week", "meal_time", "weather", "customer_type", "previous_reservations", "discount"])

    prediction = model.predict(input_data)

    result = le_target.inverse_transform(prediction)[0]
    return render_template("result.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)