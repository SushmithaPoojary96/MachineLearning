from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)


# Load dataset from CSV
data = pd.read_csv("movie.csv")

X = data[['budget', 'duration', 'rating']]
y = data['revenue']

# Train model
model = RandomForestRegressor()
model.fit(X, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    budget = float(request.form['budget'])
    duration = float(request.form['duration'])
    rating = float(request.form['rating'])

    result = model.predict([[budget, duration, rating]])

    return render_template('index.html', prediction=round(result[0],2))

if __name__ == '__main__':
    app.run(debug=True)