from flask import Flask, request, render_template
from pymongo import MongoClient
from predict import predict_customer

app = Flask(__name__)

client = MongoClient('mongodb://localhost:27017/')

db  = client['CustomerSegmentationDB']

prediction_collection = db['Predictions']

@app.route('/')
def home():
    return render_template('index.html')

@app.route("/predict", methods=["POST"])
def predict():
    age = int(request.form["age"])
    income = float(request.form["income"])
    spending_score = float(request.form["spending_score"])

    cluster, cluster_name = predict_customer(age, income, spending_score)

    prediction_collection.insert_one({"Age" : age,
                                      "AnnualIncome" : income,
                                      "SpendingScore" : spending_score,
                                      "Cluster" : cluster,
                                      "ClusterName" : cluster_name 
                                      })

    return render_template("result.html", 
                           cluster=cluster,
                           cluster_name=cluster_name,)

if __name__ == "__main__":
    app.run(debug=True)
