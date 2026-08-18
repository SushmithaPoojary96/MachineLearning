from pymongo import MongoClient
import pandas as pd
from sklearn.cluster import KMeans
import joblib

client = MongoClient('mongodb://localhost:27017/')

db = client['CustomerSegmentationDB']

customers_collection = db['Customers']

customers = list(customers_collection.find())

df = pd.DataFrame(customers)

X = df[["Age", "AnnualIncome", "SpendingScore"]]

kmeans = KMeans(n_clusters=5, random_state=42)

kmeans.fit(X)

joblib.dump(kmeans, 'kmeans_model.pkl')

print('Model Trained Sucessfully')

print("Kmeans_model.pkl Saved Sucessfully")
