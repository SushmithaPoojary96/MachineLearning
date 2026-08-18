import joblib
import pandas as pd

# Load the trained KMeans model
kmeans = joblib.load("kmeans_model.pkl")


def predict_customer(age, income, spending_score):

    # Create input data with the same column names used during training
    data = pd.DataFrame({
        "Age": [age],
        "AnnualIncome": [income],
        "SpendingScore": [spending_score]
    })

    # Predict the cluster
    cluster = int(kmeans.predict(data)[0])

    # Cluster names
    cluster_names = {
        0: "Premium Customers",
        1: "Average Customers",
        2: "Budget Customers",
        3: "High Spenders",
        4: "Young Customers"
    }

    return cluster, cluster_names.get(cluster, "Unknown Cluster")


# Test the function
if __name__ == "__main__":

    cluster, name = predict_customer(25, 60, 80)

    print("Cluster Number :", cluster)
    print("Cluster Name   :", name)