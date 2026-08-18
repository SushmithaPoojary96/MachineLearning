import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


df = pd.read_csv("loan.csv")

X = df[["Age", "Income", "CreditScore"]]
y = df["LoanStatus"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1)

model = DecisionTreeClassifier(random_state=1)
model.fit(X_train, y_train)

pickle.dump(model, open("model.pkl", "wb"))

print("Model trained Sucessfully")