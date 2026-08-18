import pandas as pd 
from pymongo import MongoClient

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

from config import MONGO_URI, DATABASE_NAME, COLLECTION_NAME

client = MongoClient(MONGO_URI)
db = client[DATABASE_NAME]
collection = db[COLLECTION_NAME]

data = list(collection.find({}, {"_id":0}))

df = pd.DataFrame(data)

le_day = LabelEncoder()
le_meal = LabelEncoder()
le_weather = LabelEncoder()
le_customer = LabelEncoder()
le_target = LabelEncoder()

df["day_of_week"] = le_day.fit_transform(df["day_of_week"])
df["meal_time"] = le_meal.fit_transform(df["meal_time"])
df["weather"] = le_weather.fit_transform(df["weather"])
df["customer_type"] = le_customer.fit_transform(df["customer_type"])
df["reservation_demand"] = le_target.fit_transform(df["reservation_demand"])


X = df[["day_of_week", "meal_time", "weather", "customer_type", "previous_reservations", "discount" ]]
y = df["reservation_demand"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

joblib.dump(model, "model.pkl")
joblib.dump(le_day, "le_day.pkl")
joblib.dump(le_meal, "le_meal.pkl")
joblib.dump(le_weather,"le_weather.pkl")
joblib.dump(le_customer, "le_customer.pkl")
joblib.dump(le_target, "le_target.pkl")

print("Model saved Sucessfully")