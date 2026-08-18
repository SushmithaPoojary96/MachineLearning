import pandas as pd 
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("GymData.csv")

gender_encoder = LabelEncoder()
goal_encoder = LabelEncoder()
diet_encoder = LabelEncoder()
medical_encoder = LabelEncoder()
membership_encoder = LabelEncoder()

df['Gender'] = gender_encoder.fit_transform(df['Gender'])
df["FitnessGoal"] = goal_encoder.fit_transform(df["FitnessGoal"])
df["DietPreference"] = diet_encoder.fit_transform(df["DietPreference"])
df["MedicalCondition"] = medical_encoder.fit_transform(df["MedicalCondition"])
df["MembershipPlan"] = membership_encoder.fit_transform(df["MembershipPlan"])

X = df[["Age",
        "Gender",
        "Weight",
        "Height",
        "FitnessGoal",
        "WorkoutDays",
        "DietPreference",
        "MedicalCondition"
        ]]

y = df["MembershipPlan"]

X_train, X_test, y_train, y_test = train_test_split(X, y,
 test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train,y_train)

pickle.dump(model, open("model.pkl", "wb"))

pickle.dump(gender_encoder,open("gender_encoder.pkl","wb"))

pickle.dump(goal_encoder,open("goal_encoder.pkl","wb"))

pickle.dump(diet_encoder,open("diet_encoder.pkl","wb"))

pickle.dump(medical_encoder,open("medical_encoder.pkl","wb"))

pickle.dump(membership_encoder,open("membership_encoder.pkl","wb"))

print("Model saved sucessfully")