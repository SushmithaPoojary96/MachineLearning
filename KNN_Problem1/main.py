from flask import Flask, render_template, request
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)

# Dataset
# [interest, performance, skill]
X = [
    [0, 2, 2],  # AI, High, Advanced
    [0, 1, 1],  # AI, Medium, Intermediate
    [1, 2, 1],  # Web, High, Intermediate
    [1, 1, 0],  # Web, Medium, Beginner
    [2, 2, 2],  # Data, High, Advanced
    [2, 1, 1],  # Data, Medium, Intermediate
]

y = [
    "Machine Learning",
    "Artificial Intelligence",
    "Full Stack Development",
    "Web Development",
    "Data Science",
    "Data Analytics"
]

# Train KNN
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

@app.route("/", methods=["GET", "POST"])
def recommend():
    course = None

    if request.method == "POST":
        interest = int(request.form["interest"])
        performance = int(request.form["performance"])
        skill = int(request.form["skill"])

        course = model.predict([[interest, performance, skill]])[0]

    return render_template("index.html", course=course)

if __name__ == "__main__":
    app.run(debug=True)
