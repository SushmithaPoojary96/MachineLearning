from flask import Flask, render_template, request
from model import recommend, df

app = Flask(__name__)

@app.route("/",methods=["GET","POST"])
def home():
    recommendation = []
    selected_movie = None

    if request.method == "POST":
        selected_movie = request.form["movie"]
        recommendation = recommend(selected_movie)

    movies = df["original_title"].tolist()

    return render_template("index.html", movies=movies,
                           recommendations=recommendation,
                           selected_movie=selected_movie)


if __name__ == "__main__":
    app.run(debug=True)