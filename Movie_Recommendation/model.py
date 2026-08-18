import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sympy import vectorize

df = pd.read_csv("movies.csv")

df = df.fillna("")

df["combined"] = (
    df["genres"] + " " +
    df["overview"] + " "+
    df["keywords"]
)

vectorizer = TfidfVectorizer(stop_words="english")

tfidf_matrix = vectorizer.fit_transform(df["combined"])

similarity = cosine_similarity(tfidf_matrix)

def recommend(movie_title, top_n=4):
    if movie_title not in df["original_title"].values:
       return["Movie not found"]

    idx = df[df["original_title"] == movie_title].index[0]

    scores = list(enumerate(similarity[idx]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    movie_indices = [i[0]  for i in scores[1:top_n+1]]

    return df["original_title"].iloc[movie_indices].tolist()




