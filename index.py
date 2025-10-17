from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import pickle

movies = pd.read_csv("tmdb_5000_movies.csv")
movies = movies [['id', 'title', 'overview','genres', 'keywords']]

movies['tags'] = movies['overview'].fillna('') + " " + movies['genres'].fillna('') + " " + movies['keywords'].fillna('')

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

similarity = cosine_similarity(vectors)

pickle.dump(movies, open('movies.pkl', 'wb'))
pickle.dump(similarity, open('similarity.pkl', 'wb'))