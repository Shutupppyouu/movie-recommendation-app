import pickle
import streamlit as st
import pickle 
from sklearn.metrics.pairwise import cosine_similarity

movies = pickle.load(open('movies.pkl', 'rb'))
similarity = pickle.load(open('similarity.pkl', 'rb'))

st.title("Movie Recommendation System")

selected_movie = st.selectbox(
    "Choose a movie to get recommendations:",
    movies['title'].values
)

def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    movie_list = sorted(list(enumerate(distances)), reverse = True, key = lambda x: x[1])[1:6]
    recommend_movies = []
    for i in movie_list:
        recommend_movies.append(movies.iloc[i[0]].title)
    return recommend_movies

if st.button("Recommend"):
    recommendations = recommend(selected_movie)
    st.subheader("Top 5 Similar Movies:")
    for movie in recommendations:
        st.write(movie)