import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
from io import StringIO
import zipfile
import os

def download_and_prepare_data():
    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    response = requests.get(url)
    with open("ml-latest-small.zip", "wb") as f:
        f.write(response.content)
    with zipfile.ZipFile("ml-latest-small.zip", "r") as zip_ref:
        zip_ref.extractall(".")
    print("chill")
    movies_df = pd.read_csv("ml-latest-small/movies.csv")
    ratings_df = pd.read_csv("ml-latest-small/ratings.csv")
    os.remove("ml-latest-small.zip")
    return movies_df, ratings_df

def prepare_movie_features(movies_df):
    movies_df['year'] = movies_df['title'].str.extract(r'\((\d{4})\)').fillna('Unknown')
    movies_df['clean_title'] = movies_df['title'].str.replace(r'\s*\(\d{4}\)\s*', "", regex=True)
    movies_df['genres_list'] = movies_df['genres'].str.split('|')
    movies_df['soup'] = movies_df['genres'] + ' ' + movies_df['year'].astype(str)
    return movies_df

def create_content_based_recommender(movies_df):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies_df['soup'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(movies_df.index, index=movies_df['clean_title']).drop_duplicates()
    return cosine_sim, indices

def get_content_based_recommendations(title, movies_df, cosine_sim, indices, n=5):
    title = title.strip()
    if title not in indices:
        close_matches = movies_df[movies_df['clean_title'].str.contains(title, case=False)]
        if len(close_matches) > 0:
            title = close_matches.iloc[0]['clean_title']
            print(f"Exact title not found. Using closest match: '{title}'")
        else:
            return f"Movie '{title}' not found in the database."
    try:
        idx = indices[title]
    except KeyError:
        return f"Movie '{title}' not found in the database."
        
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    recommendations = []
    for i, movie_idx in enumerate(movie_indices):
        movie_info = movies_df.iloc[movie_idx]
        recommendations.append({
            'title': movie_info['title'],
            'genres': movie_info['genres'],
            'similarity': sim_scores[i][1]
        })
    return recommendations

def create_collaborative_filtering_recommender(movies_df, ratings_df):
    user_movie_matrix = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')
    user_movie_matrix = user_movie_matrix.fillna(0)
    movie_similarity = user_movie_matrix.corr(method='pearson')
    return movie_similarity

def get_collaborative_recommendations(movie_id, movies_df, movie_similarity, n=5):
    if movie_id not in movie_similarity.columns:
        return f"Movie ID {movie_id} not found in the database."
    similar_scores = movie_similarity[movie_id].sort_values(ascending=False)
    similar_movies = similar_scores.iloc[1:n+1]
    recommendations = []
    for idx, score in similar_movies.items():
        movie_info = movies_df[movies_df['movieId'] == idx].iloc[0]
        recommendations.append({
            'title': movie_info['title'],
            'genres': movie_info['genres'],
            'similarity': score
        })
    return recommendations

def find_movie_id(title, movies_df):
    matches = movies_df[movies_df['clean_title'].str.contains(title, case=False)]
    if len(matches) == 0:
        return None
    return matches.iloc[0]['movieId']

def main():
    print("Movie Recommendation System")
    print("===========================")
    try:
        movies_df, ratings_df = download_and_prepare_data()
        movies_df = prepare_movie_features(movies_df)
        cosine_sim, indices = create_content_based_recommender(movies_df)
        movie_similarity = create_collaborative_filtering_recommender(movies_df, ratings_df)
        print("\nDouble chill!")
        
        while True:
            print("\nEnter a movie title to get recommendations (or 'quit' to exit):")
            user_input = input(">")
            if user_input.lower() == 'quit':
                break
                
            print("\nContent-based recommendations (similar genres/features):")
            recommendations = get_content_based_recommendations(user_input, movies_df, cosine_sim, indices)
            if isinstance(recommendations, str):
                print(recommendations)
            else:
                for i, rec in enumerate(recommendations, 1):
                    print(f"{i}. {rec['title']} - Genres: {rec['genres']} - Similarity: {rec['similarity']:.2f}")
                    
            movie_id = find_movie_id(user_input, movies_df)
            if movie_id:
                print("\nCollaborative filtering recommendations (what similar users liked):")
                recommendations = get_collaborative_recommendations(movie_id, movies_df, movie_similarity)
                if isinstance(recommendations, str):
                    print(recommendations)
                else:
                    for i, rec in enumerate(recommendations, 1):
                        print(f"{i}. {rec['title']} - Genres: {rec['genres']} - Similarity: {rec['similarity']:.2f}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()