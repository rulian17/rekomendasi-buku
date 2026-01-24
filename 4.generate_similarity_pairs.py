import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

def load_model():
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('tfidf_matrix.pkl', 'rb') as f:
        tfidf_matrix = pickle.load(f)
    return vectorizer, tfidf_matrix

from tqdm import tqdm

def generate_similarity_pairs(df, tfidf_matrix, top_n=10):
    print("Menghitung matriks kemiripan...")
    cosine_sim = cosine_similarity(tfidf_matrix)
    all_pairs = []
    
    print(f"\nMenghasilkan {top_n} rekomendasi untuk setiap buku...")
    for i in tqdm(range(len(df))):
        sim_scores = [(j, cosine_sim[i][j]) for j in range(len(df)) if i != j]
        top_similar = sorted(sim_scores, key=lambda x: x[1], reverse=True)[:top_n]
        for idx, score in top_similar:
            pair = {
                'no_rfid': df.iloc[i]['no_rfid'],
                'judul': df.iloc[i]['judul'],
                'similar_no_rfid': df.iloc[idx]['no_rfid'],
                'similar_judul': df.iloc[idx]['judul'],
                'similarity_score': score
            }
            all_pairs.append(pair)
    similarity_df = pd.DataFrame(all_pairs)
    
    return similarity_df

def main():
    df = pd.read_csv('Data_Buku_preprocessed.csv', sep=',')
    vectorizer, tfidf_matrix = load_model()
    similarity_pairs = generate_similarity_pairs(df, tfidf_matrix, top_n=10)
    output_file = 'book_similarities.csv'
    similarity_pairs.to_csv(output_file, index=False)
    print(f"Similarity pairs saved to {output_file}")
    print("\nSample of similarity pairs:")
    print("\nFormat output:")
    print("1. no_rfid: ID buku yang dicari")
    print("2. judul: Judul buku yang dicari")
    print("3. similar_no_rfid: ID buku yang mirip")
    print("4. similar_judul: Judul buku yang mirip")
    print("5. similarity_score: Skor kemiripan (0-1)")
    print("\nContoh hasil:")
    print(similarity_pairs.head(10))

if __name__ == "__main__":
    main()
