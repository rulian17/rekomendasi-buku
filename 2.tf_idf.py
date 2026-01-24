
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from tqdm import tqdm

def create_book_features(df):
    """
    Menggabungkan fitur-fitur buku (judul dan kategori) untuk pembobotan
    """
    return (df['judul_bersih'].astype(str) + ' ' + 
            df['kategori_bersih'].astype(str)).tolist()

def save_model(obj, filename):
    """
    Menyimpan model ke file pickle
    """
    with open(filename, 'wb') as f:
        pickle.dump(obj, f)
    print(f"Model berhasil disimpan ke {filename}")

if __name__ == "__main__":
    print("Membaca data hasil preprocessing...")
    df = pd.read_csv('Data_Buku_preprocessed.csv', sep=',')
    
    print("Membuat fitur gabungan dari judul dan kategori...")
    corpus = create_book_features(df)
    
    print("Melakukan pembobotan TF-IDF...")
    vectorizer = TfidfVectorizer(ngram_range=(1,2))
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    print("Menyimpan model TF-IDF...")
    save_model(tfidf_matrix, 'tfidf_matrix.pkl')
    save_model(vectorizer, 'tfidf_vectorizer.pkl')
    
    print("Menghitung cosine similarity...")
    similarity_matrix = cosine_similarity(tfidf_matrix)
    save_model(similarity_matrix, 'cosine_similarity_matrix.pkl')
    
    print('\nProses selesai! File yang dihasilkan:')
    print('1. tfidf_matrix.pkl')
    print('2. tfidf_vectorizer.pkl')
    print('3. cosine_similarity_matrix.pkl')
