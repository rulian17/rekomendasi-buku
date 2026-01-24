import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import pickle
import seaborn as sns
from collections import defaultdict

def load_tfidf_data():
    """Memuat data dan model TF-IDF yang diperlukan"""
    print("Memuat data TF-IDF...")
    # Memuat dataset
    df = pd.read_csv('Data_Buku_preprocessed.csv', sep=',')
    
    # Memuat TF-IDF matrix dan vectorizer
    with open('tfidf_matrix.pkl', 'rb') as f:
        tfidf_matrix = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    
    return df, tfidf_matrix, vectorizer

def load_word2vec_data():
    """Memuat data dan model Word2Vec yang diperlukan"""
    print("Memuat data Word2Vec...")
    # Memuat dataset
    df = pd.read_csv('Data_Buku_preprocessed.csv', encoding='latin-1')
    
    # Memuat Word2Vec model
    try:
        with open('word2vec_model.pkl', 'rb') as f:
            word2vec_model = pickle.load(f)
        return df, word2vec_model
    except:
        print("⚠ File word2vec_model.pkl tidak ditemukan!")
        return None, None

def create_wordcloud(tfidf_matrix, vectorizer, output_path):
    """Membuat word cloud dari nilai TF-IDF"""
    print("Membuat word cloud...")
    
    # Mengambil rata-rata TF-IDF untuk setiap kata
    tfidf_means = np.array(tfidf_matrix.mean(axis=0)).flatten()
    
    # Membuat dictionary kata dan bobotnya
    word_weights = {word: weight for word, weight in 
                   zip(vectorizer.get_feature_names_out(), tfidf_means)}
    
    # Membuat dan menyimpan word cloud
    wordcloud = WordCloud(width=1600, height=800,
                         background_color='white',
                         colormap='viridis',
                         max_words=100)
    
    wordcloud.generate_from_frequencies(word_weights)
    
    plt.figure(figsize=(20,10))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud berdasarkan Nilai TF-IDF', pad=20, size=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def create_top_terms_barchart(tfidf_matrix, vectorizer, output_path, top_n=10):
    """Membuat bar chart untuk top N kata dengan nilai TF-IDF tertinggi"""
    print("Membuat bar chart untuk top terms...")
    
    # Mengambil rata-rata TF-IDF untuk setiap kata
    tfidf_means = np.array(tfidf_matrix.mean(axis=0)).flatten()
    
    # Mendapatkan top N kata
    top_indices = tfidf_means.argsort()[-top_n:][::-1]
    top_words = vectorizer.get_feature_names_out()[top_indices]
    top_weights = tfidf_means[top_indices]
    
    # Membuat bar chart
    plt.figure(figsize=(15, 10))
    # Membalik urutan untuk menampilkan dari atas ke bawah
    bars = plt.barh(range(top_n-1, -1, -1), top_weights, align='center')
    plt.yticks(range(top_n-1, -1, -1), top_words)
    
    # Menambahkan nilai di setiap bar
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height()/2,
                f'{width:.3f}', ha='left', va='center', fontsize=10)
    
    plt.title('Top 10 Kata berdasarkan Nilai TF-IDF', pad=20)
    plt.xlabel('Rata-rata Nilai TF-IDF')
    plt.ylabel('Kata')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

# ============================================================================
# WORD2VEC VISUALIZATION FUNCTIONS
# ============================================================================

def create_word2vec_wordcloud(word2vec_model, output_path):
    """Membuat word cloud dari Word2Vec word importance (frequency * magnitude)"""
    print("Membuat word cloud Word2Vec...")
    
    # Hitung word importance berdasarkan magnitude vector
    word_weights = {}
    for word in word2vec_model.wv.index_to_key:
        # Magnitude = panjang vektor
        magnitude = np.linalg.norm(word2vec_model.wv[word])
        word_weights[word] = magnitude
    
    # Normalisasi weights
    max_weight = max(word_weights.values())
    word_weights = {word: weight/max_weight for word, weight in word_weights.items()}
    
    # Membuat word cloud
    wordcloud = WordCloud(width=1600, height=800,
                         background_color='white',
                         colormap='plasma',
                         max_words=100,
                         prefer_horizontal=0.7)
    
    wordcloud.generate_from_frequencies(word_weights)
    
    plt.figure(figsize=(20, 10))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud berdasarkan Word2Vec (Semantic Importance)', pad=20, size=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def create_word2vec_top_terms_barchart(word2vec_model, output_path, top_n=10):
    """Membuat bar chart untuk top N kata dengan magnitude vector tertinggi"""
    print("Membuat bar chart untuk top terms Word2Vec...")
    
    # Hitung word magnitude
    word_magnitudes = {}
    for word in word2vec_model.wv.index_to_key:
        magnitude = np.linalg.norm(word2vec_model.wv[word])
        word_magnitudes[word] = magnitude
    
    # Sort dan ambil top N
    sorted_words = sorted(word_magnitudes.items(), key=lambda x: x[1], reverse=True)
    top_words = [word for word, _ in sorted_words[:top_n]]
    top_magnitudes = [magnitude for _, magnitude in sorted_words[:top_n]]
    
    # Membuat bar chart
    plt.figure(figsize=(15, 10))
    bars = plt.barh(range(top_n-1, -1, -1), top_magnitudes, align='center', color='steelblue')
    plt.yticks(range(top_n-1, -1, -1), top_words)
    
    # Menambahkan nilai di setiap bar
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height()/2,
                f'{width:.3f}', ha='left', va='center', fontsize=10)
    
    plt.title('Top 10 Kata berdasarkan Word2Vec (Vector Magnitude)', pad=20, size=16)
    plt.xlabel('Vector Magnitude')
    plt.ylabel('Kata')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    # Membuat direktori results jika belum ada
    import os
    if not os.path.exists('results'):
        os.makedirs('results')
    
    # ========== TF-IDF VISUALIZATION ==========
    print("=" * 80)
    print("VISUALISASI TF-IDF")
    print("=" * 80)
    
    df_tfidf, tfidf_matrix, vectorizer = load_tfidf_data()
    
    print("\nMembuat visualisasi TF-IDF...")
    create_wordcloud(tfidf_matrix, vectorizer, 'results/tfidf_wordcloud.png')
    create_top_terms_barchart(tfidf_matrix, vectorizer, 'results/tfidf_top_terms.png')
    
    print("✓ Visualisasi TF-IDF selesai!")
    
    # ========== WORD2VEC VISUALIZATION ==========
    print("\n" + "=" * 80)
    print("VISUALISASI WORD2VEC")
    print("=" * 80)
    
    df_w2v, word2vec_model = load_word2vec_data()
    
    if word2vec_model is not None:
        print("\nMembuat visualisasi Word2Vec...")
        create_word2vec_wordcloud(word2vec_model, 'results/word2vec_wordcloud.png')
        create_word2vec_top_terms_barchart(word2vec_model, 'results/word2vec_top_terms.png')
        
        print("✓ Visualisasi Word2Vec selesai!")
    else:
        print("⚠ Skipping Word2Vec visualization - file model tidak ditemukan")
    
    # ========== SUMMARY ==========
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("\n✓ Semua visualisasi selesai! File hasil tersimpan di folder 'results':")
    print("\n📊 TF-IDF Visualizations:")
    print("   1. tfidf_wordcloud.png - Word cloud dari kata-kata berdasarkan nilai TF-IDF")
    print("   2. tfidf_top_terms.png - Bar chart 10 kata dengan nilai TF-IDF tertinggi")
    print("\n📊 Word2Vec Visualizations:")
    print("   3. word2vec_wordcloud.png - Word cloud berdasarkan semantic importance")
    print("   4. word2vec_top_terms.png - Bar chart 10 kata dengan magnitude tertinggi")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()