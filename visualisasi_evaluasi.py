import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics.pairwise import cosine_similarity
plt.style.use('seaborn')

def load_tfidf_data():
    """Memuat data dan model TF-IDF yang diperlukan"""
    print("Memuat data TF-IDF...")
    # Memuat dataset dari file CSV
    df = pd.read_csv('Data_Buku_preprocessed.csv', sep=',')
    
    # Memuat matriks similaritas dari file pickle
    with open('cosine_similarity_matrix.pkl', 'rb') as f:
        similarity_matrix = pickle.load(f)
    
    return df, similarity_matrix

def load_word2vec_data():
    """Memuat data dan model Word2Vec yang diperlukan"""
    print("Memuat data Word2Vec...")
    try:
        df = pd.read_csv('Data_Buku_preprocessed.csv', encoding='latin-1')
        
        with open('word2vec_similarity_matrix.pkl', 'rb') as f:
            similarity_matrix = pickle.load(f)
        
        return df, similarity_matrix
    except Exception as e:
        print(f"⚠ Error memuat Word2Vec: {e}")
        return None, None

def create_similarity_heatmap(df, similarity_matrix, title, output_file):
    """
    Membuat heatmap yang menunjukkan skor similaritas untuk 15 buku pertama
    """
    print(f"Membuat heatmap similaritas ({title})...")
    
    # Mengambil 10 buku pertama
    sample_size = min(10, len(df))
    sample_df = df.head(sample_size)
    
    # Mengambil matriks similaritas untuk sampel
    sample_similarity = similarity_matrix[:sample_size, :sample_size]
    
    # Membuat label dengan judul buku (diperpendek jika terlalu panjang)
    if 'judul' in sample_df.columns:
        col = 'judul'
    else:
        col = 'judul_utama'
    
    labels = [f"{i+1}. {title[:30]}..." if len(title) > 30 else f"{i+1}. {title}" 
             for i, title in enumerate(sample_df[col])]
    
    # Pilih colormap berdasarkan method
    if 'Word2Vec' in title:
        cmap = 'Blues'
    else:
        cmap = 'YlOrRd'
    
    # Membuat heatmap
    plt.figure(figsize=(15, 12))
    sns.heatmap(sample_similarity, 
                annot=True, 
                fmt='.2f', 
                cmap=cmap,
                xticklabels=labels,
                yticklabels=labels)
    
    plt.title(f'Heatmap Similaritas Cosine - {title} (10 Sampel Buku)', pad=20)
    plt.xlabel('ID Buku')
    plt.ylabel('ID Buku')
    
    # Memutar label sumbu x untuk keterbacaan yang lebih baik
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Menyimpan plot
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def create_evaluation_comparison(output_file):
    """Membuat bar chart perbandingan evaluation metrics TF-IDF dan Word2Vec"""
    print("Membuat perbandingan evaluasi...")
    
    # Data evaluasi dari hasil actual
    methods = ['TF-IDF', 'Word2Vec']
    precision = [81.51, 84.12]
    recall = [96.92, 94.33]
    
    x = np.arange(len(methods))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, precision, width, label='Precision', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, recall, width, label='Recall', color='coral', alpha=0.8)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Perbandingan Evaluasi: TF-IDF vs Word2Vec', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend(fontsize=11)
    ax.set_ylim([0, 100])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    # Create results directory if it doesn't exist
    import os
    if not os.path.exists('results'):
        os.makedirs('results')
    
    print("=" * 80)
    print("VISUALISASI EVALUASI - TF-IDF vs WORD2VEC")
    print("=" * 80)
    
    # ========== TF-IDF HEATMAP ==========
    print("\n[1/4] TF-IDF Similarity Heatmap")
    print("-" * 80)
    df_tfidf, sim_tfidf = load_tfidf_data()
    create_similarity_heatmap(df_tfidf, sim_tfidf, "TF-IDF", 'results/tfidf_similarity_heatmap.png')
    print("✓ Selesai")
    
    # ========== WORD2VEC HEATMAP ==========
    print("\n[2/4] Word2Vec Similarity Heatmap")
    print("-" * 80)
    df_w2v, sim_w2v = load_word2vec_data()
    if df_w2v is not None:
        create_similarity_heatmap(df_w2v, sim_w2v, "Word2Vec", 'results/word2vec_similarity_heatmap.png')
        print("✓ Selesai")
    else:
        print("⚠ Skipped - Word2Vec data tidak tersedia")
    
    # ========== EVALUATION COMPARISON ==========
    print("\n[3/3] Evaluation Metrics Comparison")
    print("-" * 80)
    create_evaluation_comparison('results/evaluation_comparison.png')
    print("✓ Selesai")
    
    # ========== SUMMARY ==========
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("\n✓ Semua visualisasi evaluasi selesai!")
    print("\n📊 File hasil tersimpan di folder 'results':")
    print("   1. tfidf_similarity_heatmap.png - Heatmap similaritas TF-IDF (10 sampel)")
    print("   2. word2vec_similarity_heatmap.png - Heatmap similaritas Word2Vec (10 sampel)")
    print("   3. evaluation_comparison.png - Perbandingan metrik evaluasi (Precision & Recall)")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
