import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_score, recall_score
import pickle
import sys

def evaluate_method(similarity_matrix, df, method_name):
    """
    Evaluasi precision dan recall untuk satu method
    """
    print(f'\n--- Evaluasi {method_name} ---')
    precisions = []
    recalls = []
    total = len(df)
    
    for idx_judul, judul_pilih in enumerate(df['judul_bersih']):
        kategori_acuan = str(df.iloc[idx_judul]['kategori_bersih']).strip().lower()
        skor = similarity_matrix.iloc[idx_judul].sort_values(ascending=False)
        rekomendasi = skor.iloc[1:6]  # Top 5 (exclude self)
        rekomendasi_judul = list(rekomendasi.index)
        
        # Create y_true based on kategori matching
        y_true = []
        for judul in rekomendasi_judul:
            if not df[df['judul_bersih'] == judul].empty:
                kategori = str(df[df['judul_bersih'] == judul]['kategori_bersih'].values[0]).strip().lower()
            else:
                kategori = None
            y_true.append(1 if kategori == kategori_acuan and kategori is not None else 0)
        
        y_pred = [1]*len(rekomendasi_judul)
        
        # Calculate metrics
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        
        precisions.append(precision)
        recalls.append(recall)
        
        percent = int(((idx_judul + 1) / total) * 100)
        bar = ('#' * (percent // 2)).ljust(50)
        sys.stdout.write(f'\rEvaluasi: |{bar}| {percent}%')
        sys.stdout.flush()
    
    print()
    avg_precision = sum(precisions) / len(precisions)
    avg_recall = sum(recalls) / len(recalls)
    
    results = {
        'method': method_name,
        'precision': avg_precision,
        'recall': avg_recall,
        'precisions': precisions,
        'recalls': recalls
    }
    
    return results

if __name__ == "__main__":
    print("=" * 70)
    print("EVALUASI TF-IDF")
    print("=" * 70)
    
    # Load data
    print("\nMembaca data...")
    df = pd.read_csv('Data_Buku_preprocessed.csv', sep=',')
    
    # Load TF-IDF similarity matrix
    print("Memuat TF-IDF model...")
    try:
        with open('cosine_similarity_matrix.pkl', 'rb') as f:
            tfidf_similarity = pickle.load(f)
        tfidf_similarity_df = pd.DataFrame(tfidf_similarity, index=df['judul_bersih'], columns=df['judul_bersih'])
        tfidf_results = evaluate_method(tfidf_similarity_df, df, "TF-IDF")
    except Exception as e:
        print(f"[ERROR] Gagal load TF-IDF: {e}")
        tfidf_results = None
    
    
    # Print comparison results
    print("\n" + "=" * 70)
    print("HASIL EVALUASI")
    print("=" * 70)
    
    if tfidf_results:
        print(f"\nTF-IDF:")
        print(f"  Precision: {tfidf_results['precision']*100:.2f}%")
        print(f"  Recall: {tfidf_results['recall']*100:.2f}%")
    
    print("\n" + "=" * 70)
