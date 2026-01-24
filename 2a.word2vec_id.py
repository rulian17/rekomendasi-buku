import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from tqdm import tqdm
from gensim.models import Word2Vec
import logging
import re

# Suppress Gensim logging
logging.getLogger('gensim').setLevel(logging.ERROR)

# Set language preference
LANGUAGE_FILTER = 'indonesian'  # Hanya gunakan buku berbahasa Indonesia

def create_book_features(df):
    features = (df['judul_bersih'].astype(str) + ' ' + 
                df['kategori_bersih'].astype(str)).tolist()
    return features

def is_likely_indonesian(word):
    # List suffix umum Bahasa Indonesia
    indonesian_suffixes = ['an', 'kan', 'i', 'nya', 'ku', 'mu', 'kami', 
                          'kita', 'mereka', 'nya', 'nya']
    
    # List prefix umum Bahasa Indonesia
    indonesian_prefixes = ['me', 'ber', 'ke', 'per', 'se', 'pra', 'ter']
    
    # List common Indonesian stop words (tidak dihilangkan, tapi sebagai indikator)
    common_id_words = ['yang', 'dan', 'di', 'ke', 'dari', 'untuk', 'dengan',
                      'ini', 'itu', 'adalah', 'telah', 'akan', 'dapat', 'pada',
                      'oleh', 'tapi', 'atau', 'seperti', 'antara', 'melalui',
                      'saat', 'sudah', 'juga', 'pula', 'saja', 'lebih', 'lagi']
    
    word_lower = word.lower()
    
    # Jika kata sangat pendek, anggap ambiguous
    if len(word_lower) <= 2:
        return True
    
    # Jika cocok dengan common ID words
    if word_lower in common_id_words:
        return True
    
    # Jika memiliki suffix/prefix Indonesia typical
    for suffix in indonesian_suffixes:
        if word_lower.endswith(suffix) and len(word_lower) > len(suffix) + 1:
            return True
    
    for prefix in indonesian_prefixes:
        if word_lower.startswith(prefix) and len(word_lower) > len(prefix) + 1:
            return True
    
    # Jika mengandung karakter non-ASCII (umum di Bahasa Indonesia)
    if any(ord(c) > 127 for c in word_lower):
        return True
    
    return True  # Default: terima semua kata (karena dataset sudah di-filter)

def prepare_corpus(corpus):
    print("Mempersiapkan corpus untuk training...")
    
    sentences = []
    word_count = 0
    word_filtered = 0
    
    for text in tqdm(corpus, desc="Preprocessing corpus"):
        # Split menjadi kata-kata
        words = text.lower().split()
        
        # Filter: ambil kata yang panjangnya > 1 karakter
        filtered_words = []
        for w in words:
            word_count += 1
            # Hapus punctuation dari edges
            w_clean = re.sub(r'^[^\w]+|[^\w]+$', '', w)
            
            # Filter berdasarkan:
            # 1. Panjang > 1 karakter
            # 2. Berisi minimal satu letter
            if len(w_clean) > 1 and any(c.isalpha() for c in w_clean):
                filtered_words.append(w_clean)
        
        word_filtered += word_count - len(filtered_words)
        
        if filtered_words:  # Jika ada kata
            sentences.append(filtered_words)
    
    print(f"✓ Total sentences: {len(sentences)}")
    print(f"✓ Total words processed: {word_count}")
    print(f"✓ Words filtered out: {word_filtered}")
    return sentences

def train_word2vec_model(sentences, vector_size=100, window=5, min_count=2, workers=4):
   
    print(f"\nTraining Word2Vec model...")
    print(f"  Vector size: {vector_size}d")
    print(f"  Window: {window}")
    print(f"  Min count: {min_count}")
    print(f"  Workers: {workers}")
    
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,    # Dimensi embedding
        window=window,              # Context window
        min_count=min_count,        # Minimum word frequency
        workers=workers,            # Parallel processing
        sg=1,                       # Skip-Gram algorithm (1 = Skip-Gram, 0 = CBOW)
        epochs=5                    # Number of training epochs
    )
    
    print(f"✓ Model trained successfully")
    print(f"  Vocabulary size: {len(model.wv)}")
    print(f"  Vector dimension: {model.vector_size}d")
    
    return model

def get_document_vector(words, model, vector_size=100):
    # Filter words yang ada di vocabulary
    vectors = [model.wv[word] for word in words if word in model.wv]
    
    if len(vectors) == 0:
        # Jika tidak ada word yang cocok, return zero vector
        return np.zeros(vector_size)
    
    # Average dari semua word vectors
    document_vector = np.mean(vectors, axis=0)
    
    return document_vector

def create_word2vec_embeddings(df, model, corpus):
    print("\nMembuat embedding untuk semua buku menggunakan Word2Vec...")
    
    n_books = len(corpus)
    vector_size = model.vector_size
    vectors_matrix = np.zeros((n_books, vector_size))
    
    for idx, text in enumerate(tqdm(corpus, desc="Embedding")):
        # Split text menjadi words
        words = text.lower().split()
        
        # Dapatkan vector untuk dokumen ini
        vectors_matrix[idx] = get_document_vector(words, model, vector_size)
    
    print(f"✓ Embedding selesai: {vectors_matrix.shape}")
    return vectors_matrix

def save_model(obj, filename):
    with open(filename, 'wb') as f:
        pickle.dump(obj, f)
    print(f"✓ Tersimpan: {filename}")

def calculate_similarity(vectors_matrix):
    print("Menghitung cosine similarity matrix...")
    similarity = cosine_similarity(vectors_matrix)
    return similarity

if __name__ == "__main__":
    print("=" * 70)
    print("REPRESENTASI TEXT MENGGUNAKAN WORD2VEC BAHASA INDONESIA")
    print("=" * 70)
    
    # Step 1: Baca data buku
    print("\n[STEP 1] Baca Dataset Buku")
    print("-" * 70)
    print("Membaca Data_Buku_preprocessed.csv...")
    df = pd.read_csv('Data_Buku_preprocessed.csv', sep=',')
    print(f"✓ Data loaded: {len(df)} buku total")
    print(f"  Kolom: {list(df.columns)}")
    
    # Step 1b: Filter hanya buku berbahasa Indonesia
    print("\n[STEP 1b] Filter Buku Berbahasa Indonesia")
    print("-" * 70)
    print(f"Komposisi bahasa dalam dataset:")
    bahasa_dist = df['BAHASA'].value_counts()
    for lang, count in bahasa_dist.items():
        pct = (count / len(df)) * 100
        print(f"  - {lang}: {count} buku ({pct:.1f}%)")
    
    # Filter hanya Indonesia
    df_filtered = df[df['BAHASA'].str.lower() == 'indonesian'].copy()
    print(f"\n✓ Filter applied: {len(df_filtered)} buku BAHASA INDONESIA")
    print(f"  Buku yang dibuang (non-Indonesia): {len(df) - len(df_filtered)}")
    df = df_filtered
    
    # Step 2: Buat corpus
    print("\n[STEP 2] Persiapkan Corpus")
    print("-" * 70)
    corpus = create_book_features(df)
    print(f"✓ Corpus created: {len(corpus)} dokumen")
    
    # Step 3: Preprocessing corpus
    print("\n[STEP 3] Preprocessing Corpus")
    print("-" * 70)
    sentences = prepare_corpus(corpus)
    
    # Step 4: Train Word2Vec Model
    print("\n[STEP 4] Train Word2Vec Model")
    print("-" * 70)
    model = train_word2vec_model(
        sentences=sentences,
        vector_size=100,    # 100 dimensi
        window=5,           # Context window 5 words
        min_count=2,        # Minimum 2 occurrences
        workers=4           # 4 threads
    )
    
    # Step 5: Buat embedding
    print("\n[STEP 5] Buat Embedding Word2Vec")
    print("-" * 70)
    word2vec_vectors = create_word2vec_embeddings(df, model, corpus)
    
    # Step 6: Simpan vectors dan model
    print("\n[STEP 6] Simpan Vectors dan Model")
    print("-" * 70)
    save_model(word2vec_vectors, 'word2vec_vectors.pkl')
    save_model(model, 'word2vec_model.pkl')
    
    # Step 7: Hitung similarity
    print("\n[STEP 7] Hitung Similarity Matrix")
    print("-" * 70)
    similarity_matrix = calculate_similarity(word2vec_vectors)
    save_model(similarity_matrix, 'word2vec_similarity_matrix.pkl')
    
    print("\nProses selesai! File yang dihasilkan:")
    print("1. word2vec_vectors.pkl - Embedding vectors (26266, 100)")
    print("2. word2vec_model.pkl - Word2Vec model untuk inference")
    print("3. word2vec_similarity_matrix.pkl - Cosine similarity matrix")
