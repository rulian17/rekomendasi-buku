# Recommendation System - Sistem Rekomendasi Buku

Sistem rekomendasi buku menggunakan TF-IDF dan Word2Vec untuk InisLite library management system.

## 📚 Deskripsi Proyek

Aplikasi ini mengimplementasikan sistem rekomendasi buku berdasarkan semantic similarity untuk perpustakaan digital. Menggunakan dua metode text representation:
- **TF-IDF**: Frequency-based approach
- **Word2Vec**: Semantic embedding approach (Skip-Gram)

## 🗂️ Struktur File

```
skripsiku/
├── 0.clean_bahasa.py              # Pembersihan kolom BAHASA
├── 1.preprocessing.py             # Preprocessing text (tokenize, stemming)
├── 2.tf_idf.py                    # Generate TF-IDF similarity matrix
├── 2a.word2vec_id.py              # Generate Word2Vec similarity matrix
├── 3.evaluasi.py                  # Evaluasi TF-IDF
├── 3a.evaluasi_word2vec.py        # Evaluasi Word2Vec
├── 4.generate_similarity_pairs.py  # Generate rekomendasi pairs
├── visualisasi_representasi_text.py  # Visualisasi TF-IDF & Word2Vec
├── visualisasi_evaluasi.py        # Visualisasi perbandingan evaluasi
│
├── Data_Buku.csv                  # Data original
├── Data_Buku_clean.csv            # Data setelah cleaning bahasa
├── Data_Buku_preprocessed.csv     # Data setelah preprocessing
├── book_similarities.csv           # Output rekomendasi pairs
│
└── *.pkl files (similarity matrices & models)
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
# Clone repository
git clone https://github.com/username/skripsiku.git
cd skripsiku

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements_api.txt
```

### Workflow

```bash
# 1. Clean bahasa column
python 0.clean_bahasa.py

# 2. Preprocessing text
python 1.preprocessing.py

# 3. Generate similarity matrix (choose one):
python 2.tf_idf.py          # TF-IDF method
python 2a.word2vec_id.py    # Word2Vec method (Indonesian only)

# 4. Evaluate methods
python 3.evaluasi.py        # TF-IDF evaluation
python 3a.evaluasi_word2vec.py  # Word2Vec evaluation

# 5. Generate recommendation pairs
python 4.generate_similarity_pairs.py

# 6. Visualisasi hasil
python visualisasi_representasi_text.py  # Wordcloud & barchart
python visualisasi_evaluasi.py  # Perbandingan metode
```

## 📊 Hasil Evaluasi

**TF-IDF (26,266 buku - semua bahasa):**
- Precision: 81.51%
- Recall: 96.92%

**Word2Vec (18,983 buku - Indonesian only):**
- Precision: 84.12%
- Recall: 94.33%

Word2Vec menghasilkan presisi lebih tinggi berkat semantic understanding, meskipun dengan dataset yang lebih kecil (hanya buku Indonesia).

## 📝 Keterangan File

### Preprocessing
- **Input**: Data_Buku.csv
- **Process**: 
  - Tokenization (NLTK word_tokenize)
  - Stopword removal (Indonesian + English)
  - Stemming (Sastrawi for Indonesian, Snowball for English)
- **Output**: Data_Buku_preprocessed.csv

### TF-IDF
- **Algorithm**: TfidfVectorizer (sklearn)
- **Parameters**: ngram_range=(1,2)
- **Output**: 
  - tfidf_matrix.pkl
  - tfidf_vectorizer.pkl
  - cosine_similarity_matrix.pkl

### Word2Vec
- **Algorithm**: Skip-Gram (Gensim)
- **Parameters**: 
  - vector_size: 100
  - window: 5
  - min_count: 2
  - epochs: 5
- **Language**: Indonesian only (auto-filtered)
- **Output**:
  - word2vec_vectors.pkl
  - word2vec_model.pkl
  - word2vec_similarity_matrix.pkl

### Evaluasi
- **Metric**: Precision & Recall
- **Method**: Kategori matching dari top-5 rekomendasi
- **For each book**:
  - Ambil top 5 rekomendasi (exclude self)
  - Hitung berapa % yang kategorinya match
  - Rata-rata dari semua buku = final score

## 🛠️ Troubleshooting

### Error: UnicodeDecodeError
```python
# Gunakan encoding parameter
pd.read_csv('file.csv', encoding='latin-1')
```

### Error: Separator mismatch
Pastikan separator konsisten:
- Data input: `sep=','` (comma)
- Data processing output: `sep=','` (comma)

### Memory issue dengan similarity matrix
Untuk dataset besar, gunakan sparse matrices atau batch processing.

## 📚 Dependencies

- pandas: Data manipulation
- scikit-learn: TF-IDF & cosine similarity
- gensim: Word2Vec
- nltk: Text preprocessing
- sastrawi: Indonesian stemming
- matplotlib & seaborn: Visualisasi
- wordcloud: Word cloud generation

Lihat `requirements.txt` untuk versi lengkap.

## 🤝 Kontribusi

Pull requests welcome! Untuk perubahan major, buka issue dulu untuk diskusi.

## 📄 License

MIT License - lihat LICENSE file untuk detail.

## ✉️ Contact

Untuk pertanyaan atau masalah, buka issue di repository ini.

---

**Last Updated**: January 2026
**Version**: 1.0.0
