import pandas as pd
import re
import string
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.stem import SnowballStemmer
import nltk
import sys
import time
import argparse
import random
import ast

# Inisialisasi stemmer
factory = StemmerFactory()
stemmer_id = factory.create_stemmer()
stemmer_en = SnowballStemmer('english')

# Gabungkan stopwords Indonesia dan Inggris
stop_words_id = set(stopwords.words('indonesian'))
stop_words_en = set(stopwords.words('english'))
all_stopwords = stop_words_id.union(stop_words_en)

def stem_token_by_language(word, language):
    """
    Stem token berdasarkan bahasa yang ditentukan
    language: 'indonesian', 'english', atau 'other'
    Untuk 'other', gunakan indonesian stemmer sebagai default
    """
    if language == 'english':
        return stemmer_en.stem(word)
    else:  # indonesian atau other
        return stemmer_id.stem(word)

def clean_text(text, is_kategori=False, language='indonesian'):
    """
    Membersihkan teks (judul atau kategori)
    is_kategori: True jika memproses kategori (perlakuan khusus untuk kategori)
    language: 'indonesian' atau 'english' untuk menentukan stemmer
    """
    if pd.isnull(text):
        return ''
    
    # 1. Case folding
    text = text.lower()
    
    # 2. Tokenizing
    tokens = word_tokenize(text)
    
    # 3. Filtering
    if is_kategori:
        # Untuk kategori: hapus stopwords, tanda baca, dan non-alpha (tanpa stemming)
        tokens = [word for word in tokens 
                 if word not in all_stopwords 
                 and word not in string.punctuation 
                 and word.isalpha()]
    else:
        # Untuk judul: hapus stopwords, tanda baca, dan non-alpha
        tokens = [word for word in tokens 
                 if word not in all_stopwords 
                 and word not in string.punctuation 
                 and word.isalpha()]
    
    # 4. Stemming (untuk judul dan kategori, gunakan language-based stemmer)
    tokens_stemmed = []
    for word in tokens:
        # Gunakan stemming berdasarkan language
        # Jika language='indonesian', gunakan Sastrawi
        # Jika language='english', gunakan Snowball Stemmer
        tokens_stemmed.append(stem_token_by_language(word, language))
    tokens = tokens_stemmed
    
    return ' '.join(tokens)


def preview_clean_text(text, is_kategori=False, language='indonesian'):
    """
    Menjalankan preprocessing namun mengembalikan tahapan intermediate untuk keperluan preview.
    Mengikuti logika yang sama dengan `clean_text` sehingga hasil akhir konsisten.
    language: 'indonesian' atau 'english' untuk menentukan stemmer
    """
    stages = {}
    if pd.isnull(text):
        stages['original'] = ''
        stages['casefold'] = ''
        stages['tokens'] = []
        stages['filtered'] = []
        stages['stemmed'] = []
        stages['final'] = ''
        return stages

    # Original
    stages['original'] = text

    # 1. Case folding
    casefold = text.lower()
    stages['casefold'] = casefold

    # 2. Tokenizing
    tokens = word_tokenize(casefold)
    stages['tokens'] = tokens

    # 3. Filtering
    if is_kategori:
        filtered = [word for word in tokens 
                   if word not in all_stopwords 
                   and word not in string.punctuation 
                   and word.isalpha()]
    else:
        filtered = [word for word in tokens
                    if word not in all_stopwords
                    and word not in string.punctuation
                    and word.isalpha()]
    stages['filtered'] = filtered

    # 4. Stemming (dengan language-based untuk judul dan kategori)
    stemmed = []
    for word in filtered:
        stemmed.append(stem_token_by_language(word, language))
    stages['stemmed'] = stemmed

    stages['final'] = ' '.join(stemmed)
    return stages

if __name__ == "__main__":
    print("Memulai preprocessing dengan WordNet dan Snowball Stemmer...")

    parser = argparse.ArgumentParser(description='Preprocessing dengan WordNet untuk deteksi bahasa dan Snowball untuk stemming')
    parser.add_argument('--preview', '-p', type=int, default=5,
                        help='Parameter untuk backward compatibility (tidak digunakan)')
    parser.add_argument('--sample-method', '-m', choices=['random', 'first'], default='random',
                        help='Parameter untuk backward compatibility (tidak digunakan)')
    parser.add_argument('--indices', '-i', type=str, default=None,
                        help='Parameter untuk backward compatibility (tidak digunakan)')
    args = parser.parse_args()

    # Download NLTK data
    print("Mengunduh NLTK data...")
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)

    # Baca data
    print("Membaca file CSV...")
    df = pd.read_csv('Data_Buku(1)_cleaned.csv', sep=',')
    total = len(df)

    # Proses judul
    print("\nMemproses judul...")
    judul_bersih = []
    for idx, judul in enumerate(df['judul'].astype(str)):
        language = df['bahasa'].iloc[idx]  # Langsung ambil dari kolom bahasa (sudah 'indonesian', 'english', atau 'other')
        # Normalisasi bahasa: jika 'other' atau tidak dikenal, gunakan 'indonesian' sebagai default
        if language not in ['indonesian', 'english']:
            language = 'indonesian'
        judul_bersih.append(clean_text(judul, is_kategori=False, language=language))
        percent = int(((idx + 1) / total) * 100)
        bar = ('#' * (percent // 2)).ljust(50)
        sys.stdout.write(f'\rPreprocessing judul: |{bar}| {percent}%')
        sys.stdout.flush()
    print()
    df['judul_bersih'] = judul_bersih

    # Proses kategori
    print("\nMemproses kategori...")
    kategori_bersih = []
    for idx, kategori in enumerate(df['kategori'].astype(str)):
        language = df['bahasa'].iloc[idx]  # Gunakan bahasa yang sama untuk kategori
        # Normalisasi bahasa: jika 'other' atau tidak dikenal, gunakan 'indonesian' sebagai default
        if language not in ['indonesian', 'english']:
            language = 'indonesian'
        kategori_bersih.append(clean_text(kategori, is_kategori=True, language=language))
        percent = int(((idx + 1) / total) * 100)
        bar = ('#' * (percent // 2)).ljust(50)
        sys.stdout.write(f'\rPreprocessing kategori: |{bar}| {percent}%')
        sys.stdout.flush()
    print()
    df['kategori_bersih'] = kategori_bersih

    # Simpan hasil preprocessing utama
    print("\nMenyimpan hasil preprocessing...")
    df.to_csv('Data_Buku_preprocessed.csv', index=False, sep=',')
    print('Preprocessing selesai. Hasil disimpan di Data_Buku_preprocessed.csv')

    # Menyimpan hasil tiap tahapan preprocessing ke CSV
    print("\nMenyimpan hasil tiap tahapan preprocessing ke CSV...")
    
    preprocessing_stages = []
    
    print("Mengumpulkan data tahapan preprocessing...")
    for idx in range(total):
        judul = df.iloc[idx]['judul']
        language = df.iloc[idx]['bahasa']
        # Normalisasi bahasa
        if language not in ['indonesian', 'english']:
            language = 'indonesian'
        
        # Proses judul dengan language-based stemming
        judul_stages = preview_clean_text(judul, is_kategori=False, language=language)
        
        preprocessing_stages.append({
            'index': idx,
            'bahasa': language,
            'judul_original': judul_stages.get('original', ''),
            'judul_casefold': judul_stages.get('casefold', ''),
            'judul_tokens': str(judul_stages.get('tokens', [])),
            'judul_filtered': str(judul_stages.get('filtered', [])),
            'judul_stemmed': str(judul_stages.get('stemmed', [])),
            'judul_final': judul_stages.get('final', ''),
        })
        
        percent = int(((idx + 1) / total) * 100)
        bar = ('#' * (percent // 2)).ljust(50)
        sys.stdout.write(f'\rMengumpulkan tahapan: |{bar}| {percent}%')
        sys.stdout.flush()
    
    print()
    
    # Buat DataFrame dan simpan ke CSV
    stages_df = pd.DataFrame(preprocessing_stages)
    stages_df.to_csv('preprocessing_stages.csv', index=False, sep=';')
    print('Hasil tiap tahapan preprocessing disimpan ke preprocessing_stages.csv')
    
    # Hitung statistik tiap tahapan
    print('\n' + '='*80)
    print('STATISTIK PREPROCESSING - JUMLAH KARAKTER DAN KATA PER TAHAPAN')
    print('='*80)
    
    stats = {
        'tahapan': ['Original', 'Case Folding', 'Tokens', 'Filtered', 'Stemmed', 'Final Saved'],
        'total_karakter': [0, 0, 0, 0, 0, 0],
        'total_kata': [0, 0, 0, 0, 0, 0],
        'rata_karakter': [0, 0, 0, 0, 0, 0],
        'rata_kata': [0, 0, 0, 0, 0, 0]
    }
    
    for idx in range(len(preprocessing_stages)):
        stages = preprocessing_stages[idx]
        
        # Original
        original_text = stages['judul_original']
        stats['total_karakter'][0] += len(original_text)
        stats['total_kata'][0] += len(original_text.split()) if original_text else 0
        
        # Case folding
        casefold_text = stages['judul_casefold']
        stats['total_karakter'][1] += len(casefold_text)
        stats['total_kata'][1] += len(casefold_text.split()) if casefold_text else 0
        
        # Tokens
        tokens_list = ast.literal_eval(stages['judul_tokens']) if stages['judul_tokens'] != '[]' else []
        tokens_str = ' '.join(tokens_list)
        stats['total_karakter'][2] += len(tokens_str)
        stats['total_kata'][2] += len(tokens_list)
        
        # Filtered
        filtered_list = ast.literal_eval(stages['judul_filtered']) if stages['judul_filtered'] != '[]' else []
        filtered_str = ' '.join(filtered_list)
        stats['total_karakter'][3] += len(filtered_str)
        stats['total_kata'][3] += len(filtered_list)
        
        # Stemmed
        stemmed_list = ast.literal_eval(stages['judul_stemmed']) if stages['judul_stemmed'] != '[]' else []
        stemmed_str = ' '.join(stemmed_list)
        stats['total_karakter'][4] += len(stemmed_str)
        stats['total_kata'][4] += len(stemmed_list)
        
        # Final saved
        final_text = stages['judul_final']
        stats['total_karakter'][5] += len(final_text)
        stats['total_kata'][5] += len(final_text.split()) if final_text else 0
    
    # Hitung rata-rata
    for i in range(6):
        stats['rata_karakter'][i] = stats['total_karakter'][i] / total if total > 0 else 0
        stats['rata_kata'][i] = stats['total_kata'][i] / total if total > 0 else 0
    
    # Tampilkan tabel statistik
    print(f"\n{'Tahapan':<20} {'Total Karakter':<20} {'Total Kata':<20} {'Rata-rata Karakter':<25} {'Rata-rata Kata':<20}")
    print('-'*105)
    for i in range(6):
        print(f"{stats['tahapan'][i]:<20} {stats['total_karakter'][i]:<20} {stats['total_kata'][i]:<20} {stats['rata_karakter'][i]:<25.2f} {stats['rata_kata'][i]:<20.2f}")
    
    print('\n' + '='*80)
    print('\nFile output yang dihasilkan:')
    print('1. Data_Buku_preprocessed.csv - Data hasil preprocessing (judul_bersih, kategori_bersih)')
    print('2. preprocessing_stages.csv - Detail tiap tahapan preprocessing per buku (dengan language-based stemming)')
    print('='*80)
