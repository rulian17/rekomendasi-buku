"""
Script untuk membersihkan dan membenarkan kolom BAHASA di Data_Buku.csv
Menangani typo, variasi penulisan, dan format yang tidak konsisten
"""

import pandas as pd
import re

print("="*80)
print("CLEANING BAHASA COLUMN")
print("="*80)

# Load data
print("\n[1/5] Loading data...")
df = pd.read_csv('Data_Buku.csv', sep=';', on_bad_lines='skip', encoding='latin-1')
print(f"[OK] {len(df)} rows loaded")

# Show original values
print("\n[2/5] Original BAHASA values:")
print("\nUnique values (first 20):")
unique_bahasa = df['bahasa'].value_counts()
for i, (bahasa, count) in enumerate(unique_bahasa.head(20).items()):
    print(f"  {i+1:2d}. '{bahasa}' : {count:5d} records")

# Create mapping untuk standardisasi
print("\n[3/5] Creating standardization mapping...")

bahasa_mapping = {
    # English variations
    'english': 'english',
    'English': 'english',
    'ENGLISH': 'english',
    'eng': 'english',
    'ENG': 'english',
    'inggris': 'english',
    'Inggris': 'english',
    'INGGRIS': 'english',
    'english ': 'english',
    ' english': 'english',
    'englsih': 'english',  # typo
    'inggri': 'english',   # typo
    
    # Indonesian variations
    'indonesia': 'indonesian',
    'Indonesian': 'indonesian',
    'INDONESIAN': 'indonesian',
    'indonesian': 'indonesian',
    'ind': 'indonesian',
    'IND': 'indonesian',
    'id': 'indonesian',
    'ID': 'indonesian',
    'indonesiam': 'indonesian',  # typo
    'indo': 'indonesian',
    'INDO': 'indonesian',
    'indonesia ': 'indonesian',
    ' indonesia': 'indonesian',
    
    # Other languages (selain Indonesia dan English -> other)
    'arabic': 'other',
    'Arabic': 'other',
    'ARABIC': 'other',
    'arab': 'other',
    'Arab': 'other',
    'ARAB': 'other',
    'ar': 'other',
    'AR': 'other',
    'arabik': 'other',
    'arabian': 'other',
    'arabic ': 'other',
    ' arabic': 'other',
      
    'belanda': 'other',
    
    'jepang': 'other',
    
 
}

# Clean function
def clean_bahasa(value):
    """Clean dan standardize bahasa value"""
    if pd.isna(value):
        return 'unknown'
    
    # Convert to string dan strip
    value_str = str(value).strip()
    
    # Check mapping
    if value_str in bahasa_mapping:
        return bahasa_mapping[value_str]
    
    # Case insensitive check
    value_lower = value_str.lower().strip()
    if value_lower in bahasa_mapping:
        return bahasa_mapping[value_lower]
    
    # Fallback: return lowercase
    return value_lower if value_str else 'unknown'

# Apply cleaning
print("\n[4/5] Applying standardization...")
df['bahasa_clean'] = df['bahasa'].apply(clean_bahasa)

# Show results
print("\nCleaned BAHASA values:")
print("\nUnique values after cleaning:")
cleaned_bahasa = df['bahasa_clean'].value_counts()
for i, (bahasa, count) in enumerate(cleaned_bahasa.items()):
    print(f"  {i+1:2d}. '{bahasa}' : {count:5d} records")

# Replace old column
print("\n[5/5] Updating dataframe...")
df['BAHASA'] = df['bahasa_clean']
df = df.drop('bahasa_clean', axis=1)

# Save
output_file = 'Data_Buku_cleaned.csv'
print(f"\nSaving to {output_file}...")
df.to_csv(output_file, sep=',', index=False)
print(f"[OK] File saved: {output_file}")

# Summary
print("\n" + "="*80)
print("CLEANING SUMMARY")
print("="*80)
print(f"\nTotal rows processed: {len(df)}")
print(f"Unique bahasa values: {df['bahasa'].nunique()}")

print("\nFinal BAHASA distribution:")
for bahasa, count in df['bahasa'].value_counts().items():
    pct = (count / len(df)) * 100
    print(f"  {bahasa:20s}: {count:6d} ({pct:5.1f}%)")

print("\n" + "="*80)
print("DONE! Use Data_Buku_cleaned.csv for next steps")
print("="*80)
