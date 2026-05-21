# ============================================
# Modul Preprocessing Text Bahasa Indonesia
# ============================================

import pandas as pd
import re
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import os

# Download resource NLTK yang diperlukan
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)


def lowercase_text(text):
    """Mengubah teks menjadi huruf kecil."""
    return text.lower()


def remove_url(text):
    """Menghapus URL dari teks."""
    return re.sub(r'https?://\S+|www\.\S+', '', text)


def remove_emoji(text):
    """Menghapus emoji dari teks."""
    emoji_pattern = re.compile(
        "["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        u"\U0001F680-\U0001F6FF"  # transport & map
        u"\U0001F1E0-\U0001F1FF"  # flags
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        u"\U0001f926-\U0001f937"
        u"\U00010000-\U0010ffff"
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.sub('', text)


def remove_numbers(text):
    """Menghapus angka dari teks."""
    return re.sub(r'\d+', '', text)


def remove_punctuation(text):
    """Menghapus tanda baca dari teks."""
    return text.translate(str.maketrans('', '', string.punctuation))


def remove_extra_whitespace(text):
    """Menghapus spasi berlebih dari teks."""
    return ' '.join(text.split())


def tokenize_text(text):
    """Tokenisasi teks menjadi list kata."""
    return word_tokenize(text)


def remove_stopwords(tokens):
    """
    Menghapus stopwords bahasa Indonesia dari list token.
    Menggabungkan stopwords NLTK dengan kata tambahan.
    """
    # Stopwords bawaan NLTK untuk bahasa Indonesia
    stop_words = set(stopwords.words('indonesian'))
    
    # Tambahan stopwords umum dalam review
    additional_stopwords = {
        'yg', 'nya', 'gak', 'ga', 'gk', 'udah', 'udh', 'aja', 'aj',
        'bgt', 'banget', 'tp', 'tapi', 'sm', 'sama', 'kalo', 'kalau',
        'dah', 'sih', 'dong', 'nih', 'tuh', 'loh', 'lah', 'kan',
        'kok', 'deh', 'ya', 'yaa', 'app', 'aplikasi'
    }
    stop_words.update(additional_stopwords)
    
    return [token for token in tokens if token not in stop_words]


def stem_tokens(tokens):
    """
    Melakukan stemming pada list token menggunakan Sastrawi.
    """
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    return [stemmer.stem(token) for token in tokens]


def preprocess_text(text):
    """
    Pipeline lengkap preprocessing teks.
    
    Parameters:
    -----------
    text : str
        Teks review yang akan diproses
    
    Returns:
    --------
    str
        Teks yang sudah diproses
    """
    if not isinstance(text, str) or text.strip() == '':
        return ''
    
    # Step 1: Lowercase
    text = lowercase_text(text)
    
    # Step 2: Hapus URL
    text = remove_url(text)
    
    # Step 3: Hapus emoji
    text = remove_emoji(text)
    
    # Step 4: Hapus angka
    text = remove_numbers(text)
    
    # Step 5: Hapus tanda baca
    text = remove_punctuation(text)
    
    # Step 6: Hapus spasi berlebih
    text = remove_extra_whitespace(text)
    
    # Step 7: Tokenisasi
    tokens = tokenize_text(text)
    
    # Step 8: Hapus stopwords
    tokens = remove_stopwords(tokens)
    
    # Step 9: Stemming
    tokens = stem_tokens(tokens)
    
    # Gabungkan kembali token menjadi string
    return ' '.join(tokens)


def add_sentiment_label(df):
    """
    Menambahkan label sentimen berdasarkan score rating.
    
    Aturan:
    - score >= 4 : positif
    - score == 3 : netral
    - score <= 2 : negatif
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame dengan kolom 'score'
    
    Returns:
    --------
    pd.DataFrame
        DataFrame dengan kolom 'sentiment' baru
    """
    def get_sentiment(score):
        if score >= 4:
            return 'positif'
        elif score == 3:
            return 'netral'
        else:
            return 'negatif'
    
    df['sentiment'] = df['score'].apply(get_sentiment)
    return df


def preprocess_dataframe(df, text_column='review'):
    """
    Melakukan preprocessing pada seluruh DataFrame.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame berisi review
    text_column : str
        Nama kolom yang berisi teks review
    
    Returns:
    --------
    pd.DataFrame
        DataFrame dengan kolom tambahan hasil preprocessing
    """
    print("[INFO] Memulai preprocessing teks...")
    print(f"[INFO] Jumlah data: {len(df)}")
    
    # Buat copy agar tidak mengubah data asli
    df_processed = df.copy()
    
    # Tambahkan label sentimen
    df_processed = add_sentiment_label(df_processed)
    print("[INFO] Label sentimen berhasil ditambahkan.")
    
    # Preprocessing teks
    total = len(df_processed)
    processed_texts = []
    
    for idx, text in enumerate(df_processed[text_column]):
        processed = preprocess_text(str(text))
        processed_texts.append(processed)
        
        # Tampilkan progress setiap 100 data
        if (idx + 1) % 100 == 0:
            print(f"[INFO] Progress: {idx + 1}/{total} review diproses...")
    
    df_processed['review_clean'] = processed_texts
    
    # Hapus baris dengan review kosong setelah preprocessing
    df_processed = df_processed[df_processed['review_clean'].str.strip() != '']
    df_processed = df_processed.reset_index(drop=True)
    
    print(f"[INFO] Preprocessing selesai. Data valid: {len(df_processed)}")
    return df_processed


def save_processed_data(df, output_dir='data/processed'):
    """
    Menyimpan data yang sudah diproses ke CSV.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame yang sudah diproses
    output_dir : str
        Direktori output
    
    Returns:
    --------
    str
        Path file yang disimpan
    """
    os.makedirs(output_dir, exist_ok=True)
    
    filepath = os.path.join(output_dir, 'reviews_processed.csv')
    df.to_csv(filepath, index=False, encoding='utf-8-sig')
    print(f"[INFO] Data terproses disimpan ke: {filepath}")
    
    return filepath


if __name__ == '__main__':
    # Contoh penggunaan
    sample_text = "Aplikasi Tokopedia bagus banget!! https://tokopedia.com harganya murah 123"
    print(f"Teks asli: {sample_text}")
    print(f"Hasil preprocessing: {preprocess_text(sample_text)}")
