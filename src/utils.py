# ============================================
# Modul Utilitas (Helper Functions)
# ============================================

import os
import pandas as pd
import sys


def setup_project_dirs():
    """
    Membuat struktur direktori project jika belum ada.
    """
    dirs = [
        'data/raw',
        'data/processed',
        'output/grafik',
        'output/model',
        'notebooks'
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    
    print("[INFO] Struktur direktori project siap.")


def load_data(filepath):
    """
    Memuat data dari file CSV.
    
    Parameters:
    -----------
    filepath : str
        Path ke file CSV
    
    Returns:
    --------
    pd.DataFrame
        DataFrame dari file CSV
    """
    if not os.path.exists(filepath):
        print(f"[ERROR] File tidak ditemukan: {filepath}")
        return None
    
    df = pd.read_csv(filepath, encoding='utf-8-sig')
    print(f"[INFO] Data berhasil dimuat: {filepath}")
    print(f"[INFO] Jumlah baris: {len(df)}, Jumlah kolom: {len(df.columns)}")
    
    return df


def get_latest_raw_file(raw_dir='data/raw'):
    """
    Mendapatkan file CSV terbaru dari direktori raw.
    
    Parameters:
    -----------
    raw_dir : str
        Direktori data mentah
    
    Returns:
    --------
    str atau None
        Path ke file terbaru, atau None jika tidak ada
    """
    if not os.path.exists(raw_dir):
        return None
    
    csv_files = [f for f in os.listdir(raw_dir) if f.endswith('.csv')]
    
    if not csv_files:
        return None
    
    # Urutkan berdasarkan waktu modifikasi
    csv_files.sort(
        key=lambda x: os.path.getmtime(os.path.join(raw_dir, x)),
        reverse=True
    )
    
    return os.path.join(raw_dir, csv_files[0])


def print_separator(title='', char='=', length=60):
    """
    Mencetak garis pemisah untuk output yang lebih rapi.
    
    Parameters:
    -----------
    title : str
        Judul yang ditampilkan
    char : str
        Karakter pemisah
    length : int
        Panjang garis
    """
    if title:
        print(f"\n{char * length}")
        print(f" {title}")
        print(f"{char * length}")
    else:
        print(char * length)


def _safe_print(text):
    """
    Mencetak teks dengan aman, mengganti karakter yang tidak bisa di-encode
    dengan tanda tanya (?) untuk menghindari UnicodeEncodeError di Windows.
    """
    encoded = text.encode(sys.stdout.encoding or 'utf-8', errors='replace')
    print(encoded.decode(sys.stdout.encoding or 'utf-8', errors='replace'))


def display_dataframe_info(df, name='DataFrame'):
    """
    Menampilkan informasi ringkas tentang DataFrame.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame yang ingin ditampilkan
    name : str
        Nama DataFrame
    """
    print_separator(f'Informasi {name}')
    print(f"Jumlah baris  : {len(df)}")
    print(f"Jumlah kolom  : {len(df.columns)}")
    print(f"Kolom         : {list(df.columns)}")
    print(f"\nTipe data:")
    _safe_print(df.dtypes.to_string())
    print(f"\nPreview data (5 baris pertama):")
    _safe_print(df.head().to_string())
    print(f"\nData kosong per kolom:")
    _safe_print(df.isnull().sum().to_string())


def check_dependencies():
    """
    Memeriksa apakah semua library yang diperlukan sudah terinstall.
    
    Returns:
    --------
    bool
        True jika semua dependensi terpenuhi
    """
    required = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'matplotlib': 'matplotlib',
        'sklearn': 'scikit-learn',
        'nltk': 'nltk',
        'Sastrawi': 'PySastrawi',
        'wordcloud': 'wordcloud',
        'streamlit': 'streamlit',
        'google_play_scraper': 'google-play-scraper',
        'joblib': 'joblib'
    }
    
    missing = []
    
    for module, package in required.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    
    if missing:
        print("[WARNING] Library berikut belum terinstall:")
        for pkg in missing:
            print(f"  - {pkg}")
        print(f"\nInstall dengan: pip install {' '.join(missing)}")
        return False
    
    print("[INFO] Semua dependensi terpenuhi.")
    return True
