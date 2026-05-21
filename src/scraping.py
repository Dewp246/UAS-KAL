# ============================================
# Modul Scraping Review Google Play Store
# ============================================

import pandas as pd
from google_play_scraper import Sort, reviews
from datetime import datetime
import os
import time


def scrape_reviews(app_id='com.tokopedia.tkpd', count=3000, lang='id', country='id'):
    """
    Scraping review aplikasi dari Google Play Store.
    
    Parameters:
    -----------
    app_id : str
        ID aplikasi di Google Play Store
    count : int
        Jumlah review yang ingin diambil
    lang : str
        Bahasa review
    country : str
        Negara asal review
    
    Returns:
    --------
    pd.DataFrame
        DataFrame berisi review yang telah di-scrape
    """
    print(f"[INFO] Memulai scraping review untuk: {app_id}")
    print(f"[INFO] Target jumlah review: {count}")
    
    all_reviews = []
    batch_size = 200  # Maksimal per batch
    continuation_token = None
    
    while len(all_reviews) < count:
        try:
            result, continuation_token = reviews(
                app_id,
                lang=lang,
                country=country,
                sort=Sort.NEWEST,
                count=min(batch_size, count - len(all_reviews)),
                continuation_token=continuation_token
            )
            
            if not result:
                print("[INFO] Tidak ada review lagi yang bisa diambil.")
                break
            
            all_reviews.extend(result)
            print(f"[INFO] Berhasil mengambil {len(all_reviews)} review...")
            
            # Delay untuk menghindari rate limiting
            time.sleep(1)
            
        except Exception as e:
            print(f"[ERROR] Gagal scraping: {e}")
            break
    
    # Konversi ke DataFrame
    df = pd.DataFrame(all_reviews)
    
    # Pilih kolom yang diperlukan
    df_clean = df[['userName', 'score', 'content', 'at']].copy()
    df_clean.columns = ['username', 'score', 'review', 'date']
    
    # Format tanggal
    df_clean['date'] = pd.to_datetime(df_clean['date']).dt.strftime('%Y-%m-%d %H:%M:%S')
    
    # Hapus review kosong
    df_clean = df_clean.dropna(subset=['review'])
    df_clean = df_clean[df_clean['review'].str.strip() != '']
    df_clean = df_clean.reset_index(drop=True)
    
    print(f"[INFO] Total review yang berhasil di-scrape: {len(df_clean)}")
    return df_clean


def save_raw_data(df, output_dir='data/raw'):
    """
    Menyimpan data mentah ke file CSV.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame hasil scraping
    output_dir : str
        Direktori output
    
    Returns:
    --------
    str
        Path file yang disimpan
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'reviews_tokopedia_{timestamp}.csv'
    filepath = os.path.join(output_dir, filename)
    
    df.to_csv(filepath, index=False, encoding='utf-8-sig')
    print(f"[INFO] Data mentah disimpan ke: {filepath}")
    
    return filepath


if __name__ == '__main__':
    # Jalankan scraping
    df_reviews = scrape_reviews(count=3000)
    save_raw_data(df_reviews)
    print("[INFO] Proses scraping selesai.")
