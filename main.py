# ============================================
# Main Script - Analisis Sentimen Review
# Tokopedia di Google Play Store
# ============================================
# 
# Script ini menjalankan pipeline lengkap:
# 1. Scraping review dari Google Play Store
# 2. Preprocessing teks bahasa Indonesia
# 3. Klasifikasi sentimen dengan Naive Bayes
# 4. Evaluasi model
# 5. Visualisasi hasil
# ============================================

import sys
import os

# Tambahkan root project ke path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.scraping import scrape_reviews, save_raw_data
from src.preprocessing import preprocess_dataframe, save_processed_data
from src.sentiment import run_sentiment_pipeline
from src.visualisasi import create_all_visualizations
from src.utils import (
    setup_project_dirs,
    load_data,
    get_latest_raw_file,
    print_separator,
    display_dataframe_info,
    check_dependencies
)


def main():
    """
    Fungsi utama yang menjalankan seluruh pipeline analisis sentimen.
    """
    print_separator('ANALISIS SENTIMEN REVIEW TOKOPEDIA')
    print('Google Play Store Review Sentiment Analysis')
    print_separator()
    
    # ---- Step 0: Persiapan ----
    print_separator('STEP 0: Persiapan')
    setup_project_dirs()
    
    if not check_dependencies():
        print("[ERROR] Silakan install dependensi yang kurang terlebih dahulu.")
        return
    
    # ---- Step 1: Scraping Review ----
    print_separator('STEP 1: Scraping Review')
    
    # Cek apakah sudah ada data raw
    latest_raw = get_latest_raw_file()
    
    if latest_raw:
        print(f"[INFO] Ditemukan data raw: {latest_raw}")
        user_input = input("Gunakan data yang sudah ada? (y/n): ").strip().lower()
        
        if user_input == 'y':
            df_raw = load_data(latest_raw)
        else:
            df_raw = scrape_reviews(app_id='com.tokopedia.tkpd', count=3000)
            save_raw_data(df_raw)
    else:
        df_raw = scrape_reviews(app_id='com.tokopedia.tkpd', count=3000)
        save_raw_data(df_raw)
    
    if df_raw is None or len(df_raw) == 0:
        print("[ERROR] Tidak ada data untuk diproses.")
        return
    
    display_dataframe_info(df_raw, 'Data Raw')
    
    # ---- Step 2: Preprocessing ----
    print_separator('STEP 2: Preprocessing Teks')
    df_processed = preprocess_dataframe(df_raw)
    save_processed_data(df_processed)
    display_dataframe_info(df_processed, 'Data Processed')
    
    # ---- Step 3: Klasifikasi Sentimen ----
    print_separator('STEP 3: Klasifikasi Sentimen')
    pipeline_results = run_sentiment_pipeline(df_processed)
    
    # ---- Step 4: Visualisasi ----
    print_separator('STEP 4: Visualisasi')
    create_all_visualizations(
        df_processed,
        results=pipeline_results['results']
    )
    
    # ---- Selesai ----
    print_separator('PIPELINE SELESAI')
    print("\nHasil analisis telah disimpan:")
    print("  - Data processed : data/processed/reviews_processed.csv")
    print("  - Model          : output/model/model_sentiment.pkl")
    print("  - Vectorizer     : output/model/tfidf_vectorizer.pkl")
    print("  - Grafik         : output/grafik/")
    print("\nUntuk menjalankan dashboard Streamlit:")
    print("  streamlit run app.py")
    print_separator()


if __name__ == '__main__':
    main()
