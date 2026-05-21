# ============================================
# Modul Visualisasi Hasil Analisis Sentimen
# ============================================

import matplotlib
matplotlib.use('Agg')  # Backend non-interaktif untuk menyimpan file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wordcloud import WordCloud
from sklearn.metrics import ConfusionMatrixDisplay
from collections import Counter
import os

# Konfigurasi style matplotlib
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12


def create_output_dirs(output_dir='output/grafik'):
    """Membuat direktori output jika belum ada."""
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def plot_sentiment_pie(df, output_dir='output/grafik'):
    """
    Membuat pie chart distribusi sentimen.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame dengan kolom 'sentiment'
    output_dir : str
        Direktori untuk menyimpan grafik
    """
    create_output_dirs(output_dir)
    
    sentiment_counts = df['sentiment'].value_counts()
    colors = ['#2ecc71', '#f39c12', '#e74c3c']  # Hijau, Kuning, Merah
    
    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        sentiment_counts.values,
        labels=sentiment_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        textprops={'fontsize': 14},
        pctdistance=0.85,
        explode=[0.02] * len(sentiment_counts)
    )
    
    # Buat donut chart
    centre_circle = plt.Circle((0, 0), 0.60, fc='white')
    fig.gca().add_artist(centre_circle)
    
    ax.set_title('Distribusi Sentimen Review Tokopedia', fontsize=16, fontweight='bold', pad=20)
    
    # Tambahkan jumlah total di tengah
    ax.text(0, 0, f'Total\n{len(df)}', ha='center', va='center', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'pie_chart_sentimen.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Pie chart disimpan ke: {filepath}")


def plot_rating_bar(df, output_dir='output/grafik'):
    """
    Membuat bar chart distribusi rating.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame dengan kolom 'score'
    output_dir : str
        Direktori untuk menyimpan grafik
    """
    create_output_dirs(output_dir)
    
    rating_counts = df['score'].value_counts().sort_index()
    colors = ['#e74c3c', '#e67e22', '#f1c40f', '#27ae60', '#2ecc71']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        rating_counts.index.astype(str),
        rating_counts.values,
        color=colors,
        edgecolor='white',
        linewidth=1.5
    )
    
    # Tambahkan label pada setiap bar
    for bar, count in zip(bars, rating_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            str(count),
            ha='center', va='bottom',
            fontsize=12, fontweight='bold'
        )
    
    ax.set_xlabel('Rating (Bintang)', fontsize=14)
    ax.set_ylabel('Jumlah Review', fontsize=14)
    ax.set_title('Distribusi Rating Review Tokopedia', fontsize=16, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'bar_chart_rating.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Bar chart disimpan ke: {filepath}")


def plot_wordcloud(df, sentiment, output_dir='output/grafik'):
    """
    Membuat word cloud berdasarkan sentimen.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame dengan kolom 'review_clean' dan 'sentiment'
    sentiment : str
        Jenis sentimen ('positif' atau 'negatif')
    output_dir : str
        Direktori untuk menyimpan grafik
    """
    create_output_dirs(output_dir)
    
    # Filter data berdasarkan sentimen
    df_filtered = df[df['sentiment'] == sentiment]
    text = ' '.join(df_filtered['review_clean'].values)
    
    if not text.strip():
        print(f"[WARNING] Tidak ada teks untuk word cloud sentimen {sentiment}")
        return
    
    # Konfigurasi warna berdasarkan sentimen
    if sentiment == 'positif':
        colormap = 'Greens'
        bg_color = '#f0fff0'
    else:
        colormap = 'Reds'
        bg_color = '#fff0f0'
    
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color=bg_color,
        colormap=colormap,
        max_words=100,
        max_font_size=100,
        random_state=42,
        collocations=False
    ).generate(text)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(
        f'Word Cloud - Sentimen {sentiment.capitalize()}',
        fontsize=16, fontweight='bold', pad=20
    )
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, f'wordcloud_{sentiment}.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Word cloud {sentiment} disimpan ke: {filepath}")


def plot_confusion_matrix(cm, labels, output_dir='output/grafik'):
    """
    Membuat visualisasi confusion matrix.
    
    Parameters:
    -----------
    cm : np.ndarray
        Confusion matrix
    labels : list
        Label kelas
    output_dir : str
        Direktori untuk menyimpan grafik
    """
    create_output_dirs(output_dir)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Confusion matrix disimpan ke: {filepath}")


def show_eda_summary(df):
    """
    Menampilkan ringkasan Exploratory Data Analysis.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame yang sudah diproses
    """
    print("\n" + "=" * 50)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 50)
    
    # Jumlah review
    print(f"\nTotal review: {len(df)}")
    
    # Distribusi rating
    print("\n--- Distribusi Rating ---")
    rating_dist = df['score'].value_counts().sort_index()
    for rating, count in rating_dist.items():
        pct = count / len(df) * 100
        bar = '#' * int(pct / 2)
        print(f"  Bintang {rating}: {count:>4} ({pct:5.1f}%) {bar}")
    
    # Distribusi sentimen
    print("\n--- Distribusi Sentimen ---")
    sentiment_dist = df['sentiment'].value_counts()
    for sentiment, count in sentiment_dist.items():
        pct = count / len(df) * 100
        print(f"  {sentiment:>8}: {count:>4} ({pct:5.1f}%)")
    
    # Rata-rata rating
    print(f"\nRata-rata rating: {df['score'].mean():.2f}")
    
    # Review paling sering muncul
    print("\n--- Review Paling Sering Muncul ---")
    top_reviews = df['review'].value_counts().head(5)
    for idx, (review, count) in enumerate(top_reviews.items(), 1):
        review_short = review[:80] + '...' if len(str(review)) > 80 else review
        print(f"  {idx}. ({count}x) \"{review_short}\"")


def create_all_visualizations(df, results=None, output_dir='output/grafik'):
    """
    Membuat semua visualisasi sekaligus.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame yang sudah diproses
    results : dict, optional
        Hasil evaluasi model
    output_dir : str
        Direktori output
    """
    print("\n[INFO] Membuat visualisasi...")
    
    # EDA Summary
    show_eda_summary(df)
    
    # Pie chart sentimen
    plot_sentiment_pie(df, output_dir)
    
    # Bar chart rating
    plot_rating_bar(df, output_dir)
    
    # Word cloud positif dan negatif
    plot_wordcloud(df, 'positif', output_dir)
    plot_wordcloud(df, 'negatif', output_dir)
    
    # Confusion matrix (jika ada hasil evaluasi)
    if results and 'confusion_matrix' in results:
        labels = sorted(df['sentiment'].unique())
        plot_confusion_matrix(results['confusion_matrix'], labels, output_dir)
    
    print("\n[INFO] Semua visualisasi berhasil dibuat.")
