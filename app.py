# ============================================
# Dashboard Streamlit - Analisis Sentimen
# Review Tokopedia
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import joblib
import os
import sys

# Tambahkan root project ke path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import preprocess_text

# ---- Konfigurasi Halaman ----
st.set_page_config(
    page_title="Analisis Sentimen Tokopedia",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---- Custom CSS untuk tampilan modern ----
st.markdown("""
<style>
    /* Font dan background */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .main-header h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        color: white;
    }
    
    .main-header p {
        font-size: 1rem;
        opacity: 0.9;
        margin-top: 0.5rem;
    }
    
    /* Metric card */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    }
    
    .metric-card h3 {
        font-size: 2rem;
        font-weight: 700;
        color: #2d3436;
        margin: 0;
    }
    
    .metric-card p {
        font-size: 0.9rem;
        color: #636e72;
        margin: 0.5rem 0 0 0;
    }
    
    /* Sentimen badge */
    .sentiment-positif {
        background-color: #00b894;
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    
    .sentiment-negatif {
        background-color: #e17055;
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    
    .sentiment-netral {
        background-color: #fdcb6e;
        color: #2d3436;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        padding-top: 2rem;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab"] {
        font-size: 1rem;
        font-weight: 500;
    }
    
    /* Divider */
    .section-divider {
        border-top: 2px solid #dfe6e9;
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ---- Fungsi Helper ----
@st.cache_resource
def load_model_cached():
    """Memuat model dan vectorizer dari file (cached)."""
    model_path = 'output/model/model_sentiment.pkl'
    vectorizer_path = 'output/model/tfidf_vectorizer.pkl'
    
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        return model, vectorizer
    return None, None


def create_sentiment_chart(df):
    """Membuat pie chart distribusi sentimen."""
    sentiment_counts = df['sentiment'].value_counts()
    colors = ['#00b894', '#fdcb6e', '#e17055']
    
    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        sentiment_counts.values,
        labels=sentiment_counts.index,
        autopct='%1.1f%%',
        colors=colors[:len(sentiment_counts)],
        startangle=90,
        textprops={'fontsize': 12}
    )
    centre_circle = plt.Circle((0, 0), 0.60, fc='white')
    fig.gca().add_artist(centre_circle)
    ax.set_title('Distribusi Sentimen', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def create_rating_chart(df):
    """Membuat bar chart distribusi rating."""
    rating_counts = df['score'].value_counts().sort_index()
    colors = ['#e74c3c', '#e67e22', '#f1c40f', '#27ae60', '#2ecc71']
    
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        rating_counts.index.astype(str),
        rating_counts.values,
        color=colors[:len(rating_counts)],
        edgecolor='white',
        linewidth=1.5
    )
    for bar, count in zip(bars, rating_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                str(count), ha='center', va='bottom', fontweight='bold')
    
    ax.set_xlabel('Rating', fontsize=12)
    ax.set_ylabel('Jumlah', fontsize=12)
    ax.set_title('Distribusi Rating', fontsize=14, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig


def create_wordcloud_fig(df, sentiment):
    """Membuat word cloud berdasarkan sentimen."""
    text_col = 'review_clean' if 'review_clean' in df.columns else 'review'
    df_filtered = df[df['sentiment'] == sentiment]
    text = ' '.join(df_filtered[text_col].dropna().values)
    
    if not text.strip():
        return None
    
    colormap = 'Greens' if sentiment == 'positif' else 'Reds'
    bg_color = '#f0fff0' if sentiment == 'positif' else '#fff0f0'
    
    wc = WordCloud(
        width=800, height=400,
        background_color=bg_color,
        colormap=colormap,
        max_words=80,
        random_state=42,
        collocations=False
    ).generate(text)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(f'Word Cloud - {sentiment.capitalize()}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def get_sentiment_badge(sentiment):
    """Menghasikan HTML badge untuk sentimen."""
    return f'<span class="sentiment-{sentiment}">{sentiment.upper()}</span>'


# ---- Header ----
st.markdown("""
<div class="main-header">
    <h1>Analisis Sentimen Review Tokopedia</h1>
    <p>Dashboard interaktif untuk analisis sentimen review Google Play Store</p>
</div>
""", unsafe_allow_html=True)


# ---- Sidebar ----
with st.sidebar:
    st.markdown("### Menu Navigasi")
    menu = st.radio(
        "Pilih halaman:",
        ["Dashboard", "Upload Dataset", "Prediksi Sentimen"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### Tentang")
    st.markdown("""
    Project analisis sentimen review
    aplikasi Tokopedia dari Google Play Store
    menggunakan Naive Bayes Classifier.
    """)
    st.markdown("---")
    st.markdown("Dibuat untuk tugas kuliah")


# ---- Halaman Dashboard ----
if menu == "Dashboard":
    # Coba muat data processed
    data_path = 'data/processed/reviews_processed.csv'
    
    if os.path.exists(data_path):
        df = pd.read_csv(data_path, encoding='utf-8-sig')
        
        # Metrik utama
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{len(df)}</h3>
                <p>Total Review</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_rating = df['score'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <h3>{avg_rating:.2f}</h3>
                <p>Rata-rata Rating</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            positif_pct = (df['sentiment'] == 'positif').sum() / len(df) * 100
            st.markdown(f"""
            <div class="metric-card">
                <h3>{positif_pct:.1f}%</h3>
                <p>Review Positif</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            negatif_pct = (df['sentiment'] == 'negatif').sum() / len(df) * 100
            st.markdown(f"""
            <div class="metric-card">
                <h3>{negatif_pct:.1f}%</h3>
                <p>Review Negatif</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        
        # Visualisasi
        tab1, tab2, tab3 = st.tabs(["Sentimen", "Rating", "Word Cloud"])
        
        with tab1:
            col_left, col_right = st.columns([1, 1])
            with col_left:
                fig_sentiment = create_sentiment_chart(df)
                st.pyplot(fig_sentiment)
            with col_right:
                st.markdown("#### Distribusi Sentimen")
                sentiment_df = df['sentiment'].value_counts().reset_index()
                sentiment_df.columns = ['Sentimen', 'Jumlah']
                sentiment_df['Persentase'] = (sentiment_df['Jumlah'] / len(df) * 100).round(1)
                st.dataframe(sentiment_df, use_container_width=True, hide_index=True)
        
        with tab2:
            fig_rating = create_rating_chart(df)
            st.pyplot(fig_rating)
        
        with tab3:
            col_wc1, col_wc2 = st.columns(2)
            with col_wc1:
                fig_pos = create_wordcloud_fig(df, 'positif')
                if fig_pos:
                    st.pyplot(fig_pos)
                else:
                    st.info("Tidak ada data untuk word cloud positif.")
            with col_wc2:
                fig_neg = create_wordcloud_fig(df, 'negatif')
                if fig_neg:
                    st.pyplot(fig_neg)
                else:
                    st.info("Tidak ada data untuk word cloud negatif.")
        
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        
        # Preview data
        st.markdown("#### Preview Dataset")
        st.dataframe(df.head(20), use_container_width=True, hide_index=True)
    
    else:
        st.warning("Data belum tersedia. Silakan jalankan `python main.py` terlebih dahulu atau upload dataset pada menu 'Upload Dataset'.")


# ---- Halaman Upload Dataset ----
elif menu == "Upload Dataset":
    st.markdown("### Upload Dataset CSV")
    st.markdown("Upload file CSV berisi review untuk dianalisis. File harus memiliki kolom `review` dan `score`.")
    
    uploaded_file = st.file_uploader("Pilih file CSV", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file, encoding='utf-8-sig')
            
            st.success(f"File berhasil di-upload! ({len(df_upload)} baris)")
            
            # Preview data
            st.markdown("#### Preview Data")
            st.dataframe(df_upload.head(10), use_container_width=True, hide_index=True)
            
            # Informasi kolom
            st.markdown("#### Informasi Kolom")
            col_info = pd.DataFrame({
                'Kolom': df_upload.columns,
                'Tipe Data': df_upload.dtypes.astype(str).values,
                'Non-Null': df_upload.count().values,
                'Null': df_upload.isnull().sum().values
            })
            st.dataframe(col_info, use_container_width=True, hide_index=True)
            
            # Validasi kolom wajib
            required_cols = ['review', 'score']
            missing_cols = [col for col in required_cols if col not in df_upload.columns]
            
            if missing_cols:
                st.error(f"Kolom wajib tidak ditemukan: {', '.join(missing_cols)}")
            else:
                if st.button("Proses Dataset", type="primary"):
                    with st.spinner("Memproses dataset..."):
                        from src.preprocessing import preprocess_dataframe, save_processed_data, add_sentiment_label
                        
                        # Tambahkan label sentimen
                        df_labeled = add_sentiment_label(df_upload)
                        
                        # Simpan ke processed
                        save_processed_data(df_labeled)
                        
                        st.success("Dataset berhasil diproses dan disimpan!")
                        st.info("Silakan kembali ke halaman Dashboard untuk melihat visualisasi.")
        
        except Exception as e:
            st.error(f"Gagal membaca file: {str(e)}")


# ---- Halaman Prediksi Sentimen ----
elif menu == "Prediksi Sentimen":
    st.markdown("### Prediksi Sentimen Review")
    st.markdown("Masukkan teks review untuk memprediksi sentimennya.")
    
    # Muat model
    model, vectorizer = load_model_cached()
    
    if model is not None and vectorizer is not None:
        # Input teks
        review_input = st.text_area(
            "Masukkan review:",
            placeholder="Contoh: Aplikasi ini sangat bagus dan membantu sekali...",
            height=120
        )
        
        if st.button("Prediksi Sentimen", type="primary"):
            if review_input.strip():
                with st.spinner("Memproses prediksi..."):
                    # Preprocessing teks
                    text_clean = preprocess_text(review_input)
                    
                    # Prediksi
                    text_tfidf = vectorizer.transform([text_clean])
                    prediction = model.predict(text_tfidf)[0]
                    probabilities = model.predict_proba(text_tfidf)[0]
                    
                    # Tampilkan hasil
                    st.markdown("---")
                    st.markdown("#### Hasil Prediksi")
                    
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.markdown(f"**Sentimen:**")
                        st.markdown(get_sentiment_badge(prediction), unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown("**Probabilitas:**")
                        labels = model.classes_
                        for label, prob in zip(labels, probabilities):
                            color = '#00b894' if label == 'positif' else '#e17055' if label == 'negatif' else '#fdcb6e'
                            st.progress(prob, text=f"{label}: {prob:.2%}")
                    
                    # Tampilkan detail
                    with st.expander("Detail Preprocessing"):
                        st.markdown(f"**Teks asli:** {review_input}")
                        st.markdown(f"**Teks setelah preprocessing:** {text_clean}")
            else:
                st.warning("Silakan masukkan teks review terlebih dahulu.")
        
        st.markdown("---")
        st.markdown("#### Prediksi Batch")
        st.markdown("Masukkan beberapa review sekaligus (satu review per baris).")
        
        batch_input = st.text_area(
            "Masukkan beberapa review:",
            placeholder="Review 1\nReview 2\nReview 3",
            height=150,
            key="batch_input"
        )
        
        if st.button("Prediksi Batch", type="secondary"):
            if batch_input.strip():
                reviews_list = [r.strip() for r in batch_input.split('\n') if r.strip()]
                
                if reviews_list:
                    with st.spinner(f"Memproses {len(reviews_list)} review..."):
                        results = []
                        for review in reviews_list:
                            text_clean = preprocess_text(review)
                            text_tfidf = vectorizer.transform([text_clean])
                            pred = model.predict(text_tfidf)[0]
                            results.append({
                                'Review': review[:100],
                                'Sentimen': pred
                            })
                        
                        df_results = pd.DataFrame(results)
                        st.dataframe(df_results, use_container_width=True, hide_index=True)
                        
                        # Ringkasan
                        st.markdown("**Ringkasan:**")
                        summary = df_results['Sentimen'].value_counts()
                        for s, c in summary.items():
                            st.markdown(f"- {s}: {c} review")
            else:
                st.warning("Silakan masukkan review terlebih dahulu.")
    
    else:
        st.warning("Model belum tersedia. Silakan jalankan `python main.py` terlebih dahulu untuk melatih model.")


# ---- Footer ----
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#b2bec3; font-size:0.85rem;'>"
    "Analisis Sentimen Review Tokopedia | Google Play Store | Naive Bayes Classifier"
    "</div>",
    unsafe_allow_html=True
)
