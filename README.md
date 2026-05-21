# Analisis Sentimen Review Tokopedia di Google Play Store

Project ini melakukan scraping review pengguna aplikasi Tokopedia dari Google Play Store,
preprocessing teks bahasa Indonesia, klasifikasi sentimen menggunakan machine learning (Naive Bayes),
serta visualisasi hasil analisis melalui dashboard Streamlit.

---

## Deskripsi

Tujuan dari project ini adalah:
1. Mengumpulkan review pengguna Tokopedia dari Google Play Store secara otomatis
2. Melakukan preprocessing teks bahasa Indonesia (lowercase, hapus URL, emoji, angka, tanda baca, stopword removal, stemming)
3. Memberikan label sentimen berdasarkan rating (positif, netral, negatif)
4. Melatih model klasifikasi sentimen menggunakan Naive Bayes dengan fitur TF-IDF
5. Mengevaluasi performa model (accuracy, precision, recall, F1-score, confusion matrix)
6. Membuat visualisasi (pie chart, bar chart, word cloud)
7. Menyediakan dashboard interaktif menggunakan Streamlit

---

## Flow Project

```
Scraping Review --> Preprocessing Teks --> Labeling Sentimen --> EDA
       |                                                          |
       v                                                          v
  Data Raw (CSV)                                          Visualisasi
       |                                                          |
       v                                                          v
  Preprocessing                                        Pie Chart, Bar Chart,
       |                                                Word Cloud
       v
  Feature Extraction (TF-IDF)
       |
       v
  Training Model (Naive Bayes)
       |
       v
  Evaluasi Model
       |
       v
  Simpan Model (.pkl)
       |
       v
  Dashboard Streamlit
```

---

## Struktur Folder

```
project-playstore-review/
│
├── data/
│   ├── raw/                    # Data mentah hasil scraping
│   └── processed/              # Data yang sudah diproses
│
├── notebooks/                  # Jupyter notebooks (eksplorasi)
│
├── src/
│   ├── __init__.py             # Package init
│   ├── scraping.py             # Modul scraping Google Play Store
│   ├── preprocessing.py        # Modul preprocessing teks
│   ├── sentiment.py            # Modul klasifikasi sentimen (ML)
│   ├── visualisasi.py          # Modul visualisasi
│   └── utils.py                # Fungsi utilitas
│
├── output/
│   ├── grafik/                 # Grafik hasil visualisasi
│   └── model/                  # Model ML yang disimpan
│
├── requirements.txt            # Daftar dependensi
├── README.md                   # Dokumentasi project
├── main.py                     # Script utama (pipeline)
└── app.py                      # Dashboard Streamlit
```

---

## Cara Install

### 1. Clone atau download project

```bash
cd project-playstore-review
```

### 2. Buat virtual environment (opsional tapi disarankan)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install dependensi

```bash
pip install -r requirements.txt
```

### 4. Download resource NLTK (otomatis saat pertama kali dijalankan)

Resource NLTK akan otomatis di-download saat menjalankan `main.py`, namun bisa juga dijalankan manual:

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
```

---

## Cara Menjalankan

### Menjalankan Pipeline Lengkap

```bash
python main.py
```

Script ini akan menjalankan seluruh pipeline secara berurutan:
1. Scraping review dari Google Play Store (minimal 1000 review)
2. Preprocessing teks bahasa Indonesia
3. Labeling sentimen berdasarkan rating
4. Ekstraksi fitur menggunakan TF-IDF
5. Training model Naive Bayes
6. Evaluasi model
7. Membuat visualisasi dan menyimpan ke folder output

### Menjalankan Dashboard Streamlit

```bash
streamlit run app.py
```

Dashboard akan terbuka di browser dengan fitur:
- Visualisasi distribusi sentimen dan rating
- Word cloud positif dan negatif
- Preview dataset
- Upload dataset CSV baru
- Prediksi sentimen review baru (single dan batch)

---

## Library yang Digunakan

| Library | Kegunaan |
|---------|----------|
| `pandas` | Manipulasi dan analisis data |
| `numpy` | Operasi numerik |
| `matplotlib` | Visualisasi data (grafik) |
| `scikit-learn` | Machine learning (Naive Bayes, TF-IDF, evaluasi) |
| `nltk` | Natural Language Processing (tokenisasi, stopwords) |
| `PySastrawi` | Stemming bahasa Indonesia |
| `wordcloud` | Membuat word cloud |
| `streamlit` | Dashboard web interaktif |
| `google-play-scraper` | Scraping review Google Play Store |
| `joblib` | Menyimpan dan memuat model ML |

---

## Labeling Sentimen

Label sentimen ditentukan berdasarkan rating (score) review:

| Rating | Label |
|--------|-------|
| 4 - 5 | Positif |
| 3 | Netral |
| 1 - 2 | Negatif |

---

## Evaluasi Model

Model dievaluasi menggunakan metrik berikut:
- **Accuracy**: Proporsi prediksi benar dari seluruh data
- **Precision**: Proporsi prediksi positif yang benar
- **Recall**: Proporsi data positif yang berhasil diprediksi
- **F1-Score**: Rata-rata harmonik precision dan recall
- **Confusion Matrix**: Matriks perbandingan prediksi vs aktual
- **Classification Report**: Laporan lengkap per kelas sentimen

---

## Contoh Output

### Grafik yang Dihasilkan

Grafik disimpan di folder `output/grafik/`:
- `pie_chart_sentimen.png` - Pie chart distribusi sentimen
- `bar_chart_rating.png` - Bar chart distribusi rating
- `wordcloud_positif.png` - Word cloud review positif
- `wordcloud_negatif.png` - Word cloud review negatif
- `confusion_matrix.png` - Confusion matrix model

### Model yang Disimpan

Model disimpan di folder `output/model/`:
- `model_sentiment.pkl` - Model Naive Bayes yang sudah dilatih
- `tfidf_vectorizer.pkl` - TF-IDF Vectorizer

### Dataset

- `data/raw/reviews_tokopedia_*.csv` - Data mentah hasil scraping
- `data/processed/reviews_processed.csv` - Data yang sudah diproses

### Contoh Output Terminal

```
============================================================
 ANALISIS SENTIMEN REVIEW TOKOPEDIA
============================================================
Google Play Store Review Sentiment Analysis
============================================================

============================================================
 STEP 1: Scraping Review
============================================================
[INFO] Memulai scraping review untuk: com.tokopedia.tkpd
[INFO] Target jumlah review: 1000
[INFO] Berhasil mengambil 200 review...
[INFO] Berhasil mengambil 400 review...
...

============================================================
 STEP 2: Preprocessing Teks
============================================================
[INFO] Memulai preprocessing teks...
[INFO] Progress: 100/1000 review diproses...
...

============================================================
 STEP 3: Klasifikasi Sentimen
============================================================
[INFO] Melakukan ekstraksi fitur TF-IDF...
[INFO] Jumlah fitur: 3500
[INFO] Data training: 800 sampel
[INFO] Data testing : 200 sampel
[INFO] Melatih model Naive Bayes...

==================================================
HASIL EVALUASI MODEL
==================================================
Accuracy  : 0.85xx
Precision : 0.85xx
Recall    : 0.85xx
F1-Score  : 0.85xx

--- Classification Report ---
              precision    recall  f1-score   support
      negatif      0.xx      0.xx      0.xx       xxx
       netral      0.xx      0.xx      0.xx       xxx
      positif      0.xx      0.xx      0.xx       xxx
```

---

## Catatan Penting

1. Scraping memerlukan koneksi internet
2. Proses preprocessing (terutama stemming) memerlukan waktu yang cukup lama karena menggunakan Sastrawi
3. Jumlah review yang berhasil di-scrape mungkin kurang dari target karena keterbatasan API
4. Jika sudah pernah melakukan scraping, program akan menanyakan apakah ingin menggunakan data yang sudah ada
5. Dashboard Streamlit memerlukan model yang sudah dilatih (jalankan `main.py` terlebih dahulu)

---

## Teknologi

- **Python 3.8+**
- **Machine Learning**: Naive Bayes (MultinomialNB)
- **NLP**: NLTK, Sastrawi
- **Feature Extraction**: TF-IDF Vectorizer
- **Visualization**: Matplotlib, WordCloud
- **Dashboard**: Streamlit
- **Scraping**: google-play-scraper
