# ============================================
# Modul Klasifikasi Sentimen (Machine Learning)
# ============================================

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import joblib
import os


def extract_features(texts, max_features=5000):
    """
    Ekstraksi fitur menggunakan TF-IDF Vectorizer.
    
    Parameters:
    -----------
    texts : pd.Series atau list
        Kumpulan teks yang sudah di-preprocessing
    max_features : int
        Jumlah fitur maksimal
    
    Returns:
    --------
    tuple
        (tfidf_matrix, vectorizer)
    """
    print("[INFO] Melakukan ekstraksi fitur TF-IDF...")
    
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),  # Unigram dan bigram
        min_df=2,            # Minimal muncul di 2 dokumen
        max_df=0.95          # Maksimal muncul di 95% dokumen
    )
    
    tfidf_matrix = vectorizer.fit_transform(texts)
    print(f"[INFO] Jumlah fitur: {tfidf_matrix.shape[1]}")
    
    return tfidf_matrix, vectorizer


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Membagi data menjadi training dan testing set.
    
    Parameters:
    -----------
    X : sparse matrix
        Fitur TF-IDF
    y : pd.Series
        Label sentimen
    test_size : float
        Proporsi data testing (default 20%)
    random_state : int
        Random seed untuk reprodusibilitas
    
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Menjaga proporsi label di train dan test
    )
    
    print(f"[INFO] Data training: {X_train.shape[0]} sampel")
    print(f"[INFO] Data testing : {X_test.shape[0]} sampel")
    
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """
    Melatih model Naive Bayes untuk klasifikasi sentimen.
    
    Parameters:
    -----------
    X_train : sparse matrix
        Fitur training
    y_train : pd.Series
        Label training
    
    Returns:
    --------
    MultinomialNB
        Model yang sudah dilatih
    """
    print("[INFO] Melatih model Naive Bayes...")
    
    model = MultinomialNB(alpha=1.0)  # Laplace smoothing
    model.fit(X_train, y_train)
    
    # Akurasi pada data training
    train_acc = model.score(X_train, y_train)
    print(f"[INFO] Akurasi training: {train_acc:.4f}")
    
    return model


def evaluate_model(model, X_test, y_test):
    """
    Mengevaluasi performa model pada data testing.
    
    Parameters:
    -----------
    model : MultinomialNB
        Model yang sudah dilatih
    X_test : sparse matrix
        Fitur testing
    y_test : pd.Series
        Label testing
    
    Returns:
    --------
    dict
        Dictionary berisi metrik evaluasi
    """
    print("\n" + "=" * 50)
    print("HASIL EVALUASI MODEL")
    print("=" * 50)
    
    # Prediksi
    y_pred = model.predict(X_test)
    
    # Hitung metrik
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"\nAccuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    
    # Classification Report
    print("\n--- Classification Report ---")
    report = classification_report(y_test, y_pred, zero_division=0)
    print(report)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("--- Confusion Matrix ---")
    print(cm)
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'classification_report': report,
        'confusion_matrix': cm,
        'y_pred': y_pred
    }
    
    return results


def save_model(model, vectorizer, output_dir='output/model'):
    """
    Menyimpan model dan vectorizer ke file.
    
    Parameters:
    -----------
    model : MultinomialNB
        Model yang sudah dilatih
    vectorizer : TfidfVectorizer
        Vectorizer TF-IDF
    output_dir : str
        Direktori output
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Simpan model
    model_path = os.path.join(output_dir, 'model_sentiment.pkl')
    joblib.dump(model, model_path)
    print(f"[INFO] Model disimpan ke: {model_path}")
    
    # Simpan vectorizer
    vectorizer_path = os.path.join(output_dir, 'tfidf_vectorizer.pkl')
    joblib.dump(vectorizer, vectorizer_path)
    print(f"[INFO] Vectorizer disimpan ke: {vectorizer_path}")


def load_model(model_dir='output/model'):
    """
    Memuat model dan vectorizer dari file.
    
    Parameters:
    -----------
    model_dir : str
        Direktori model
    
    Returns:
    --------
    tuple
        (model, vectorizer)
    """
    model_path = os.path.join(model_dir, 'model_sentiment.pkl')
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    print("[INFO] Model dan vectorizer berhasil dimuat.")
    return model, vectorizer


def predict_sentiment(text, model, vectorizer, preprocessor=None):
    """
    Memprediksi sentimen dari teks baru.
    
    Parameters:
    -----------
    text : str
        Teks review yang akan diprediksi
    model : MultinomialNB
        Model klasifikasi
    vectorizer : TfidfVectorizer
        Vectorizer TF-IDF
    preprocessor : callable, optional
        Fungsi preprocessing teks
    
    Returns:
    --------
    dict
        Hasil prediksi berisi label dan probabilitas
    """
    # Preprocessing jika ada
    if preprocessor:
        text_clean = preprocessor(text)
    else:
        text_clean = text
    
    # Transformasi menggunakan vectorizer
    text_tfidf = vectorizer.transform([text_clean])
    
    # Prediksi
    prediction = model.predict(text_tfidf)[0]
    probabilities = model.predict_proba(text_tfidf)[0]
    
    # Mapping probabilitas ke label
    labels = model.classes_
    prob_dict = {label: float(prob) for label, prob in zip(labels, probabilities)}
    
    return {
        'text_original': text,
        'text_clean': text_clean,
        'prediction': prediction,
        'probabilities': prob_dict
    }


def run_sentiment_pipeline(df, text_column='review_clean', label_column='sentiment'):
    """
    Menjalankan pipeline lengkap klasifikasi sentimen.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame dengan kolom teks dan label
    text_column : str
        Nama kolom teks
    label_column : str
        Nama kolom label
    
    Returns:
    --------
    dict
        Dictionary berisi model, vectorizer, dan hasil evaluasi
    """
    # Pastikan tidak ada data kosong
    df_valid = df[df[text_column].str.strip() != ''].copy()
    
    # Step 1: Ekstraksi fitur
    X, vectorizer = extract_features(df_valid[text_column])
    y = df_valid[label_column]
    
    # Step 2: Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Step 3: Training model
    model = train_model(X_train, y_train)
    
    # Step 4: Evaluasi model
    results = evaluate_model(model, X_test, y_test)
    
    # Step 5: Simpan model
    save_model(model, vectorizer)
    
    return {
        'model': model,
        'vectorizer': vectorizer,
        'results': results,
        'X_test': X_test,
        'y_test': y_test
    }
