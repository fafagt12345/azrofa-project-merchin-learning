"""
Indonesian Reading Interest - Full ML Pipeline
File: indonesian_reading_interest_pipeline.py
Description: Pipeline lengkap untuk analisis "Tingkat Kegemaran Membaca" (TGM) yang siap untuk data asli.
Fungsi: load data (dengan pembersihan), hitung skor TGM, EDA, preprocessing, training, evaluation, feature importance.
Cara pakai (dengan file): python indonesian_reading_interest.py --file path/to/data.csv
Cara pakai (dummy data): python indonesian_reading_interest.py

Dependencies:
  pip install pandas numpy scikit-learn matplotlib seaborn joblib argparse

Output:
  - Folder `iri_output/` berisi gambar, model, preprocessor, hasil evaluasi

"""

import os
import time
import argparse
import logging
from datetime import datetime
from io import StringIO
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import csv

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report, auc
)
from sklearn.impute import SimpleImputer

sns.set_style('whitegrid')
plt.style.use('seaborn-v0_8-pastel')

# --- Konfigurasi Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# --- Konfigurasi ---
OUTPUT_DIR = 'iri_output'
RANDOM_STATE = 42
N_SPLITS_CV = 5 # Jumlah fold untuk cross-validation

# -----------------------------
# Util & Data Loading
# -----------------------------

def create_tgm_dataset(num_samples=200) -> pd.DataFrame:
    """
    Membuat dataset dummy yang realistis berdasarkan deskripsi survei "Tingkat Kegemaran Membaca" (TGM).
    """
    logging.info(f"Membuat dataset dummy TGM dengan {num_samples} sampel...")
    base_reading_habit = np.random.normal(0.5, 0.2, num_samples)
    base_internet_habit = np.random.normal(0.5, 0.2, num_samples)

    data = {
        'Usia': np.random.randint(15, 65, num_samples),
        'Jenis Kelamin': np.random.choice(['Pria', 'Wanita'], num_samples),
        'Pendidikan': np.random.choice(['SD', 'SMP', 'SMA', 'S1', 'S2/S3'], num_samples, p=[0.1, 0.2, 0.4, 0.25, 0.05]),
        'Reading Frequency per week': np.clip(base_reading_habit * 7 + np.random.normal(0, 1), 0, 7).round(1),
        'Daily Reading Duration (in minutes)': np.clip(base_reading_habit * 120 + np.random.normal(0, 30), 0, 180).round(0),
        'Number of Readings per Quarter': np.clip(base_reading_habit * 20 + np.random.normal(0, 5), 0, 30).round(0),
        'Internet Access Frequency per Week': np.clip(base_internet_habit * 7 + np.random.normal(0, 1), 0, 7).round(1),
        'Daily Internet Duration (in minutes)': np.clip(base_internet_habit * 240 + np.random.normal(0, 60), 0, 300).round(0)
    }
    return pd.DataFrame(data)

def calculate_and_prepare_tgm_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """Menghitung skor TGM, membuat kolom target, dan menghapus fitur sumber untuk mencegah data leakage."""
    tgm_feature_cols = [
        'Reading Frequency per week', 'Number of Readings per Quarter', 'Daily Reading Duration (in minutes)',
        'Internet Access Frequency per Week', 'Daily Internet Duration (in minutes)'
    ]
    
    if not all(col in df.columns for col in tgm_feature_cols):
        raise ValueError("Dataset tidak memiliki semua kolom yang dibutuhkan untuk perhitungan TGM (nama kolom harus dalam Bahasa Inggris).")

    logging.info("Menghitung skor TGM dan membuat kolom target...")
    df_filled = df.copy()
    df_filled[tgm_feature_cols[3]] = df_filled[tgm_feature_cols[3]].fillna(0)
    df_filled[tgm_feature_cols[4]] = df_filled[tgm_feature_cols[4]].fillna(0)

    # Formula TGM: (0.3*RF + 0.3*DRD + 0.3*NR) + (0.05*IAF + 0.05*DID)
    # RF: tgm_feature_cols[0] -> 'Reading Frequency per week'
    # DRD: tgm_feature_cols[2] -> 'Daily Reading Duration (in minutes)'
    # NR: tgm_feature_cols[1] -> 'Number of Readings per Quarter'
    # IAF: tgm_feature_cols[3] -> 'Internet Access Frequency per Week'
    # DID: tgm_feature_cols[4] -> 'Daily Internet Duration (in minutes)'
    tgm_score = (0.3 * df_filled[tgm_feature_cols[0]] + 0.3 * df_filled[tgm_feature_cols[2]] + 0.3 * df_filled[tgm_feature_cols[1]]) + \
                (0.05 * df_filled[tgm_feature_cols[3]] + 0.05 * df_filled[tgm_feature_cols[4]])

    # Menyesuaikan bins berdasarkan deskripsi resmi (misal, 20.1-40 menjadi batas di 20 dan 40)
    bins = [-np.inf, 20, 40, 60, 80, np.inf] # Batas atas inklusif, jadi 20.1 masuk ke bin > 20
    labels = ['Sangat Rendah', 'Rendah', 'Sedang', 'Tinggi', 'Sangat Tinggi']
    df['Tingkat Kegemaran Membaca'] = pd.cut(tgm_score, bins=bins, labels=labels, right=True)
    
    cols_to_drop = tgm_feature_cols + ['TGM Score', 'Category', 'Tingkat Kegemaran Membaca (Reading Interest)']
    df_processed = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')
    return df_processed, 'Tingkat Kegemaran Membaca'

def ensure_output_dir(path: str = OUTPUT_DIR):
    os.makedirs(path, exist_ok=True)


def load_data(file_path: str, delimiter: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Muat dataset dari file CSV yang ditentukan, dengan deteksi pemisah otomatis."""
    if not os.path.exists(file_path):
        logging.error(f"File '{file_path}' tidak ditemukan.")
        return None
    
    try:
        # --- PERBAIKAN: Penanganan delimiter, koma desimal, dan N/A ---
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Ganti koma desimal dengan titik, lalu baca dari string
        content_cleaned = content.replace(',', '.')
        df = pd.read_csv(StringIO(content_cleaned), sep=';', na_values='N/A')
        
        logging.info(f"Dataset '{file_path}' berhasil dimuat: {df.shape[0]} baris x {df.shape[1]} kolom")
        return df
    except Exception as e:
        logging.error(f"Gagal memuat file CSV '{file_path}'. Alasan: {e}")
        return None


# -----------------------------
# EDA
# -----------------------------

def exploratory_data_analysis(df: pd.DataFrame, outdir: str = OUTPUT_DIR):
    ensure_output_dir(outdir)
    logging.info('Memulai Analisis Data Eksplorasi (EDA)...')
    logging.info(f"5 baris pertama data:\n{df.head().to_string()}")
    
    # Simpan info dan describe ke file
    with open(os.path.join(outdir, 'eda_summary.txt'), 'w') as f:
        f.write("=== Ringkasan Data ===\n")
        df.info(buf=f)
        f.write("\n\n=== Statistik Deskriptif ===\n")
        f.write(df.describe(include='all').to_string())

    # Missing
    missing = df.isnull().sum()

    # Distribusi numerik (Histogram dan Boxplot)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f'Distribusi Fitur Numerik: {col}', fontsize=14)

        # Histogram
        sns.histplot(df[col], kde=True, ax=axes[0])
        axes[0].set_title('Histogram')
        axes[0].set_xlabel(col)
        axes[0].set_ylabel('Frekuensi')

        # Boxplot
        sns.boxplot(x=df[col], ax=axes[1])
        axes[1].set_title('Boxplot')
        axes[1].set_xlabel(col)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(outdir, f'distribusi_{col}.png'))
        plt.close()

    # Kategorikal
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    for col in cat_cols:
        plt.figure(figsize=(6, 4))
        order = df[col].value_counts().index
        sns.countplot(y=col, data=df, order=order)
        plt.title(f'Distribusi {col}')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f'count_{col}.png'))
        plt.close()

    # Korelasi numerik
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr()
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
        plt.title('Matriks Korelasi (Numerik)')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'corr_numeric.png'))
        plt.close()

    # --- Analisis Bivariat Tambahan ---
    logging.info("Membuat visualisasi bivariat tambahan...")

    # 1. Numerik vs Kategorikal (terutama terhadap target jika ada)
    target_col_guess = 'Tingkat Kegemaran Membaca'
    if target_col_guess in cat_cols:
        for num_col in numeric_cols:
            plt.figure(figsize=(10, 6))
            sns.violinplot(x=target_col_guess, y=num_col, data=df)
            plt.title(f'Distribusi {num_col} berdasarkan {target_col_guess}')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f'bivar_violin_{num_col}_vs_{target_col_guess}.png'))
            plt.close()

    # 2. Kategorikal vs Kategorikal (contoh: Pendidikan vs Jenis Kelamin)
    if 'Pendidikan' in cat_cols and 'Jenis Kelamin' in cat_cols:
        plt.figure(figsize=(10, 6))
        sns.countplot(data=df, x='Pendidikan', hue='Jenis Kelamin', order=df['Pendidikan'].value_counts().index)
        plt.title('Distribusi Pendidikan berdasarkan Jenis Kelamin')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'bivar_cat_Pendidikan_vs_JK.png'))
        plt.close()

    # 3. Pair Plot untuk melihat hubungan antar semua fitur numerik
    if len(numeric_cols) > 1:
        logging.info("Membuat pair plot untuk fitur numerik (mungkin butuh waktu)...")
        try:
            # Tambahkan target ke pairplot jika ada untuk melihat hubungannya
            hue_col = target_col_guess if target_col_guess in df.columns else None
            
            pair_df = df[numeric_cols + ([hue_col] if hue_col else [])]
            
            sns.pairplot(pair_df, hue=hue_col, diag_kind='kde')
            plt.suptitle('Pair Plot Fitur Numerik', y=1.02)
            plt.savefig(os.path.join(outdir, 'pairplot_numeric.png'))
            plt.close()
        except Exception as e:
            logging.warning(f"Gagal membuat pair plot: {e}")

    logging.info(f"Gambar-gambar dan ringkasan EDA disimpan di '{outdir}'")


# -----------------------------
# Preprocessing
# -----------------------------

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Pipeline untuk fitur numerik: imputasi median, lalu scaling
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Pipeline untuk fitur kategorikal: imputasi modus, lalu one-hot encoding
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ],
        remainder='passthrough' # 'passthrough' lebih aman jika ada kolom tak terduga
    )
    return preprocessor


def preprocess_split(df: pd.DataFrame, target_col: str, test_size: float = 0.2) -> Tuple:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' tidak ditemukan di dataset")

    X = df.drop(columns=[target_col], errors='ignore')
    y = df[target_col]

    stratify_param = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify_param
    )

    preprocessor = build_preprocessor(X_train)

    return X_train, X_test, y_train, y_test, preprocessor


# -----------------------------
# Modeling
# -----------------------------

def get_models_and_params() -> Dict[str, Tuple[Any, Dict]]:
    """Mendefinisikan model dan ruang hyperparameter untuk GridSearchCV."""
    models_params = {
        'LogisticRegression': (
            LogisticRegression(random_state=RANDOM_STATE, max_iter=1000, solver='saga'),
            {
                'model__C': [0.1, 1.0, 10],
                'model__penalty': ['l1', 'l2']
            }
        ),
        'RandomForest': (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                'model__n_estimators': [100, 200],
                'model__max_depth': [None, 10, 20]
            }
        ),
        'GradientBoosting': (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                'model__n_estimators': [100, 200],
                'model__learning_rate': [0.05, 0.1]
            }
        )
    }
    return models_params


def train_models(X_train: pd.DataFrame, y_train: pd.Series, preprocessor: ColumnTransformer) -> Tuple[Dict, Dict]:
    models_params = get_models_and_params()
    pipelines = {}
    training_times = {}

    for name, (model, params) in models_params.items():
        logging.info(f"Memulai Hyperparameter Tuning untuk {name}...")
        start = time.time()
        pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
        
        # Gunakan StratifiedKFold untuk menjaga distribusi kelas saat cross-validation
        cv = StratifiedKFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=RANDOM_STATE)

        # GridSearchCV akan mencari parameter terbaik
        grid_search = GridSearchCV(pipe, params, cv=cv, scoring='f1_weighted', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)

        elapsed = time.time() - start
        pipelines[name] = grid_search.best_estimator_ # Simpan model terbaik
        training_times[name] = elapsed
        logging.info(f"Tuning {name} selesai dalam {elapsed:.2f} detik. Parameter terbaik: {grid_search.best_params_}")

    return pipelines, training_times, preprocessor


# -----------------------------
# Evaluation & Plots
# -----------------------------

def evaluate_models(pipelines: Dict[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series, training_times: Dict[str, float], outdir: str = OUTPUT_DIR):
    ensure_output_dir(outdir)
    results = {}
    y_preds = {}
    y_probas = {}

    for name, pipe in pipelines.items():
        logging.info(f"Mengevaluasi model {name}...")
        y_pred = pipe.predict(X_test)
        
        # --- PERBAIKAN: Evaluasi untuk Multi-Kelas ---
        # Pastikan model memiliki predict_proba untuk ROC-AUC
        if hasattr(pipe, "predict_proba"):
            y_proba = pipe.predict_proba(X_test)
            # Hitung ROC-AUC untuk multi-kelas dengan One-vs-Rest
            roc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
        else:
            y_proba = np.empty(len(y_test)) # Placeholder
            y_proba[:] = np.nan
            roc = np.nan

        # Gunakan 'weighted' average untuk metrik multi-kelas
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        results[name] = {'Akurasi': acc, 'Presisi': prec, 'Recall': rec, 'F1': f1, 'ROC-AUC': roc}
        y_preds[name] = y_pred
        
        # Simpan proba untuk kelas positif (jika biner) atau semua kelas (jika multi-kelas)
        # Untuk plot ROC, kita akan menyederhanakannya atau menghapusnya karena kompleks untuk multi-kelas
        y_probas[name] = y_proba 

        logging.info(f"Evaluasi {name} -> Akurasi: {acc:.3f}, F1 (weighted): {f1:.3f}, ROC-AUC (weighted): {roc:.3f}")

    results_df = pd.DataFrame(results).T
    # Save summary
    results_df.to_csv(os.path.join(outdir, 'model_results_summary.csv'))

    # Plot comparisons
    metrics = ['Akurasi', 'Presisi', 'Recall', 'F1', 'ROC-AUC']
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    for i, metric in enumerate(metrics):
        results_df[metric].plot(kind='bar', ax=axes[i], edgecolor='black', alpha=0.7)
        axes[i].set_title(metric)
        axes[i].set_ylim([0, 1])
        axes[i].tick_params(axis='x', rotation=45)
    training_series = pd.Series(training_times)
    training_series.plot(kind='bar', ax=axes[5], edgecolor='black', alpha=0.7)
    axes[5].set_title('Waktu Pelatihan (detik)')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'models_comparison.png'))
    plt.close()

    # Confusion matrices
    n = len(y_preds)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8, 4 * rows))
    axes = axes.ravel()
    class_labels = sorted(y_test.unique())
    for i, (name, y_pred) in enumerate(y_preds.items()):
        cm = confusion_matrix(y_test, y_pred, labels=class_labels)
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], xticklabels=class_labels, yticklabels=class_labels)
        axes[i].set_title(f'Confusion Matrix - {name}')
        axes[i].set_xlabel('Prediksi')
        axes[i].set_ylabel('Aktual')
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'confusion_matrices.png'))
    plt.close()
    
    # Plotting ROC curve untuk multi-kelas bisa sangat ramai.
    # Untuk saat ini, kita akan mengandalkan nilai ROC-AUC numerik sebagai metrik utama.
    logging.info("Plotting ROC curve dilewati karena kompleksitas visualisasi multi-kelas.")

    return results_df


# -----------------------------
# Feature importance
# -----------------------------

def analyze_feature_importance(results_df: pd.DataFrame, pipelines: Dict[str, Pipeline], X_train: pd.DataFrame, outdir: str = OUTPUT_DIR):
    ensure_output_dir(outdir)
    best_model_name = results_df['ROC-AUC'].idxmax()
    best_pipe = pipelines[best_model_name]
    model = best_pipe.named_steps['model']

    # Hanya jika model punya feature_importances_
    if hasattr(model, 'feature_importances_'):
        logging.info(f"Mengekstrak Tingkat Kepentingan Fitur dari {best_model_name}")
        pre = best_pipe.named_steps['preprocessor']
        
        # Mengambil nama fitur setelah transformasi (lebih robust)
        try:
            feature_names = pre.get_feature_names_out()
        except Exception as e:
            logging.warning(f"Tidak dapat mengambil nama fitur secara otomatis: {e}. Plot mungkin tidak memiliki label.")
            feature_names = [f'feature_{i}' for i in range(model.feature_importances_.shape[0])]

        importances = model.feature_importances_
        fi_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
        fi_df = fi_df.sort_values('importance', ascending=False)
        fi_df.to_csv(os.path.join(outdir, 'feature_importances.csv'), index=False)
        # plot top 10
        top = fi_df.head(10)
        plt.figure(figsize=(8, 5))
        plt.barh(top['feature'][::-1], top['importance'][::-1])
        plt.title(f'10 Fitur Terpenting - {best_model_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'feature_importance.png'))
        plt.close()
        return fi_df
    else:
        logging.warning(f"Model {best_model_name} tidak mendukung 'feature_importances_'.")
        return None


# -----------------------------
# Save artifacts
# -----------------------------

def save_artifacts(results_df: pd.DataFrame, pipelines: Dict[str, Pipeline], preprocessor: ColumnTransformer, outdir: str = OUTPUT_DIR):
    ensure_output_dir(outdir)
    best = results_df['ROC-AUC'].idxmax()
    best_pipe = pipelines[best]

    model_path = os.path.join(outdir, f'best_model_{best}.pkl')
    joblib.dump(best_pipe, model_path)
    joblib.dump(preprocessor, os.path.join(outdir, 'preprocessor.pkl'))
    results_df.to_csv(os.path.join(outdir, 'final_results.csv'))
    logging.info(f"Model terbaik '{best}' dan artefak lainnya disimpan di '{outdir}'")


# -----------------------------
# Main
# -----------------------------

def main(file_path: Optional[str]):
    start_time = time.time()
    ensure_output_dir()

    if file_path:
        df_raw = load_data(file_path, delimiter)
        df_raw = load_data(file_path)
        if df_raw is None:
            logging.error("Proses dihentikan karena gagal memuat data.")
            return
    else:
        logging.info("Tidak ada file yang diberikan, menggunakan dataset dummy TGM.")
        df_raw = create_tgm_dataset()

    try:
        df, target_col = calculate_and_prepare_tgm_data(df_raw.copy())
        logging.info(f"Analisis akan dijalankan dengan target: '{target_col}'")
    except ValueError as e:
        logging.error(f"Error: {e}. Pastikan file CSV Anda berisi kolom-kolom yang diperlukan atau jalankan tanpa argumen --file untuk menggunakan data dummy.")
        return

    exploratory_data_analysis(df_raw, OUTPUT_DIR) # Lakukan EDA pada data mentah sebelum fitur TGM dihapus

    try:
        X_train, X_test, y_train, y_test, preprocessor = preprocess_split(df, target_col)
    except Exception as e:
        logging.error(f'Preprocessing error: {e}')
        return

    pipelines, training_times, _ = train_models(X_train, y_train, preprocessor)

    results_df = evaluate_models(pipelines, X_test, y_test, training_times, OUTPUT_DIR)

    fi = analyze_feature_importance(results_df, pipelines, X_train, OUTPUT_DIR)

    save_artifacts(results_df, pipelines, preprocessor, OUTPUT_DIR)

    end_time = time.time()
    logging.info('--- PIPELINE SELESAI ---')
    logging.info('Total waktu: {:.2f} detik'.format(end_time - start_time))
    logging.info(f'Direktori output: {OUTPUT_DIR}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Indonesian Reading Interest ML Pipeline')
    parser.add_argument('--file', type=str, default=None, help='Path opsional ke dataset CSV. Jika tidak ada, data dummy TGM akan dibuat.')
    args = parser.parse_args()
    main(args.file)
