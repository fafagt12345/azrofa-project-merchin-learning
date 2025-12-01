"""
Indonesian Reading Interest - Full ML Pipeline
File: indonesian_reading_interest_pipeline.py
Description: Pipeline lengkap untuk kasus klasifikasi "reading_interest" (1 = tertarik, 0 = tidak)
Fungsi: load data (CSV atau dummy), EDA, preprocessing, train/test split, multiple models, evaluation, feature importance, save artifacts.
Cara pakai: python indonesian_reading_interest_pipeline.py --file path/to/data.csv

Dependencies:
  pip install pandas numpy scikit-learn matplotlib seaborn joblib argparse

Output:
  - Folder `iri_output/` berisi gambar, model, preprocessor, hasil evaluasi

"""

import os
import time
import argparse
from datetime import datetime
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report, auc
)

sns.set_style('whitegrid')
plt.style.use('seaborn-v0_8-pastel')

# --- Konfigurasi ---
OUTPUT_DIR = 'iri_output'
TARGET_COL = 'reading_interest'  # 1 = tertarik, 0 = tidak
RANDOM_STATE = 42

# -----------------------------
# Util & Data Loading
# -----------------------------

def ensure_output_dir(path: str = OUTPUT_DIR):
    os.makedirs(path, exist_ok=True)


def create_dummy_iri_dataset(n: int = 500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Buat dataset dummy untuk Indonesian Reading Interest"""
    np.random.seed(seed)
    ages = np.random.randint(12, 70, n)
    income = np.random.choice(['Low', 'Middle', 'High'], n, p=[0.4, 0.45, 0.15])
    education = np.random.choice(['Primary', 'Secondary', 'Bachelor', 'Master+'], n, p=[0.1, 0.5, 0.3, 0.1])
    urban_rural = np.random.choice(['Urban', 'Rural'], n, p=[0.7, 0.3])
    digital_usage = np.random.choice(['Low', 'Medium', 'High'], n, p=[0.2, 0.5, 0.3])
    fav_genre = np.random.choice(['Fiksi', 'Nonfiksi', 'Komik', 'Ilmiah', 'Self-help'], n)
    time_spent = np.round(np.random.exponential(scale=30, size=n)).astype(int)  # menit per minggu
    freq = np.random.choice(['Daily', 'Weekly', 'Monthly', 'Rarely'], n, p=[0.2, 0.5, 0.2, 0.1])
    library_member = np.random.choice([0, 1], n, p=[0.7, 0.3])

    # Buat target dengan sedikit logika: lebih banyak waktu dan akses digital tinggi -> lebih tertarik
    prob_interest = (
        0.1 +
        0.002 * (ages - 12) +
        0.015 * time_spent +
        0.15 * (digital_usage == 'High').astype(int) +
        0.1 * library_member
    )
    prob_interest = np.clip(prob_interest / prob_interest.max(), 0, 1)
    reading_interest = (np.random.rand(n) < prob_interest * 0.8).astype(int)

    df = pd.DataFrame({
        'age': ages,
        'income_bracket': income,
        'education_level': education,
        'urban_rural': urban_rural,
        'digital_platform_usage': digital_usage,
        'favorite_genre': fav_genre,
        'time_spent_min_per_week': time_spent,
        'reading_frequency': freq,
        'library_member': library_member,
        TARGET_COL: reading_interest
    })

    return df


def load_data(file_path: Optional[str] = None) -> pd.DataFrame:
    """Jika file_path ada, baca CSV. Jika tidak, buat dataset dummy."""
    if file_path:
        if not os.path.exists(file_path):
            print(f"File '{file_path}' tidak ditemukan. Membuat dummy dataset sebagai gantinya.")
            return create_dummy_iri_dataset()
        df = pd.read_csv(file_path)
        print(f"Dataset '{file_path}' dimuat: {df.shape[0]} baris x {df.shape[1]} kolom")
        return df
    else:
        print("Tidak ada file diberi -> membuat dummy dataset...")
        return create_dummy_iri_dataset()


# -----------------------------
# EDA
# -----------------------------

def exploratory_data_analysis(df: pd.DataFrame, outdir: str = OUTPUT_DIR):
    ensure_output_dir(outdir)
    print('=== Analisis Data Eksplorasi (EDA) ===')
    print(df.head())
    print('\nInfo:')
    print(df.info())
    print('\nStatistik Deskriptif:')
    print(df.describe(include='all'))

    # Missing
    missing = df.isnull().sum()
    print('\nData Hilang per Kolom:')
    print(missing[missing > 0])

    # Distribusi numerik
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        plt.figure(figsize=(6, 4))
        sns.histplot(df[col], kde=True)
        plt.title(f'Distribusi {col}')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f'hist_{col}.png'))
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

    print('Gambar-gambar EDA disimpan di', outdir)


# -----------------------------
# Preprocessing
# -----------------------------

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ],
        remainder='drop'
    )
    return preprocessor


def preprocess_split(df: pd.DataFrame, target_col: str = TARGET_COL, test_size: float = 0.2) -> Tuple:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' tidak ditemukan di dataset")

    X = df.drop(columns=[target_col])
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

def get_models() -> Dict[str, Any]:
    models = {
        'LogisticRegression': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1), # n_jobs=-1 uses all available cores
        'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
        'SVC': SVC(probability=True, random_state=RANDOM_STATE)
    }
    return models


def train_models(X_train: pd.DataFrame, y_train: pd.Series, preprocessor: ColumnTransformer) -> Tuple[Dict, Dict]:
    models = get_models()
    pipelines = {}
    training_times = {}

    for name, model in models.items():
        print(f"Melatih model {name}...")
        start = time.time()
        pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
        pipe.fit(X_train, y_train)
        elapsed = time.time() - start
        pipelines[name] = pipe
        training_times[name] = elapsed
        print(f"Model {name} selesai dilatih dalam {elapsed:.2f} detik")

    return pipelines, training_times


# -----------------------------
# Evaluation & Plots
# -----------------------------

def evaluate_models(pipelines: Dict[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series, training_times: Dict[str, float], outdir: str = OUTPUT_DIR):
    ensure_output_dir(outdir)
    results = {}
    y_preds = {}
    y_probas = {}

    for name, pipe in pipelines.items():
        print(f"Mengevaluasi model {name}...")
        y_pred = pipe.predict(X_test)
        
        # Pastikan model memiliki predict_proba, jika tidak, ROC-AUC tidak bisa dihitung dengan cara ini
        if hasattr(pipe, "predict_proba"):
            y_proba = pipe.predict_proba(X_test)[:, 1]
            roc = roc_auc_score(y_test, y_proba)
        else: # Untuk model seperti SVC tanpa probability=True
            y_proba = np.empty(len(y_test)) # Placeholder
            y_proba[:] = np.nan
            roc = np.nan

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        results[name] = {'Akurasi': acc, 'Presisi': prec, 'Recall': rec, 'F1': f1, 'ROC-AUC': roc}
        y_preds[name] = y_pred
        y_probas[name] = y_proba

        print(f"Model {name} -> Akurasi: {acc:.3f}, ROC-AUC: {roc:.3f}")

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
    for i, (name, y_pred) in enumerate(y_preds.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[i])
        axes[i].set_title(f'Confusion Matrix - {name}')
        axes[i].set_xlabel('Prediksi')
        axes[i].set_ylabel('Aktual')
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'confusion_matrices.png'))
    plt.close()

    # ROC curves
    plt.figure(figsize=(8, 6))
    for name, proba in y_probas.items():
        if not np.isnan(proba).all():
            fpr, tpr, _ = roc_curve(y_test, proba)
            auc_score = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{name} (AUC={auc_score:.3f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('Tingkat Positif Palsu (FPR)')
    plt.ylabel('Tingkat Positif Benar (TPR)')
    plt.legend()
    plt.title('Kurva ROC')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'roc_curves.png'))
    plt.close()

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
        print(f"Mengekstrak Tingkat Kepentingan Fitur dari {best_model_name}")
        pre = best_pipe.named_steps['preprocessor']
        # numeric names
        num_cols = pre.transformers_[0][2]
        cat_transformer = pre.transformers_[1][1]
        try:
            cat_feature_names = cat_transformer.get_feature_names_out(pre.transformers_[1][2])
        except Exception:
            # fallback
            cat_feature_names = []
        feature_names = list(num_cols) + list(cat_feature_names)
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
        print(f"Model {best_model_name} tidak support feature_importances_")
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
    print('Model dan artefak disimpan di', outdir)


# -----------------------------
# Main
# -----------------------------

def main(file_path: Optional[str] = None):
    start_time = time.time()
    ensure_output_dir()

    df = load_data(file_path)
    exploratory_data_analysis(df, OUTPUT_DIR)

    try:
        X_train, X_test, y_train, y_test, preprocessor = preprocess_split(df, TARGET_COL)
    except Exception as e:
        print('Preprocessing error:', e)
        return

    pipelines, training_times = train_models(X_train, y_train, preprocessor)

    results_df = evaluate_models(pipelines, X_test, y_test, training_times, OUTPUT_DIR)

    fi = analyze_feature_importance(results_df, pipelines, X_train, OUTPUT_DIR)

    save_artifacts(results_df, pipelines, preprocessor, OUTPUT_DIR)

    end_time = time.time()
    print('\n--- RINGKASAN ---')
    print('Total waktu: {:.2f} detik'.format(end_time - start_time))
    print('Direktori output:', OUTPUT_DIR)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Indonesian Reading Interest ML Pipeline')
    parser.add_argument('--file', type=str, default=None, help='Path to CSV dataset (optional)')
    args = parser.parse_args()
    main(args.file)
