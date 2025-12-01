import streamlit as st
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
import csv
from streamlit.runtime.uploaded_file_manager import UploadedFile
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --- KONFIGURASI GLOBAL ---
RANDOM_STATE = 42
OUTPUT_DIR = 'output'

# --- MODEL DEFINITIONS ---
MODELS = {
    'LogisticRegression': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
    'SVC': SVC(probability=True, random_state=RANDOM_STATE)
}

# --- FUNGSI UNTUK APLIKASI STREAMLIT ---

@st.cache_data  # Cache agar tidak perlu load ulang terus
def load_data(uploaded_file: Optional[UploadedFile] = None) -> pd.DataFrame:
    """Memuat data dari file yang diunggah atau membuat dataset dummy."""
    if uploaded_file:
        delimiter = None
        try:
            # Deteksi delimiter otomatis dari file yang diunggah
            try:
                uploaded_file.seek(0)
                sample = uploaded_file.read(2048).decode('utf-8')
                uploaded_file.seek(0)
                dialect = csv.Sniffer().sniff(sample)
                delimiter = dialect.delimiter
                st.info(f"Pemisah (delimiter) terdeteksi: '{delimiter}'")
            except (csv.Error, UnicodeDecodeError) as e:
                st.warning(f"Sniffer gagal ({e}), mencoba deteksi manual.")
                uploaded_file.seek(0)
                header = uploaded_file.readline().decode('utf-8')
                uploaded_file.seek(0)
                delimiter = ';' if header.count(';') > header.count(',') else ','
                st.warning(f"Deteksi otomatis gagal, mencoba dengan delimiter: '{delimiter}'")

            df = pd.read_csv(uploaded_file, delimiter=delimiter, engine='python')
            st.success(f"Dataset '{uploaded_file.name}' berhasil dimuat.")
            # Hapus session state lama jika file baru diunggah
            if 'analysis_results' in st.session_state:
                del st.session_state['analysis_results']
            return df
        except Exception as e:
            st.error(f"Gagal memuat file: {e}. Beralih ke dataset dummy.")
            return create_tgm_dataset()
    else:
        st.info("Tidak ada file diunggah. Menggunakan dataset dummy.")
        return create_tgm_dataset()

def create_tgm_dataset(num_samples=200):
    """
    Membuat dataset dummy yang lebih realistis berdasarkan deskripsi survei "Tingkat Kegemaran Membaca" (TGM).
    """
    # Membuat korelasi dasar antar variabel
    base_reading_habit = np.random.normal(0.5, 0.2, num_samples)
    base_internet_habit = np.random.normal(0.5, 0.2, num_samples)

    data = {
        'Usia': np.random.randint(15, 65, num_samples),
        'Jenis Kelamin': np.random.choice(['Pria', 'Wanita'], num_samples),
        'Pendidikan': np.random.choice(['SD', 'SMP', 'SMA', 'S1', 'S2/S3'], num_samples, p=[0.1, 0.2, 0.4, 0.25, 0.05]),
        # Variabel-variabel ini sekarang berkorelasi dan lebih realistis
        'Frekuensi Membaca (mingguan)': np.clip(base_reading_habit * 7 + np.random.normal(0, 1), 0, 7).round(1),
        'Durasi Membaca (menit/hari)': np.clip(base_reading_habit * 120 + np.random.normal(0, 30), 0, 180).round(0),
        'Jumlah Bacaan (kuartalan)': np.clip(base_reading_habit * 20 + np.random.normal(0, 5), 0, 30).round(0),
        'Frekuensi Internet (mingguan)': np.clip(base_internet_habit * 7 + np.random.normal(0, 1), 0, 7).round(1),
        'Durasi Internet (menit/hari)': np.clip(base_internet_habit * 240 + np.random.normal(0, 60), 0, 300).round(0)
    }
    df = pd.DataFrame(data)

    # Hitung Skor TGM sesuai formula
    # TGM = (0.3*RF + 0.3*DRD + 0.3*NR) + (0.05*IAF + 0.05*DID)
    # Menggunakan nama kolom yang baru
    tgm_score = (0.3 * df['Frekuensi Membaca (mingguan)'] +
                 0.3 * df['Durasi Membaca (menit/hari)'] +
                 0.3 * df['Jumlah Bacaan (kuartalan)'] +
                 0.05 * df['Frekuensi Internet (mingguan)'] +
                 0.05 * df['Durasi Internet (menit/hari)'])

    # Buat Kategori TGM (Target) berdasarkan deskripsi
    # Sangat Rendah: 0-20, Rendah: 20.1-40, Sedang: 40.1-60, Tinggi: 60.1-80, Sangat Tinggi: 80.1-100
    bins = [-np.inf, 20, 40, 60, 80, np.inf]
    labels = ['Sangat Rendah', 'Rendah', 'Sedang', 'Tinggi', 'Sangat Tinggi']
    df['Tingkat Kegemaran Membaca'] = pd.cut(tgm_score, bins=bins, labels=labels, right=True)

    return df

@st.cache_resource
def run_analysis(df: pd.DataFrame, target_column: str):
    """Fungsi utama untuk menjalankan seluruh analisis dan mengembalikan hasilnya."""
    results = {}
    if target_column not in df.columns:
        st.error(f"Kolom target '{target_column}' tidak ditemukan di dalam dataset.")
        return None

    X = df.drop(columns=[target_column])
    y = df[target_column]

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # --- PERBAIKAN: Logika stratifikasi yang lebih tangguh dan sederhana ---
    num_classes = y.nunique()
    stratify_param = y if num_classes > 1 else None
    
    # Cek apakah stratifikasi bisa dilakukan
    if stratify_param is not None and any(y.value_counts() < 2):
         stratify_param = None
         st.warning("Stratifikasi dinonaktifkan karena beberapa kelas hanya memiliki 1 sampel.")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify_param
    )

    for name, model in MODELS.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
            "recall": recall_score(y_test, y_pred, average='weighted', zero_division=0),
            "f1_score": f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        # Simpan juga confusion matrix dan label kelas untuk plotting
        cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
        
        # --- PERBAIKAN: Ekstrak dan simpan Feature Importance ---
        feature_importance_df = None
        # Cek apakah model dalam pipeline memiliki atribut feature_importances_
        model_step = pipeline.named_steps['classifier']
        if hasattr(model_step, 'feature_importances_'):
            preprocessor_step = pipeline.named_steps['preprocessor']
            
            # Dapatkan nama fitur setelah transformasi (scaling, one-hot encoding)
            try:
                feature_names = preprocessor_step.get_feature_names_out()
            except Exception:
                # Fallback jika get_feature_names_out gagal
                feature_names = [f"feature_{i}" for i in range(model_step.feature_importances_.shape[0])]

            importances = model_step.feature_importances_
            feature_importance_df = pd.DataFrame({
                'Fitur': feature_names,
                'Tingkat Kepentingan': importances
            }).sort_values(by='Tingkat Kepentingan', ascending=False)

        results[name] = {"model": pipeline, "metrics": metrics, "confusion_matrix": cm, 
                         "class_labels": pipeline.classes_, "feature_importance": feature_importance_df}

    return results

def main():
    """Fungsi utama untuk menjalankan aplikasi Streamlit."""
    st.set_page_config(page_title="Analisis Minat Baca", layout="wide")

    with st.sidebar:
        st.header("1. Pengaturan Data")
        uploaded_file = st.file_uploader("Unggah file CSV Anda", type=["csv"])

    # --- PERBAIKAN: Membuat judul dinamis berdasarkan nama file ---
    if uploaded_file:
        title = f"📊 Dashboard Analisis: {uploaded_file.name}"
    else:
        title = "📊 Dashboard Analisis Minat Baca (Data Dummy)"
    st.title(title)

    # Muat data dan simpan ke session state agar tidak hilang saat interaksi
    if 'data' not in st.session_state or uploaded_file:
        st.session_state.data = load_data(uploaded_file)
    df = st.session_state.data

    target_col_selection = None
    if not df.empty:
        with st.sidebar:
            st.header("2. Pengaturan Analisis")
            # Coba set default ke 'Tingkat Kegemaran Membaca' jika ada, jika tidak, gunakan kolom terakhir
            default_target = 'Tingkat Kegemaran Membaca'
            if default_target not in df.columns:
                default_target = df.columns[-1]
            
            default_index = list(df.columns).index(default_target)
            target_col_selection = st.selectbox("Pilih Kolom Target (Prediksi)", df.columns, index=default_index)

            if st.button("🚀 Jalankan Analisis Model", type="primary"):
                with st.spinner("Sedang melatih model dan melakukan evaluasi..."):
                    # Buat salinan df untuk analisis agar data asli tidak berubah
                    df_for_analysis = df.copy()
                    # Hapus baris dengan target NaN sebelum analisis
                    original_rows = len(df_for_analysis)
                    df_for_analysis.dropna(subset=[target_col_selection], inplace=True)
                    if len(df_for_analysis) < original_rows:
                        st.warning(f"Ditemukan dan dihapus {original_rows - len(df_for_analysis)} baris karena kolom target '{target_col_selection}' kosong.")

                    analysis_results = run_analysis(df_for_analysis, target_col_selection)
                    if analysis_results:
                        # Simpan hasil ke session state
                        st.session_state['analysis_results'] = analysis_results
                        st.session_state['metrics_df'] = pd.DataFrame({model: res['metrics'] for model, res in analysis_results.items()}).T
                        st.success("Analisis selesai! Lihat hasilnya di tab 'Hasil Analisis Model'.")
                    else:
                        st.error("Terjadi kesalahan saat analisis.")

    # Tentukan tab yang akan ditampilkan
    tabs_to_show = ["📄 Pratinjau Data", "🔍 Eksplorasi Data", "🤖 Hasil Analisis Model"]
    if 'analysis_results' in st.session_state:
        tabs_to_show.append("🔮 Prediksi Manual")

    # Layout menggunakan tab
    tabs = st.tabs(tabs_to_show)
    with tabs[0]: # Pratinjau Data
        st.header("Pratinjau Data Mentah")
        st.dataframe(df)
        st.subheader("Statistik Deskriptif (Kolom Numerik)")
        st.dataframe(df.describe())

    with tabs[1]: # Eksplorasi Data
        st.header("Eksplorasi Data Awal (EDA)")
        if not df.empty:
            st.subheader("Statistik Utama Dataset")
            col1, col2, col3 = st.columns(3)
            col1.metric("Jumlah Baris", f"{df.shape[0]:,}")
            col2.metric("Jumlah Kolom", f"{df.shape[1]:,}")
            if target_col_selection and target_col_selection in df.columns:
                col3.metric(f"Jumlah Kategori '{target_col_selection}'", df[target_col_selection].nunique())
            else:
                col3.metric("Kolom Target", "Belum Dipilih")

            st.divider()

            st.subheader("Distribusi Data pada Setiap Kolom")
            for col in df.columns:
                with st.expander(f"Analisis Kolom: **{col}**"):
                    if pd.api.types.is_numeric_dtype(df[col]):
                        st.write("Tipe: Numerik")
                        fig, ax = plt.subplots()
                        sns.histplot(df[col], kde=True, ax=ax)
                        ax.set_title(f'Distribusi {col}')
                        st.pyplot(fig)
                    else:
                        st.write("Tipe: Kategorikal")
                        fig, ax = plt.subplots()
                        # Urutkan berdasarkan jumlah untuk visualisasi yang lebih baik
                        value_counts = df[col].value_counts()
                        sns.barplot(x=value_counts.index, y=value_counts.values, ax=ax, palette='viridis')
                        ax.set_title(f'Distribusi {col}')
                        ax.set_ylabel('Jumlah')
                        plt.xticks(rotation=45, ha='right')
                        st.pyplot(fig)
        else:
            st.info("Data belum dimuat. Unggah file CSV atau gunakan dataset dummy.")

    with tabs[2]: # Hasil Analisis Model
        st.header("Hasil Analisis & Pemodelan")

        # Cek apakah hasil analisis sudah ada di session state
        if 'analysis_results' in st.session_state:
            analysis_results = st.session_state['analysis_results']
            metrics_df = st.session_state['metrics_df']

            # PERBAIKAN: Tentukan model terbaik di sini agar bisa digunakan di seluruh tab
            best_model_name = metrics_df['f1_score'].idxmax()

            st.subheader("Tabel Perbandingan Metrik Model")
            st.dataframe(metrics_df.style.highlight_max(axis=0, color='lightgreen'))

            st.subheader("Grafik Perbandingan F1-Score Antar Model")
            fig_metrics, ax_metrics = plt.subplots(figsize=(10, 6))
            metrics_to_plot = metrics_df['f1_score']
            sns.barplot(x=metrics_to_plot.index, y=metrics_to_plot.values, ax=ax_metrics, palette='viridis')
            ax_metrics.set_title("Perbandingan F1-Score", fontsize=16)
            ax_metrics.set_xlabel("Model")
            ax_metrics.set_ylabel("F1-Score")
            ax_metrics.tick_params(axis='x', rotation=45)
            st.pyplot(fig_metrics)

            st.divider()

            # --- FITUR BARU: Menampilkan Feature Importance dari Model Terbaik ---
            st.subheader(f"Analisis Faktor Pendorong - Model Terbaik ({best_model_name})")
            best_model_results = analysis_results.get(best_model_name)
            
            if best_model_results and best_model_results['feature_importance'] is not None:
                fi_df = best_model_results['feature_importance']
                
                # Ambil top 15 fitur
                top_n = 15
                fi_df_top = fi_df.head(top_n)

                fig_fi, ax_fi = plt.subplots(figsize=(10, 8))
                sns.barplot(x='Tingkat Kepentingan', y='Fitur', data=fi_df_top, ax=ax_fi, palette='rocket')
                ax_fi.set_title(f'Top {top_n} Fitur Paling Berpengaruh ({best_model_name})')
                ax_fi.set_xlabel('Tingkat Kepentingan (Importance)')
                ax_fi.set_ylabel('Fitur')
                st.pyplot(fig_fi)
                
                with st.expander("Lihat semua data tingkat kepentingan fitur"):
                    st.dataframe(fi_df)
            else:
                st.info(f"Model terbaik ({best_model_name}) tidak mendukung analisis tingkat kepentingan fitur (contohnya: SVC).")

            st.divider()

            st.subheader("Detail Confusion Matrix per Model")
            for model_name, result in analysis_results.items():
                with st.expander(f"Lihat Confusion Matrix untuk {model_name}"):
                    fig_cm, ax_cm = plt.subplots()
                    sns.heatmap(result['confusion_matrix'], annot=True, fmt='d', cmap='Blues', 
                                xticklabels=result['class_labels'], yticklabels=result['class_labels'], ax=ax_cm)
                    ax_cm.set_title(f"Confusion Matrix - {model_name}")
                    ax_cm.set_xlabel("Prediksi")
                    ax_cm.set_ylabel("Aktual")
                    st.pyplot(fig_cm)
        else:
            st.info("Silakan pilih kolom target dan klik 'Jalankan Analisis Model' di sidebar untuk melihat hasilnya.")
    
    # Tab Prediksi Manual hanya muncul jika analisis sudah dijalankan
    if 'analysis_results' in st.session_state:
        with tabs[3]:
            st.header("Prediksi Manual Menggunakan Model Terbaik")

            # Ambil hasil dari session state
            analysis_results = st.session_state['analysis_results']
            metrics_df = st.session_state['metrics_df']
            
            best_model = analysis_results[best_model_name]['model']
            
            st.info(f"Model terbaik yang digunakan untuk prediksi adalah **{best_model_name}** (F1-Score: {metrics_df.loc[best_model_name, 'f1_score']:.4f}).")

            # Dapatkan daftar kolom fitur (tanpa target)
            feature_cols = df.drop(columns=[target_col_selection]).columns

            # Buat form untuk input pengguna
            with st.form("prediction_form"):
                input_data = {}
                st.subheader("Masukkan Data Responden Baru:")
                
                # Buat widget input dinamis berdasarkan tipe data kolom
                for col in feature_cols:
                    if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 2: # Anggap numerik jika bukan biner
                        min_val = float(df[col].min())
                        max_val = float(df[col].max())
                        mean_val = float(df[col].mean())
                        input_data[col] = st.number_input(f"Masukkan {col}", min_value=min_val, max_value=max_val, value=mean_val, step=1.0)
                    else:
                        # PERBAIKAN: Tangani nilai NaN dan tipe data campuran sebelum sorting
                        unique_vals = [str(val) for val in df[col].dropna().unique()]
                        input_data[col] = st.selectbox(f"Pilih {col}", options=sorted(unique_vals))
                
                submitted = st.form_submit_button("Prediksi Tingkat Kegemaran Membaca")

                if submitted:
                    # Ubah input menjadi DataFrame
                    input_df = pd.DataFrame([input_data])
                    
                    # Lakukan prediksi
                    prediction = best_model.predict(input_df)
                    prediction_proba = best_model.predict_proba(input_df)
                    
                    st.success(f"**Hasil Prediksi:** Responden ini memiliki tingkat kegemaran membaca **{prediction[0]}**.")
                    st.write("Probabilitas Prediksi per Kategori:")
                    st.dataframe(pd.DataFrame(prediction_proba, columns=best_model.classes_, index=['Probabilitas']))

if __name__ == '__main__':
    main()
