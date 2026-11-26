# Deteksi Anomali & Segmentasi Transaksi Keuangan (End-to-End Machine Learning)

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Yellowbrick](https://img.shields.io/badge/Yellowbrick-Elbow%20Analysis-blue)](https://www.scikit-yb.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)

> Proyek *End-to-End Machine Learning* untuk analisis perilaku transaksi keuangan, segmentasi nasabah/anomali berbasis **K-Means Clustering & PCA** (*Unsupervised Learning*), serta pembangunan model prediktif berbasis **Decision Tree, Random Forest, dan Hyperparameter Tuning** (*Supervised Learning*).

---

## Latar Belakang & Permasalahan

Pertumbuhan pesat transaksi perbankan digital di kanal `ATM`, `Online`, dan `Branch` meningkatkan risiko anomali serta penyalahgunaan akun. Pada praktiknya, dataset transaksi mentah sering kali belum memiliki label `Fraud / Normal` yang siap latih, serta mengandung nilai hilang (*missing values*), duplikat, pencilan ekstrem (*outliers*), dan atribut identitas seperti ID transaksi dan alamat IP.

Proyek ini menyelesaikan tantangan tersebut melalui alur dua fase:
1. Melakukan pembersihan data mendalam dan *unsupervised clustering* untuk menemukan segmen perilaku transaksi yang jelas serta menghasilkan label `Target` secara objektif.
2. Melatih dan mengoptimasi model *supervised classification* pada data hasil interpretasi (*inverse-transformed*) agar sistem dapat mengklasifikasikan profil transaksi baru secara otomatis.

---

## Tujuan Proyek

- Mengeksplorasi pola transaksi, profil demografi nasabah, dan korelasi antar variabel keuangan.
- Membangun model *clustering* K-Means optimal berdasarkan *Silhouette Elbow Method* serta membandingkannya dengan reduksi dimensi PCA.
- Melakukan *inverse transform* terhadap hasil cluster agar profil tiap segmen dapat diinterpretasikan dalam satuan bisnis asli (USD, usia tahun, detik, nama lokasi/profesi).
- Melatih, membandingkan, dan melakukan *hyperparameter tuning* model klasifikasi (`Decision Tree` dan `Random Forest`) menggunakan `GridSearchCV`.

---

## Informasi Dataset

- **Dataset Awal (`Clustering_Bima_Setia_Sugiharto.ipynb`):** **2.537 baris × 16 kolom** transaksi keuangan (mencakup fitur ID, tanggal, nilai transaksi, saldo, lokasi kota di AS, kanal, perangkat, IP, usia, profesi, durasi transaksi, dan percobaan login).
- **Dataset Bersih Pasca-Preprocessing (`data_clustering.csv` & `data_clustering_inverse.csv`):** **1.945 baris × 11 kolom** (10 fitur + `Target`), dengan **0 nilai kosong**:

| Fitur | Tipe | Deskripsi |
| :--- | :--- | :--- |
| `TransactionAmount` | Numerik | Nilai nominal transaksi (USD: `0.26` – `903.19` pasca outlier removal) |
| `TransactionType` | Kategorikal | Jenis transaksi (`Debit` / `Credit`) |
| `Location` | Kategorikal | Kota lokasi transaksi berlangsung di AS |
| `Channel` | Kategorikal | Kanal transaksi (`ATM`, `Online`, `Branch`) |
| `CustomerAge` | Numerik | Usia nasabah (`18` – `80` tahun) |
| `CustomerOccupation` | Kategorikal | Profesi nasabah (`Doctor`, `Student`, dll.) |
| `TransactionDuration` | Numerik | Durasi transaksi dalam detik (`10` – `300` detik) |
| `LoginAttempts` | Numerik | Jumlah percobaan login sebelum transaksi (`1.0` pasca IQR filtering) |
| `AccountBalance` | Numerik | Saldo rekening pasca transaksi (`102.20` – `14,977.99`) |
| `CustomerAgeGroup` | Rekayasa Fitur | Binning kuantil usia (`rendah`, `sedang`, `tinggi` via `pd.qcut(q=3)`) |
| `Target` | Label Cluster | Hasil segmentasi K-Means (`0`: 980 sampel, `1`: 965 sampel) |

---

## Metodologi & Alur Pengerjaan

### Fase 1: Clustering & Interpretasi (`Clustering_Bima_Setia_Sugiharto.ipynb`)
1. **EDA:** Visualisasi *Correlation Matrix*, histogram distribusi numerik, serta *Boxplot* dan *Violinplot* `TransactionAmount` per `CustomerOccupation`.
2. **Data Cleaning & Feature Engineering:**
   - Menghapus seluruh baris bernilai null dan `21` data duplikat.
   - Menghapus kolom non-prediktif (`TransactionID`, `AccountID`, `DeviceID`, `IP Address`, `MerchantID`, `PreviousTransactionDate`, `TransactionDate`).
   - Encoding kolom kategorikal dengan `LabelEncoder`.
   - Penanganan outlier dengan metode **IQR** (`Q1 - 1.5×IQR` s.d. `Q3 + 1.5×IQR`), menyisakan **1.945 sampel bersih**.
   - Standarisasi fitur numerik menggunakan `StandardScaler` serta binning fitur `CustomerAge` menjadi `CustomerAgeGroup` (3 kuantil).
3. **Pemodelan Clustering:**
   - Penentuan jumlah cluster optimal dengan `KElbowVisualizer(KMeans(), k=(2,10), metric='silhouette')` → menghasilkan **$k = 2$**.
   - Pelatihan `KMeans(n_clusters=2, random_state=42)` dan perbandingan dengan model K-Means pada ruang reduksi **PCA (2 komponen)**.
4. **Interpretasi & Export:**
   - Mengembalikan nilai fitur ke skala asli melalui `scaler.inverse_transform` dan `encoder.inverse_transform`.
   - Menyimpan dataset `data_clustering.csv`, `data_clustering_inverse.csv`, serta artefak `model_clustering.h5` dan `PCA_model_clustering.h5`.

### Fase 2: Klasifikasi & Hyperparameter Tuning (`Klasifikasi_Bima_Setia_Sugiharto.ipynb`)
1. **Memuat & Encoding Data:** Membaca `data_clustering_inverse.csv` (1.945 baris) lalu menerapkan One-Hot Encoding (`pd.get_dummies(..., drop_first=True)` → **55 fitur prediktor + 1 kolom Target**).
2. **Data Splitting:** `train_test_split(test_size=0.2, random_state=42, stratify=y)` menghasilkan **1.556 data latih** dan **389 data uji**.
3. **Pemodelan & Tuning:**
   - Baseline: `DecisionTreeClassifier(random_state=42)` (`decision_tree_model.h5`).
   - Eksplorasi model pembanding: `RandomForestClassifier(random_state=42)` (`explore__Random-Forest__classification.h5`).
   - Optimasi: `GridSearchCV` pada `DecisionTreeClassifier` dengan 5-fold CV (`criterion`: `['gini', 'entropy']`, `max_depth`: `[None, 5, 10, 15]`, `min_samples_split`: `[2, 5, 10]`) → `tuning_classification.h5`.

---

## Struktur Repositori

```text
Financial-Fraud-Detection-ML/
├── Clustering_Bima_Setia_Sugiharto.ipynb        # Notebook EDA, preprocessing, K-Means, PCA & inverse transform
├── Klasifikasi_Bima_Setia_Sugiharto.ipynb       # Notebook OHE, Decision Tree, Random Forest & GridSearchCV
├── data_clustering.csv                          # Dataset hasil clustering dalam skala standar (1.945 baris)
├── data_clustering_inverse.csv                  # Dataset hasil clustering dalam skala asli (1.945 baris)
├── model_clustering.h5                          # Artefak model K-Means tersimpan (joblib)
├── PCA_model_clustering.h5                      # Artefak model K-Means pada komponen PCA (joblib)
├── decision_tree_model.h5                       # Artefak model baseline Decision Tree (joblib)
├── explore__Random-Forest__classification.h5    # Artefak model Random Forest (joblib)
├── tuning_classification.h5                     # Artefak model terbaik hasil GridSearchCV (joblib)
└── README.md
```

---

## Hasil & Evaluasi Model

### 1. Evaluasi & Profil Clustering (`k = 2`)
- **Silhouette Score (K-Means `k=2`):** **`0.5722`** (`0.572159925838334`)

| Cluster (`Target`) | Jumlah Data | Mean Amount | Mean Usia | Mean Durasi | Mean Saldo | Modus Profesi & Kelompok Usia | Karakteristik Segmen |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **Cluster 0** | 980 | \$255.55 | 45.06 thn | 121.12 dtk | \$5,142.17 | `Doctor` (`sedang`) | Nasabah dewasa mapan dengan saldo simpanan rata-rata lebih tinggi dan durasi transaksi lebih hati-hati |
| **Cluster 1** | 965 | \$258.15 | 44.33 thn | 117.30 dtk | \$5,058.81 | `Student` (`rendah`) | Nasabah lebih muda dengan transaksi cepat dan saldo rata-rata lebih rendah |

### 2. Evaluasi Model Klasifikasi (389 Data Uji)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Keterangan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Decision Tree** (Baseline) | **100%** (`1.00`) | `1.00` | `1.00` | `1.00` | Support: 196 (Kelas 0), 193 (Kelas 1) |
| **Random Forest** | **100%** (`1.00`) | `1.00` | `1.00` | `1.00` | Konsisten sempurna di kedua kelas |
| **Tuned Decision Tree** (`GridSearchCV`, 5-fold CV) | **100%** (`1.00`) | `1.00` | `1.00` | `1.00` | Best CV score: **99.36%** (`criterion='gini'`, `max_depth=None`, `min_samples_split=2`) |

> **Catatan Teknis:** Performa uji 100% pada model klasifikasi terjadi karena label `Target` dihasilkan secara deterministik oleh batas partisi K-Means pada ruang fitur yang sama. Selain itu, penghapusan outlier berbasis IQR turut menyaring entri dengan `LoginAttempts > 1`, sehingga pada skenario deteksi fraud nyata di produksi disarankan tetap mempertahankan atau menandai outlier tersebut sebagai fitur sinyal anomali.

---

## Teknologi yang Digunakan

- **Bahasa:** Python 3
- **Analisis & Visualisasi:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `yellowbrick`
- **Machine Learning & Persistensi:** `scikit-learn` (`LabelEncoder`, `StandardScaler`, `KMeans`, `PCA`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GridSearchCV`), `joblib`

---

## Cara Menjalankan Proyek

### 1. Clone Repositori & Instal Dependensi
```bash
git clone https://github.com/Bimzt/Financial-Fraud-Detection-ML.git
cd Financial-Fraud-Detection-ML
pip install pandas numpy scikit-learn matplotlib seaborn yellowbrick joblib jupyter
```

### 2. Jalankan Notebook Secara Berurutan
1. Buka dan jalankan seluruh sel pada `Clustering_Bima_Setia_Sugiharto.ipynb` untuk memuat dataset mentah, menjalankan preprocessing, melatih K-Means & PCA, serta menghasilkan `data_clustering.csv` dan `data_clustering_inverse.csv`.
2. Buka dan jalankan seluruh sel pada `Klasifikasi_Bima_Setia_Sugiharto.ipynb` untuk melatih Decision Tree, Random Forest, dan GridSearchCV di atas `data_clustering_inverse.csv`.

> Catatan penamaan file: Sel penyimpanan Random Forest di `Klasifikasi_Bima_Setia_Sugiharto.ipynb` menulis ke `'explore_<Random-Forest>_classification.h5'`, sedangkan artefak tersimpan di repositori ini bernama `explore__Random-Forest__classification.h5`.
