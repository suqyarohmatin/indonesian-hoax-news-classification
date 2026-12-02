# KLASIFIKASI JUDUL BERITA HOAKS BERBAHASA INDONESIA MENGGUNAKAN MACHINE LEARNING DAN DEEP LEARNING

## INFORMASI PROYEK

**Judul Proyek:**  
Klasifikasi Judul Berita Hoaks Berbahasa Indonesia Menggunakan Machine Learning dan Deep Learning

**Anggota Kelompok:**
1. Rayyan Afif / 244311025
2. Suqya Rohmatin / 244311028

**Program Studi:** Teknologi Rekayasa Perangkat Lunak  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.  
**Tahun Akademik:** 2026/2027  
**Link GitHub Repository:** https://github.com/suqyarohmatin/indonesian-hoax-news-classification  
**Link Video Pembahasan:** Belum tersedia.  
**SDG yang Dipilih:** SDG 16: Perdamaian, Keadilan, dan Kelembagaan yang Tangguh.  
**Target SDG yang Relevan:** Target 16.10, yaitu menjamin akses publik terhadap informasi serta melindungi kebebasan fundamental.

---

# 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Proyek ini disusun mengikuti kerangka **Machine Learning Lifecycle** yang terdiri dari empat tahapan utama yang saling berkaitan dan dapat dilakukan secara berulang (iteratif).

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|---|---|---|---|
| **Learning Problem** | **L** | Apa target, objective, dan data yang digunakan? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model atau arsitektur apa yang digunakan? Bagaimana hypothesis space dan inductive bias-nya? | Bab 6 |
| **Optimization** | **O** | Bagaimana model dilatih dan dioptimasi melalui penyesuaian data serta hyperparameter? | Bab 6 |
| **Predict & Evaluate** | **P** | Seberapa baik hasil prediksi model berdasarkan metrik evaluasi? | Bab 7 |

### Alur Machine Learning Lifecycle

```text
L (Learning Problem)
        |
        v
M (Model Design)
        |
        v
O (Optimization)
        |
        v
P (Predict & Evaluate)
        |
        v
Iterasi / Perbaikan Berdasarkan Hasil Evaluasi
        |
        +---------------------> Kembali ke Tahap L, M, atau O
```

Pada proyek ini, tahap Learning Problem telah dilakukan melalui perumusan masalah, pengumpulan dataset, pemeriksaan data, Exploratory Data Analysis (EDA), dan Data Preparation.

Tahap Model Design dirancang menggunakan tiga pendekatan, yaitu Multinomial Naive Bayes, Support Vector Machine (SVM), dan Long Short-Term Memory (LSTM). Implementasi model yang tersedia pada notebook terbaru adalah Support Vector Machine menggunakan LinearSVC.

Pada tahap Optimization, dilakukan penyeimbangan data training menggunakan teknik undersampling. Proses optimasi model selanjutnya direncanakan melalui pengujian hyperparameter.

Hasil evaluasi digunakan sebagai dasar untuk mengetahui performa model, mengidentifikasi kesalahan klasifikasi, dan menentukan pengembangan selanjutnya.

---

# 1. LEARNING OUTCOMES

Pada proyek ini, mahasiswa diharapkan dapat:

1. **[L]** Mengidentifikasi permasalahan nyata dari ide sendiri yang selaras dengan salah satu tujuan Sustainable Development Goals (SDGs), kemudian merumuskan problem statement yang terdiri dari target, objective, dan data secara jelas.
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) untuk memahami karakteristik dataset yang digunakan.
3. **[L]** Melakukan Data Preparation yang sesuai dengan karakteristik dataset teks berbahasa Indonesia.
4. **[M]** Merancang tiga pendekatan model Machine Learning dengan justifikasi hypothesis space dan inductive bias, yaitu:
   - Model baseline: Multinomial Naive Bayes.
   - Model advanced Machine Learning: Support Vector Machine (SVM).
   - Model Deep Learning: Long Short-Term Memory (LSTM).
5. **[O]** Melakukan optimasi model secara sistematis melalui penyesuaian data training dan pengujian hyperparameter.
6. **[P]** Menggunakan metrik evaluasi yang sesuai dengan jenis tugas klasifikasi, seperti Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix.
7. Menyusun laporan hasil eksperimen secara ilmiah dan sistematis.
8. Mengunggah seluruh kode dan dokumentasi proyek ke GitHub.
9. Menerapkan prinsip software engineering dalam pengembangan proyek agar kode lebih terstruktur dan dapat direproduksi.

---

# 2. PROJECT OVERVIEW [L]

## 2.1 Latar Belakang

Penyebaran berita hoaks melalui media sosial dan platform digital telah menjadi salah satu permasalahan dalam penyebaran informasi di Indonesia. Tingginya volume dan kecepatan aliran informasi digital menyebabkan masyarakat rentan menerima serta menyebarkan informasi yang salah sebelum sempat memverifikasi kebenarannya.

Pembuktian kebenaran berita secara manual membutuhkan waktu, tenaga, dan sumber daya yang cukup banyak. Oleh karena itu, diperlukan pendekatan berbasis teknologi yang dapat membantu proses penyaringan informasi.

Pengembangan sistem otomatis berbasis Machine Learning dan Deep Learning dapat menjadi salah satu pendekatan untuk membantu proses klasifikasi berita. Dengan memanfaatkan teknik Natural Language Processing (NLP), teks berita dapat diolah sehingga model mampu mempelajari pola kata dan karakteristik teks yang berkaitan dengan kategori berita.

Pada proyek ini dikembangkan pendekatan klasifikasi biner untuk membedakan berita hoaks dan berita valid berbahasa Indonesia berdasarkan judul berita.

Sistem yang dikembangkan dirancang sebagai alat bantu penyaringan awal informasi bagi masyarakat, bukan sebagai pengambil keputusan mutlak mengenai kebenaran suatu berita. Hasil prediksi tetap memerlukan verifikasi lebih lanjut dari sumber informasi yang terpercaya.

Implementasi proyek ini mendukung Sustainable Development Goals (SDG) 16, yaitu Perdamaian, Keadilan, dan Kelembagaan yang Tangguh. Secara khusus, proyek berkaitan dengan Target 16.10 melalui upaya membantu masyarakat memperoleh akses informasi yang lebih terpercaya.

**Referensi (berformat APA):**

> Jocelynne, C., Wijayakusuma, I. L., & Harini, L. P. I. (2025). Detection of Political Hoax News Using Fine-Tuning IndoBERT. Journal of Applied Informatics and Computing, 9(2), 354–360. https://doi.org/10.30871/jaic.v9i2.8989

> Rachmawati, O. C. R., & Darmawan, Z. M. E. (2024). The Comparison of Deep Learning Models for Indonesian Political Hoax News Detection. CommIT Journal, 18(2), 123–135. https://doi.org/10.21512/commit.v18i2.10929

## 2.2 Keterkaitan dengan SDGs (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban |
|---|---|---|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | SDG 16: Peace, Justice, and Strong Institutions (Perdamaian, Keadilan, dan Kelembagaan yang Tangguh). |
| **Target SDG** | Target mana yang paling relevan? | Target 16.10: Menjamin akses publik terhadap informasi serta melindungi kebebasan fundamental. |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Tingginya penyebaran berita hoaks di platform digital yang dapat menyebabkan disinformasi, konflik sosial, dan kesalahpahaman masyarakat. Pihak yang terdampak adalah masyarakat umum pengguna internet dan media sosial. |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | Machine Learning dan Deep Learning dapat membantu melakukan klasifikasi awal terhadap judul berita secara otomatis berdasarkan pola kata dan karakteristik teks. |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi terhadap target SDG? | Menghasilkan alat bantu klasifikasi awal yang dapat membantu masyarakat lebih waspada terhadap informasi yang diterima. |
| **Pertimbangan etika** | Apa risiko bias atau dampak kesalahan prediksi? | Terdapat risiko berita valid dianggap hoaks dan berita hoaks dianggap valid. Selain itu, dataset memiliki potensi bias berdasarkan sumber berita. Hasil prediksi bukan keputusan final mengenai kebenaran suatu berita. |

**Sumber ide:**

Ide proyek ini muncul karena sering mendengar pengalaman anggota keluarga, khususnya nenek, yang pernah mempercayai informasi hoaks yang dibaca melalui telepon genggam. Pengalaman tersebut menjadi salah satu alasan untuk mengembangkan sistem yang dapat membantu masyarakat melakukan penyaringan awal terhadap informasi digital.

## 2.3 Ringkasan Alur Lifecycle Proyek

Proyek ini dijalankan melalui tahapan Machine Learning Lifecycle yang meliputi Learning Problem (L), Model Design (M), Optimization (O), dan Predict & Evaluate (P).

Pada tahap Learning Problem, permasalahan dirumuskan sebagai binary text classification dengan target prediksi berupa berita valid (0) dan berita hoaks (1). Dataset diperoleh dari Kaggle yang merupakan gabungan empat sumber berita berbahasa Indonesia, yaitu CNN Indonesia, Kompas, Tempo, dan TurnBackHoax.

Pada tahap Data Understanding dilakukan pemeriksaan karakteristik dataset, jumlah data, missing values, distribusi label, distribusi sumber berita, serta Exploratory Data Analysis (EDA).

Pada tahap Data Preparation dilakukan penanganan missing values, penghapusan penanda kategori pada judul, lowercasing, pemeriksaan dan penghapusan data duplikat, konversi format tanggal, pemilihan fitur, pembagian data, penyeimbangan kelas training, stopword removal, dan stemming.

Pada tahap Model Design direncanakan tiga pendekatan model, yaitu Multinomial Naive Bayes sebagai baseline, Support Vector Machine sebagai advanced Machine Learning, dan Long Short-Term Memory sebagai Deep Learning.

Pada tahap Optimization dilakukan penyesuaian distribusi kelas pada data training menggunakan teknik undersampling. Tahap optimasi model selanjutnya dilakukan melalui pengujian hyperparameter.

---

# 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING [L]

## 3.1 Problem Statements

Permasalahan yang diangkat dalam proyek ini dirumuskan sebagai berikut:

1. **Efisiensi Verifikasi Teks:** Bagaimana membangun model klasifikasi otomatis yang dapat membedakan judul berita hoaks dan berita valid berbahasa Indonesia berdasarkan judul berita secara cepat dan tepat sehingga dapat membantu proses penyaringan informasi?

2. **Kinerja Model:** Bagaimana menerapkan algoritma Machine Learning untuk mengklasifikasikan judul berita hoaks berbahasa Indonesia berdasarkan pola kata pada judul berita?

3. **Penanganan Unstructured Text dan Imbalanced Data:** Bagaimana menerapkan teknik preprocessing dan ekstraksi fitur teks yang sesuai untuk mengolah variasi kosakata serta menangani ketidakseimbangan kelas pada dataset judul berita berbahasa Indonesia?

4. **Kemampuan Generalisasi Model:** Bagaimana kemampuan model dalam melakukan klasifikasi terhadap data yang belum pernah digunakan selama proses training dengan mempertimbangkan keterkaitan antara sumber dataset dan label klasifikasi?

## 3.2 Formulasi Learning Problem (WAJIB)

Permasalahan dirumuskan menggunakan kerangka Learning Problem sebagai berikut:

| Komponen | Pertanyaan Panduan | Jawaban |
|---|---|---|
| **Target** | Apa yang diprediksi? Jenis tugas apa yang digunakan? | Target prediksi berupa label kategori berita biner, yaitu Hoaks (1) atau Valid/Non-Hoaks (0). Jenis tugas: Supervised Learning - Binary Text Classification. |
| **Objective** | Apa yang dioptimalkan? Apa metrik keberhasilan utama? | Mengoptimalkan kemampuan model dalam membedakan judul berita valid dan hoaks. Metrik evaluasi yang diperhatikan meliputi Accuracy, Precision, Recall, dan F1-Score, terutama pada kelas hoaks. |
| **Data** | Apa sumber, ukuran, jenis, dan asumsi data? | Sumber data berasal dari Kaggle, yaitu Indonesian Fact and Hoax Political News. Jumlah data awal adalah 31.353 baris dan setelah cleaning menjadi 31.282 baris. Fitur pemodelan adalah judul berita (`Title`) dengan target `hoax`. |

Jenis pembelajaran yang digunakan adalah **Supervised Learning - Binary Text Classification**, yaitu proses pembelajaran menggunakan data yang telah memiliki label untuk memprediksi kategori berita.

## 3.3 Goals

Tujuan proyek dirumuskan sebagai berikut:

1. Membangun model Machine Learning untuk memprediksi judul berita hoaks berdasarkan pola judul berita.
2. Melakukan analisis dan eksplorasi terhadap dataset berita berbahasa Indonesia.
3. Menerapkan teknik preprocessing untuk mengolah teks judul berita.
4. Menggunakan metode ekstraksi fitur yang sesuai untuk klasifikasi teks.
5. Mengembangkan pendekatan model baseline, advanced Machine Learning, dan Deep Learning.
6. Melakukan optimasi dan evaluasi model menggunakan metrik yang sesuai.
7. Menghasilkan sistem klasifikasi yang dapat dikembangkan lebih lanjut.
8. Mendukung Target SDG 16.10 melalui pengembangan alat bantu penyaringan awal informasi hoaks.

## 3.4 Solution Approach [M]

Proyek ini dirancang menggunakan tiga model dengan karakteristik yang berbeda.

### Model 1 - Baseline Model

**Nama Model:** Multinomial Naive Bayes.

**Teori Singkat:**

Multinomial Naive Bayes merupakan algoritma klasifikasi berbasis probabilitas yang menggunakan Teorema Bayes untuk menentukan kategori data berdasarkan distribusi fitur.

Dalam klasifikasi teks, algoritma ini dapat digunakan untuk mempelajari hubungan antara kemunculan kata dan kategori berita.

**Alasan Pemilihan:**

Multinomial Naive Bayes dipilih sebagai model baseline karena memiliki struktur sederhana, efisien, dan sesuai untuk klasifikasi teks.

**Status Implementasi:** Belum diimplementasikan pada notebook terbaru.

### Model 2 - Advanced / ML Model

**Nama Model:** Support Vector Machine (SVM) menggunakan LinearSVC.

**Teori Singkat:**

Support Vector Machine merupakan algoritma supervised learning yang digunakan untuk menyelesaikan permasalahan klasifikasi dengan mencari hyperplane optimal yang memisahkan kelas data.

Pada proyek ini, SVM dirancang menggunakan representasi fitur teks hasil TF-IDF untuk mempelajari pola kata dan kombinasi kata yang berkaitan dengan kategori berita.

**Alasan Pemilihan:**

SVM dipilih karena sesuai untuk pengolahan data teks dengan jumlah fitur yang tinggi dan representasi sparse seperti TF-IDF.

Model LinearSVC digunakan untuk melakukan klasifikasi teks menggunakan batas keputusan linear.

**Status Implementasi:** Implementasi tersedia pada notebook proyek. Tahapan pemodelan dan evaluasinya dibahas pada bagian selanjutnya.

### Model 3 - Deep Learning Model

**Nama Model:** Long Short-Term Memory (LSTM).

**Teori Singkat:**

LSTM merupakan salah satu arsitektur Recurrent Neural Network yang dirancang untuk memproses data berurutan.

Arsitektur ini memiliki mekanisme memory cell yang memungkinkan model mempertahankan informasi penting dari urutan kata.

**Alasan Pemilihan:**

LSTM dipilih karena sesuai untuk data teks yang memiliki karakteristik sekuensial. Model ini direncanakan untuk mempelajari hubungan antarkata dan pola urutan kata dalam judul berita.

**Status Implementasi:** Belum diimplementasikan pada notebook terbaru.

---

# 4. DATA UNDERSTANDING [L]

## 4.1 Informasi Dataset

**Sumber Dataset:**

[Indonesian Fact and Hoax Political News - Kaggle](https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news)

Dataset yang digunakan dalam proyek ini merupakan gabungan empat kumpulan data berita berbahasa Indonesia, yaitu CNN Indonesia, Kompas, Tempo, dan TurnBackHoax.

File dataset yang digunakan berasal dari folder `Cleaned` di dalam arsip ZIP. Setiap file Excel dibaca menggunakan library Pandas, kemudian digabungkan menjadi satu DataFrame.

Pada proses penggabungan, setiap dataset diberikan kolom tambahan bernama `source` untuk menunjukkan asal sumber berita. Kolom tersebut digunakan untuk memudahkan pemeriksaan distribusi data berdasarkan sumber dan label klasifikasi.

### Proses Penggabungan Dataset

Empat file Excel yang digunakan:

| Sumber Dataset | Nama File |
|---|---|
| CNN Indonesia | `dataset_cnn_10k_cleaned.xlsx` |
| Kompas | `dataset_kompas_4k_cleaned.xlsx` |
| Tempo | `dataset_tempo_6k_cleaned.xlsx` |
| TurnBackHoax | `dataset_turnbackhoax_10_cleaned.xlsx` |

Penggabungan dilakukan menggunakan fungsi `pd.concat()` setelah seluruh file Excel berhasil dibaca.

Hasil penggabungan menghasilkan **31.353 baris dan 13 kolom**.

### Distribusi Dataset Awal

| Sumber Dataset | Jumlah Baris | Label |
|---|---:|---|
| CNN Indonesia | 9.630 | Valid (0) |
| Kompas | 4.750 | Valid (0) |
| Tempo | 6.592 | Valid (0) |
| TurnBackHoax | 10.381 | Hoaks (1) |
| **Total** | **31.353** | |

### Karakteristik Dataset

| Komponen | Keterangan |
|---|---|
| Jumlah baris awal | 31.353 |
| Jumlah kolom setelah penggabungan | 13 kolom |
| Format file | XLSX |
| Bahasa | Indonesia |
| Jenis data | Teks dan metadata |
| Jenis pembelajaran | Supervised Learning |
| Jenis tugas | Binary Text Classification |
| Target prediksi | `hoax` |
| Label 0 | Berita valid/non-hoaks |
| Label 1 | Berita hoaks |

Dataset termasuk data teks tidak terstruktur (*unstructured text*) karena informasi utamanya berupa judul dan isi artikel. Selain itu, dataset memiliki beberapa kolom metadata seperti waktu publikasi, penulis, tag, URL, dan sumber berita.

> **Catatan sumber:** Seluruh data valid berasal dari CNN Indonesia, Kompas, dan Tempo, sedangkan seluruh data hoaks berasal dari TurnBackHoax. Kondisi tersebut menunjukkan adanya keterkaitan yang sangat kuat antara sumber dataset dan label klasifikasi sehingga berpotensi menimbulkan source bias.

## 4.2 Deskripsi Fitur

Setelah empat dataset digabungkan, terdapat 13 kolom dengan tipe data yang berbeda-beda.

Berikut deskripsi kolom berdasarkan hasil penggabungan dataset:

| Nama Fitur | Tipe Data | Deskripsi |
|---|---|---|
| `Unnamed: 0` | Integer | Kolom indeks dari file asal. |
| `Title` | Object | Judul artikel berita. |
| `Timestamp` | Object | Waktu publikasi artikel. |
| `FullText` | Object | Isi artikel berita. |
| `Tags` | Object | Tag atau kategori artikel. |
| `Author` | Object | Nama penulis artikel. |
| `Url` | Object | Alamat sumber artikel. |
| `text_new` | Object | Teks hasil pemrosesan yang tersedia pada sebagian sumber. |
| `hoax` | Integer | Label target klasifikasi, yaitu 0 atau 1. |
| `source` | Object | Sumber asal dataset. |
| `politik` | Float | Penanda kategori politik. |
| `Narasi` | Object | Narasi klaim pada dataset TurnBackHoax. |
| `Clean Narasi` | Object | Narasi yang telah dibersihkan. |

### Penyederhanaan Dataset

Pada tahap awal dilakukan penyederhanaan dataset dengan membuat kolom sementara bernama `text_clean`.

Kolom tersebut dibuat berdasarkan ketersediaan data dengan urutan:

1. Menggunakan `text_new` apabila tersedia, kemudian mengisi nilai kosong menggunakan `FullText`.
2. Menggunakan `Clean Narasi` apabila `text_new` tidak tersedia, kemudian mengisi nilai kosong menggunakan `FullText`.
3. Menggunakan `FullText` apabila kolom sebelumnya tidak tersedia.

Setelah itu, dilakukan pemilihan kolom inti yang terdiri dari:

```python
keep_cols = ['Title', 'Timestamp', 'text_clean', 'hoax']

data = data[keep_cols].copy()
```

Hasil penyederhanaan menghasilkan dataset dengan empat kolom, yaitu `Title`, `Timestamp`, `text_clean`, dan `hoax`.

Namun, pada tahap pemodelan akhir, kolom `text_clean` tidak digunakan dan dihapus. Fitur yang digunakan hanya judul berita (`Title`) dan label klasifikasi (`hoax`).

### Fitur yang Digunakan untuk Pemodelan

Fitur yang digunakan dalam proses klasifikasi adalah:

- `Title`: Judul berita sebagai variabel input (X).
- `hoax`: Label klasifikasi sebagai variabel target (y).

Dengan demikian, model menggunakan judul berita saja sebagai input, bukan gabungan judul dan isi artikel.

## 4.3 Kondisi Data

### 4.3.1 Missing Values

Berdasarkan hasil pemeriksaan awal setelah empat dataset digabungkan, ditemukan beberapa nilai kosong pada sejumlah kolom.

Hasil pemeriksaan missing values:

| Nama Kolom | Jumlah Missing Values |
|---|---:|
| `Unnamed: 0` | 0 |
| `Title` | 21 |
| `Timestamp` | 21 |
| `FullText` | 27 |
| `Tags` | 162 |
| `Author` | 337 |
| `Url` | 0 |
| `text_new` | 10.408 |
| `hoax` | 0 |
| `source` | 0 |
| `politik` | 20.972 |
| `Narasi` | 20.972 |
| `Clean Narasi` | 24.851 |

Nilai kosong pada kolom `Title` perlu ditangani karena kolom tersebut merupakan fitur utama yang digunakan dalam proses klasifikasi.

Setelah dilakukan penyederhanaan dataset, pemeriksaan menunjukkan terdapat nilai kosong sebagai berikut:

| Nama Kolom | Missing Values |
|---|---:|
| `Title` | 21 |
| `Timestamp` | 21 |
| `text_clean` | 27 |
| `hoax` | 0 |

Penanganan missing values dilakukan dengan menghapus baris yang tidak memiliki judul berita menggunakan fungsi `dropna()` pada kolom `Title`.

Setelah proses tersebut, hasil pemeriksaan menunjukkan:

| Nama Kolom | Sisa Missing Values |
|---|---:|
| `Title` | 0 |
| `Timestamp` | 0 |
| `text_clean` | 6 |
| `hoax` | 0 |

Enam nilai kosong pada `text_clean` tetap ada karena kolom tersebut tidak digunakan dalam pemodelan akhir. Kolom `text_clean` kemudian dihapus sebelum proses data splitting.

### 4.3.2 Duplicate Data

Pemeriksaan duplikasi dilakukan berdasarkan kesamaan judul berita setelah proses penghapusan penanda kategori dan lowercasing pada judul.

Pemeriksaan dilakukan menggunakan kolom `Title` untuk mengetahui judul yang muncul lebih dari satu kali.

Hasil pemeriksaan menunjukkan:

- Jumlah kelompok judul duplikat: 49.
- Jumlah baris duplikat tambahan: 50.
- Jumlah judul dengan konflik label: 0.

Sebelum penghapusan, dilakukan pemeriksaan konflik label untuk memastikan judul yang sama tidak memiliki label berbeda.

Hasil pemeriksaan menunjukkan tidak ditemukan judul yang sama dengan label berbeda. Oleh karena itu, penghapusan data duplikat dilakukan menggunakan fungsi `drop_duplicates()` dengan parameter `subset=['Title']` dan `keep='first'`.

Hasilnya, jumlah data berkurang dari 31.332 menjadi 31.282 baris.

Dengan demikian, setelah proses penghapusan, tidak ditemukan lagi judul duplikat maupun konflik label berdasarkan pemeriksaan yang dilakukan.

### 4.3.3 Pemeriksaan Variasi Panjang Judul

Pemeriksaan variasi panjang judul dilakukan untuk mengetahui karakteristik jumlah kata pada judul berita berdasarkan kategori valid dan hoaks.

Pemeriksaan dilakukan dengan menghitung jumlah kata pada kolom `Title`, kemudian memisahkan data berdasarkan label 0 dan 1.

Hasil perhitungan divisualisasikan menggunakan Boxplot untuk membandingkan distribusi panjang judul pada kedua kategori.

Berdasarkan hasil visualisasi, terdapat variasi jumlah kata pada judul berita valid maupun hoaks. Beberapa judul memiliki jumlah kata lebih tinggi dibandingkan sebagian besar data lainnya.

Pemeriksaan ini hanya digunakan untuk mengetahui karakteristik panjang judul. Pada notebook tidak dilakukan perhitungan IQR maupun penghapusan data berdasarkan outlier.

Data tetap dipertahankan karena perbedaan panjang judul tidak secara otomatis menunjukkan bahwa data tersebut salah atau tidak valid.

### 4.3.4 Imbalanced Data

Berdasarkan pemeriksaan awal, jumlah berita valid lebih banyak dibandingkan jumlah berita hoaks.

Distribusi label sebelum proses cleaning:

| Kelas | Jumlah | Persentase |
|---|---:|---:|
| Valid (0) | 20.972 | 66,89% |
| Hoaks (1) | 10.381 | 33,11% |
| **Total** | **31.353** | **100%** |

Setelah proses cleaning, distribusi label menjadi:

| Kelas | Jumlah | Persentase |
|---|---:|---:|
| Valid (0) | 20.940 | 66,94% |
| Hoaks (1) | 10.342 | 33,06% |
| **Total** | **31.282** | **100%** |

Distribusi tersebut menunjukkan bahwa dataset memiliki ketidakseimbangan kelas (*imbalanced data*) dengan perbandingan sekitar 2:1. Kelas valid merupakan kelas mayoritas, sedangkan kelas hoaks merupakan kelas minoritas.

Kondisi tersebut perlu diperhatikan dalam proses pemodelan agar model tidak terlalu cenderung memprediksi kelas mayoritas.

Untuk menangani kondisi tersebut, pada tahap Data Preparation dilakukan penyeimbangan kelas menggunakan teknik undersampling yang hanya diterapkan pada data training. Data validation dan testing tetap mempertahankan distribusi kelas aslinya.

### 4.3.5 Noise dan Kualitas Data

Teks berita yang berasal dari beberapa sumber memiliki kemungkinan perbedaan format penulisan, tanda baca, karakter khusus, dan penggunaan spasi yang tidak konsisten.

Selain itu, terdapat perbedaan gaya penulisan antara artikel berita dari portal berita dan artikel pemeriksaan fakta dari TurnBackHoax.

Pada pemeriksaan judul TurnBackHoax ditemukan beberapa penanda kategori yang terdapat pada awal judul berita.

Hasil pemeriksaan sepuluh penanda kategori teratas:

| Penanda Kategori | Jumlah |
|---|---:|
| SALAH | 8.025 |
| BENAR | 425 |
| HOAX | 394 |
| KLARIFIKASI | 318 |
| DISINFORMASI | 184 |
| BERITA | 175 |
| FALSE | 129 |
| EDUKASI | 42 |
| Top 5 | 34 |
| ACARA | 15 |

Hasil pemeriksaan menunjukkan terdapat 425 judul dengan penanda `[BENAR]`, meskipun seluruh data TurnBackHoax diberikan label `hoax = 1`.

Kondisi tersebut menunjukkan adanya potensi ketidaksesuaian antara penanda kategori pada judul dengan label klasifikasi yang diberikan pada dataset.

Penanda kategori seperti `[SALAH]`, `[BENAR]`, `[HOAX]`, `[KLARIFIKASI]`, dan `[DISINFORMASI]` berpotensi memberikan petunjuk langsung mengenai kategori berita kepada model.

Oleh karena itu, penanda kategori di awal judul dihapus menggunakan Regular Expression (Regex) sebelum digunakan dalam proses pemodelan.

Meskipun demikian, penghapusan penanda kategori belum sepenuhnya menyelesaikan permasalahan kualitas label. Pemeriksaan fakta secara manual tetap diperlukan untuk memastikan kesesuaian antara isi informasi dan label yang diberikan.

### 4.3.6 Asumsi Data dan Potensi Source Bias

Dataset digunakan untuk kebutuhan *supervised learning*. Model mempelajari hubungan antara teks judul berita sebagai input dan label `hoax` sebagai target klasifikasi.

Namun, berdasarkan hasil pemeriksaan distribusi sumber dan label, ditemukan bahwa setiap sumber dataset memiliki kategori yang berbeda secara konsisten.

Distribusi sumber berdasarkan label:

| Sumber Dataset | Valid (0) | Hoaks (1) | Total |
|---|---:|---:|---:|
| CNN Indonesia | 9.630 | 0 | 9.630 |
| Kompas | 4.750 | 0 | 4.750 |
| Tempo | 6.592 | 0 | 6.592 |
| TurnBackHoax | 0 | 10.381 | 10.381 |
| **Total** | **20.972** | **10.381** | **31.353** |

Berdasarkan tabel tersebut, seluruh data valid berasal dari CNN Indonesia, Kompas, dan Tempo, sedangkan seluruh data hoaks berasal dari TurnBackHoax.

Kondisi ini menunjukkan adanya keterkaitan yang sangat kuat antara sumber dataset dan label klasifikasi. Permasalahan tersebut dikenal sebagai *source bias*.

Akibatnya, model berpotensi mempelajari karakteristik gaya penulisan, pemilihan kata, atau format judul dari masing-masing sumber, bukan benar-benar mengenali karakteristik berita hoaks dan berita valid.

Pada tahap Data Preparation, kolom `source` tidak digunakan sebagai fitur input model. Model menggunakan kolom `Title` sebagai input dan `hoax` sebagai target.

Meskipun demikian, penghapusan kolom `source` tidak otomatis menghilangkan source bias karena pola bahasa dan karakteristik penulisan dari sumber berita masih dapat terdapat dalam judul.

Pembagian data menggunakan metode stratified split dengan `random_state=42` bertujuan menjaga proporsi kelas valid dan hoaks pada setiap bagian data. Namun, pembagian secara acak belum sepenuhnya mengatasi keterkaitan antara sumber berita dan label.

Oleh karena itu, evaluasi lanjutan perlu menggunakan dataset dengan sumber berita yang lebih beragam pada setiap kelas serta pengujian berdasarkan pemisahan sumber berita untuk mengetahui kemampuan generalisasi model secara lebih objektif.

## 4.4 Exploratory Data Analysis (EDA)

Exploratory Data Analysis (EDA) merupakan proses pemeriksaan dan pemahaman karakteristik dataset sebelum dilakukan pemodelan.

Pada notebook yang dijalankan, telah dibuat tiga visualisasi utama untuk memahami distribusi label, variasi panjang judul, serta keterkaitan sumber dataset dengan label klasifikasi.

### Visualisasi 1: Distribusi Kelas Berita Valid dan Hoaks

Visualisasi pertama menggunakan grafik batang (*bar chart*) untuk memperlihatkan jumlah berita berdasarkan label klasifikasi.

Hasil pemeriksaan sebelum cleaning:

| Kelas | Jumlah |
|---|---:|
| Valid (0) | 20.972 |
| Hoaks (1) | 10.381 |
| **Total** | **31.353** |

**Insight berdasarkan hasil aktual:**

Berdasarkan visualisasi distribusi kelas, jumlah berita valid sebanyak 20.972 data atau 66,89%, sedangkan berita hoaks sebanyak 10.381 data atau 33,11%.

Hal ini menunjukkan bahwa dataset memiliki ketidakseimbangan kelas (*imbalanced data*), dengan jumlah berita valid sebagai kelas mayoritas.

Kondisi tersebut perlu diperhatikan dalam proses pelatihan dan evaluasi model agar performa klasifikasi pada kelas hoaks tetap dapat diukur dengan baik.

**Gambar 4.1 Distribusi Kelas Berita Valid dan Hoaks**

![Distribusi Kelas Berita Valid dan Hoaks](Docs/images/eda-distribusi-label.png)

### Visualisasi 2: Distribusi Jumlah Kata dalam Judul Berita

Visualisasi kedua menggunakan Boxplot untuk memperlihatkan distribusi jumlah kata pada kolom `Title` berdasarkan kategori berita valid dan hoaks.

Pemeriksaan dilakukan dengan menghitung jumlah kata dari setiap judul, kemudian memisahkan data berdasarkan label 0 dan 1.

**Insight berdasarkan hasil aktual:**

Berdasarkan visualisasi Boxplot, kedua kategori berita memiliki variasi panjang judul yang berbeda.

Terdapat sejumlah judul yang memiliki jumlah kata lebih tinggi dibandingkan sebagian besar data lainnya. Kondisi tersebut menunjukkan adanya variasi panjang teks pada masing-masing kategori.

Meskipun demikian, panjang judul tidak dapat dijadikan indikator langsung untuk menentukan kebenaran suatu berita. Visualisasi ini hanya digunakan untuk memahami karakteristik data teks yang digunakan dalam penelitian.

**Gambar 4.2 Distribusi Panjang Judul Berdasarkan Kelas**

![Distribusi Panjang Judul Berdasarkan Kelas](Docs/images/eda-panjang-judul.png)

### Visualisasi 3: Distribusi Kelas Berdasarkan Sumber Dataset

Visualisasi ketiga menggunakan *stacked bar chart* untuk menunjukkan distribusi kelas berita pada setiap sumber dataset.

**Insight berdasarkan hasil aktual:**

Berdasarkan visualisasi distribusi kelas berdasarkan sumber dataset, CNN Indonesia, Kompas, dan Tempo seluruhnya memiliki label valid, sedangkan TurnBackHoax seluruhnya memiliki label hoaks.

Hal ini menunjukkan bahwa terdapat keterkaitan yang sangat kuat antara sumber dataset dan label klasifikasi.

Kondisi tersebut berpotensi menimbulkan source bias karena model dapat mempelajari karakteristik penulisan atau format judul dari sumber berita, bukan benar-benar mengenali karakteristik berita hoaks dan berita valid.

**Gambar 4.3 Distribusi Kelas Berdasarkan Sumber Dataset**

![Distribusi Kelas Berdasarkan Sumber Dataset](Docs/images/eda-sumber-label.png)

> **Catatan:** Ketiga visualisasi tersebut dibuat menggunakan Python dan Matplotlib pada Google Colab. Visualisasi distribusi kelas dan distribusi berdasarkan sumber menggunakan dataset sebelum cleaning, sedangkan visualisasi panjang judul menggunakan kolom `Title`, bukan isi artikel `FullText`.

---

# 5. DATA PREPARATION

Bagian ini menjelaskan tahapan transformasi dan preprocessing yang dilakukan terhadap dataset sebelum digunakan dalam proses pemodelan.

## 5.1 Data Cleaning

Data cleaning dilakukan untuk memastikan data yang digunakan memiliki struktur dan kualitas yang sesuai untuk proses klasifikasi.

Tahapan yang dilakukan meliputi:

### 1. Handling Missing Values

Pada pemeriksaan awal ditemukan 21 nilai kosong pada kolom `Title`.

Strategi yang digunakan adalah menghapus baris yang memiliki nilai kosong pada kolom `Title` menggunakan fungsi `dropna()`.

Implementasi:

```python
data = data.dropna(subset=['Title'])
```

Penghapusan dipilih karena judul merupakan informasi utama yang digunakan sebagai input dalam proses klasifikasi.

Hasilnya, sebanyak 21 baris data dihapus sehingga jumlah data berkurang dari 31.353 menjadi 31.332 baris.

Setelah penghapusan tersebut, masih terdapat enam nilai kosong pada kolom `text_clean`. Namun, kolom `text_clean` tidak digunakan dalam pemodelan akhir sehingga tidak dilakukan penghapusan tambahan berdasarkan kolom tersebut.

### 2. Removing Duplicates

Penghapusan data duplikat dilakukan berdasarkan kesamaan judul berita.

Sebelum dibandingkan, teks pada kolom `Title` diubah menjadi huruf kecil dan penanda kategori pada awal judul dihapus.

Langkah ini dilakukan agar judul dengan perbedaan penanda kategori dan huruf kapital dapat diperiksa secara lebih konsisten.

Hasil pemeriksaan menemukan 49 kelompok judul duplikat dengan jumlah 50 baris duplikat tambahan.

Sebelum penghapusan, dilakukan pemeriksaan konflik label. Hasilnya menunjukkan tidak ditemukan judul yang sama dengan label berbeda.

Penghapusan dilakukan menggunakan fungsi:

```python
data = data.drop_duplicates(
    subset=['Title'],
    keep='first'
).copy()
```

Hasilnya, jumlah data berkurang dari 31.332 menjadi 31.282 baris.

### 3. Data Type Conversion

Konversi tipe data dilakukan untuk memastikan kolom `Timestamp` dapat diproses menjadi format tanggal.

Pada proses ini, format tanggal dari sumber yang berbeda diseragamkan melalui beberapa tahapan, yaitu:

1. Menghapus awalan `Kompas.com -` apabila tersedia.
2. Menghapus keterangan `Diperbarui`.
3. Menghapus nama hari pada awal tanggal.
4. Menghapus keterangan waktu `WIB`.
5. Mengubah nama bulan Bahasa Indonesia menjadi Bahasa Inggris.
6. Mengonversi data menggunakan fungsi `pd.to_datetime()`.

Implementasi:

```python
data['Timestamp'] = pd.to_datetime(
    ts,
    format='mixed',
    dayfirst=True,
    errors='coerce'
)

data['Timestamp'] = (
    data['Timestamp'].dt.strftime('%Y-%m-%d')
)
```

Hasil konversi:

| Keterangan | Jumlah |
|---|---:|
| Total data | 31.282 |
| Timestamp berhasil dikonversi | 31.282 |
| Timestamp gagal dikonversi | 0 |

Kolom `Timestamp` selanjutnya digunakan untuk pemeriksaan distribusi tahun berdasarkan kategori berita, kemudian dihapus karena tidak digunakan sebagai fitur utama dalam pemodelan.

### Hasil Akhir Data Cleaning

| Keterangan | Jumlah |
|---|---:|
| Data awal | 31.353 |
| Data dihapus karena Title kosong | 21 |
| Data setelah penanganan missing values | 31.332 |
| Data duplikat tambahan yang dihapus | 50 |
| **Data setelah cleaning** | **31.282** |

Distribusi label setelah proses cleaning:

| Kelas | Jumlah | Persentase |
|---|---:|---:|
| Valid (0) | 20.940 | 66,94% |
| Hoaks (1) | 10.342 | 33,06% |
| **Total** | **31.282** | **100%** |

## 5.2 Feature Engineering

Feature engineering dilakukan untuk memilih fitur yang relevan dengan tujuan klasifikasi dan menghapus fitur yang tidak diperlukan.

Tahapan yang dilakukan adalah sebagai berikut:

### 1. Menghapus Penanda Kategori pada Judul

Menghapus penanda kategori yang terdapat pada awal judul berita, seperti `[SALAH]`, `[BENAR]`, `[HOAX]`, dan penanda lainnya.

Penghapusan dilakukan menggunakan Regular Expression (Regex) agar model tidak terlalu bergantung pada penanda kategori yang berpotensi memberikan petunjuk langsung terhadap label.

Implementasi:

```python
import re

def hapus_tags(title):
    cleaned = re.sub(
        r'^\s*[\[\(][^\]\)]+[\]\)]\s*',
        '',
        str(title)
    )
    return cleaned.strip()

data['Title'] = data['Title'].apply(hapus_tags)
```

### 2. Menghapus Fitur yang Tidak Digunakan

Pada tahap awal dilakukan pemeriksaan distribusi tahun berdasarkan kategori berita menggunakan kolom `Timestamp`.

Hasil pemeriksaan kemudian digunakan sebagai bahan pertimbangan dalam pemilihan fitur.

Kolom sementara `Year` dan `Kategori_Hoax` digunakan untuk membantu pemeriksaan distribusi tersebut. Setelah pemeriksaan selesai, kolom berikut dihapus:

- `Timestamp`
- `Year`
- `Kategori_Hoax`
- `text_clean`

Penghapusan dilakukan karena kolom-kolom tersebut tidak digunakan sebagai input utama dalam pemodelan akhir.

### 3. Pemilihan Fitur dan Target

Setelah proses cleaning dan pemilihan fitur, dataset akhir terdiri dari dua kolom, yaitu:

- `Title` sebagai variabel input (X).
- `hoax` sebagai variabel target (y).

Implementasi:

```python
X = data['Title']
y = data['hoax']
```

Dengan demikian, model menggunakan judul berita untuk memprediksi label klasifikasi.

## 5.3 Data Splitting

Data splitting dilakukan untuk membagi dataset menjadi tiga bagian, yaitu data training, validation, dan testing.

Strategi yang digunakan adalah pembagian data dengan perbandingan 70:15:15.

### Hasil Pembagian Data

| Jenis Data | Persentase | Jumlah Sampel |
|---|---:|---:|
| Training | 70% | 21.897 |
| Validation | 15% | 4.692 |
| Testing | 15% | 4.693 |
| **Total** | **100%** | **31.282** |

Pembagian data dilakukan menggunakan fungsi `train_test_split()` dari library Scikit-learn melalui dua tahap pembagian.

Tahap pertama memisahkan 70% data training dan 30% data sementara. Selanjutnya, data sementara dibagi kembali menjadi data validation dan testing dengan perbandingan yang sama.

Metode stratify digunakan untuk mempertahankan proporsi kelas valid dan hoaks pada masing-masing bagian data. Selain itu, digunakan `random_state=42` agar proses pembagian menghasilkan hasil yang konsisten ketika kode dijalankan kembali.

Implementasi:

```python
from sklearn.model_selection import train_test_split

# Memisahkan fitur dan target
X = data['Title']
y = data['hoax']

# Pembagian data training dan data sementara
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Membagi data sementara menjadi validation dan testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)
```

Distribusi kelas pada setiap bagian data sebelum balancing:

| Dataset | Valid (0) | Hoaks (1) | Total |
|---|---:|---:|---:|
| Training | 14.658 | 7.239 | 21.897 |
| Validation | 3.141 | 1.551 | 4.692 |
| Testing | 3.141 | 1.552 | 4.693 |
| **Total** | **20.940** | **10.342** | **31.282** |

Data training digunakan untuk mempelajari pola klasifikasi. Data validation digunakan untuk memantau performa dan memilih konfigurasi model, sedangkan data testing digunakan untuk evaluasi akhir model.

## 5.4 Data Balancing

Data balancing dilakukan untuk mengatasi ketidakseimbangan kelas pada data training.

Pada implementasi notebook digunakan teknik **Undersampling**, yaitu mengurangi jumlah data pada kelas mayoritas agar jumlahnya sama dengan kelas minoritas.

Dalam proyek ini, kelas Valid (0) merupakan kelas mayoritas, sedangkan kelas Hoaks (1) merupakan kelas minoritas.

Tahapan yang dilakukan adalah:

1. Menggabungkan fitur dan label dari data training.
2. Memisahkan data berdasarkan kelas valid dan hoaks.
3. Mengambil sampel kelas valid sebanyak jumlah data hoaks.
4. Menggabungkan kembali kedua kelas.
5. Mengacak data training hasil balancing.

Implementasi:

```python
# Menggabungkan fitur dan label training
train_data = pd.DataFrame({
    'Title': X_train,
    'hoax': y_train
})

# Memisahkan data berdasarkan kelas
data_valid = train_data[train_data['hoax'] == 0]
data_hoaks = train_data[train_data['hoax'] == 1]

# Mengambil jumlah data yang sama
data_valid = data_valid.sample(
    n=len(data_hoaks),
    random_state=42
)

# Menggabungkan kembali data
train_balanced = pd.concat([
    data_valid,
    data_hoaks
])

# Mengacak data training
train_balanced = train_balanced.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Memisahkan kembali fitur dan label
X_train = train_balanced['Title']
y_train = train_balanced['hoax']
```

### Hasil Balancing Data Training

| Kategori | Sebelum Balancing | Setelah Balancing |
|---|---:|---:|
| Valid (0) | 14.658 | 7.239 |
| Hoaks (1) | 7.239 | 7.239 |
| **Total** | **21.897** | **14.478** |

Balancing hanya diterapkan pada data training. Data validation dan testing tetap menggunakan distribusi aslinya agar evaluasi model dapat dilakukan menggunakan data yang tidak diseimbangkan.

## 5.5 Stopword Removal

Stopword removal merupakan tahapan preprocessing untuk menghapus kata-kata yang dianggap kurang memiliki informasi penting dalam proses klasifikasi teks.

Pada proyek ini digunakan library Sastrawi untuk memperoleh daftar stopword bahasa Indonesia.

Implementasi:

```python
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory
)

factory = StopWordRemoverFactory()

stopwords = set(factory.get_stop_words())

# Mempertahankan kata negasi
kata_penting = {
    'tidak',
    'bukan',
    'belum',
    'jangan'
}

stopwords = stopwords - kata_penting
```

Selanjutnya dibuat fungsi untuk menghapus stopword dari teks:

```python
def remove_stopwords(text):
    if not isinstance(text, str):
        return ""

    words = re.findall(r'\b\w+\b', text.lower())

    filtered_words = [
        word for word in words
        if word not in stopwords
    ]

    return ' '.join(filtered_words)
```

Penerapan stopword removal dilakukan pada data training, validation, dan testing.

```python
X_train = X_train.apply(remove_stopwords)
X_val = X_val.apply(remove_stopwords)
X_test = X_test.apply(remove_stopwords)
```

Dalam proses ini, kata negasi seperti `tidak`, `bukan`, `belum`, dan `jangan` dipertahankan karena dapat memengaruhi makna suatu pernyataan.

Contoh hasil stopword removal:

| Sebelum | Sesudah |
|---|---|
| informasi pengangkatan pppk tanpa tes | informasi pengangkatan pppk tes |
| penemu listrik naufal rizky tidak dipedulikan jokowi | penemu listrik naufal rizky tidak dipedulikan jokowi |
| pesan undian berhadiah dari pt pertamina | pesan undian berhadiah pt pertamina |

## 5.6 Stemming

Stemming merupakan proses mengubah kata yang memiliki imbuhan menjadi bentuk kata dasar.

Pada proyek ini digunakan library **Sastrawi Stemmer** untuk melakukan proses stemming pada teks berbahasa Indonesia.

Implementasi:

```python
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

factory = StemmerFactory()
stemmer = factory.create_stemmer()
```

Untuk mempertahankan beberapa kata tertentu agar tidak berubah, digunakan daftar kata yang dilindungi (`kata_dilindungi`).

Beberapa contoh kata yang dilindungi antara lain:

- `pemilu`
- `pemerintah`
- `pemerintahan`
- `meninggal`
- `relawan`
- `kejaksaan`
- `kementerian`
- `pernyataan`

Selain itu, digunakan `lru_cache` untuk menyimpan hasil stemming kata yang telah diproses sehingga pemrosesan kata yang sama tidak perlu dilakukan berulang kali.

Implementasi:

```python
from functools import lru_cache

@lru_cache(maxsize=None)
def stem_kata(kata):
    if kata in kata_dilindungi:
        return kata

    return stemmer.stem(kata)
```

Selanjutnya, dibuat fungsi stemming untuk memproses setiap kata dalam teks:

```python
def stemming(text):
    if not isinstance(text, str):
        return ""

    return ' '.join(
        stem_kata(kata) for kata in text.split()
    )
```

Penerapan stemming dilakukan pada seluruh bagian data:

```python
X_train = X_train.apply(stemming)
X_val = X_val.apply(stemming)
X_test = X_test.apply(stemming)
```

Contoh hasil stemming:

| Sebelum | Sesudah |
|---|---|
| pemerintah memberikan bantuan kepada masyarakat | pemerintah beri bantu kepada masyarakat |

Penggunaan caching bertujuan mengurangi pemrosesan kata secara berulang sehingga proses stemming menjadi lebih efisien.

## 5.7 Ringkasan Data Preparation

Tahapan Data Preparation dilakukan untuk memastikan dataset memiliki kualitas, struktur, dan format yang sesuai sebelum digunakan dalam proses pemodelan.

Berikut ringkasan tahapan Data Preparation yang dilakukan:

| Tahapan | Apa yang Dilakukan? | Mengapa Dilakukan? | Implementasi |
|---|---|---|---|
| **Data Cleaning** | Menangani missing values dan menghapus data duplikat. | Memastikan data memiliki informasi utama yang dibutuhkan dan mengurangi redundansi. | `dropna()` dan `drop_duplicates()` |
| **Feature Engineering** | Memilih `Title` sebagai fitur input dan `hoax` sebagai target. | Memusatkan klasifikasi pada judul berita. | Pemilihan kolom Pandas |
| **Text Cleaning** | Menghapus penanda kategori di awal judul. | Mengurangi petunjuk kategori yang terdapat pada judul. | Regular Expression (Regex) |
| **Lowercasing** | Mengubah seluruh teks menjadi huruf kecil. | Menyeragamkan format penulisan. | `str.lower()` |
| **Timestamp Processing** | Menyeragamkan format tanggal dan memeriksa distribusi tahun. | Memastikan data tanggal dapat diperiksa dengan format yang konsisten. | `pd.to_datetime()` |
| **Data Splitting** | Membagi data menjadi training, validation, dan testing dengan perbandingan 70:15:15. | Memisahkan proses pembelajaran dan evaluasi. | `train_test_split()` |
| **Data Balancing** | Menyeimbangkan kelas pada data training. | Mengurangi ketimpangan jumlah kelas ketika proses pelatihan. | Undersampling |
| **Stopword Removal** | Menghapus kata yang kurang informatif dan mempertahankan kata negasi. | Mengurangi kata yang kurang berkontribusi terhadap klasifikasi tanpa menghilangkan kata negasi penting. | Sastrawi StopWordRemover |
| **Stemming** | Mengubah kata berimbuhan menjadi kata dasar. | Menyeragamkan bentuk kata dalam teks. | Sastrawi Stemmer dan `lru_cache` |

### Kesimpulan Data Preparation

Berdasarkan seluruh tahapan yang telah dilakukan, dataset berhasil dipersiapkan dari 31.353 data awal menjadi 31.282 data setelah proses penanganan missing values dan penghapusan duplikat.

Fitur yang digunakan untuk pemodelan adalah judul berita (`Title`) sebagai input dan kolom `hoax` sebagai target klasifikasi.

Dataset kemudian dibagi menjadi training, validation, dan testing menggunakan perbandingan 70:15:15 dengan metode stratified split dan `random_state=42`.

Pada data training dilakukan undersampling sehingga jumlah data berkurang dari 21.897 menjadi 14.478 data dengan distribusi kelas yang seimbang, yaitu 7.239 data valid dan 7.239 data hoaks.

Selanjutnya, teks diproses melalui tahapan stopword removal dan stemming menggunakan library Sastrawi. Kata negasi tetap dipertahankan agar makna pernyataan tidak berubah secara berlebihan.

Dengan demikian, tahapan Data Preparation telah dilakukan dan data siap digunakan untuk proses pemodelan Machine Learning.

## 6. MODELING [M + O]

Tahap modeling dilakukan untuk membangun model klasifikasi berita hoaks berbahasa Indonesia menggunakan pendekatan Machine Learning dan Deep Learning. Pada tahap ini, Multinomial Naive Bayes digunakan sebagai baseline model untuk mengetahui kemampuan awal klasifikasi berdasarkan fitur teks yang telah direpresentasikan menggunakan TF-IDF.

Model baseline digunakan sebagai pembanding sebelum menerapkan model lanjutan, yaitu Linear Support Vector Machine (SVM). Kedua model menggunakan dataset, pembagian data, dan representasi fitur yang sama agar hasil evaluasi dapat dibandingkan secara lebih adil.

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model [M]

**Nama Model:** Multinomial Naive Bayes (MNB)

**Teori Singkat:**

Multinomial Naive Bayes merupakan algoritma klasifikasi probabilistik yang menggunakan Teorema Bayes untuk menentukan kelas suatu data berdasarkan probabilitas kemunculan fitur terhadap masing-masing kelas.

Model ini menghitung probabilitas suatu dokumen termasuk ke dalam kategori tertentu berdasarkan fitur kata yang terdapat di dalam dokumen tersebut.

Pada proyek ini, Multinomial Naive Bayes digunakan untuk mengklasifikasikan judul berita ke dalam dua kategori, yaitu berita valid (0) dan berita hoaks (1). Fitur teks direpresentasikan menggunakan metode TF-IDF dengan 20.000 fitur dan kombinasi unigram serta bigram.

Multinomial Naive Bayes menggunakan asumsi bahwa setiap fitur bersifat independen secara kondisional terhadap fitur lainnya apabila kelas telah diketahui. Untuk menghindari probabilitas bernilai nol pada fitur tertentu, digunakan teknik additive smoothing melalui parameter `alpha`.

**Alasan Pemilihan:**

Multinomial Naive Bayes dipilih sebagai baseline karena memiliki proses training yang relatif cepat, sederhana, dan sesuai untuk permasalahan klasifikasi teks.

Model ini digunakan sebagai pembanding awal untuk mengetahui kemampuan dasar pendekatan probabilistik dalam membedakan berita valid dan berita hoaks sebelum dibandingkan dengan algoritma yang lebih kompleks, seperti Linear Support Vector Machine (SVM).

Selain itu, model ini dapat menggunakan representasi TF-IDF sehingga dapat dimanfaatkan untuk mengklasifikasikan judul berita berdasarkan fitur kata yang terdapat di dalamnya.

#### 6.1.2 Hypothesis Space & Inductive Bias [M]

**Model Family / Arsitektur:**

Multinomial Naive Bayes termasuk dalam keluarga *Probabilistic Generative Model*, yaitu model yang memperkirakan probabilitas suatu kelas berdasarkan distribusi fitur yang terdapat pada data.

**Hypothesis Space:**

Hypothesis space merupakan kumpulan kemungkinan model atau fungsi yang digunakan untuk memetakan input menjadi output klasifikasi.

Pada Multinomial Naive Bayes, hypothesis space berupa kumpulan distribusi probabilitas yang digunakan untuk memperkirakan hubungan antara fitur kata dan kategori berita. Model menentukan kelas berdasarkan probabilitas posterior tertinggi.

Secara matematis, prediksi dapat dituliskan sebagai:

\[
\hat{c}=\arg\max_{c\in\{0,1\}}
\left[
\log P(c)+\sum_{j=1}^{V}x_j\log P(w_j|c)
\right]
\]

Keterangan:

- \(\hat{c}\): kelas hasil prediksi.
- \(c\): kategori berita, yaitu valid atau hoaks.
- \(P(c)\): probabilitas awal suatu kelas.
- \(P(w_j|c)\): probabilitas fitur kata ke-j terhadap kelas tertentu.
- \(x_j\): bobot fitur kata berdasarkan TF-IDF.
- \(V\): jumlah seluruh fitur kata.

**Inductive Bias / Asumsi:**

1. **Conditional Independence:** setiap fitur kata dianggap independen secara kondisional terhadap fitur lainnya apabila kelas berita telah diketahui.
2. **Bag-of-Words Representation:** model menggunakan fitur kata sebagai dasar klasifikasi dan tidak secara langsung memahami urutan kata seperti model berbasis sequence.
3. **Probabilistic Classification:** keputusan klasifikasi didasarkan pada perbandingan probabilitas posterior setiap kelas.
4. **Additive Smoothing:** penggunaan parameter `alpha` membantu menghindari probabilitas nol pada fitur yang tidak muncul dalam kelas tertentu.

**Implikasi terhadap Dataset:**

Asumsi Multinomial Naive Bayes sesuai digunakan sebagai pendekatan awal pada dataset berita berbahasa Indonesia karena judul berita telah diubah menjadi representasi numerik menggunakan TF-IDF.

Meskipun hubungan antarkata dalam sebuah kalimat sebenarnya dapat saling bergantung, pendekatan Naive Bayes tetap dapat digunakan sebagai baseline yang sederhana dan efisien.

Penggunaan unigram dan bigram pada TF-IDF juga membantu merepresentasikan kata tunggal maupun kombinasi dua kata sebagai fitur dalam proses klasifikasi.

#### 6.1.3 Implementasi (Ringkas) [M]

Implementasi Multinomial Naive Bayes dilakukan menggunakan library Scikit-learn. Dataset yang digunakan merupakan hasil preprocessing dari notebook sebelumnya.

Fitur yang digunakan dalam proses klasifikasi adalah **judul berita (`Title`)**, bukan keseluruhan isi artikel.

Tahapan preprocessing yang dilakukan meliputi:

1. Cleaning dan lowercasing judul berita.
2. Penghapusan judul duplikat.
3. Pembagian dataset menjadi training, validation, dan testing.
4. Undersampling hanya pada data training.
5. Stopword removal menggunakan Sastrawi dengan mempertahankan kata negasi.
6. Stemming menggunakan Sastrawi.
7. Transformasi teks menggunakan TF-IDF.

**Konfigurasi TF-IDF:**

- `max_features = 20000`
- `ngram_range = (1, 2)`
- `sublinear_tf = True`

**Pembagian Dataset:**

Pembagian data awal dilakukan menggunakan rasio 70% training, 15% validation, dan 15% testing dengan stratified splitting.

| Jenis Data | Jumlah Data |
|---|---:|
| Training sebelum undersampling | 21.897 |
| Validation | 4.692 |
| Testing | 4.693 |
| **Total data awal** | **31.282** |

Setelah pembagian data, dilakukan undersampling pada data training untuk menyamakan jumlah kelas valid dan hoaks.

| Jenis Data | Jumlah Data Setelah Proses |
|---|---:|
| Training setelah undersampling | 14.478 |
| Validation (tidak diubah) | 4.692 |
| Testing (tidak diubah) | 4.693 |

Distribusi kelas training setelah undersampling terdiri dari:

- Valid (0): 7.239 data.
- Hoaks (1): 7.239 data.

**Implementasi Model:**

Model Multinomial Naive Bayes dibangun menggunakan konfigurasi baseline berikut:

```python
from sklearn.naive_bayes import MultinomialNB

# Membuat model baseline
nb_model = MultinomialNB(
    alpha=1.0,
    fit_prior=True
)

# Training model
nb_model.fit(
    x_train_tfidf,
    y_train
)

# Prediksi data validation
y_val_pred_nb = nb_model.predict(
    x_val_tfidf
)
```

**Dimensi Matriks Fitur TF-IDF:**

Matriks fitur TF-IDF menggunakan 20.000 fitur dengan rincian:

- Training: 14.478 × 20.000
- Validation: 4.692 × 20.000
- Testing: 4.693 × 20.000

TF-IDF hanya di-fit pada data training, sedangkan data validation dan testing menggunakan transformasi dari vectorizer yang sama.

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi [O]

**Objective / Loss yang Dioptimalkan:**

Multinomial Naive Bayes melakukan estimasi probabilitas kelas dan probabilitas fitur berdasarkan data training. Prediksi ditentukan berdasarkan probabilitas posterior terbesar.

Dalam proses estimasi probabilitas fitur, digunakan teknik additive smoothing untuk menghindari probabilitas nol. Teknik ini dikendalikan melalui parameter `alpha`.

Berbeda dengan model yang menggunakan gradient descent, Multinomial Naive Bayes tidak melakukan optimasi iteratif menggunakan optimizer seperti Adam atau SGD. Parameter probabilitas model dihitung berdasarkan distribusi fitur dan kelas pada data training.

**Parameter yang Digunakan:**

```python
nb_model = MultinomialNB(
    alpha=1.0,
    fit_prior=True
)
```

| Parameter | Nilai | Keterangan |
|---|---|---|
| `alpha` | 1.0 | Menggunakan additive/Laplace smoothing. |
| `fit_prior` | True | Probabilitas prior kelas dihitung dari data training. |
| `class_prior` | None | Prior kelas tidak ditentukan secara manual. |

**Proses Training:**

Model dilatih menggunakan data training yang telah melalui proses undersampling dan transformasi TF-IDF.

Berdasarkan hasil eksekusi notebook terbaru, proses training menghasilkan:

- Jumlah fitur: 20.000.
- Jumlah kelas: 2, yaitu 0 dan 1.
- Alpha: 1.0.
- Fit prior: True.
- Training time: **0,0177 detik**.

Pada tahap ini, model menggunakan konfigurasi baseline dengan `alpha=1.0` tanpa pencarian hyperparameter secara sistematis. Konfigurasi tersebut digunakan sebagai hasil awal untuk perbandingan dengan model lanjutan.

Waktu training merupakan hasil pengukuran pada satu kali eksekusi notebook dan dapat berbeda bergantung pada lingkungan komputasi.

#### 6.1.5 Hasil Evaluasi Awal [O → P]

Evaluasi awal Multinomial Naive Bayes dilakukan menggunakan validation set yang berjumlah 4.692 data. Evaluasi ini bertujuan mengetahui kemampuan awal model dalam membedakan berita valid dan berita hoaks sebelum dilakukan evaluasi akhir menggunakan test set.

**Hasil Accuracy:**

- Accuracy: 0,9403.
- Accuracy dalam persentase: **94,03%**.
- Training Time: **0,0177 detik**.

**Classification Report:**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Non-Hoaks | 0,9601 | 0,9503 | 0,9552 | 3.141 |
| Hoaks | 0,9015 | 0,9201 | 0,9107 | 1.551 |
| **Macro Average** | **0,9308** | **0,9352** | **0,9329** | **4.692** |
| **Weighted Average** | **0,9407** | **0,9403** | **0,9405** | **4.692** |

**Confusion Matrix:**

Hasil confusion matrix pada validation set menunjukkan:

| Keterangan | Prediksi Non-Hoaks | Prediksi Hoaks |
|---|---:|---:|
| Aktual Non-Hoaks | 2.985 | 156 |
| Aktual Hoaks | 124 | 1.427 |

Berdasarkan confusion matrix tersebut, model berhasil mengklasifikasikan 2.985 berita valid dan 1.427 berita hoaks dengan benar.

Sementara itu, terdapat 156 berita valid yang salah diklasifikasikan sebagai hoaks (*False Positive*) dan 124 berita hoaks yang salah diklasifikasikan sebagai berita valid (*False Negative*).

**Analisis Hasil Awal:**

Berdasarkan hasil evaluasi pada validation set, model Multinomial Naive Bayes memperoleh accuracy sebesar **94,03%**.

Pada kelas hoaks, model menghasilkan precision sebesar **90,15%**, yang menunjukkan ketepatan prediksi ketika model mengklasifikasikan suatu berita sebagai hoaks. Sementara itu, nilai recall sebesar **92,01%** menunjukkan kemampuan model dalam mengenali berita yang sebenarnya termasuk kategori hoaks.

Nilai F1-score kelas hoaks sebesar **91,07%** menunjukkan keseimbangan antara precision dan recall dalam mengklasifikasikan berita hoaks.

Berdasarkan confusion matrix, terdapat 1.427 berita hoaks yang berhasil diklasifikasikan dengan benar, sedangkan 124 berita hoaks salah diklasifikasikan sebagai berita valid. Selain itu, terdapat 156 berita valid yang salah diprediksi sebagai hoaks.

Hasil tersebut menunjukkan bahwa Multinomial Naive Bayes mampu memberikan performa awal yang baik sebagai model baseline. Namun, model masih menghasilkan kesalahan klasifikasi pada kedua kategori berita sehingga diperlukan pembandingan dengan model lainnya.

**Perbandingan dengan Linear Support Vector Machine (SVM):**

Berdasarkan hasil eksperimen terbaru pada validation set, perbandingan performa kedua model adalah sebagai berikut:

| Metrik | Multinomial Naive Bayes | Linear SVM |
|---|---:|---:|
| Accuracy | 94,03% | 95,38% |
| Precision Hoaks | 90,15% | 91,48% |
| Recall Hoaks | 92,01% | 94,84% |
| F1-Score Hoaks | 91,07% | 93,13% |

Berdasarkan tabel tersebut, Linear SVM memperoleh hasil lebih tinggi dibandingkan Multinomial Naive Bayes pada seluruh metrik yang ditampilkan.

Linear SVM menghasilkan accuracy sebesar 95,38%, sedangkan Multinomial Naive Bayes memperoleh 94,03%. Pada kelas hoaks, Linear SVM juga menghasilkan precision sebesar 91,48%, recall sebesar 94,84%, dan F1-score sebesar 93,13%.

Dengan demikian, Linear SVM menunjukkan performa klasifikasi yang lebih baik pada eksperimen validation set terbaru. Sementara itu, Multinomial Naive Bayes tetap berfungsi sebagai baseline model yang digunakan untuk memberikan gambaran awal kemampuan klasifikasi sebelum menerapkan algoritma lanjutan.

Hasil perbandingan ini masih merupakan evaluasi pada validation set. Evaluasi akhir terhadap data testing diperlukan untuk menilai kemampuan generalisasi model.

**Catatan Keterbatasan Dataset:**

Dataset memiliki keterkaitan yang kuat antara sumber berita dan label. Data valid berasal dari CNN, Kompas, dan Tempo, sedangkan data hoaks berasal dari TurnBackHoax.

Kondisi tersebut berpotensi menyebabkan model mempelajari karakteristik sumber berita, bukan hanya pola yang berkaitan dengan kebenaran suatu berita.

Oleh karena itu, hasil evaluasi perlu diinterpretasikan berdasarkan karakteristik dataset yang digunakan dan belum dapat dianggap sebagai bukti bahwa model mampu memverifikasi kebenaran berita secara independen dari berbagai sumber.

#### 6.1.6 Hyperparameter Tuning Baseline Model [O]

Setelah memperoleh hasil evaluasi awal, dilakukan proses *hyperparameter tuning* pada model Multinomial Naive Bayes. Proses ini bertujuan untuk mencari kombinasi parameter yang memberikan performa klasifikasi terbaik, khususnya dalam mengenali berita hoaks.

Pada eksperimen awal, model menggunakan konfigurasi `alpha=1.0` dan `fit_prior=True`. Melalui proses tuning, dilakukan pengujian terhadap beberapa kombinasi nilai parameter untuk mengetahui apakah performa model dapat ditingkatkan.

**Parameter yang Diuji:**

Proses pencarian parameter menggunakan metode Grid Search dengan kombinasi berikut:

| Parameter | Nilai yang Diuji | Keterangan |
|---|---|---|
| `alpha` | 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0 | Mengatur tingkat additive smoothing pada Multinomial Naive Bayes. |
| `fit_prior` | True, False | Menentukan apakah probabilitas prior kelas dihitung berdasarkan distribusi data training. |

Dengan kombinasi tersebut, terdapat 14 kombinasi parameter yang diuji.

**Metode Hyperparameter Tuning:**

Pencarian parameter terbaik dilakukan menggunakan `GridSearchCV` dengan strategi 5-Fold Stratified Cross Validation.

Konfigurasi yang digunakan adalah:

| Komponen | Konfigurasi |
|---|---|
| Metode pencarian | Grid Search |
| Cross Validation | 5-Fold Stratified |
| Scoring | F1-Score |
| Shuffle | True |
| Random State | 42 |
| Jumlah kombinasi parameter | 14 |
| Total proses fitting | 70 kali |

F1-Score digunakan sebagai metrik utama karena penelitian ini berfokus pada klasifikasi berita hoaks. Metrik tersebut mempertimbangkan keseimbangan antara precision dan recall sehingga model tidak hanya dinilai berdasarkan jumlah prediksi yang benar secara keseluruhan.

Pada eksperimen tuning menggunakan Pipeline TF-IDF dan Multinomial Naive Bayes, proses TF-IDF dimasukkan ke dalam pipeline agar proses ekstraksi fitur dilakukan bersama model pada setiap fold cross validation.

**Hasil Grid Search:**

Berdasarkan hasil pencarian parameter, diperoleh konfigurasi terbaik sebagai berikut:

| Parameter | Konfigurasi Terbaik |
|---|---|
| `alpha` | 0.5 |
| `fit_prior` | True |
| Best Cross Validation F1-Score | 0.9278 |
| Waktu tuning | 62.06 detik |

Hasil tersebut menunjukkan bahwa kombinasi `alpha=0.5` dan `fit_prior=True` memberikan nilai F1-Score cross validation tertinggi pada eksperimen Pipeline TF-IDF dan Multinomial Naive Bayes.

Sebagai catatan, eksperimen awal menggunakan matriks TF-IDF yang telah tersedia juga menghasilkan parameter terbaik yang sama, dengan Best CV F1-Score sebesar 0.9302 dan waktu tuning 4.19 detik. Hasil tersebut merupakan eksperimen terpisah dari pencarian parameter menggunakan Pipeline.

**Perbandingan Baseline dan Tuned Naive Bayes:**

Setelah memperoleh parameter terbaik, model hasil tuning dibandingkan dengan model baseline menggunakan validation set yang terdiri dari 4.692 data.

Hasil perbandingan ditampilkan pada tabel berikut:

| Metrik | Baseline Naive Bayes | Tuned Naive Bayes |
|---|---:|---:|
| Accuracy | 94.03% | 94.03% |
| Precision Hoaks | 90.15% | 89.84% |
| Recall Hoaks | 92.01% | 92.39% |
| F1-Score Hoaks | 91.07% | 91.10% |

Berdasarkan hasil tersebut, model hasil tuning memperoleh accuracy yang sama dengan model baseline, yaitu 94.03%.

Pada kelas hoaks, nilai precision mengalami penurunan dari 90.15% menjadi 89.84%. Namun, recall meningkat dari 92.01% menjadi 92.39%, sedangkan F1-Score meningkat dari 91.07% menjadi 91.10%.

Peningkatan F1-Score tersebut menunjukkan bahwa tuning memberikan sedikit perbaikan dalam keseimbangan precision dan recall pada kelas hoaks. Meskipun demikian, peningkatan yang diperoleh relatif kecil sehingga tuning belum menghasilkan peningkatan performa yang signifikan secara keseluruhan.

**Classification Report Tuned Naive Bayes:**

Hasil evaluasi model setelah tuning menghasilkan nilai sebagai berikut:

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Non-Hoaks | 0.9619 | 0.9484 | 0.9551 | 3.141 |
| Hoaks | 0.8984 | 0.9239 | 0.9110 | 1.551 |
| Macro Average | 0.9302 | 0.9362 | 0.9331 | 4.692 |
| Weighted Average | 0.9409 | 0.9403 | 0.9405 | 4.692 |

Model Tuned Naive Bayes memperoleh accuracy sebesar **94.03%** pada validation set.

Pada kelas hoaks, model memperoleh precision sebesar 89.84%, recall sebesar 92.39%, dan F1-Score sebesar 91.10%. Hasil tersebut menunjukkan bahwa model mampu mengenali sebagian besar berita hoaks pada data validation, meskipun masih terdapat sejumlah kesalahan klasifikasi.

**Penyimpanan Model dan Hasil Eksperimen:**

Model hasil tuning disimpan menggunakan library Joblib dengan nama:

`multinomial_naive_bayes_tuned.joblib`

Selain model, hasil perbandingan dan hasil Grid Search juga disimpan dalam format CSV, yaitu:

- `nb_baseline_vs_tuning.csv`
- `nb_grid_search_results.csv`

Penyimpanan tersebut dilakukan agar model hasil tuning dan hasil eksperimen dapat digunakan kembali tanpa harus mengulangi seluruh proses pencarian parameter.

**Kesimpulan Hyperparameter Tuning:**

Berdasarkan eksperimen yang telah dilakukan, parameter terbaik untuk Multinomial Naive Bayes adalah `alpha=0.5` dan `fit_prior=True`.

Hasil tuning menunjukkan peningkatan F1-Score kelas hoaks dari 91.07% menjadi 91.10%, sementara accuracy tetap sebesar 94.03%. Hal ini menunjukkan bahwa proses tuning berhasil memberikan sedikit peningkatan pada performa model, khususnya dalam keseimbangan precision dan recall kelas hoaks.

Namun, peningkatan tersebut masih relatif kecil. Oleh karena itu, Multinomial Naive Bayes tetap digunakan sebagai model baseline untuk dibandingkan dengan model lanjutan, yaitu Linear Support Vector Machine dan Bidirectional LSTM.

Seluruh hasil evaluasi pada bagian ini merupakan hasil pengujian menggunakan validation set, bukan test set. Evaluasi akhir tetap perlu dilakukan menggunakan test set untuk mengetahui kemampuan generalisasi model.

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** Support Vector Machine (SVM) dengan kernel Radial Basis Function (RBF).  
**Teori Singkat:**  
SVM merupakan algortima supervised learning yang digunakan untuk mengelompokkan data ke dalam kelas tertentu. SVM bekerja degan cara mencari batas pemisah terbaik antara kelas berdasarkan jarak antar data.

Pada Penelitian ini, SVM digunakan untuk klasifikasi judul berita menjadi dua kelas, yaitu Non-Hoaks(0) dan Hoaks(1). Sebelum diproses SVM, judul berita diubah menjadi angka menggunakan TF-IDF.

**Alasan Pemilihan:**  
SVM dipilih karena cocok untuk klasifikasi teks dengan jumlah fitur yang banyak dan mampu membedakan pola antar kelas.

**Keunggulan:**
- Cocok untuk klasifikasi teks.
- Mampu menangani banyak fitur.
- Memiliki parameter yang dapat diatur untuk meningkatkan performa.

**Kelemahan:**
- Proses pelatihan bisa membutuhkan waktu yang lama.
- Performa dipegaruhi pemilihan parameter.
- Kernel RBF lebih sulit dijelaskan dibandingkan kernel linear.
  
#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** SVM dengan kernel RBF menggunakan fitur TF-IDF.
- **Hypothesis space:** Model dapat membentuk batas pemisah non-linear untuk membedakan kelas Non-Hoaks dan Hoaks.
- **Inductive bias / asumsi:** SVM mencari batas pemisah terbaik antar kelas, sedangkan kernel RBF memungkinkan model mempelajari pola yang lebih kompleks.
- **Perbandingan dengan baseline:** Multinomial Naive Bayes menggunakan pendekatan probabilitas, sedangkan SVM menggunakan batas pemisah antar kelas.

#### 6.2.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.svm import LinearSVC

# Buat model SVM
svm_model = LinearSVC(
    C=1.0,
    random_state = 42
)

# Training
svm_model.fit(x_train_tfidf, y_train)
```

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

Hyperparameter tuning dilakukan menggunakan Grid Search dengan 5-Fold Cross Validation.

Search Space:
- C: [0.01, 0.1, 1, 10, 100]
- kernel: ['linear', 'rbf']
- ngram_range: [(1,1), (1,2), (1,3)]
- max_features: 20000 (tetap)

Hasil Tuning:
- Metode: Grid Search
- Jumlah kombinasi: 30
- Skema validasi: 5-Fold Cross Validation
- Best Parameters: C=10, kernel='rbf', ngram_range=(1,1)

**Perbandingan Sebelum dan Sesudah Tuning:**

| Metrik | Sebelum Tuning | Sesudah Tuning |
|---|---:|---:|
| Accuracy | 95,38% | 95,06% |
| Precision Hoaks | 91,48% | 89,85% |
| Recall Hoaks | 94,84% | 95,87% |
| F1-Score Hoaks | 93,13% | 92,76% |

Hasil menunjukkan bahwa tuning meningkatkan recall kelas Hoaks dari 94,84% menjadi 95,87%. Namun, accuracy, precision, dan F1-score mengalami sedikit penurunan. Dengan demikian, tuning belum meningkatkan seluruh metrik evaluasi.

#### 6.2.5 Kontrol Overfitting  **[O]**

Kontrol overfitting dilakukan dengan mengatur parameter regularisasi `C`. Pengujian dilakukan menggunakan C=0.1, C=1, dan C=10.

**Hasil Pengujian:**

| C | Train Accuracy | Validation Accuracy | Train F1 | Validation F1 |
|---:|---:|---:|---:|---:|
| 0.1 | 91,85% | 88,53% | 92,26% | 84,81% |
| 1 | 99,46% | 94,48% | 99,46% | 91,96% |
| 10 | 99,99% | 95,06% | 99,99% | 92,76% |

C=10 menghasilkan F1-score validation tertinggi sebesar 92,76%. Namun, terdapat perbedaan antara performa training dan validation yang menunjukkan bahwa model masih memiliki indikasi overfitting.

#### 6.2.6 Hasil Model  **[O → P]**

Evaluasi dilakukan pada validation set menggunakan konfigurasi terbaik hasil Grid Search, yaitu SVM dengan kernel RBF, C=10, dan unigram.

**Hasil Evaluasi:**

| Metrik | Non-Hoaks | Hoaks |
|---|---:|---:|
| Precision | 97,89% | 89,85% |
| Recall | 94,65% | 95,87% |
| F1-Score | 96,24% | 92,76% |

**Metrik Keseluruhan:**

| Metrik | Hasil |
|---|---:|
| Accuracy | 95,06% |
| Macro F1-Score | 94,50% |
| Weighted F1-Score | 95,09% |

Model memperoleh accuracy sebesar 95,06% pada validation set dengan recall kelas Hoaks sebesar 95,87%. Hasil ini menunjukkan bahwa model mampu mengenali sebagian besar berita Hoaks pada data validation.

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model **[M]**

**Nama Model:** Bidirectional Long Short-Term Memory (BiLSTM)

**Jenis Deep Learning:**
- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [x] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**

Model Bidirectional LSTM dipilih karena data yang digunakan berupa teks judul berita yang memiliki urutan kata. LSTM dapat mempelajari hubungan antar kata dalam suatu urutan teks, sedangkan Bidirectional LSTM memproses urutan kata dari dua arah, yaitu maju dan mundur.

Dengan demikian, model diharapkan dapat memahami konteks kata dari kedua arah untuk membantu mengklasifikasikan judul berita ke dalam dua kelas, yaitu Non-Hoaks dan Hoaks.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias **[M]**

**Inductive bias arsitektur:**

BiLSTM memiliki inductive bias berupa pemrosesan data secara sekuensial. Model mempelajari hubungan dan ketergantungan antar kata berdasarkan urutan kemunculannya. Penggunaan dua arah memungkinkan model mempelajari konteks dari kata-kata sebelum dan sesudah suatu kata.

**Hypothesis space:**

Kapasitas model ditentukan oleh ukuran vocabulary, dimensi embedding, jumlah unit LSTM, serta jumlah neuron pada Dense Layer.

Konfigurasi arsitektur yang digunakan:
- Vocabulary size: 12.491 kata.
- Panjang input: 13 token.
- Embedding dimension: 100.
- Bidirectional LSTM: 64 unit pada setiap arah.
- Dense layer: 32 neuron.
- Output layer: 1 neuron dengan aktivasi sigmoid.
- Total parameter arsitektur: 1.337.741 parameter.

**Deskripsi Layer:**

| No. | Layer | Konfigurasi | Output Shape |
|---|---|---|---|
| 1 | Input | Input shape = (13,) | (None, 13) |
| 2 | Embedding | Input dim = 12.491, output dim = 100, mask_zero = True | (None, 13, 100) |
| 3 | SpatialDropout1D | Dropout = 0,2 | (None, 13, 100) |
| 4 | Bidirectional LSTM | 64 unit, return_sequences = False | (None, 128) |
| 5 | Dense | 32 unit, activation = ReLU | (None, 32) |
| 6 | Dropout | Dropout = 0,3 | (None, 32) |
| 7 | Output Dense | 1 unit, activation = Sigmoid | (None, 1) |

Arsitektur menggunakan Embedding untuk mengubah token menjadi representasi vektor. Selanjutnya, SpatialDropout1D digunakan untuk mengurangi ketergantungan berlebihan terhadap fitur tertentu. Bidirectional LSTM mempelajari konteks teks dari dua arah, kemudian Dense Layer memproses hasilnya sebelum menghasilkan prediksi klasifikasi.

#### 6.3.3 Input & Preprocessing Khusus **[M]**

**Input shape:**

- Input setiap data: (13,)
- Bentuk data training: (14.478, 13)
- Bentuk data validation: (4.692, 13)
- Bentuk data testing: (4.693, 13)

**Preprocessing khusus untuk Deep Learning:**

Preprocessing dilakukan dengan mengubah teks menjadi urutan angka agar dapat diproses oleh model BiLSTM.

Tahapan preprocessing yang dilakukan:

1. **Memuat data:** Mengambil data training, validation, dan testing dari hasil preprocessing sebelumnya.
2. **Tokenization:** Menggunakan `Tokenizer` dari TensorFlow Keras dengan konfigurasi `num_words = 20000` dan `oov_token = '<OOV>'`.
3. **Fitting Tokenizer:** Tokenizer hanya dilatih menggunakan data training untuk menghindari kebocoran informasi dari data validation dan testing.
4. **Sequence Conversion:** Mengubah teks menjadi urutan angka berdasarkan indeks kata dalam vocabulary.
5. **Menentukan panjang input:** Menetapkan `MAX_LEN = 13` berdasarkan persentil ke-95 dari panjang sequence data training.
6. **Handling Empty Sequence:** Sequence yang tidak menghasilkan token diganti dengan indeks token `<OOV>`.
7. **Padding dan Truncating:** Menggunakan `pad_sequences` dengan konfigurasi `padding = 'post'` dan `truncating = 'post'`.

**Hasil preprocessing:**

- MAX_WORDS: 20.000
- Vocabulary size aktual: 12.491 kata
- MAX_LEN: 13 token
- Padding: Post-padding
- Truncating: Post-truncating

Setelah preprocessing, seluruh data memiliki panjang sequence yang sama, yaitu 13 token, sehingga dapat digunakan sebagai input model BiLSTM.

#### 6.3.4 Optimization: Konfigurasi Training **[O]**

**Training Configuration:**

Konfigurasi training yang digunakan pada eksperimen BiLSTM adalah:

```text
- Optimizer: Adam
- Learning rate: 0.0005 (konfigurasi eksperimen terbaik)
- Loss function: binary_crossentropy
- Metrics: accuracy
- Batch size: 32
- Maximum epochs: 10
- Validation data: Menggunakan validation set terpisah
- Early Stopping:
    - Monitor: val_loss
    - Patience: 3
    - Restore best weights: True
- ReduceLROnPlateau:
    - Monitor: val_loss
    - Factor: 0.5
    - Patience: 2
    - Minimum learning rate: 0.00001
- Regularisasi:
    - SpatialDropout1D: 0.2
    - Dropout: 0.3
```

Jumlah epoch ditetapkan maksimal 10, tetapi proses training dapat berhenti lebih awal apabila nilai validation loss tidak mengalami perbaikan sesuai konfigurasi EarlyStopping.

**Eksperimen optimasi (perbandingan 2 konfigurasi):**

| Eksperimen | Learning Rate | Batch Size | Dropout | Val Loss | Val Accuracy | Val F1 Hoaks |
|---|---:|---:|---:|---:|---:|---:|
| Exp-1 | 0.001 | 32 | 0.3 | 0.1499 | 0.9454 | 0.9207 |
| Exp-2 | 0.0005 | 32 | 0.3 | 0.1451 | 0.9506 | 0.9266 |

**Analisis hasil eksperimen:**

Berdasarkan hasil perbandingan, Exp-2 dipilih sebagai konfigurasi terbaik karena menghasilkan validation loss lebih rendah, yaitu 0.1451, serta validation accuracy sebesar 0.9506 dan F1-score kelas Hoaks sebesar 0.9266.

Pemilihan model terbaik dilakukan berdasarkan nilai F1-score kelas Hoaks, kemudian validation loss sebagai pertimbangan berikutnya. Dengan demikian, Exp-2 digunakan sebagai model BiLSTM terbaik.

#### 6.3.5 Implementasi (Ringkas) **[M + O]**

**Framework:** TensorFlow/Keras

Implementasi model menggunakan arsitektur Sequential dari TensorFlow Keras.

```python
def build_bilstm(learning_rate=0.001, dense_dropout=0.3):

    model = Sequential([
        Input(shape=(MAX_LEN,)),

        Embedding(
            input_dim=vocab_size,
            output_dim=100,
            mask_zero=True
        ),

        SpatialDropout1D(0.2),

        Bidirectional(
            LSTM(64, return_sequences=False)
        ),

        Dense(32, activation='relu'),

        Dropout(dense_dropout),

        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model
```

**Proses training model:**

```python
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    min_lr=0.00001,
    verbose=1
)

model = build_bilstm(
    learning_rate=0.0005,
    dense_dropout=0.3
)

history = model.fit(
    X_train_pad,
    y_train,
    validation_data=(X_val_pad, y_val),
    epochs=10,
    batch_size=32,
    callbacks=[
        early_stopping,
        reduce_lr
    ],
    verbose=1
)
```

#### 6.3.6 Training Process & Diagnosis Optimasi **[O]**

**Training Time:**

Waktu training untuk konfigurasi terbaik (Exp-2) adalah sekitar **91,37 detik** atau 1 menit 31 detik.

**Computational Resource:**

- Platform: Google Colab
- Perangkat komputasi: CPU
- Framework: TensorFlow 2.21.0
- Optimizer: Adam

**Training History Visualization:**

Notebook menghasilkan dua visualisasi untuk memantau proses training model terbaik:

1. **Training & Validation Loss:** Menampilkan perubahan nilai loss training dan validation pada setiap epoch.
2. **Training & Validation Accuracy:** Menampilkan perubahan nilai accuracy training dan validation pada setiap epoch.

**1. Training & Validation Loss**

![Training dan Validation Loss - BiLSTM](Docs/images/training_validation_loss.png)

**2. Training & Validation Accuracy**

![Training dan Validation Accuracy - BiLSTM](Docs/images/training_validation_accuracy.png)

**Analisis Training:**

Berdasarkan hasil training Exp-2, diperoleh perkembangan sebagai berikut:

| Epoch | Training Loss | Validation Loss | Training Accuracy | Validation Accuracy |
|---|---:|---:|---:|---:|
| 1 | 0.2661 | 0.1479 | 0.8879 | 0.9474 |
| 2 | 0.1026 | 0.1451 | 0.9648 | 0.9506 |
| 3 | 0.0606 | 0.1943 | 0.9802 | 0.9422 |
| 4 | 0.0372 | 0.2520 | 0.9892 | 0.9352 |
| 5 | 0.0186 | 0.3325 | 0.9946 | 0.9337 |

**1. Apakah model mengalami overfitting?**

Ya, terdapat indikasi overfitting. Hal ini terlihat dari training loss yang terus menurun hingga 0.0186, sedangkan validation loss meningkat hingga 0.3325 pada epoch ke-5.

Terdapat selisih antara training loss dan validation loss sebesar 0.3139. Selain itu, training accuracy meningkat hingga 0.9946, tetapi validation accuracy justru menurun menjadi 0.9337.

Kondisi tersebut menunjukkan bahwa model semakin baik mempelajari data training, tetapi kemampuan generalisasinya terhadap data validation mulai menurun.

**2. Apakah model sudah converge?**

Model menunjukkan penurunan training loss dan peningkatan training accuracy secara konsisten. Namun, berdasarkan validation loss, model belum menunjukkan konvergensi yang baik terhadap data validation karena nilai terbaik hanya tercapai pada epoch ke-2, kemudian mengalami peningkatan.

**3. Apakah perlu lebih banyak epoch?**

Tidak disarankan menambah epoch secara langsung karena model sudah menunjukkan indikasi overfitting setelah epoch ke-2. Penambahan epoch tanpa perubahan konfigurasi berpotensi memperburuk kemampuan generalisasi model.

Perbaikan selanjutnya dapat difokuskan pada pengaturan regularisasi dan peningkatan variasi data training.

**4. Apakah learning rate sesuai?**

Berdasarkan hasil eksperimen, learning rate 0.0005 pada Exp-2 memberikan hasil lebih baik dibandingkan learning rate 0.001 pada Exp-1.

Penggunaan ReduceLROnPlateau juga membantu mengurangi learning rate dari 0.0005 menjadi 0.00025 ketika validation loss tidak mengalami perbaikan. Meskipun demikian, validation loss tetap meningkat setelah epoch ke-2, sehingga pengaturan learning rate saja belum sepenuhnya mengatasi overfitting.

**Catatan proses training:**

Walaupun Exp-2 menjalankan training hingga 5 epoch, callback EarlyStopping menggunakan `restore_best_weights=True`, sehingga bobot model dikembalikan ke kondisi terbaik, yaitu pada epoch ke-2. Oleh karena itu, model terbaik yang digunakan bukan bobot dari epoch terakhir.

**Hasil evaluasi pada data validation:**

Berdasarkan classification report model BiLSTM terbaik:

| Kelas | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Non-Hoaks | 0.9718 | 0.9538 | 0.9627 |
| Hoaks | 0.9099 | 0.9439 | 0.9266 |

Validation accuracy yang diperoleh adalah **0.9506 atau 95,06%**.

Hasil ini menunjukkan bahwa model memiliki kemampuan yang cukup baik dalam mengklasifikasikan kedua kelas pada data validation. Namun, hasil tersebut belum merupakan evaluasi akhir pada data testing.

#### 6.3.7 Model Summary

Berikut rangkuman arsitektur model BiLSTM terbaik berdasarkan hasil `best_model.summary()`.

```text
Model: "sequential_8"

Layer (type)                  Output Shape       Param #
========================================================
Embedding                     (None, 13, 100)    1,249,100
SpatialDropout1D              (None, 13, 100)            0
Bidirectional (LSTM)          (None, 128)           84,480
Dense                         (None, 32)             4,128
Dropout                       (None, 32)                 0
Dense                         (None, 1)                 33
========================================================

Total layer parameters: 1,337,741
Trainable parameters:    1,337,741
Non-trainable parameters:        0
```

**Keterangan:**

- Embedding memiliki 1.249.100 parameter untuk merepresentasikan kata dalam bentuk vektor.
- Bidirectional LSTM memiliki 84.480 parameter untuk mempelajari hubungan antar kata dari dua arah.
- Dense layer memiliki 4.128 parameter untuk memproses hasil ekstraksi fitur.
- Output layer memiliki 33 parameter untuk menghasilkan prediksi klasifikasi biner.

**Catatan:** Pada output `best_model.summary()` di notebook, TensorFlow juga menampilkan 2.675.484 optimizer parameters sehingga total yang tercetak menjadi 4.013.225. Jumlah parameter layer model tetap 1.337.741, dengan 1.337.741 trainable parameters dan 0 non-trainable parameters.
---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

**Pilih metrik yang sesuai dengan jenis tugas:**

#### **Untuk Klasifikasi:**
- **Accuracy**: Proporsi prediksi yang benar
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean dari precision dan recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Visualisasi prediksi

#### **Untuk Regresi:**
- **MSE (Mean Squared Error)**: Rata-rata kuadrat error
- **RMSE (Root Mean Squared Error)**: Akar dari MSE
- **MAE (Mean Absolute Error)**: Rata-rata absolute error
- **R² Score**: Koefisien determinasi
- **MAPE (Mean Absolute Percentage Error)**: Error dalam persentase

#### **Untuk NLP (Text Classification):**
- **Accuracy**
- **F1-Score** (terutama untuk imbalanced data)
- **Precision & Recall**
- **Perplexity** (untuk language models)

#### **Untuk Computer Vision:**
- **Accuracy**
- **IoU (Intersection over Union)** - untuk object detection/segmentation
- **Dice Coefficient** - untuk segmentation
- **mAP (mean Average Precision)** - untuk object detection

#### **Untuk Clustering:**
- **Silhouette Score**
- **Davies-Bouldin Index**
- **Calinski-Harabasz Index**

#### **Untuk Recommender System:**
- **RMSE**
- **Precision@K**
- **Recall@K**
- **NDCG (Normalized Discounted Cumulative Gain)**

**Justifikasi pemilihan metrik:** [Mengapa metrik ini selaras dengan Objective di Bab 3.2? Mengapa accuracy saja cukup/tidak cukup?]

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi pada **test set** yang tidak pernah dipakai saat training maupun tuning.

#### 7.2.1 Model 1 (Baseline)

**Metrik:**
```
[Tuliskan hasil metrik, contoh:]
- Accuracy: 0.75
- Precision: 0.73
- Recall: 0.76
- F1-Score: 0.74
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

#### 7.2.2 Model 2 (Advanced/ML)

**Metrik:**
```
- Accuracy: 0.85
- Precision: 0.84
- Recall: 0.86
- F1-Score: 0.85
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Feature Importance (jika applicable):**  
[Insert plot feature importance untuk tree-based models]

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**
```
- Accuracy: 0.89
- Precision: 0.88
- Recall: 0.90
- F1-Score: 0.89
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Training History:**  
[Sudah diinsert di Section 6.3.6]

**Test Set Predictions:**  
[Tampilkan minimal 5 contoh prediksi benar dan salah]

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model | Accuracy | Precision | Recall | F1-Score | Training Time | Inference Time |
|-------|----------|-----------|--------|----------|---------------|----------------|
| Baseline (Model 1) | 0.75 | 0.73 | 0.76 | 0.74 | 2s | 0.01s |
| Advanced (Model 2) | 0.85 | 0.84 | 0.86 | 0.85 | 30s | 0.05s |
| Deep Learning (Model 3) | 0.89 | 0.88 | 0.90 | 0.89 | 15min | 0.1s |

**Visualisasi Perbandingan:**  
[Insert bar chart atau plot perbandingan metrik]

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   [Sebutkan model mana yang terbaik dan mengapa]

2. **Perbandingan dengan Baseline:**  
   [Jelaskan peningkatan performa dari baseline ke model lainnya]

3. **Trade-off:**  
   [Jelaskan trade-off antara performa vs kompleksitas vs waktu training]

4. **Error Analysis:**  
   [Jelaskan jenis kesalahan yang sering terjadi, kasus yang sulit diprediksi]

5. **Overfitting/Underfitting & Generalization Gap:**  
   [Bandingkan performa train vs validation vs test; analisis apakah model overfitting atau underfitting]

6. **Kesesuaian Inductive Bias:**  
   [Apakah asumsi tiap model (Bab 6.x.2) terbukti sesuai dengan data? Jelaskan dengan bukti hasil]

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Jelaskan minimal **satu** iterasi perbaikan berdasarkan hasil evaluasi:

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
|--------------------------|-----------------------|----------|--------------------|
| [misal: recall kelas minoritas rendah] | [L] data | [misal: class weight / SMOTE] | [ ... ] |
| [misal: gap train-val besar] | [O] optimasi | [misal: tambah dropout, early stopping] | [ ... ] |
| [misal: model terlalu sederhana] | [M] desain | [misal: tambah layer / ganti arsitektur] | [ ... ] |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
[Sebutkan model terbaik berdasarkan evaluasi]

**Alasan:**  
[Jelaskan mengapa model tersebut lebih unggul]

**Pencapaian Goals:**  
[Apakah goals di Section 3.3 tercapai? Jelaskan]

### 8.2 Key Insights

**Insight dari Data:**
- [Insight 1]
- [Insight 2]
- [Insight 3]

**Insight dari Modeling:**
- [Insight 1]
- [Insight 2]

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|-------|-----------------|-----------|
| **L** – Learning Problem | [ ... ] | [ ... ] |
| **M** – Model Design | [ ... ] | [ ... ] |
| **O** – Optimization | [ ... ] | [ ... ] |
| **P** – Predict & Evaluate | [ ... ] | [ ... ] |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
[Jelaskan bagaimana proyek ini dapat digunakan di dunia nyata]

**Kontribusi terhadap SDGs:**  
[Jelaskan secara jujur dan terukur bagaimana hasil proyek mendukung target SDG yang dipilih (Bab 2.2), serta keterbatasan kontribusinya]

**Pembelajaran yang didapat:**  
[Jelaskan apa yang Anda pelajari dari proyek ini]

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**
- [ ] Mengumpulkan lebih banyak data
- [ ] Menambah variasi data
- [ ] Feature engineering lebih lanjut

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [ ] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [ ] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [URL GitHub Anda]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**
```
project/
├── data/                 # [L] dataset (jangan upload jika besar)
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb      # [L]
│   ├── 02_data_preparation.ipynb          # [L]
│   ├── 03_model_design_baseline_ml.ipynb  # [M]
│   ├── 04_deep_learning_optimization.ipynb# [M+O]
│   └── 05_evaluation_comparison.ipynb     # [P]
├── src/                  # script modular
├── models/               # model tersimpan
├── reports/figures/
├── requirements.txt
└── README.md
```

### 10.2 Environment & Dependencies

**Python Version:** [3.8 / 3.9 / 3.10 / 3.11]

**Main Libraries & Versions:**
```
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2

# Deep Learning Framework (pilih salah satu)
tensorflow==2.14.0  # atau
torch==2.1.0        # PyTorch

# Additional libraries (sesuaikan)
xgboost==1.7.6
lightgbm==4.0.0
opencv-python==4.8.0  # untuk computer vision
nltk==3.8.1           # untuk NLP
transformers==4.30.0  # untuk BERT, dll
```

### 10.3 Reproducibility Checklist
- [ ] Random seed ditetapkan (misal 42) di semua library
- [ ] Notebook dapat dijalankan ulang dari awal sampai akhir
- [ ] Test set tidak dipakai saat training/tuning
- [ ] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
|--------|-----------------|-----------|--------------------------|
| **1** | **L** – Learning Problem | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2** | **L** – Data | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub dibuat |
| **3** | **M** – Model Design | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2) | Hasil baseline & advanced pada validation set. **Checkpoint 2** |
| **4** | **M → O** | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end (training awal) |
| **5** | **O** – Optimization | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi |

**Catatan untuk dosen:**
- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | [ ... ] |
| Judul ide | [ ... ] |
| SDG & target yang dipilih | [ ... ] |
| Masalah nyata yang diangkat | [ ... ] |
| Tugas ML (Target & jenis tugas) | [ ... ] |
| Objective & metrik utama | [ ... ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ ... ] |
| Rencana tiga model (baseline / advanced / deep learning) | [ ... ] |
| Risiko & pertimbangan etika (bias, privasi) | [ ... ] |
| Referensi awal (minimal 2) | [ ... ] |

**Kriteria persetujuan dosen:**
- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu
