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

Data Preparation merupakan tahap pengolahan dataset sebelum digunakan dalam proses pemodelan. Tahapan ini bertujuan memastikan data memiliki kualitas, struktur, dan format yang sesuai untuk proses klasifikasi berita Hoaks dan Non-Hoaks.

## 5.1 Data Cleaning

Data cleaning dilakukan untuk memastikan data yang digunakan memiliki struktur dan kualitas yang sesuai untuk proses klasifikasi.

### 1. Handling Missing Values

Pada pemeriksaan awal ditemukan nilai kosong pada beberapa kolom dataset.

Hasil pemeriksaan menunjukkan:

| Kolom | Jumlah Missing Values |
|---|---:|
| Title | 21 |
| Timestamp | 21 |
| text_clean | 27 |
| hoax | 0 |

Strategi yang digunakan adalah menghapus baris yang memiliki nilai kosong pada kolom `Title` menggunakan fungsi `dropna()`.

**Implementasi:**

```python
data = data.dropna(subset=['Title'])
```

Penghapusan dipilih karena judul merupakan informasi utama yang digunakan sebagai input dalam proses klasifikasi.

Hasilnya, sebanyak 21 baris data dihapus sehingga jumlah data berkurang dari 31.353 menjadi 31.332 baris.

Setelah penghapusan tersebut, masih terdapat enam nilai kosong pada kolom `text_clean`. Namun, kolom `text_clean` tidak digunakan dalam pemodelan akhir sehingga tidak dilakukan penghapusan tambahan berdasarkan kolom tersebut.

### 2. Removing Category Tags

Penghapusan penanda kategori dilakukan terhadap penanda yang terdapat pada awal judul berita, seperti `[SALAH]`, `[BENAR]`, `[HOAX]`, dan penanda lainnya.

Penghapusan dilakukan menggunakan Regular Expression (Regex) agar model tidak terlalu bergantung pada penanda kategori yang berpotensi memberikan petunjuk langsung terhadap label.

**Implementasi:**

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

### 3. Lowercasing

Lowercasing dilakukan dengan mengubah seluruh teks pada kolom `Title` menjadi huruf kecil.

Tahapan ini bertujuan menyeragamkan format penulisan sehingga kata yang sama tidak dianggap berbeda hanya karena penggunaan huruf kapital.

**Implementasi:**

```python
data['Title'] = data['Title'].str.lower()
```

### 4. Removing Duplicates

Penghapusan data duplikat dilakukan berdasarkan kesamaan judul berita pada kolom `Title`.

Sebelum dibandingkan, judul telah melalui proses penghapusan penanda kategori dan lowercasing. Langkah ini membuat pemeriksaan judul duplikat menjadi lebih konsisten.

Hasil pemeriksaan menemukan 49 kelompok judul duplikat dengan jumlah 50 baris duplikat tambahan.

Sebelum penghapusan dilakukan, terlebih dahulu diperiksa apakah terdapat judul yang sama dengan label berbeda. Hasil pemeriksaan menunjukkan tidak ditemukan judul yang memiliki konflik label.

**Implementasi pemeriksaan konflik label:**

```python
konflik_label = (
    data.groupby('Title')
    .agg(
        jumlah=('Title', 'size'),
        jumlah_label=('hoax', 'nunique'),
        daftar_label=('hoax', 'unique')
    )
    .reset_index()
)

konflik_label = konflik_label[
    konflik_label['jumlah_label'] > 1
]
```

Hasil pemeriksaan:

- Jumlah kelompok judul duplikat: 49.
- Jumlah baris duplikat tambahan: 50.
- Jumlah judul dengan konflik label: 0.

Karena tidak ditemukan konflik label, penghapusan duplikat dilakukan dengan mempertahankan kemunculan pertama.

**Implementasi:**

```python
data = data.drop_duplicates(
    subset=['Title'],
    keep='first'
).copy()
```

Hasilnya, jumlah data berkurang dari 31.332 menjadi 31.282 baris.

### 5. Data Type Conversion

Konversi tipe data dilakukan untuk menyeragamkan format tanggal pada kolom `Timestamp`.

Pada proses ini, format tanggal dari berbagai sumber disesuaikan melalui beberapa tahapan, yaitu:

1. Menghapus awalan `Kompas.com -` apabila tersedia.
2. Menghapus keterangan `Diperbarui`.
3. Menghapus nama hari pada awal tanggal.
4. Menghapus keterangan waktu `WIB`.
5. Mengubah nama bulan Bahasa Indonesia menjadi Bahasa Inggris.
6. Menghapus bagian waktu `00:00:00` apabila tersedia.
7. Mengonversi data menggunakan fungsi `pd.to_datetime()`.

**Implementasi konversi tanggal:**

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

**Hasil konversi:**

| Keterangan | Jumlah |
|---|---:|
| Total data | 31.282 |
| Timestamp berhasil dikonversi | 31.282 |
| Timestamp gagal dikonversi | 0 |

Kolom `Timestamp` selanjutnya digunakan untuk pemeriksaan distribusi tahun berdasarkan kategori berita. Setelah pemeriksaan selesai, kolom tersebut dihapus karena tidak digunakan sebagai fitur utama dalam pemodelan.

### Hasil Akhir Data Cleaning

| Keterangan | Jumlah |
|---|---:|
| Data awal | 31.353 |
| Data dihapus karena Title kosong | 21 |
| Data setelah penanganan missing values | 31.332 |
| Data duplikat tambahan yang dihapus | 50 |
| **Data setelah cleaning** | **31.282** |

**Distribusi label setelah proses cleaning:**

| Kelas | Jumlah | Persentase |
|---|---:|---:|
| Valid (0) | 20.940 | 66,94% |
| Hoaks (1) | 10.342 | 33,06% |
| **Total** | **31.282** | **100%** |

## 5.2 Feature Engineering

Feature engineering dilakukan untuk memilih fitur yang relevan dengan tujuan klasifikasi dan menghapus fitur yang tidak diperlukan dalam proses pemodelan.

### 1. Pemeriksaan Distribusi Tahun

Pada tahap awal dilakukan pemeriksaan distribusi tahun berdasarkan kategori berita menggunakan kolom `Timestamp`.

Pemeriksaan ini dilakukan untuk mengetahui persebaran data berita berdasarkan tahun dan kategori.

Kolom sementara `Year` dan `Kategori_Hoax` digunakan untuk membantu proses pemeriksaan tersebut.

Setelah pemeriksaan selesai, kolom sementara tidak digunakan sebagai fitur pemodelan.

### 2. Menghapus Fitur yang Tidak Digunakan

Setelah proses pemeriksaan distribusi tahun selesai, beberapa kolom dihapus karena tidak digunakan sebagai input utama dalam pemodelan.

Kolom yang dihapus meliputi:

- `Timestamp`
- `Year`
- `Kategori_Hoax`
- `text_clean`

**Implementasi:**

```python
data.drop(
    columns=['Timestamp', 'Year', 'Kategori_Hoax'],
    inplace=True
)

data.drop(
    columns=['text_clean'],
    inplace=True
)
```

Penghapusan dilakukan agar dataset hanya menyimpan fitur yang diperlukan dalam proses klasifikasi.

### 3. Pemilihan Fitur dan Target

Setelah proses cleaning dan pemilihan fitur selesai, dataset akhir terdiri dari dua kolom, yaitu:

| Kolom | Keterangan |
|---|---|
| `Title` | Variabel input (X), berupa judul berita |
| `hoax` | Variabel target (y), berupa label klasifikasi |

**Implementasi:**

```python
X = data['Title']
y = data['hoax']
```

Dengan demikian, model menggunakan judul berita untuk memprediksi label klasifikasi, yaitu Valid atau Non-Hoaks (0) dan Hoaks (1).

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

Metode `stratify` digunakan untuk mempertahankan proporsi kelas Valid dan Hoaks pada masing-masing bagian data. Selain itu, digunakan `random_state=42` agar proses pembagian menghasilkan hasil yang konsisten ketika kode dijalankan kembali.

**Implementasi:**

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

### Distribusi Kelas Sebelum Balancing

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
2. Memisahkan data berdasarkan kelas Valid dan Hoaks.
3. Mengambil sampel kelas Valid sebanyak jumlah data Hoaks.
4. Menggabungkan kembali kedua kelas.
5. Mengacak data training hasil balancing.

**Implementasi:**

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

Pada proyek ini digunakan library Sastrawi untuk memperoleh daftar stopword Bahasa Indonesia.

**Implementasi:**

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

Selanjutnya dibuat fungsi untuk menghapus stopword dari teks.

**Implementasi fungsi:**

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

Penerapan stopword removal dilakukan pada data training, validation, dan testing. Data training yang digunakan berasal dari hasil balancing.

**Implementasi:**

```python
# Training berasal dari data hasil balancing
X_train = train_balanced['Title'].apply(remove_stopwords)

# Validation dan testing berasal dari data sebelum balancing
X_val = X_val.apply(remove_stopwords)
X_test = X_test.apply(remove_stopwords)
```

Dalam proses ini, kata negasi seperti `tidak`, `bukan`, `belum`, dan `jangan` dipertahankan karena dapat memengaruhi makna suatu pernyataan.

**Contoh hasil stopword removal:**

| Sebelum | Sesudah |
|---|---|
| informasi pengangkatan pppk tanpa tes | informasi pengangkatan pppk tes |
| penemu listrik naufal rizky tidak dipedulikan jokowi | penemu listrik naufal rizky tidak dipedulikan jokowi |
| pesan undian berhadiah dari pt pertamina | pesan undian berhadiah pt pertamina |

## 5.6 Stemming

Stemming merupakan proses mengubah kata yang memiliki imbuhan menjadi bentuk kata dasar.

Pada proyek ini digunakan library Sastrawi Stemmer untuk melakukan proses stemming pada teks berbahasa Indonesia.

**Implementasi:**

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
- `terkait`
- `peserta`
- `pemimpin`
- `pimpinan`
- `kementerian`
- `pengamat`
- `alasan`
- `ketum`
- `akui`
- `selama`
- `melalui`
- `berantai`
- `bali`
- `pernyataan`

Selain itu, digunakan `lru_cache` untuk menyimpan hasil stemming kata yang telah diproses sehingga pemrosesan kata yang sama tidak perlu dilakukan berulang kali.

**Implementasi:**

```python
from functools import lru_cache

@lru_cache(maxsize=None)
def stem_kata(kata):
    if kata in kata_dilindungi:
        return kata

    return stemmer.stem(kata)
```

Selanjutnya, dibuat fungsi stemming untuk memproses setiap kata dalam teks.

**Implementasi fungsi:**

```python
def stemming(text):
    if not isinstance(text, str):
        return ""

    return ' '.join(
        stem_kata(kata) for kata in text.split()
    )
```

Penerapan stemming dilakukan pada seluruh bagian data.

**Implementasi:**

```python
X_train = X_train.apply(stemming)
X_val = X_val.apply(stemming)
X_test = X_test.apply(stemming)
```

**Contoh hasil stemming:**

| Sebelum | Sesudah |
|---|---|
| pemerintah memberikan bantuan kepada masyarakat | pemerintah beri bantu kepada masyarakat |

Penggunaan caching bertujuan mengurangi pemrosesan kata secara berulang sehingga proses stemming menjadi lebih efisien.

## 5.7 Ringkasan Data Preparation

Tahapan Data Preparation dilakukan untuk memastikan dataset memiliki kualitas, struktur, dan format yang sesuai sebelum digunakan dalam proses pemodelan.

Berikut ringkasan tahapan Data Preparation yang dilakukan:

| Tahapan | Apa yang Dilakukan? | Mengapa Dilakukan? | Implementasi |
|---|---|---|---|
| Data Cleaning | Menangani missing values dan menghapus data duplikat. | Memastikan data memiliki informasi utama yang dibutuhkan dan mengurangi redundansi. | `dropna()` dan `drop_duplicates()` |
| Removing Category Tags | Menghapus penanda kategori di awal judul. | Mengurangi petunjuk kategori yang terdapat pada judul. | Regular Expression (Regex) |
| Lowercasing | Mengubah seluruh teks menjadi huruf kecil. | Menyeragamkan format penulisan. | `str.lower()` |
| Timestamp Processing | Menyeragamkan format tanggal dan memeriksa distribusi tahun. | Memastikan data tanggal dapat diperiksa dengan format yang konsisten. | `pd.to_datetime()` |
| Feature Engineering | Memilih Title sebagai fitur input dan hoax sebagai target. | Memusatkan klasifikasi pada judul berita. | Pemilihan kolom Pandas |
| Data Splitting | Membagi data menjadi training, validation, dan testing dengan perbandingan 70:15:15. | Memisahkan proses pembelajaran dan evaluasi. | `train_test_split()` |
| Data Balancing | Menyeimbangkan kelas pada data training. | Mengurangi ketimpangan jumlah kelas ketika proses pelatihan. | Undersampling |
| Stopword Removal | Menghapus kata yang kurang informatif dan mempertahankan kata negasi. | Mengurangi kata yang kurang berkontribusi terhadap klasifikasi tanpa menghilangkan kata negasi penting. | Sastrawi StopWordRemover |
| Stemming | Mengubah kata berimbuhan menjadi kata dasar. | Menyeragamkan bentuk kata dalam teks. | Sastrawi Stemmer dan `lru_cache` |

### Kesimpulan Data Preparation

Berdasarkan seluruh tahapan yang telah dilakukan, dataset berhasil dipersiapkan dari 31.353 data awal menjadi 31.282 data setelah proses penanganan missing values dan penghapusan duplikat.

Fitur yang digunakan untuk pemodelan adalah judul berita (`Title`) sebagai input dan kolom `hoax` sebagai target klasifikasi.

Dataset kemudian dibagi menjadi training, validation, dan testing menggunakan perbandingan 70:15:15 dengan metode stratified split dan `random_state=42`.

Pada data training dilakukan undersampling sehingga jumlah data berkurang dari 21.897 menjadi 14.478 data dengan distribusi kelas yang seimbang, yaitu 7.239 data Valid dan 7.239 data Hoaks.

Selanjutnya, teks diproses melalui tahapan stopword removal dan stemming menggunakan library Sastrawi. Kata negasi tetap dipertahankan agar makna pernyataan tidak berubah secara berlebihan.

Setelah seluruh proses selesai, data hasil preprocessing disimpan dalam tiga file, yaitu:

- `train_processed.csv`
- `val_processed.csv`
- `test_processed.csv`

Dengan demikian, tahapan Data Preparation telah dilakukan dan data siap digunakan untuk proses pemodelan Machine Learning.

## 6. MODELING [M + O]

Tahap modeling dilakukan untuk membangun model klasifikasi berita hoaks berbahasa Indonesia menggunakan pendekatan Machine Learning dan Deep Learning. Pada tahap ini, Multinomial Naive Bayes digunakan sebagai baseline model untuk mengetahui kemampuan awal klasifikasi berdasarkan fitur teks yang telah direpresentasikan menggunakan TF-IDF.

Model baseline digunakan sebagai pembanding sebelum menerapkan model lanjutan, yaitu Linear Support Vector Machine (SVM). Kedua model menggunakan dataset, pembagian data, dan representasi fitur yang sama agar hasil evaluasi dapat dibandingkan secara lebih adil.


### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model **[M]**

**Nama Model:** Multinomial Naive Bayes (MNB)

**Teori Singkat:**

Multinomial Naive Bayes merupakan algoritma klasifikasi probabilistik yang menggunakan Teorema Bayes untuk menentukan kelas suatu data berdasarkan probabilitas kemunculan fitur terhadap masing-masing kelas. Pada klasifikasi teks, fitur direpresentasikan melalui kata atau kombinasi kata yang terdapat dalam dokumen.

Pada proyek ini, Multinomial Naive Bayes digunakan untuk mengklasifikasikan judul berita berbahasa Indonesia ke dalam dua kategori, yaitu berita valid (0) dan berita hoaks (1). Fitur teks direpresentasikan menggunakan metode TF-IDF dengan maksimum 20.000 fitur dan kombinasi unigram serta bigram.

Multinomial Naive Bayes menggunakan asumsi bahwa setiap fitur bersifat independen secara kondisional terhadap fitur lainnya apabila kelas telah diketahui. Untuk menghindari probabilitas nol pada fitur tertentu, digunakan teknik *additive smoothing* melalui parameter `alpha`.

**Alasan Pemilihan:**

- Dataset yang digunakan merupakan data teks berupa judul berita berbahasa Indonesia, sehingga Multinomial Naive Bayes sesuai digunakan sebagai pendekatan awal untuk klasifikasi teks berbasis fitur kata.
- Model memiliki struktur sederhana dan proses training yang relatif cepat. Pada eksekusi notebook terbaru, waktu training tercatat sekitar 0,0077 detik.
- Model dapat menggunakan representasi TF-IDF untuk membedakan karakteristik kata pada berita valid dan berita hoaks.
- Hasilnya digunakan sebagai acuan (*benchmark*) untuk menilai apakah model yang lebih kompleks, seperti Linear Support Vector Machine (SVM), memberikan peningkatan performa yang berarti.

#### 6.1.2 Hypothesis Space & Inductive Bias **[M]**

- **Model family / arsitektur:** Multinomial Naive Bayes termasuk dalam keluarga *Probabilistic Generative Model*, yaitu model yang memperkirakan distribusi probabilitas fitur berdasarkan kelas data.
- **Hypothesis space:** Himpunan distribusi probabilitas yang menggambarkan hubungan antara fitur kata dan kategori berita. Model menentukan kelas berdasarkan probabilitas posterior tertinggi dari setiap kategori.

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
- \(P(c)\): probabilitas prior suatu kelas.
- \(P(w_j|c)\): probabilitas fitur kata ke-j terhadap kelas tertentu.
- \(x_j\): bobot fitur kata berdasarkan TF-IDF.
- \(V\): jumlah seluruh fitur kata.

- **Inductive bias / asumsi:**
  1. *Conditional Independence*: setiap fitur kata dianggap independen secara kondisional apabila kelas berita telah diketahui.
  2. *Bag-of-Words Representation*: model memanfaatkan representasi kata sebagai fitur dan tidak secara langsung memahami urutan kata atau konteks kalimat secara utuh.
  3. *Probabilistic Classification*: keputusan klasifikasi didasarkan pada perbandingan probabilitas posterior setiap kelas.
  4. *Additive Smoothing*: parameter `alpha` membantu menghindari probabilitas nol pada fitur yang tidak muncul dalam kelas tertentu.

- **Implikasi terhadap dataset:** Asumsi Multinomial Naive Bayes sesuai digunakan sebagai pendekatan awal pada dataset judul berita yang telah dikonversi menjadi representasi numerik TF-IDF. Penggunaan unigram dan bigram membantu model memanfaatkan kata tunggal maupun kombinasi dua kata. Namun, model belum mampu memahami konteks dan hubungan semantik antarkata secara menyeluruh sehingga hasil klasifikasi tetap perlu dibandingkan dengan algoritma lain.

#### 6.1.3 Implementasi (Ringkas) **[M]**

Implementasi Multinomial Naive Bayes dilakukan menggunakan library Scikit-learn. Dataset yang digunakan merupakan hasil preprocessing dari notebook Data Preparation sebelumnya.

Fitur yang digunakan dalam proses klasifikasi adalah **judul berita (`Title`)**, sedangkan target klasifikasi menggunakan kolom `hoax`.

Tahapan preprocessing yang dilakukan meliputi:

1. Cleaning dan normalisasi teks judul.
2. Penghapusan judul berita duplikat.
3. Pembagian dataset menjadi training, validation, dan testing.
4. Undersampling hanya pada data training untuk menyeimbangkan kelas.
5. Stopword removal menggunakan Sastrawi dengan mempertahankan kata negasi.
6. Stemming menggunakan Sastrawi.
7. Transformasi teks menggunakan TF-IDF.

**Konfigurasi TF-IDF:**

- `max_features = 20000`
- `ngram_range = (1, 2)`
- TF-IDF di-fit menggunakan data training, kemudian diterapkan pada validation dan testing menggunakan vectorizer yang sama.

**Pembagian Dataset:**

Berdasarkan hasil Data Preparation dan output notebook baseline terbaru:

| Jenis Data | Jumlah Data |
|---|---:|
| Training setelah undersampling | 14.478 |
| Validation | 4.692 |
| Testing | 4.692 |
| **Total data yang digunakan** | **23.862** |

Distribusi kelas setelah proses undersampling dan pembagian data:

| Jenis Data | Valid (0) | Hoaks (1) | Total |
|---|---:|---:|---:|
| Training | 7.239 | 7.239 | 14.478 |
| Validation | 3.141 | 1.551 | 4.692 |
| Testing | 3.140 | 1.552 | 4.692 |

Data training diseimbangkan menggunakan undersampling, sedangkan data validation dan testing tidak diubah distribusi kelasnya.

**Implementasi Model:**

Model Multinomial Naive Bayes dibangun menggunakan konfigurasi baseline berikut:

```python
from sklearn.naive_bayes import MultinomialNB

# Membuat model baseline
baseline_mnb = MultinomialNB(
    alpha=1.0,
    fit_prior=True
)

# Training model
baseline_mnb.fit(
    X_train_tfidf,
    y_train
)

# Prediksi data validation
y_val_pred = baseline_mnb.predict(
    X_val_tfidf
)
```

**Dimensi Matriks Fitur TF-IDF:**

Matriks TF-IDF menggunakan 20.000 fitur dengan rincian:

- Training: 14.478 × 20.000
- Validation: 4.692 × 20.000
- Testing: 4.692 × 20.000

TF-IDF hanya di-fit pada data training untuk proses baseline, sedangkan validation dan testing menggunakan transformasi dari vectorizer yang sama.

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi **[O]**

**Objective / Estimasi Model:**

Multinomial Naive Bayes melakukan estimasi probabilitas kelas dan probabilitas fitur berdasarkan data training. Prediksi ditentukan berdasarkan probabilitas posterior terbesar.

Pada proses estimasi probabilitas fitur digunakan teknik *additive smoothing* melalui parameter `alpha`. Parameter tersebut berfungsi mengatur tingkat smoothing untuk menghindari probabilitas nol pada fitur tertentu.

Berbeda dengan model yang menggunakan *gradient descent*, Multinomial Naive Bayes tidak melakukan optimasi iteratif menggunakan optimizer seperti Adam atau SGD. Probabilitas model dihitung berdasarkan distribusi fitur dan kelas pada data training.

**Parameter yang Digunakan pada Baseline:**

```python
baseline_mnb = MultinomialNB(
    alpha=1.0,
    fit_prior=True
)
```

| Hyperparameter | Nilai Baseline | Keterangan |
|---|---|---|
| `alpha` | 1.0 | Menggunakan additive smoothing. |
| `fit_prior` | True | Probabilitas prior dihitung berdasarkan distribusi kelas training. |
| `class_prior` | None | Prior kelas tidak ditentukan secara manual. |

**Regularisasi dan Pengendalian Model:**

Pada Multinomial Naive Bayes, pengaturan `alpha` berperan dalam smoothing probabilitas fitur. Nilai `alpha` yang terlalu kecil dapat menghasilkan estimasi probabilitas yang lebih sensitif terhadap data training, sedangkan nilai yang terlalu besar dapat membuat distribusi probabilitas menjadi lebih halus.

Pada baseline digunakan `alpha=1.0` sebagai parameter awal. Selanjutnya, nilai `alpha` dan `fit_prior` diuji melalui proses hyperparameter tuning menggunakan Grid Search dan 5-Fold Stratified Cross Validation.

#### 6.1.5 Hasil Awal **[O → P]**

**a. Hasil baseline sebelum tuning (validation set, 4.692 sampel)**

Hasil evaluasi awal Multinomial Naive Bayes diperoleh menggunakan data training dan validation. Data testing belum digunakan pada tahap ini agar tetap tersedia untuk evaluasi akhir.

| Metrik | Train | Validation |
|---|---:|---:|
| Accuracy | 0.9631 | 0.9427 |
| Precision (Macro) | 0.9633 | 0.9330 |
| Recall (Macro) | 0.9631 | 0.9384 |
| F1 (Macro) | 0.9631 | 0.9356 |
| F1 (Weighted) | 0.9631 | 0.9428 |
| Log Loss | 0.1479 | 0.1763 |

F1 per kelas pada validation:

- Valid: 0.9569
- Hoaks: 0.9144

**b. Classification Report:**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Valid | 0.9629 | 0.9510 | 0.9569 | 3.141 |
| Hoaks | 0.9031 | 0.9259 | 0.9144 | 1.551 |
| **Macro Average** | **0.9330** | **0.9384** | **0.9356** | **4.692** |
| **Weighted Average** | **0.9432** | **0.9427** | **0.9428** | **4.692** |

**c. Confusion Matrix:**

Hasil confusion matrix pada validation set menunjukkan:

| Keterangan | Prediksi Valid | Prediksi Hoaks |
|---|---:|---:|
| Aktual Valid | 2.987 | 154 |
| Aktual Hoaks | 115 | 1.436 |

Model berhasil mengklasifikasikan 2.987 berita valid dan 1.436 berita hoaks dengan benar.

Sementara itu, terdapat 154 berita valid yang salah diklasifikasikan sebagai hoaks (*False Positive*) dan 115 berita hoaks yang salah diklasifikasikan sebagai berita valid (*False Negative*).

Total kesalahan prediksi adalah 269 dari 4.692 data validation.

**d. Analisis Generalisasi Model:**

Berdasarkan hasil evaluasi, F1 Macro training sebesar 0.9631 dan F1 Macro validation sebesar 0.9356.

Selisih keduanya adalah:

- F1 Macro Train: 0.9631
- F1 Macro Validation: 0.9356
- Generalization Gap: 0.0275

Selisih tersebut masih berada di bawah ambang pemeriksaan awal 0.05 yang digunakan pada notebook. Artinya, belum terlihat kesenjangan performa yang besar antara data training dan validation. Namun, nilai tersebut tetap merupakan indikasi awal dan bukan bukti bahwa model sepenuhnya bebas dari overfitting.

**e. Interpretasi Model dan Analisis Shortcut Learning:**

Analisis interpretasi dilakukan dengan melihat kata atau frasa yang relatif berkaitan dengan setiap kelas berdasarkan selisih log-probabilitas.

Beberapa kata yang relatif berkaitan dengan kelas valid antara lain `politik`, `pemilu 2024`, `pkb`, `ppp`, dan `airlangga`.

Sementara itu, beberapa kata yang relatif berkaitan dengan kelas hoaks antara lain `hoax`, `video`, `akun facebook`, `foto`, `virus`, dan `akun whatsapp`.

Hasil tersebut digunakan untuk memeriksa kemungkinan *shortcut learning*, yaitu kondisi ketika model terlalu mengandalkan petunjuk tertentu dalam data daripada mempelajari karakteristik yang lebih umum.

**Audit Source Bias:**

Pemeriksaan source bias dilakukan dengan mengidentifikasi ketersediaan kolom sumber berita seperti `source`, `publisher`, `media`, dan `domain`.

Namun, dataset yang digunakan pada notebook baseline hanya memiliki kolom `Title` dan `hoax`. Oleh karena itu, source bias berdasarkan penerbit atau media belum dapat diukur secara langsung melalui dataset yang tersedia.

**f. Analisis Kesalahan Prediksi:**

Hasil analisis kesalahan pada validation menunjukkan:

| Jenis Kesalahan | Jumlah |
|---|---:|
| False Positive | 154 |
| False Negative | 115 |
| **Total Kesalahan** | **269** |

Notebook juga menampilkan contoh judul berita yang salah diklasifikasikan beserta probabilitas prediksi dan nilai confidence.

Hasil tersebut membantu mengidentifikasi contoh berita yang perlu ditinjau lebih lanjut. Namun, confidence yang tinggi tidak selalu menjamin bahwa prediksi model benar.

**Interpretasi Hasil Baseline:**

Berdasarkan hasil eksperimen awal, Multinomial Naive Bayes mampu memberikan performa klasifikasi yang cukup baik dengan F1 Macro validation sebesar 0.9356.

Model mampu mengenali kedua kategori berita, meskipun masih terdapat sejumlah kesalahan klasifikasi. Selain itu, analisis interpretasi menunjukkan bahwa beberapa kata tertentu memiliki keterkaitan yang kuat dengan kelas masing-masing sehingga perlu ditinjau untuk memastikan model tidak terlalu bergantung pada petunjuk kata tertentu.

Dengan demikian, Multinomial Naive Bayes digunakan sebagai baseline awal untuk mengetahui kemampuan dasar pendekatan probabilistik sebelum dilakukan optimasi hyperparameter dan perbandingan dengan model lanjutan.

#### 6.1.6 Hyperparameter Tuning Baseline Model **[O]**

Setelah mendapatkan hasil baseline, dilakukan proses *hyperparameter tuning* untuk mencari konfigurasi parameter Multinomial Naive Bayes yang memberikan performa terbaik berdasarkan F1 Macro Cross Validation.

**Metode Tuning:**

Pencarian parameter menggunakan Grid Search dengan `GridSearchCV` dan 5-Fold Stratified Cross Validation.

F1 Macro dipilih sebagai metrik utama karena memperhitungkan keseimbangan precision dan recall pada kelas valid maupun hoaks.

| Komponen | Konfigurasi |
|---|---|
| Metode pencarian | Grid Search |
| Cross Validation | 5-Fold Stratified |
| Scoring | F1 Macro |
| Shuffle | True |
| Random State | 42 |
| Jumlah kombinasi | 20 |
| Total proses fitting | 100 kali |
| Waktu tuning | 87,83 detik |

**Hyperparameter yang Diuji:**

| Hyperparameter | Search Space |
|---|---|
| `alpha` | 0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0 |
| `fit_prior` | True, False |

Proses pencarian dilakukan menggunakan Pipeline yang terdiri dari TF-IDF dan Multinomial Naive Bayes. TF-IDF dimasukkan ke dalam pipeline agar proses pembentukan fitur dilakukan kembali pada setiap fold training selama Cross Validation, sehingga mencegah kebocoran informasi dari fold validasi ke proses fitting vectorizer.

**Parameter yang Digunakan:**

| Parameter | Sebelum Tuning (Baseline) | Sesudah Tuning (Best) |
|---|---|---|
| `alpha` | 1.0 | **0.5** |
| `fit_prior` | True | **True** |
| `max_features` | 20.000 | 20.000 |
| `ngram_range` | (1, 2) | (1, 2) |
| `random_state` | 42 | 42 |

**Hasil Grid Search:**

Berdasarkan hasil pencarian 20 kombinasi parameter, diperoleh lima kombinasi terbaik berikut:

| Peringkat | Alpha | Fit Prior | Mean Train F1 Macro | Mean CV F1 Macro | Std CV F1 Macro |
|---:|---:|---|---:|---:|---:|
| 1 | 0.50 | True | 0.9704 | **0.9330** | 0.0054 |
| 2 | 0.50 | False | 0.9704 | 0.9328 | 0.0054 |
| 3 | 1.00 | True | 0.9657 | 0.9324 | 0.0063 |
| 4 | 1.00 | False | 0.9656 | 0.9322 | 0.0063 |
| 5 | 1.50 | True | 0.9629 | 0.9319 | 0.0060 |

F1 Macro CV terbaik: **0.9330 ± 0.0054**.

Hasil tersebut menunjukkan bahwa konfigurasi `alpha=0.5` dan `fit_prior=True` menghasilkan nilai F1 Macro Cross Validation tertinggi dibandingkan kombinasi parameter lainnya.

**Perbandingan Sebelum dan Sesudah Tuning (Validation Set):**

| Metrik | Sebelum Tuning | Sesudah Tuning | Selisih |
|---|---:|---:|---:|
| Accuracy | 0.9427 | 0.9427 | 0.0000 |
| Precision Macro | 0.9330 | 0.9327 | -0.0003 |
| Recall Macro | 0.9384 | 0.9389 | +0.0005 |
| F1 Macro | 0.9356 | 0.9357 | +0.0001 |
| F1 Weighted | 0.9428 | 0.9429 | +0.0001 |
| Log Loss | 0.1763 | 0.1587 | -0.0176 |

**Perbandingan F1 Macro Train dan Validation:**

| Metrik | Baseline MNB | Tuned MNB | Selisih |
|---|---:|---:|---:|
| F1 Macro Train | 0.9631 | 0.9678 | +0.0047 |
| F1 Macro Validation | 0.9356 | 0.9357 | +0.0001 |
| Generalization Gap | 0.0275 | 0.0321 | +0.0046 |

**Interpretasi:**

Berdasarkan hasil perbandingan, tuning tidak menghasilkan peningkatan performa klasifikasi yang besar.

Accuracy validation tetap sebesar 0.9427. F1 Macro hanya meningkat dari 0.9356 menjadi 0.9357. Precision Macro mengalami sedikit penurunan, sedangkan Recall Macro mengalami sedikit peningkatan.

Di sisi lain, Log Loss validation mengalami penurunan dari 0.1763 menjadi 0.1587. Hal tersebut menunjukkan bahwa kualitas probabilitas prediksi berdasarkan Log Loss mengalami perbaikan pada tuned model.

Generalization Gap meningkat dari 0.0275 menjadi 0.0321. Dengan demikian, selisih performa training dan validation pada tuned model sedikit lebih besar dibandingkan baseline. Oleh karena itu, tuning belum dapat dikatakan mengurangi overfitting.

Peningkatan F1 Macro yang hanya sebesar 0.0001 juga menunjukkan bahwa optimasi memberikan perubahan yang sangat kecil terhadap performa klasifikasi secara keseluruhan.

**Diagnosis Kecocokan Model:**

Berdasarkan hasil eksperimen:

- Model baseline memiliki F1 Macro training sebesar 0.9631 dan validation sebesar 0.9356.
- Model tuned memiliki F1 Macro training sebesar 0.9678 dan validation sebesar 0.9357.
- Kedua model menunjukkan selisih performa train dan validation yang relatif kecil pada ambang pemeriksaan awal 0.05.
- Tuned model memiliki Log Loss validation yang lebih rendah, tetapi peningkatan F1 Macro sangat terbatas.

Dengan demikian, model belum menunjukkan indikasi underfitting berdasarkan nilai evaluasi yang diperoleh. Namun, masih terdapat kesenjangan antara performa training dan validation yang perlu diperhatikan.

**Penyimpanan Model dan Hasil Eksperimen:**

Model hasil tuning disimpan menggunakan library Joblib dengan nama:

`tuned_multinomial_nb.joblib`

Model tersebut berupa Pipeline yang mencakup TF-IDF dan Multinomial Naive Bayes sehingga proses transformasi teks dapat dilakukan kembali ketika model digunakan.

Hasil eksperimen juga disimpan dalam format CSV:

- `baseline_mnb_grid_search_results.csv`
- `baseline_mnb_best_parameters.csv`
- `baseline_vs_tuned_mnb.csv`
- `tuned_mnb_confusion_matrix.csv`

Sementara itu, hasil baseline tetap disimpan secara terpisah, termasuk model `baseline_multinomial_nb.joblib`, hasil evaluasi, confusion matrix, audit source bias, audit shortcut learning, dan analisis kesalahan prediksi.

**Kesimpulan:** Berdasarkan hasil eksperimen, parameter terbaik Multinomial Naive Bayes adalah `alpha=0.5` dan `fit_prior=True`, dengan F1 Macro Cross Validation sebesar 0.9330.

Hasil tuning menunjukkan bahwa F1 Macro validation meningkat sangat kecil dari 0.9356 menjadi 0.9357, sedangkan Accuracy tetap sebesar 0.9427. Log Loss mengalami perbaikan dari 0.1763 menjadi 0.1587, tetapi Generalization Gap sedikit meningkat.

Dengan demikian, hasil tuning belum memberikan peningkatan performa klasifikasi yang signifikan. Multinomial Naive Bayes tetap digunakan sebagai baseline probabilistik untuk menjadi pembanding terhadap model lanjutan, yaitu Linear Support Vector Machine (SVM) dan model Deep Learning.

Evaluasi akhir menggunakan test set tetap diperlukan untuk mengetahui kemampuan generalisasi model terhadap data yang belum pernah digunakan selama proses pemilihan parameter.

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** Support Vector Machine (SVM).  
**Teori Singkat:**  
SVM merupakan algoritma supervised learning yang digunakan untuk mengklasifikasikan data ke dalam kelas tertentu. SVM bekerja degan cara mencari batas pemisah terbaik antara kelas berdasarkan jarak antar data.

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
- Hasil model akan sulit diinterpretasikan.
  
#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** SVM menggunakan fitur TF-IDF.
- **Hypothesis space:** Model dapat membentuk batas pemisah untuk membedakan kelas Non-Hoaks dan Hoaks.
- **Inductive bias / asumsi:** SVM mencari batas pemisah terbaik dengan memaksimalkan jarak antar kelas.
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
- Best Cross-Validation F1-Score : 94,34%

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

Berdasarkan hasil pengujian, nilai C=10 menghasilkan F1-score validation tertinggi sebesar 92,76%. Namun, performa pada data training mencapai 99,99%, sehingga terdapat kesenjangan yang cukup besar dengan performa validation. Hal ini menunjukkan bahwa model memiliki indikasi overfitting.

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

# 6.3 Model 3 — Deep Learning Model (WAJIB)

## 6.3.1 Deskripsi Model [M]

**Nama Model:** Bidirectional Long Short-Term Memory (BiLSTM)

**Jenis Deep Learning:**

- [ ] Multilayer Perceptron (MLP) – untuk tabular
- [ ] Convolutional Neural Network (CNN) – untuk image
- [x] Recurrent Neural Network (LSTM/GRU) – untuk sequential/text
- [ ] Transfer Learning – untuk image
- [ ] Transformer-based – untuk NLP
- [ ] Autoencoder – untuk unsupervised
- [ ] Neural Collaborative Filtering – untuk recommender

**Alasan Pemilihan:**

BiLSTM dipilih karena data yang digunakan berupa teks, yaitu judul berita berbahasa Indonesia. Urutan kata dalam judul memiliki informasi konteks yang dapat membantu membedakan berita Hoaks dan Non-Hoaks. LSTM mempelajari hubungan antar kata, sedangkan Bidirectional LSTM memproses urutan teks dari dua arah sehingga dapat memanfaatkan konteks sebelum dan sesudah suatu kata.

## 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias [M]

**Inductive bias arsitektur:**

BiLSTM memiliki asumsi bahwa urutan kata dan hubungan antar kata membawa informasi penting untuk menentukan kelas teks. Pemrosesan dua arah memungkinkan model mempelajari konteks dari awal ke akhir dan dari akhir ke awal judul berita. Embedding digunakan untuk merepresentasikan token sebagai vektor numerik, sedangkan dropout digunakan untuk membantu mengurangi overfitting.

**Hypothesis space:**

Model mempelajari fungsi pemetaan dari sequence token dengan panjang 15 menuju probabilitas dua kelas, yaitu Non-Hoaks (0) dan Hoaks (1). Model final menggunakan embedding berdimensi 50, BiLSTM dengan 64 unit pada setiap arah, satu dense layer berisi 8 neuron, dan output sigmoid.

**Deskripsi Layer Model Final:**

| No. | Layer              | Output Shape   | Parameter | Keterangan                                    |
| --- | ------------------ | -------------- | --------- | --------------------------------------------- |
| 1   | Input              | (None, 15)     | 0         | Sequence token judul berita                   |
| 2   | Embedding          | (None, 15, 50) | 964.550   | Vocabulary 19.291 dengan dimensi embedding 50 |
| 3   | SpatialDropout1D   | (None, 15, 50) | 0         | Dropout 0,2                                   |
| 4   | Bidirectional LSTM | (None, 128)    | 58.880    | 64 unit untuk masing-masing arah              |
| 5   | Dense + ReLU       | (None, 8)      | 1.032     | 8 neuron                                      |
| 6   | Dropout            | (None, 8)      | 0         | Dropout 0,5                                   |
| 7   | Dense + Sigmoid    | (None, 1)      | 9         | Prediksi probabilitas kelas Hoaks             |

**Total parameters:** 1.024.471  
**Trainable parameters:** 1.024.471  
**Non-trainable parameters:** 0

Catatan: Ringkasan model preview pada bagian awal notebook menggunakan konfigurasi berbeda (embedding 32 dimensi dan LSTM 16 unit per arah). Tabel di atas menjelaskan konfigurasi model final yang digunakan setelah eksperimen optimasi.

## 6.3.3 Input & Preprocessing Khusus [M]

**Input:**

- Data berupa judul berita berbahasa Indonesia.
- Fitur/input: kolom `Title`.
- Label target: kolom `hoax`.
- Kelas 0: Non-Hoaks.
- Kelas 1: Hoaks.
- Panjang input model: 15 token per sampel, atau `(None, 15)` per batch.

**Preprocessing khusus untuk Deep Learning:**

1. **Tokenization:** menggunakan `Tokenizer` dari TensorFlow/Keras dengan `MAX_WORDS = 20000` dan token khusus `<OOV>` untuk kata yang tidak dikenal.
2. **Fitting tokenizer:** tokenizer hanya di-fit menggunakan data training agar informasi dari validation dan testing tidak bocor ke proses pembentukan vocabulary.
3. **Vocabulary:** jumlah vocabulary yang tercatat adalah 19.291 token.
4. **Penentuan panjang sequence:** panjang input ditetapkan 15 token berdasarkan persentil ke-95 panjang judul pada data training.
5. **Padding dan truncating:** menggunakan `padding='post'` dan `truncating='post'` agar seluruh sequence memiliki panjang yang sama.
6. **Sequence kosong:** diisi menggunakan indeks token `<OOV>`.

**Pembagian data:**

| Bagian Data | Jumlah Sampel | Proporsi |
| ----------- | ------------- | -------- |
| Training    | 14.478        | 0.6065   |
| Validation  | 4.692         | 0.1966   |
| Testing     | 4.692         | 0.1966   |
| **Total**   | **23.862**    | **1.0000** |

**Shape hasil preprocessing:**

| Data       | Shape         |
| ---------- | ------------- |
| Training   | `(14478, 15)` |
| Validation | `(4692, 15)`  |
| Testing    | `(4692, 15)`  |

Augmentasi data tidak dicantumkan sebagai tahapan pada notebook yang diringkas ini.

## 6.3.4 Optimization: Konfigurasi Training [O]

**Training Configuration:**

- Optimizer: Adam
- Loss function: `binary_crossentropy`
- Metrics: `accuracy`
- Learning rate konfigurasi terpilih: `0.0001`
- Batch size: `32`
- Maksimum epoch training final: `30`
- Embedding dimension: `50`
- Unit BiLSTM: `64` per arah
- SpatialDropout1D: `0.2`
- Dense layer: `8` neuron dengan aktivasi ReLU
- Dropout: `0.5`
- Output layer: `1` neuron dengan aktivasi Sigmoid

**Eksperimen Optimasi:**

Sembilan konfigurasi eksperimen dilakukan untuk membandingkan pengaruh learning rate, batch size, dropout, dan jumlah unit BiLSTM terhadap performa model. Nilai metrik pada tabel berikut merupakan hasil evaluasi validation.

| Eksperimen | Learning Rate | Batch Size | Dropout | Unit BiLSTM | Accuracy | Precision Hoaks | Recall Hoaks | F1-Score Hoaks | Waktu (detik) |
| ---------- | ------------- | ---------- | ------- | ----------- | -------- | --------------- | ------------ | -------------- | ------------- |
| Exp-1      | 0.001         | 32         | 0.3     | 64          | 0.9514   | 0.9101          | 0.9465       | 0.9279         | 97.58         |
| Exp-2      | 0.001         | 32         | 0.5     | 64          | 0.9501   | 0.9235          | 0.9259       | 0.9247         | 92.21         |
| Exp-3      | 0.001         | 32         | 0.6     | 64          | 0.9508   | 0.9135          | 0.9400       | 0.9266         | 87.14         |
| Exp-4      | 0.0005        | 32         | 0.5     | 64          | 0.9474   | 0.9312          | 0.9078       | 0.9194         | 85.13         |
| **Exp-5**  | **0.0001**    | **32**     | **0.5** | **64**      | **0.9589** | **0.9233**    | **0.9549**   | **0.9388**     | **89.15**     |
| Exp-6      | 0.001         | 16         | 0.5     | 64          | 0.9518   | 0.9133          | 0.9439       | 0.9283         | 157.92        |
| Exp-7      | 0.001         | 64         | 0.5     | 64          | 0.9544   | 0.9223          | 0.9413       | 0.9317         | 51.46         |
| Exp-8      | 0.001         | 32         | 0.5     | 32          | 0.9467   | 0.9277          | 0.9097       | 0.9186         | 75.76         |
| Exp-9      | 0.001         | 32         | 0.5     | 128         | 0.9474   | 0.9153          | 0.9265       | 0.9209         | 186.70        |

**Analisis Hasil Eksperimen:**

- Exp-5 menghasilkan F1-Score Hoaks validation tertinggi, yaitu `0.9388`, dengan accuracy `0.9589`.
- Exp-7 memiliki waktu training paling singkat, yaitu `51.46` detik, tetapi F1-Score Hoaks-nya (`0.9317`) masih lebih rendah daripada Exp-5.
- Exp-9 menggunakan 128 unit BiLSTM dan membutuhkan waktu paling lama, yaitu `186.70` detik, tanpa menghasilkan F1-Score yang lebih tinggi.
- Berdasarkan F1-Score kelas Hoaks pada data validation, Exp-5 dipilih sebagai konfigurasi terbaik.

**Konfigurasi Model Terpilih:**

| Parameter                 | Nilai  |
| ------------------------- | ------ |
| Eksperimen                | Exp-5  |
| Learning rate             | 0.0001 |
| Batch size                | 32     |
| Dropout                   | 0.5    |
| Unit BiLSTM               | 64     |
| Embedding dimension       | 50     |
| F1-Score Hoaks validation | 0.9388 |
| Accuracy validation       | 0.9589 |

## 6.3.5 Implementasi (Ringkas) [M + O]

**Framework:** TensorFlow / Keras

Implementasi model menggunakan layer Input, Embedding, SpatialDropout1D, Bidirectional LSTM, Dense, Dropout, dan output Sigmoid. Alur implementasinya secara ringkas:

```python
model = Sequential([
    Input(shape=(15,)),
    Embedding(input_dim=19291, output_dim=50),
    SpatialDropout1D(0.2),
    Bidirectional(LSTM(64)),
    Dense(8, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
```

Potongan kode di atas menggambarkan susunan layer dan konfigurasi model final. Nama variabel dan detail pemanggilan pada notebook dapat berbeda.

## 6.3.6 Training Process & Diagnosis Optimasi [O]

**Training Time:**

Model final dilatih menggunakan konfigurasi Exp-5 dengan maksimum 30 epoch. Proses training berhenti pada epoch ke-7 karena callback EarlyStopping. Waktu training model final adalah **64.82 detik**.

**Callbacks:**

1. **EarlyStopping**
   - `monitor='val_loss'`
   - `patience=3`
   - `mode='min'`
   - `restore_best_weights=True`

   EarlyStopping menghentikan training ketika validation loss tidak membaik selama tiga epoch dan mengembalikan bobot terbaik.

2. **ModelCheckpoint**
   - `monitor='val_loss'`
   - `save_best_only=True`
   - `mode='min'`
   - File model: `model_final.keras`

   ModelCheckpoint menyimpan model dengan validation loss terbaik.

**Training History:**

| Epoch | Training Accuracy | Validation Accuracy | Training Loss | Validation Loss |
| ----- | ----------------- | ------------------- | ------------- | --------------- |
| 1     | 0.7501            | 0.9284              | 0.5700        | 0.2257          |
| 2     | 0.9292            | 0.9503              | 0.2441        | 0.1616          |
| 3     | 0.9499            | 0.9561              | 0.1855        | 0.1497          |
| 4     | 0.9601            | 0.9589              | 0.1445        | **0.1453**      |
| 5     | 0.9662            | 0.9591              | 0.1245        | 0.1462          |
| 6     | 0.9697            | 0.9599              | 0.1135        | 0.1477          |
| 7     | 0.9724            | 0.9587              | 0.0994        | 0.1506          |

- Epoch terbaik berdasarkan validation loss: epoch ke-4.
- Validation loss terbaik: `0.1453`.
- Bobot terbaik dipulihkan dari epoch ke-4.

**Analisis Training:**

**Apakah model mengalami overfitting?**

Terdapat indikasi overfitting ringan setelah epoch ke-4. Training loss terus menurun, sedangkan validation loss mulai meningkat dari `0.1453` pada epoch ke-4 menjadi `0.1506` pada epoch ke-7. Oleh karena itu, bobot epoch ke-4 dipertahankan sebagai bobot terbaik melalui callback.

**Apakah model sudah converge?**

Training loss terus menurun selama tujuh epoch. Namun, validation loss mencapai nilai terbaik pada epoch ke-4 lalu meningkat. Hal ini menunjukkan bahwa peningkatan pembelajaran pada data training setelah epoch ke-4 tidak diikuti peningkatan performa validation.

**Apakah perlu lebih banyak epoch?**

Tidak perlu menambah epoch pada proses ini, karena EarlyStopping telah menghentikan training ketika validation loss tidak lagi membaik.

**Apakah learning rate sesuai?**

Konfigurasi learning rate `0.0001` dipilih karena menghasilkan F1-Score Hoaks validation tertinggi pada eksperimen, yaitu `0.9388`.

**Computational Resource:**

Rincian perangkat komputasi tidak dicantumkan pada ringkasan hasil notebook yang digunakan untuk menyusun bagian ini.

## 6.3.7 Model Summary

Model final yang dipilih adalah BiLSTM untuk klasifikasi dua kelas, yaitu Non-Hoaks dan Hoaks. Model menggunakan embedding 50 dimensi, BiLSTM 64 unit pada setiap arah, dense layer 8 neuron dengan aktivasi ReLU, serta output sigmoid.

**Ringkasan Arsitektur Model:**

| Layer              | Output Shape   | Parameter |
| ------------------ | -------------- | --------- |
| Input              | (None, 15)     | 0         |
| Embedding          | (None, 15, 50) | 964.550   |
| SpatialDropout1D   | (None, 15, 50) | 0         |
| Bidirectional LSTM | (None, 128)    | 58.880    |
| Dense (ReLU)       | (None, 8)      | 1.032     |
| Dropout            | (None, 8)      | 0         |
| Dense (Sigmoid)    | (None, 1)      | 9         |
| **Total**          |                | **1.024.471** |

**Evaluasi Model Final:**

| Metrik                    | Hasil  |
| ------------------------- | ------ |
| Test Loss                 | 0.1513 |
| Test Accuracy             | 0.9544 |
| Precision Hoaks           | 0.9272 |
| Recall Hoaks              | 0.9356 |
| F1-Score Hoaks            | 0.9314 |
| Macro Average F1-Score    | 0.9486 |
| Weighted Average F1-Score | 0.9544 |

**Classification Report:**

| Kelas            | Precision | Recall | F1-Score | Support |
| ---------------- | --------- | ------ | -------- | ------- |
| Non-Hoaks        | 0.9680    | 0.9637 | 0.9658   | 3.140   |
| Hoaks            | 0.9272    | 0.9356 | 0.9314   | 1.552   |
| Macro Average    | 0.9476    | 0.9496 | 0.9486   | 4.692   |
| Weighted Average | 0.9545    | 0.9544 | 0.9544   | 4.692   |

**Confusion Matrix:**

| Aktual / Prediksi | Non-Hoaks | Hoaks |
| ----------------- | --------- | ----- |
| Aktual Non-Hoaks  | 3.026     | 114   |
| Aktual Hoaks      | 100       | 1.452 |

Model memprediksi dengan benar 4.478 dari 4.692 data testing, sedangkan 214 data mengalami kesalahan klasifikasi.

**Penyimpanan Model:**

Model final disimpan dalam format Keras dengan nama file:

```text
model_final.keras
```

**Kesimpulan:**

Model BiLSTM berhasil digunakan untuk mengklasifikasikan judul berita berbahasa Indonesia ke dalam kelas Non-Hoaks dan Hoaks. Dari sembilan eksperimen, Exp-5 dipilih karena menghasilkan F1-Score Hoaks validation tertinggi, yaitu `0.9388`. Pada data testing, model memperoleh accuracy `0.9544` dan F1-Score Hoaks `0.9314`. Hasil ini menunjukkan performa yang baik pada dataset pengujian, tetapi prediksi model tetap dapat keliru sehingga tidak dapat dijadikan satu-satunya dasar untuk menetapkan kebenaran suatu berita.


. EVALUATION [P]
Evaluasi dilakukan untuk mengetahui kemampuan model dalam mengklasifikasikan judul berita berbahasa Indonesia ke dalam dua kelas, yaitu Valid/Non-Hoaks (0) dan Hoaks (1). Evaluasi menggunakan data validation untuk membantu pemilihan model dan data testing untuk mengukur performa akhir pada data yang tidak digunakan dalam proses pelatihan.

Pada laporan ini, hasil testing yang tersedia secara lengkap adalah hasil model Deep Learning BiLSTM. Hasil testing Multinomial Naive Bayes dan SVM belum tercantum pada bahan eksperimen yang tersedia. Oleh karena itu, hasil kedua model tersebut disajikan sebagai hasil validation dan tidak dianggap sebagai hasil evaluasi testing.
# 7. EVALUATION

## 7.1 Metrik Evaluasi

Proyek ini merupakan permasalahan *binary text classification*, sehingga metrik evaluasi yang digunakan adalah Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix. Metrik tambahan berupa Macro F1-Score dan Weighted F1-Score digunakan untuk memberikan gambaran performa pada kedua kelas.

Kelas positif dalam evaluasi ditetapkan sebagai Hoaks (1), sedangkan kelas negatif adalah Valid/Non-Hoaks (0).

| Metrik | Rumus/Keterangan | Tujuan Penggunaan |
|---|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Mengukur proporsi seluruh prediksi yang benar. |
| Precision Hoaks | TP / (TP + FP) | Mengukur ketepatan model ketika memprediksi suatu judul sebagai Hoaks. |
| Recall Hoaks | TP / (TP + FN) | Mengukur kemampuan model menemukan berita Hoaks yang sebenarnya. |
| F1-Score Hoaks | 2 × (Precision × Recall) / (Precision + Recall) | Menyeimbangkan Precision dan Recall pada kelas Hoaks. |
| Macro F1-Score | Rata-rata F1-Score dari kedua kelas | Menilai performa kedua kelas dengan bobot yang sama. |
| Weighted F1-Score | Rata-rata F1-Score dengan bobot jumlah sampel | Menggambarkan performa keseluruhan dengan mempertimbangkan jumlah data tiap kelas. |
| Confusion Matrix | Tabel perbandingan label aktual dan prediksi | Mengetahui jumlah prediksi benar dan jenis kesalahan klasifikasi. |

### Alasan Pemilihan Metrik

Accuracy digunakan untuk memberikan gambaran ketepatan prediksi secara keseluruhan. Namun, Accuracy saja belum cukup karena dataset memiliki distribusi kelas yang tidak seimbang, yaitu kelas Valid lebih banyak daripada kelas Hoaks. Oleh karena itu, Precision, Recall, dan F1-Score pada kelas Hoaks menjadi perhatian utama.

Precision Hoaks penting untuk mengetahui seberapa banyak judul yang diprediksi Hoaks memang termasuk kelas Hoaks. Recall Hoaks penting untuk mengetahui seberapa banyak berita Hoaks yang berhasil ditemukan oleh model. F1-Score digunakan untuk melihat keseimbangan antara Precision dan Recall.

Macro F1-Score juga digunakan karena memberikan bobot yang sama kepada kelas Valid dan Hoaks. Confusion Matrix digunakan untuk melihat jenis kesalahan prediksi secara lebih rinci. ROC-AUC tidak dicantumkan karena nilai hasil evaluasinya belum tersedia pada hasil eksperimen yang digunakan dalam laporan ini.

## 7.2 Hasil Evaluasi Model

### 7.2.1 Model 1 — Multinomial Naive Bayes

Hasil evaluasi Multinomial Naive Bayes yang tersedia pada notebook adalah hasil validation. Setelah hyperparameter tuning, model menggunakan konfigurasi `alpha=0.5` dan `fit_prior=True`.

**Hasil Validation Setelah Tuning**

| Metrik | Nilai |
|---|---:|
| Accuracy | 0.9427 |
| Precision Macro | 0.9327 |
| Recall Macro | 0.9389 |
| F1-Score Macro | 0.9357 |
| F1-Score Weighted | 0.9429 |
| Log Loss | 0.1587 |

Hasil tersebut menunjukkan bahwa model memperoleh Accuracy sebesar 0.9427 dan Macro F1-Score sebesar 0.9357 pada data validation. Nilai Log Loss setelah tuning sebesar 0.1587, lebih rendah dibandingkan hasil baseline sebelum tuning sebesar 0.1763.

**Hasil Testing**

Hasil evaluasi Multinomial Naive Bayes pada test set belum tersedia pada bahan eksperimen yang digunakan untuk menyusun laporan ini. Oleh karena itu, nilai Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix testing tidak dicantumkan agar tidak menggunakan angka perkiraan.

### 7.2.2 Model 2 — Support Vector Machine (SVM)

Hasil evaluasi SVM yang tersedia pada laporan eksperimen merupakan hasil validation. Model yang dilaporkan pada hasil tuning memperoleh Accuracy sebesar 0.9506 dan Macro F1-Score sebesar 0.9450.

**Hasil Validation**

| Metrik | Nilai |
|---|---:|
| Accuracy | 0.9506 |
| Precision Hoaks | 0.8985 |
| Recall Hoaks | 0.9587 |
| F1-Score Hoaks | 0.9276 |
| Macro F1-Score | 0.9450 |
| Weighted F1-Score | 0.9509 |

Hasil tersebut menunjukkan bahwa model memiliki Recall Hoaks sebesar 0.9587. Artinya, model berhasil mengenali sebagian besar data Hoaks pada validation set. Namun, Precision Hoaks sebesar 0.8985 menunjukkan bahwa masih terdapat judul berita valid yang diprediksi sebagai Hoaks.

**Hasil Testing**

Hasil evaluasi SVM pada test set belum tersedia pada bahan eksperimen yang digunakan dalam laporan ini. Hasil validation di atas tidak dapat dianggap sebagai hasil testing.

**Catatan Konfigurasi**

Bagian implementasi sebelumnya menyebut LinearSVC, sedangkan hasil tuning mencantumkan penggunaan kernel `rbf`. Kedua konfigurasi tersebut berbeda. LinearSVC merupakan model linear dan tidak menggunakan parameter kernel. Sebelum laporan final dikumpulkan, konfigurasi yang benar perlu disamakan dengan kode notebook yang benar-benar dijalankan.

### 7.2.3 Model 3 — Deep Learning BiLSTM

Model BiLSTM dievaluasi menggunakan test set yang dilaporkan berjumlah 4.692 sampel. Evaluasi dilakukan menggunakan model final dengan konfigurasi learning rate 0.0001, batch size 32, dan bobot terbaik yang disimpan melalui ModelCheckpoint.

**Hasil Evaluasi Testing**

| Metrik | Nilai |
|---|---:|
| Test Loss | 0.1513 |
| Accuracy | 0.9544 |
| Precision Hoaks | 0.9272 |
| Recall Hoaks | 0.9356 |
| F1-Score Hoaks | 0.9314 |
| Macro F1-Score | 0.9486 |
| Weighted F1-Score | 0.9544 |

Hasil tersebut menunjukkan bahwa model memperoleh Accuracy sebesar 0.9544. Pada kelas Hoaks, model menghasilkan Precision sebesar 0.9272, Recall sebesar 0.9356, dan F1-Score sebesar 0.9314.

**Classification Report**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Non-Hoaks (0) | 0.9680 | 0.9637 | 0.9658 | 3.140 |
| Hoaks (1) | 0.9272 | 0.9356 | 0.9314 | 1.552 |
| Macro Average | 0.9476 | 0.9496 | 0.9486 | 4.692 |
| Weighted Average | 0.9545 | 0.9544 | 0.9544 | 4.692 |

**Confusion Matrix**

| Aktual / Prediksi | Prediksi Non-Hoaks | Prediksi Hoaks |
|---|---:|---:|
| Aktual Non-Hoaks | 3.026 | 114 |
| Aktual Hoaks | 100 | 1.452 |

Berdasarkan confusion matrix, model berhasil memprediksi 3.026 berita Non-Hoaks dan 1.452 berita Hoaks dengan benar. Terdapat 114 berita Non-Hoaks yang salah diprediksi sebagai Hoaks dan 100 berita Hoaks yang salah diprediksi sebagai Non-Hoaks.

Dengan demikian, model menghasilkan 4.478 prediksi benar dari 4.692 sampel testing. Jumlah kesalahan klasifikasi adalah 214 sampel.

**Catatan Jumlah Data Testing**

Notebook Data Preparation menghasilkan 4.693 data testing, sedangkan ringkasan evaluasi BiLSTM mencatat 4.692 sampel. Perbedaan satu sampel ini perlu diperiksa dengan mencocokkan file `test_processed.csv` yang digunakan saat training dan evaluasi BiLSTM. Nilai metrik dan confusion matrix di atas mengikuti hasil evaluasi BiLSTM yang tercatat, bukan hasil penghitungan ulang.

## 7.3 Perbandingan Ketiga Model

Perbandingan berikut menggunakan hasil validation yang tersedia pada laporan eksperimen. Hasil testing ketiga model belum seluruhnya tersedia, sehingga tabel ini merupakan perbandingan sementara dan bukan perbandingan final berdasarkan test set.

| Model | Accuracy Validation | Precision Hoaks | Recall Hoaks | F1-Score Hoaks | Macro F1-Score |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes (Tuned) | 0.9427 | Belum dilaporkan setelah tuning | Belum dilaporkan setelah tuning | Belum dilaporkan setelah tuning | 0.9357 |
| SVM (Hasil Tuning) | 0.9506 | 0.8985 | 0.9587 | 0.9276 | 0.9450 |
| BiLSTM (Exp-5) | 0.9589 | 0.9233 | 0.9549 | 0.9388 | Belum dilaporkan untuk eksperimen ini |

### Analisis Perbandingan

1. **Multinomial Naive Bayes** menghasilkan Accuracy validation sebesar 0.9427 dan Macro F1-Score sebesar 0.9357. Model ini digunakan sebagai baseline karena sederhana dan memiliki waktu training baseline yang relatif singkat. Setelah tuning, peningkatan F1 Macro validation hanya sebesar 0.0001 dibandingkan baseline awal.

2. **SVM** menghasilkan Accuracy validation sebesar 0.9506 dan Macro F1-Score sebesar 0.9450. Recall kelas Hoaks sebesar 0.9587 menjadi nilai yang menonjol, meskipun Precision Hoaks masih sebesar 0.8985.

3. **BiLSTM** pada eksperimen Exp-5 menghasilkan Accuracy validation sebesar 0.9589 dan F1-Score Hoaks sebesar 0.9388. Nilai tersebut merupakan nilai terbaik untuk F1-Score Hoaks di antara sembilan eksperimen BiLSTM.

Berdasarkan metrik validation yang tersedia, BiLSTM Exp-5 memperoleh Accuracy tertinggi dibandingkan angka validation MNB dan SVM yang tercatat. BiLSTM juga menghasilkan F1-Score Hoaks sebesar 0.9388, lebih tinggi daripada F1-Score Hoaks SVM sebesar 0.9276.

Namun, Macro F1-Score validation BiLSTM pada eksperimen tersebut belum tersedia, sehingga perbandingan Macro F1 ketiga model belum dapat dilakukan secara lengkap.

### Perbandingan Waktu Komputasi

| Model / Proses | Waktu yang Tercatat | Keterangan |
|---|---:|---|
| Multinomial Naive Bayes | 0.0077 detik | Waktu training baseline yang tercatat; bukan waktu Grid Search. |
| Tuning Multinomial Naive Bayes | 87.83 detik | Waktu Grid Search 5-Fold. |
| SVM | Belum tersedia | Waktu training dan inference tidak tercantum pada hasil yang tersedia. |
| BiLSTM Final | 64.82 detik | Waktu training model final. |
| Eksperimen BiLSTM Exp-5 | 89.15 detik | Waktu eksperimen pada tabel optimasi. |

Waktu dari proses yang berbeda tidak sepenuhnya setara. Sebagai contoh, waktu Grid Search mencakup proses fitting berulang, sedangkan waktu training final hanya mencakup pelatihan model. Oleh karena itu, waktu tersebut tidak digunakan sebagai satu-satunya dasar untuk menentukan model terbaik.

**Kesimpulan Sementara Perbandingan**

BiLSTM menunjukkan hasil validation yang paling tinggi pada Accuracy dan F1-Score Hoaks di antara metrik yang tersedia. Namun, penetapan model terbaik secara final masih memerlukan evaluasi MNB dan SVM pada test set yang sama, serta pemeriksaan kesamaan data testing dan konfigurasi SVM.

## 7.4 Analisis Hasil

### 1. Model dengan Hasil Validation Terbaik

Berdasarkan hasil validation yang tersedia, BiLSTM pada eksperimen Exp-5 memperoleh Accuracy sebesar 0.9589 dan F1-Score Hoaks sebesar 0.9388. Hasil ini menunjukkan performa validation yang baik untuk mengenali judul berita Hoaks.

Meskipun demikian, model terbaik secara keseluruhan belum dapat ditetapkan secara mutlak karena hasil test set untuk Multinomial Naive Bayes dan SVM belum tersedia. Perbandingan akhir perlu dilakukan dengan menguji ketiga model pada test set yang sama.

### 2. Perbandingan dengan Baseline

Multinomial Naive Bayes memberikan hasil awal sebagai model pembanding dengan F1 Macro validation sebesar 0.9356 sebelum tuning. Setelah tuning, F1 Macro validation meningkat menjadi 0.9357. Peningkatan tersebut sangat kecil, yaitu 0.0001.

SVM memperoleh Macro F1 validation sebesar 0.9450, sedangkan BiLSTM Exp-5 memperoleh F1-Score Hoaks sebesar 0.9388. Karena metrik yang dilaporkan tidak seluruhnya sama, perbandingan ini perlu dibaca sesuai jenis metriknya dan tidak dijadikan peringkat mutlak.

### 3. Trade-off Performa, Kompleksitas, dan Waktu Training

Multinomial Naive Bayes memiliki struktur yang sederhana dan waktu training baseline yang singkat. Model ini sesuai digunakan sebagai baseline, tetapi pendekatan probabilistiknya memiliki asumsi independensi fitur.

SVM dapat menghasilkan batas pemisah yang baik pada representasi TF-IDF dan memperoleh Macro F1 validation sebesar 0.9450. Namun, pengaturan regularisasi perlu diperhatikan. Pada pengujian nilai C, konfigurasi C=10 menghasilkan performa validation lebih tinggi, tetapi juga menunjukkan selisih yang besar antara training dan validation.

BiLSTM dapat mempelajari urutan kata melalui arsitektur recurrent dan pemrosesan dua arah. Model ini memiliki jumlah parameter sebanyak 1.024.471 dan membutuhkan proses training yang lebih kompleks dibandingkan baseline Naive Bayes. Penggunaan EarlyStopping dan ModelCheckpoint membantu menghentikan training ketika validation loss tidak lagi membaik serta mempertahankan bobot terbaik.

### 4. Error Analysis

Berdasarkan confusion matrix BiLSTM pada test set, terdapat dua jenis kesalahan klasifikasi:

| Jenis Kesalahan | Jumlah | Penjelasan |
|---|---:|---|
| False Positive | 114 | Berita Non-Hoaks diprediksi sebagai Hoaks. |
| False Negative | 100 | Berita Hoaks diprediksi sebagai Non-Hoaks. |
| Total Kesalahan | 214 | Seluruh prediksi yang tidak sesuai label aktual. |

False Positive dapat menyebabkan berita valid dianggap sebagai Hoaks. Sementara itu, False Negative dapat menyebabkan berita Hoaks dianggap sebagai berita valid. Kedua jenis kesalahan tersebut perlu diperhatikan karena keluaran model digunakan sebagai alat bantu penyaringan awal informasi.

Kesalahan klasifikasi dapat dipengaruhi oleh kemiripan kosakata, judul yang singkat, konteks yang tidak lengkap pada judul, variasi gaya penulisan, serta kemungkinan ketidaksesuaian label dataset. Karena model hanya menggunakan judul, informasi dari isi artikel dan konteks sumber berita tidak dipertimbangkan secara langsung.

### 5. Overfitting, Underfitting, dan Generalization Gap

**Multinomial Naive Bayes**

Setelah tuning, F1 Macro training sebesar 0.9678 dan F1 Macro validation sebesar 0.9357, sehingga generalization gap sebesar 0.0321. Nilai ini menunjukkan adanya perbedaan performa training dan validation, tetapi belum melewati ambang pemeriksaan awal 0.05 yang digunakan pada eksperimen.

**SVM**

Pada pengujian regularisasi, konfigurasi C=10 memperoleh Train F1 sebesar 0.9999 dan Validation F1 sebesar 0.9276. Selisih tersebut menunjukkan indikasi overfitting karena model memiliki performa hampir sempurna pada data training, tetapi lebih rendah pada data validation.

**BiLSTM**

Training loss terus menurun selama tujuh epoch. Validation loss mencapai nilai terbaik sebesar 0.1453 pada epoch ke-4, kemudian meningkat sampai 0.1506 pada epoch ke-7. Kondisi tersebut menunjukkan indikasi overfitting ringan setelah epoch ke-4. EarlyStopping dan ModelCheckpoint digunakan untuk mempertahankan bobot terbaik berdasarkan validation loss.

### 6. Kesesuaian Inductive Bias

Multinomial Naive Bayes menggunakan asumsi bahwa fitur kata bersifat independen secara kondisional terhadap kelas. Asumsi tersebut membuat model sederhana dan cepat, tetapi tidak secara langsung menangkap konteks maupun urutan kata.

SVM berfokus pada pembentukan batas pemisah antar kelas. Pendekatan ini sesuai untuk representasi TF-IDF yang memiliki banyak fitur, tetapi performanya bergantung pada konfigurasi regularisasi dan jenis kernel.

BiLSTM memiliki inductive bias yang sesuai untuk data sekuensial karena memproses urutan token dan hubungan konteks dari dua arah. Hasil eksperimen menunjukkan performa yang baik, tetapi belum dapat disimpulkan bahwa BiLSTM memahami kebenaran berita secara menyeluruh karena input hanya berupa judul dan dataset memiliki potensi source bias.

### 7. Keterbatasan Evaluasi

Beberapa keterbatasan yang perlu diperhatikan adalah:

1. Hasil testing MNB dan SVM belum tersedia sehingga perbandingan final ketiga model belum lengkap.
2. Jumlah test set pada notebook Data Preparation adalah 4.693, sedangkan hasil evaluasi BiLSTM mencatat 4.692 sampel.
3. Dataset memiliki keterkaitan yang kuat antara sumber berita dan label. Semua berita valid berasal dari CNN Indonesia, Kompas, dan Tempo, sedangkan berita Hoaks berasal dari TurnBackHoax.
4. Model hanya menggunakan judul berita, sehingga tidak membaca isi artikel, bukti pendukung, maupun konteks informasi secara lengkap.
5. Label dataset belum dapat dianggap sempurna dan tetap memiliki potensi kesalahan atau ketidaksesuaian.

Dengan keterbatasan tersebut, hasil evaluasi hanya menunjukkan kemampuan model pada dataset yang digunakan. Hasil ini belum cukup untuk menyatakan bahwa model dapat memverifikasi kebenaran seluruh berita dari berbagai sumber.

## 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Hasil evaluasi digunakan sebagai dasar untuk menentukan perbaikan pada tahap Learning Problem, Model Design, dan Optimization.

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak / Status |
|---|---|---|---|
| Distribusi kelas tidak seimbang, yaitu Valid lebih banyak daripada Hoaks. | [L] Data | Melakukan undersampling pada data training. | Jumlah training berubah dari 21.897 menjadi 14.478 dengan masing-masing kelas berjumlah 7.239. Dampak khusus terhadap kenaikan metrik belum diuji secara terpisah. |
| Ditemukan penanda kategori pada awal judul yang dapat menjadi petunjuk label. | [L] Data Preparation | Menghapus penanda kategori menggunakan Regex dan melakukan lowercasing sebelum pemodelan. | Mengurangi petunjuk eksplisit dari penanda kategori. Pengaruh kuantitatifnya belum diukur melalui eksperimen ablation. |
| BiLSTM menunjukkan validation loss terbaik pada epoch ke-4 dan meningkat setelahnya. | [O] Optimization | Menggunakan EarlyStopping dan ModelCheckpoint dengan monitor `val_loss`. | Bobot terbaik dari epoch ke-4 dipertahankan dengan validation loss 0.1453. |
| Learning rate memengaruhi performa BiLSTM. | [O] Optimization | Membandingkan sembilan kombinasi learning rate, batch size, dropout, dan unit BiLSTM. | Exp-5 dipilih dengan learning rate 0.0001, Accuracy validation 0.9589, dan F1-Score Hoaks 0.9388. |
| Terdapat keterkaitan kuat antara sumber berita dan label. | [L] Data | Merencanakan pengumpulan data dengan sumber yang lebih beragam pada setiap kelas dan evaluasi berdasarkan pemisahan sumber. | Belum diuji pada eksperimen saat ini; perlu dilakukan pada pengembangan berikutnya. |

### Kesimpulan Iterasi

Iterasi yang telah dilakukan terutama berfokus pada penanganan ketidakseimbangan kelas dan optimasi BiLSTM. Sementara itu, perbaikan terkait source bias memerlukan penambahan dataset dan pengujian lanjutan.

---

# 8. CONCLUSION

## 8.1 Kesimpulan Utama

Proyek ini mengembangkan pendekatan klasifikasi judul berita berbahasa Indonesia ke dalam dua kategori, yaitu Valid/Non-Hoaks (0) dan Hoaks (1), menggunakan pendekatan Machine Learning dan Deep Learning.

Dataset awal terdiri dari 31.353 baris yang berasal dari empat sumber, yaitu CNN Indonesia, Kompas, Tempo, dan TurnBackHoax. Setelah penanganan missing values dan penghapusan duplikat, jumlah data menjadi 31.282 baris. Fitur yang digunakan untuk pemodelan adalah judul berita (`Title`), sedangkan target klasifikasi adalah `hoax`.

Data dibagi menjadi training, validation, dan testing dengan perbandingan 70:15:15. Pada data training diterapkan undersampling sehingga jumlah data menjadi 14.478 dengan distribusi seimbang, yaitu 7.239 data Valid dan 7.239 data Hoaks.

Tiga pendekatan model yang dibahas dalam proyek ini adalah Multinomial Naive Bayes sebagai baseline, Support Vector Machine sebagai model Machine Learning lanjutan, dan BiLSTM sebagai model Deep Learning.

Hasil validation yang tersedia menunjukkan bahwa Multinomial Naive Bayes memperoleh Accuracy 0.9427 setelah tuning, SVM memperoleh Accuracy 0.9506, dan BiLSTM Exp-5 memperoleh Accuracy 0.9589 serta F1-Score Hoaks 0.9388.

Pada evaluasi testing BiLSTM, model memperoleh Accuracy 0.9544, Precision Hoaks 0.9272, Recall Hoaks 0.9356, dan F1-Score Hoaks 0.9314. Model berhasil mengklasifikasikan 4.478 dari 4.692 data testing dengan benar.

Berdasarkan hasil tersebut, BiLSTM menunjukkan performa yang baik pada dataset pengujian yang digunakan. Namun, model belum dapat dinyatakan sebagai model terbaik secara final dibandingkan MNB dan SVM karena hasil testing kedua model tersebut belum tersedia.

Model dengan hasil validation paling menjanjikan berdasarkan angka yang tersedia adalah BiLSTM pada eksperimen Exp-5. Penetapan model terbaik secara final tetap memerlukan evaluasi ketiga model menggunakan test set yang sama dan konfigurasi eksperimen yang telah diverifikasi.

## 8.2 Key Insights

### Insight dari Data

1. Dataset terdiri dari 31.353 judul berita awal dan menjadi 31.282 data setelah proses cleaning.
2. Distribusi label tidak seimbang. Kelas Valid berjumlah 20.940 data (66,94%), sedangkan kelas Hoaks berjumlah 10.342 data (33,06%).
3. Seluruh data Valid berasal dari CNN Indonesia, Kompas, dan Tempo, sedangkan seluruh data Hoaks berasal dari TurnBackHoax. Kondisi ini menimbulkan potensi source bias yang perlu diperhatikan.
4. Penghapusan penanda kategori dan pemeriksaan duplikat diperlukan agar model tidak terlalu mengandalkan petunjuk eksplisit pada judul.

### Insight dari Modeling

1. Multinomial Naive Bayes dapat digunakan sebagai baseline yang sederhana dan cepat untuk klasifikasi teks berbasis TF-IDF.
2. SVM memperoleh Macro F1 validation sebesar 0.9450, tetapi pengujian regularisasi menunjukkan indikasi overfitting pada konfigurasi C=10.
3. BiLSTM mampu memanfaatkan urutan kata dan memperoleh Accuracy testing 0.9544 serta F1-Score Hoaks 0.9314.
4. Penggunaan EarlyStopping dan ModelCheckpoint membantu mempertahankan bobot BiLSTM dengan validation loss terbaik pada epoch ke-4.
5. Performa model yang tinggi pada dataset belum menjamin kemampuan memverifikasi kebenaran berita dari sumber yang berbeda, terutama karena adanya potensi source bias dan keterbatasan input berupa judul saja.

## 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|---|---|---|
| L – Learning Problem | Menetapkan klasifikasi biner judul berita dengan target Valid (0) dan Hoaks (1), serta memilih SDG 16 Target 16.10. | Rumusan target, kualitas label, dan keragaman sumber data sangat memengaruhi hasil pembelajaran. |
| M – Model Design | Menggunakan Multinomial Naive Bayes, SVM, dan BiLSTM dengan karakteristik berbeda. | Model baseline membantu memberi pembanding, sedangkan model lanjutan perlu disesuaikan dengan karakteristik data teks. |
| O – Optimization | Menerapkan undersampling pada data training, tuning parameter, serta EarlyStopping pada BiLSTM. | Optimasi harus dilakukan dengan data training dan validation tanpa menggunakan test set untuk memilih konfigurasi. |
| P – Predict & Evaluate | Menggunakan Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix. | Evaluasi tidak cukup hanya menggunakan Accuracy. Kesalahan klasifikasi dan potensi bias dataset juga harus dianalisis. |

## 8.4 Kontribusi Proyek

### Manfaat Praktis

Proyek ini menghasilkan model klasifikasi awal yang dapat membantu melakukan penyaringan judul berita berbahasa Indonesia berdasarkan pola yang dipelajari dari dataset. Model dapat menjadi salah satu alat bantu untuk meningkatkan kewaspadaan pengguna ketika menerima informasi digital.

Model tidak dimaksudkan sebagai alat penentu kebenaran berita secara otomatis. Pengguna tetap perlu membaca isi berita, memeriksa sumber, membandingkan informasi dengan sumber terpercaya, dan melakukan verifikasi lebih lanjut.

### Kontribusi terhadap SDGs

Proyek ini berkaitan dengan SDG 16, khususnya Target 16.10, yaitu menjamin akses publik terhadap informasi serta melindungi kebebasan fundamental.

Kontribusi proyek berada pada pengembangan prototipe klasifikasi awal yang dapat membantu pengguna mengenali judul yang memiliki pola terkait berita Hoaks.

Kontribusi tersebut masih bersifat terbatas karena model hanya menggunakan judul berita dan dataset memiliki potensi source bias. Oleh karena itu, proyek belum dapat diklaim menyelesaikan masalah penyebaran hoaks atau menjamin akses publik terhadap informasi yang benar.

### Pembelajaran yang Didapat

Melalui proyek ini, mahasiswa mempelajari proses Machine Learning Lifecycle mulai dari perumusan masalah, pemahaman data, preprocessing teks, pembagian data, penyeimbangan kelas, perancangan model, optimasi hyperparameter, hingga evaluasi.

Proyek ini juga menunjukkan pentingnya pemeriksaan kualitas label, pencegahan data leakage, penggunaan metrik yang sesuai, serta analisis keterbatasan dataset sebelum menarik kesimpulan.

---

# 9. FUTURE WORK

Pengembangan selanjutnya diperlukan untuk meningkatkan kualitas data, kemampuan generalisasi model, serta kesiapan sistem apabila akan digunakan oleh pengguna.

Beberapa rencana pengembangan selanjutnya meliputi:

- [ ] **Penambahan Dataset:** Mengumpulkan lebih banyak data berita dari berbagai sumber agar distribusi sumber pada kelas Valid dan Hoaks lebih beragam.
- [ ] **Pengurangan Source Bias:** Melakukan pengujian dengan pemisahan data berdasarkan sumber berita untuk mengetahui kemampuan generalisasi model terhadap sumber yang belum pernah dipelajari.
- [ ] **Penggunaan Isi Berita:** Mengembangkan model yang tidak hanya menggunakan judul, tetapi juga mempertimbangkan isi artikel untuk memperoleh konteks yang lebih lengkap.
- [ ] **Eksperimen Model:** Mencoba pendekatan NLP lainnya, seperti IndoBERT, untuk membandingkan performanya dengan model yang telah digunakan.
- [ ] **Peningkatan Evaluasi:** Melengkapi pengujian seluruh model pada test set yang sama dan melakukan analisis kesalahan secara lebih mendalam.
- [ ] **Pengembangan Aplikasi:** Mengembangkan sistem klasifikasi berita hoaks berbasis web agar model dapat digunakan sebagai alat bantu penyaringan informasi.

Pengembangan tersebut diharapkan dapat meningkatkan kemampuan model dalam mengenali pola berita hoaks sekaligus mengurangi ketergantungan terhadap karakteristik sumber data tertentu.

## 9. FUTURE WORK

Pengembangan selanjutnya diperlukan untuk meningkatkan kualitas data, kemampuan generalisasi model, serta kesiapan sistem apabila akan digunakan oleh pengguna.

### 9.1 Data

- [ ] Mengumpulkan lebih banyak data dari sumber yang beragam.
- [ ] Menambah variasi judul berita Valid dan Hoaks dari setiap sumber agar label tidak hanya berkaitan dengan satu penerbit.
- [ ] Melakukan pemeriksaan label dan validasi manual terhadap sampel data, terutama data dengan penanda kategori yang tidak selaras dengan label.
- [ ] Melakukan pengujian berdasarkan pemisahan sumber berita (*source-based split*) untuk menguji kemampuan generalisasi model.
- [ ] Menggunakan isi artikel selain judul sebagai fitur tambahan setelah kualitas dan kelengkapan teks diperiksa.

### 9.2 Model

- [ ] Menyelesaikan evaluasi test set untuk Multinomial Naive Bayes dan SVM.
- [ ] Memverifikasi konfigurasi SVM yang benar, terutama perbedaan `LinearSVC` dan `SVC(kernel='rbf')`.
- [ ] Melakukan tuning hyperparameter secara lebih luas dengan skema validasi yang konsisten.
- [ ] Mencoba model Transformer bahasa Indonesia, misalnya IndoBERT, sebagai eksperimen lanjutan.
- [ ] Melakukan analisis ablation untuk mengukur pengaruh stopword removal, stemming, balancing, dan penghapusan penanda kategori.
- [ ] Menguji model dengan data dari sumber berita yang tidak digunakan pada proses training.

### 9.3 Deployment

- [ ] Membuat API menggunakan Flask atau FastAPI.
- [ ] Membuat antarmuka web sederhana menggunakan Streamlit atau Gradio.
- [ ] Menambahkan penjelasan bahwa prediksi model merupakan indikasi awal, bukan keputusan verifikasi fakta.
- [ ] Melakukan pengujian penggunaan dan evaluasi hasil prediksi sebelum sistem dipublikasikan.

### 9.4 Optimization

- [ ] Mengukur waktu inference dan kebutuhan memori setiap model secara konsisten.
- [ ] Mempelajari model compression seperti quantization apabila dibutuhkan untuk deployment.
- [ ] Mengoptimalkan preprocessing dan proses prediksi agar lebih efisien.

---

# 10. REPRODUCIBILITY (WAJIB)

Reproducibility bertujuan agar proses eksperimen dapat dijalankan kembali oleh anggota kelompok atau pihak lain dengan tahapan dan konfigurasi yang terdokumentasi.

## 10.1 GitHub Repository

**Link Repository:**

[https://github.com/suqyarohmatin/indonesian-hoax-news-classification](https://github.com/suqyarohmatin/indonesian-hoax-news-classification)

Repository proyek digunakan untuk menyimpan notebook, kode pemrosesan data, dokumentasi, dan hasil eksperimen.

### Komponen Repository

Tanda centang hanya diberikan pada komponen yang keberadaannya didukung oleh file atau informasi yang tersedia. Komponen lain dibiarkan belum dicentang sampai dipastikan sudah diunggah ke repository GitHub.

- [x] Notebook Data Preparation (`02_Data_Preparation.ipynb`).
- [ ] Notebook eksperimen Multinomial Naive Bayes dan hasil tuning.
- [ ] Notebook eksperimen SVM dan hasil tuning.
- [ ] Notebook eksperimen BiLSTM dan evaluasi.
- [ ] File `requirements.txt` yang berisi versi library aktual.
- [ ] `README.md` berisi penjelasan proyek dan cara menjalankan notebook.
- [ ] Folder dokumentasi visualisasi dan hasil eksperimen.
- [ ] File `.gitignore` untuk mengecualikan file sementara, environment, dan dataset besar yang tidak perlu diunggah.

### Rekomendasi Struktur Folder Repository

```text
indonesian-hoax-news-classification/
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb
│   ├── 02_Data_Preparation.ipynb
│   ├── 03_model_baseline_mnb.ipynb
│   ├── 04_model_svm.ipynb
│   ├── 05_model_bilstm.ipynb
│   └── 06_evaluation_comparison.ipynb
│
├── models/
│   └── README.md
│
├── Docs/
│   └── images/
│       ├── eda-distribusi-label.png
│       ├── eda-panjang-judul.png
│       └── eda-sumber-label.png
│
├── results/
│   ├── metrics/
│   └── figures/
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Catatan:** Struktur di atas merupakan rekomendasi penataan repository. Nama dan lokasi file perlu disesuaikan dengan file yang benar-benar tersedia di GitHub.

## 10.2 Environment & Dependencies

Bahasa pemrograman yang digunakan adalah **Python**.

Library utama yang digunakan atau disebut dalam notebook proyek:

| Library | Kegunaan |
|---|---|
| Pandas | Membaca, menggabungkan, dan mengolah dataset. |
| NumPy | Operasi numerik. |
| Scikit-learn | Data splitting, TF-IDF, model Machine Learning, tuning, dan evaluasi. |
| Matplotlib | Visualisasi data dan hasil eksperimen. |
| TensorFlow / Keras | Pembuatan dan pelatihan model BiLSTM. |
| Sastrawi | Stopword removal dan stemming bahasa Indonesia. |
| Joblib | Penyimpanan model atau pipeline Machine Learning. |
| OpenPyXL | Membaca file Excel melalui Pandas. |

Versi Python dan versi library yang tepat harus dicatat dari environment yang benar-benar digunakan. Jangan menggunakan nomor versi perkiraan.

Untuk membuat daftar dependency berdasarkan environment aktif, jalankan perintah berikut:

```bash
python --version
pip freeze > requirements.txt
```

File `requirements.txt` yang dihasilkan perlu diperiksa agar hanya memuat dependency yang relevan dengan proyek.

## 10.3 Reproducibility Checklist

- [x] `random_state=42` digunakan pada pembagian data dan proses undersampling.
- [x] Data dibagi menjadi training, validation, dan testing.
- [x] Undersampling hanya diterapkan pada data training.
- [x] TF-IDF pada eksperimen Machine Learning perlu di-fit pada data training, kemudian digunakan untuk transformasi validation dan testing.
- [x] Tokenizer BiLSTM di-fit hanya menggunakan data training.
- [x] Validation dan testing tidak digunakan untuk membentuk vocabulary tokenizer.
- [x] Hasil preprocessing diekspor ke file CSV.
- [ ] Versi Python dan seluruh library dicatat dalam `requirements.txt`.
- [ ] Seluruh notebook dijalankan ulang dari awal hingga akhir untuk memastikan hasil dapat direproduksi.
- [ ] Test set MNB dan SVM dievaluasi menggunakan file testing yang sama dengan eksperimen pembanding.
- [ ] Perbedaan jumlah data testing 4.693 dan 4.692 diperiksa dan didokumentasikan.
- [ ] Konfigurasi SVM disamakan antara penjelasan laporan dan kode notebook.

---

# 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan proyek dipetakan mengikuti Machine Learning Lifecycle L → M → O → P. Tabel berikut menunjukkan pembagian aktivitas dan hasil yang perlu diselesaikan selama enam minggu.

Status pada kolom terakhir menggambarkan kondisi berdasarkan hasil dan dokumen yang tersedia saat laporan disusun.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint | Status Berdasarkan Dokumen |
|---|---|---|---|---|
| 1 | L – Learning Problem | Menentukan ide proyek yang berkaitan dengan SDG, memilih dataset, mencari referensi, dan merumuskan target, objective, serta data. | Formulir ide dan proposal singkat. Checkpoint 1. | Tersedia: judul proyek, SDG 16 Target 16.10, dataset, dan rumusan masalah. |
| 2 | L – Data | Memahami dataset, melakukan EDA, cleaning, feature engineering, splitting, balancing, serta preprocessing teks. | Notebook Data Preparation dan repository GitHub. | Tersedia: notebook `02_Data_Preparation.ipynb` dan hasil preprocessing. |
| 3 | M – Model Design | Merancang dan menguji baseline Multinomial Naive Bayes serta model SVM. Menjelaskan hypothesis space dan inductive bias. | Hasil baseline dan advanced model pada validation set. Checkpoint 2. | Tersedia: hasil validation MNB dan SVM; hasil testing perlu dilengkapi. |
| 4 | M → O | Melakukan tuning model Machine Learning serta merancang dan menjalankan model Deep Learning. | Model Deep Learning berjalan dari preprocessing sampai training. | Tersedia: eksperimen BiLSTM dan konfigurasi model final. |
| 5 | O – Optimization | Membandingkan learning rate, batch size, dropout, dan jumlah unit BiLSTM. Menganalisis training history dan overfitting. | Tabel eksperimen dan model final. Checkpoint 3. | Tersedia: sembilan eksperimen BiLSTM, EarlyStopping, dan ModelCheckpoint. |
| 6 | P – Predict & Evaluate | Mengevaluasi test set, membandingkan tiga model, melakukan error analysis, menyusun kesimpulan, dan finalisasi repository. | Laporan akhir, repository GitHub, video pembahasan, dan presentasi. | Sebagian selesai: evaluasi testing BiLSTM tersedia; testing MNB/SVM, verifikasi jumlah data, dan video masih perlu dilengkapi. |

**Catatan:** Timeline ini merupakan pemetaan aktivitas enam minggu berdasarkan kerangka tugas. Tanggal pelaksanaan dan bukti pengumpulan setiap checkpoint perlu disesuaikan dengan kegiatan kelompok yang sebenarnya.

---

# 12. RUBRIK PENILAIAN (USULAN)

Tabel berikut merupakan rubrik penilaian yang tercantum pada kerangka tugas. Bobot penilaian akhir mengikuti keputusan dosen pengampu.

| Komponen | Tahap | Bobot |
|---|---|---:|
| Orisinalitas ide mahasiswa dan keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang, dan referensi | L | 10% |
| Data understanding dan data preparation tanpa data leakage | L | 10% |
| Model design: baseline dan advanced serta justifikasi hypothesis space/inductive bias | M | 15% |
| Model Deep Learning: arsitektur, training minimal 10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, dan perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan tiga model, error analysis, dan iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, dan struktur folder | – | 5% |
| Video pembahasan dan kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

**Catatan:** Bobot tersebut merupakan usulan pada template tugas dan bukan nilai yang telah diberikan kepada kelompok.

---

# LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

## SDG yang Dipilih dalam Proyek

**SDG 16 – Perdamaian, Keadilan, dan Kelembagaan yang Tangguh (Peace, Justice, and Strong Institutions).**

Target yang relevan: **Target 16.10**, yaitu menjamin akses publik terhadap informasi serta melindungi kebebasan fundamental.

Proyek klasifikasi judul berita Hoaks dipilih karena penyebaran informasi yang salah dapat mengganggu kualitas informasi yang diterima masyarakat. Model yang dikembangkan diharapkan dapat menjadi alat bantu penyaringan awal, bukan pengganti proses pemeriksaan fakta.

**Referensi resmi SDGs:**

[Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

### Daftar 17 Tujuan Pembangunan Berkelanjutan

| SDG | Nama (Indonesia) | Contoh Arah Ide Machine Learning |
|---|---|---|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi. |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman atau prediksi hasil panen. |
| 3 | Kehidupan Sehat dan Sejahtera | Prediksi risiko penyakit dari data klinis. |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi atau analisis ulasan pembelajaran. |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks. |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan atau kualitas air minum. |
| 7 | Energi Bersih dan Terjangkau | Prediksi konsumsi atau produksi energi. |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran. |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan atau predictive maintenance. |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat atau analisis akses layanan publik. |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara atau kepadatan lalu lintas. |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah atau prediksi limbah makanan. |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan atau deteksi titik api. |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan atau deteksi sampah laut. |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna atau deteksi deforestasi. |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks atau berita palsu dan deteksi fraud. |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi atau analisis data terbuka pemerintah. |

---

# LAMPIRAN B. FORMULIR PENGAJUAN IDE

| Komponen | Isian Mahasiswa |
|---|---|
| Nama / NIM | 1. Rayyan Afif / 244311025; 2. Suqya Rohmatin / 244311028 |
| Judul ide | Klasifikasi Judul Berita Hoaks Berbahasa Indonesia Menggunakan Machine Learning dan Deep Learning. |
| SDG dan target yang dipilih | SDG 16: Perdamaian, Keadilan, dan Kelembagaan yang Tangguh; Target 16.10 tentang akses publik terhadap informasi. |
| Masalah nyata yang diangkat | Penyebaran berita hoaks melalui media digital dapat menyebabkan kesalahpahaman dan membuat masyarakat menerima informasi yang belum terverifikasi. Verifikasi manual membutuhkan waktu sehingga diperlukan alat bantu penyaringan awal. |
| Tugas ML (Target dan jenis tugas) | Supervised Learning – Binary Text Classification. Target: label berita Valid/Non-Hoaks (0) atau Hoaks (1), berdasarkan judul berita. |
| Objective dan metrik utama | Mengembangkan model yang dapat mengklasifikasikan judul berita. Metrik utama: Accuracy, Precision, Recall, F1-Score, Macro F1-Score, dan Confusion Matrix, dengan perhatian khusus pada kelas Hoaks. |
| Dataset (sumber, URL, ukuran, jenis data) | Indonesian Fact and Hoax Political News dari Kaggle: [Dataset Kaggle](https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news). Dataset awal berjumlah 31.353 baris dan 13 kolom hasil gabungan empat sumber. Setelah cleaning menjadi 31.282 baris. Data berupa teks judul berita dan metadata; fitur pemodelan adalah `Title`, target `hoax`. |
| Rencana tiga model (baseline / advanced / deep learning) | 1. Multinomial Naive Bayes sebagai baseline. 2. Support Vector Machine (SVM) sebagai advanced Machine Learning. 3. Bidirectional LSTM (BiLSTM) sebagai Deep Learning. |
| Risiko dan pertimbangan etika | Potensi source bias karena sumber berita valid dan hoaks berbeda. Terdapat risiko False Positive dan False Negative. Prediksi tidak boleh dianggap sebagai keputusan final mengenai kebenaran berita. Pemeriksaan sumber dan verifikasi manual tetap diperlukan. |
| Referensi awal | Jocelynne, C., Wijayakusuma, I. L., & Harini, L. P. I. (2025). Detection of Political Hoax News Using Fine-Tuning IndoBERT. Journal of Applied Informatics and Computing, 9(2), 354–360. https://doi.org/10.30871/jaic.v9i2.8989; Rachmawati, O. C. R., & Darmawan, Z. M. E. (2024). The Comparison of Deep Learning Models for Indonesian Political Hoax News Detection. CommIT Journal, 18(2), 123–135. https://doi.org/10.21512/commit.v18i2.10929 |

### Pemeriksaan Kelengkapan Ide Kelompok

Tanda centang berikut didasarkan pada informasi yang sudah tercantum dalam laporan. Ini menunjukkan kelengkapan isi pengajuan ide, bukan persetujuan resmi dari dosen.

- [x] Ide berasal dari mahasiswa dan telah dirumuskan sebagai proyek kelompok.
- [x] Selaras dengan SDG 16 dan Target 16.10.
- [x] Dapat dirumuskan sebagai masalah Machine Learning dengan target yang jelas.
- [x] Dataset tersedia dan memiliki label untuk supervised learning.
- [x] Rencana model mencakup baseline, advanced Machine Learning, dan Deep Learning.

---

# DAFTAR PUSTAKA

1. Jocelynne, C., Wijayakusuma, I. L., & Harini, L. P. I. (2025). Detection of Political Hoax News Using Fine-Tuning IndoBERT. *Journal of Applied Informatics and Computing, 9*(2), 354–360. https://doi.org/10.30871/jaic.v9i2.8989

2. Kaggle. (n.d.). *Indonesian Fact and Hoax Political News*. https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news

3. Rachmawati, O. C. R., & Darmawan, Z. M. E. (2024). The Comparison of Deep Learning Models for Indonesian Political Hoax News Detection. *CommIT Journal, 18*(2), 123–135. https://doi.org/10.21512/commit.v18i2.10929

4. United Nations. (2015). *Transforming our world: The 2030 Agenda for Sustainable Development*. https://sdgs.un.org/2030agenda
