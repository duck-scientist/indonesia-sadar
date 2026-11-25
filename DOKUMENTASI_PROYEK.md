# Dokumentasi Proyek: Analisis Sosial Media & Key Opinion Leader (KOL) Detection

Dokumentasi ini merangkum seluruh alur kerja, solusi teknis kendala scraping, pemrosesan Social Network Analysis (SNA), deteksi KOL, serta panduan Gephi dan rekomendasi integrasi Machine Learning.

---

## 1. Ringkasan & Alur Kerja Proyek (Pipeline Linear 1-to-1)

```
[01_scrape_playwright.py] (Pendekatan Sensus: 1 Nov -> 20 Okt)
         │
         ▼ Menghasilkan: raw_tweets.csv
         │ (author_username, text, created_at, is_retweet, in_reply_to_username, retweet_count, likes_count)
         │
         ├─────────────────────────────────────────────────┐
         ▼                                                 ▼
[02_gephi_process.py]                             [03_kol_detection.py]
  ├── nodes.csv                                     ├── kol_analysis_result.xlsx
  ├── edges.csv (Source, Target, Type, Weight)      │   (SNA Centrality + Total Likes & RT)
  └── deliverable_sna.xlsx                          └── top_kol_chart.png
           │
           ▼
[Aplikasi Gephi] (Visualisasi Graf Jaringan)
```

---

## 2. Keselarasan Fitur Data (Linearitas 100% dengan Bab 3 Metodologi)

Seluruh fitur yang kamu rancang di draf Bab 3 kini **sudah diimplementasikan penuh** di kode scraper dan pipeline:

| Nama Fitur di Bab 3 | Tipe Data | Status di Kode | Peran Metodologis dalam Riset |
| :--- | :--- | :---: | :--- |
| `author_username` | String | ✅ Ada di CSV | Simpul asal (*Source Node*) dalam pemodelan jaringan interaksi. |
| `text` | Text | ✅ Ada di CSV | Korpus teks untuk **Analisis Sentimen (NLP/ML)** & ekstraksi mention. |
| `created_at` | Datetime | ✅ Ada di CSV | Waktu & tanggal publikasi (format UTC) untuk validasi rentang sensus 20–31 Okt. |
| `is_retweet` | Boolean | ✅ Ada di CSV | Penanda biner untuk membedakan cuitan orisinal vs amplifikasi. |
| `in_reply_to_username` | String | ✅ Ada di CSV | Simpul tujuan (*Target Node*) dalam pembentukan **Reply Network**. |
| `mentioned_username` | List / String | ✅ Diekstrak di `02` | Simpul tujuan (*Target Node*) dalam pembentukan **Mention Network** (via regex). |
| `retweet_count` | Integer | ✅ Ada di CSV | Jumlah *retweet* numerik untuk indikator popularitas & amplifikasi KOL. |
| `likes_count` | Integer | ✅ Ada di CSV | Jumlah *likes* numerik untuk mengukur *engagement* audiens terhadap KOL. |

---

## 3. Logika Sensus Scraper (`01_scrape_playwright.py`)

* **Arah Penelusuran:** Bergerak mundur secara kronologis dari **1 November 2026** menuju **20 Oktober 2026** (menggunakan tab `&f=live`).
* **Kondisi Berhenti Sensus Otomatis:**
  1. *Batas Bawah Waktu:* Ketika tweet yang terbaca memiliki `created_at` lebih lama dari **`2026-10-20`**, script otomatis mengakhiri proses.
  2. *Batas Akhir Feed:* Jika setelah 15 kali scroll berturut-turut tidak ada tweet baru (timeline X habis).
* **Ekstraksi Metrik Interaksi:**
  * Jumlah Retweet dan Like diekstrak langsung dari elemen interaksi X menggunakan fungsi `parse_metric` yang mendukung format ribuan (`K`) dan jutaan (`M`).
* **Pencadangan Data Lama:**
  * Data 1.000 tweet percobaan sebelumnya otomatis dicadangkan ke `raw_tweets_sample_1000.csv`.
  * Fitur **Autosave** tetap aktif menyimpan ke `raw_tweets.csv` setiap 5 putaran scroll.

---

## 4. Pemrosesan Jaringan & Deliverable (`02_gephi_process.py`)

* Menghubungkan interaksi balasan (*reply*) dan sebutan (*mention*).
* Menyimpan `likes_count` dan `retweet_count` ke dalam kolom `NumberLike` dan `NumberRepost` di file `deliverable_sna.xlsx`.
* Menghasilkan file standar Gephi: `nodes.csv` dan `edges.csv`.

---

## 5. Deteksi KOL & Visualisasi (`03_kol_detection.py`)

* Menghitung metrik sentralitas SNA:
  * **In-Degree Centrality (40%):** Popularitas rujukan akun.
  * **PageRank (30%):** Kualitas keterhubungan struktural.
  * **Betweenness Centrality (15%):** Peran sebagai jembatan (*broker*) opini antar klaster.
  * **Post Count (15%):** Keaktifan produksi cuitan.
* Menghitung total Like dan Retweet yang diperoleh masing-masing akun.
* Mengekspor ranking lengkap ke `kol_analysis_result.xlsx` dan diagram Top 10 ke `top_kol_chart.png`.
