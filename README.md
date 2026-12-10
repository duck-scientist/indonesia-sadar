# Analisis Jaringan Sosial & Sentimen Gerakan `#IndonesiaSadar`

Repositori ini berisi *pipeline* lengkap **Social Network Analysis (SNA)**, **Deteksi Komunitas (Louvain)**, **Identifikasi Key Opinion Leader (EWM-TOPSIS)**, **Analisis Temporal**, serta **Analisis Sentimen Multi-LLM (3 API LLM Terpisah + Fleiss' Kappa)** terhadap percakapan X (Twitter) bertagar `#IndonesiaSadar`, `#SadarDipalak`, `#SadarDibakar`, dan `#SadarDimiskinkan`.

---

## Ringkasan Temuan Utama

| Aspek Analisis | Metode | Hasil Utama |
|---|---|---|
| **Pengumpulan Data** | Playwright + GraphQL Intercept | `54.747` baris data (`7.575` tweet asli, `47.172` retweet) |
| **Struktur Jaringan** | Directed Weighted Graph | `24.490` akun (*nodes*), `50.722` pasangan relasi (*edges*) |
| **Deteksi Komunitas** | Louvain Modularity | `39` komunitas terdeteksi dengan skor Modularity $Q = 0.4763$ |
| **Identifikasi KOL** | Entropy-Weight TOPSIS (EWM-TOPSIS) | Top 1 Global: `@poconggaib` (`KOL_Score = 98.10`, `In-Degree = 7.499`) |
| **Analisis Temporal** | Equal Time-Window ($3 \times 2$ hari) | Pergeseran aktor utama: `@bemuiofficial` (W1) $\rightarrow$ `@poconggaib` (W2) $\rightarrow$ `@yoon_nakyum` (W3); Modularity meningkat `0.5042` $\rightarrow$ `0.5598` $\rightarrow$ `0.6983` |
| **Analisis Sentimen** | 3 API LLM Terpisah (Groq `qwen/qwen3.8-27b`, Google `gemini-3.5-flash-lite`, OpenRouter `nvidia/nemotron-3.5-lightning:free`) + Majority Voting | Fleiss' Kappa $\kappa = 0.7228$ (`72.28%` — *Substantial Agreement*), kesepakatan bulat 3/3 `73.47%`, mayoritas ($\ge 2/3$) `98.81%` |

---

## Visualisasi Hasil

### 1. Peta Galaksi Jaringan & Klaster Komunitas
![Galaxy Network](Output/network_galaxy_full.png)

### 2. Top 10 Key Opinion Leaders (EWM-TOPSIS)
![Top KOL Chart](Output/top_kol_chart.png)

### 3. Evolusi Jaringan per Jendela Waktu ($3 \times 2$ Hari)
![Temporal Evolution](Output/temporal_evolution_chart.png)

### 4. Distribusi Sentimen pada 10 Komunitas Terbesar
![Community Sentiment](Output/community_sentiment_chart.png)

---

## Struktur Direktori

```text
.
├── Processing/
│   ├── config.py                       # Parameter query, rentang tanggal, & kontrol tahapan
│   ├── .env.example                    # Template token X & API key 3 LLM (salin menjadi .env)
│   ├── 01_scrape_playwright.py         # Scraper GraphQL (Search, Thread, Quotes, Retweeters)
│   ├── 02_gephi_process.py             # Pembentukan nodes, edges, edges_temporal, & Excel SNA
│   ├── raw_tweets_v3.csv               # Data mentah hasil scraping
│   ├── users_v3.csv                    # Profil akun (followers, following, verified)
│   ├── tweet_sentiments_3llm_unique_cache.csv # Cache label 3 LLM per teks unik
│   └── tweet_sentiments_3llm_cache.csv        # Cache hasil sentimen & Majority Voting 7.575 tweet
│
├── SNA/
│   ├── 03_kol_detection.py             # Sub-Tahap 3A: Louvain & EWM-TOPSIS KOL Detection
│   ├── 04_temporal_sentiment.py        # Sub-Tahap 3B: Temporal 3x2 hari, Sentimen & Fleiss' Kappa
│   ├── 05_visualize_backbone.py        # Generator Galaxy Network (.gexf) & peta topologi
│   ├── nodes.csv / edges.csv           # Graf jaringan lengkap (24.490 nodes, 50.722 edges)
│   ├── nodes_core.csv / edges_core.csv # Subgraf inti k-core (k=2) untuk Gephi
│   ├── edges_temporal.csv              # Data interaksi berstempel waktu untuk analisis temporal
│   ├── backbone_gephi.gexf             # File Gephi backbone (~378 nodes)
│   └── gephi_galaxy_ribuan.gexf        # File Gephi galaxy (4.250 nodes, 12.169 edges)
│
├── Output/
│   ├── deliverable_sna.xlsx            # Network Data, Raw Data Post, & Raw Data Comment
│   ├── kol_analysis_result.xlsx        # Ranking KOL Global, Top KOL per Community, & Bobot EWM
│   ├── temporal_sentiment_result.xlsx  # Temporal Summary, Top KOL per Fase, Sentimen, & Fleiss' Kappa
│   └── *.png                           # Grafik visualisasi siap laporan
│
├── DOKUMENTASI_PROYEK.md
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan Ulang Pipeline

### 1. Instalasi Dependensi
```powershell
pip install -r requirements.txt
pip install playwright numpy networkx matplotlib statsmodels openpyxl scikit-learn openai
playwright install chromium
```

### 2. Konfigurasi Token & API Key (Jika scraping ulang / anotasi LLM dari nol)
Salin `Processing/.env.example` menjadi `Processing/.env`, lalu isi cookie `X_AUTH_TOKEN` dan `X_CT0` (untuk scraping X) serta 3 API key LLM (`GROQ_API_KEY`, `GEMINI_API_KEY`, dan salah satu penyedia ke-3 seperti `OPENROUTER_API_KEY` / `MISTRAL_API_KEY`) untuk analisis sentimen.

### 3. Eksekusi Script Secara Berurutan
```powershell
# Tahap 1: Scraping data X (atur SKIP_SEARCH di Processing/config.py sesuai kebutuhan)
python Processing/01_scrape_playwright.py

# Tahap 2: Preprocessing & pembentukan graf interaksi
python Processing/02_gephi_process.py

# Tahap 3A: Deteksi Komunitas Louvain & Ranking KOL (EWM-TOPSIS)
python SNA/03_kol_detection.py

# Tahap 3B: Analisis Temporal (3x2 hari) & Sentimen 3-Anotator (Fleiss' Kappa)
python SNA/04_temporal_sentiment.py

# Tahap 4: Pembuatan file Gephi (.gexf) & peta visualisasi jaringan
python SNA/05_visualize_backbone.py
```

---

## Catatan Metodologi
- **Waktu Proxy Retweet:** Endpoint `Retweeters` di X tidak menyertakan timestamp kapan pengguna melakukan retweet, sehingga baris dari daftar retweeters menggunakan waktu publikasi tweet aslinya sebagai proxy (ditandai `time_is_proxy = True`). Pada analisis temporal, metrik `In_Degree_NonProxy` (hanya `reply`, `quote`, dan `mention`) ikut disajikan untuk mengontrol bias proxy tersebut.
- **Bobot EWM-TOPSIS:** Bobot kriteria sentralitas dihitung secara objektif dari sebaran entropi data: `In_Degree` (`25.55%`), `Betweenness` (`25.35%`), `PageRank` (`21.20%`), `Eigenvector` (`20.74%`), dan `Post_Count` (`7.16%`).
