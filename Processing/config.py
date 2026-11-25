"""
Konfigurasi scraper (01_scrape_playwright.py).
Token login TIDAK ditulis di sini -> simpan di file .env (lihat .env.example).
"""
import os
from datetime import date

# ---------------- Query & rentang waktu ----------------
QUERY = "(#IndonesiaSadar OR #SadarDipalak OR #SadarDibakar OR #SadarDimiskinkan)"
START_DATE = date(2026, 10, 20)
END_DATE = date(2026, 11, 1)      # eksklusif -> data sampai akhir 31 Oktober
SEARCH_TABS = ["live"]            # tambah "top" untuk hasil lebih banyak (request 2x)

# ---------------- Kontrol tahapan ----------------
SKIP_SEARCH = True                # True = lewati Tahap 1, pakai raw_tweets_v3.csv yang sudah ada
RUN_THREADS = False                # Tahap 2: reply dari thread terpopuler
RUN_QUOTES = False                 # Tahap 3: quote tweet
RUN_RETWEETERS = True             # Tahap 4: daftar retweeter

# ---------------- Batas scroll ----------------
MAX_SCROLL_SEARCH = 150
MAX_SCROLL_THREAD = 40
MAX_SCROLL_LIST = 50              # halaman quotes & retweeters
MAX_NO_NEW = 6                    # berhenti jika 6 scroll berturut-turut tanpa data baru

# ---------------- Jumlah target tahap 2-4 ----------------
TOP_N_THREADS = 100
TOP_N_QUOTES = 30
TOP_N_RETWEETERS = 50

HEADLESS = False

# ---------------- File ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CSV = os.path.join(BASE_DIR, "raw_tweets_v3.csv")
USERS_CSV = os.path.join(BASE_DIR, "users_v3.csv")


# ---------------- Baca token dari .env ----------------
def _load_env():
    """Parser .env sederhana (tanpa library tambahan).
    Dicari di folder Processing/ dulu, lalu folder root proyek."""
    for path in (os.path.join(BASE_DIR, ".env"),
                 os.path.join(os.path.dirname(BASE_DIR), ".env")):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))
        break


_load_env()
AUTH_TOKEN = os.environ.get("X_AUTH_TOKEN", "")
CT0 = os.environ.get("X_CT0", "")
