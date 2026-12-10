import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
import threading
import time
from collections import Counter
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from statsmodels.stats.inter_rater import fleiss_kappa

# Pastikan encoding console Windows mendukung karakter UTF-8
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Pastikan folder konfigurasi matplotlib tidak bermasalah di Windows
os.environ['MPLCONFIGDIR'] = os.path.join(os.environ.get('TEMP', '.'), 'matplotlib_cache')

BATCH_SIZE_LLM = 25
MAX_RETRIES = 10
FORCE_RERUN_SENTIMENT = False

# Stopwords Bahasa Indonesia + kata umum X untuk ekstraksi 3 kata kunci dominan per komunitas
STOPWORDS_ID = {
    "yang", "yg", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "utk", "dengan",
    "dgn", "pada", "adalah", "yaitu", "atau", "juga", "jg", "tidak", "tak", "gak",
    "ga", "nggak", "enggak", "bukan", "ada", "bisa", "akan", "sudah", "udah", "sdh",
    "belum", "blm", "lagi", "lg", "saja", "aja", "kok", "kan", "lah", "kah", "pun",
    "nya", "aku", "saya", "gue", "gw", "elo", "lu", "lo", "kamu", "kita", "kami",
    "mereka", "dia", "ia", "anda", "kalian", "orang", "org", "sama", "sm", "kalau",
    "kalo", "kl", "jika", "bila", "karena", "krn", "sebab", "jadi", "jd", "terus",
    "trs", "tapi", "tp", "tetapi", "namun", "lebih", "sangat", "banget", "bgt",
    "paling", "banyak", "semua", "para", "dalam", "dlm", "atas", "bawah", "oleh",
    "sebagai", "sbg", "seperti", "kayak", "kyk", "kek", "gini", "gitu", "begitu",
    "begini", "mau", "ingin", "harus", "jangan", "jgn", "udah", "dah", "ya", "yah",
    "iya", "nih", "tuh", "deh", "dong", "sih", "mah", "rt", "amp", "http",
    "https", "co", "com", "pak", "bu", "mas", "mbak", "bang", "kak", "min", "om",
    "apa", "siapa", "mana", "kapan", "gimana", "bagaimana", "kenapa", "mengapa",
    "berapa", "cuma", "hanya", "masih", "msh", "sampai", "sampe", "buat", "biar",
    "agar", "supaya", "waktu", "saat", "ketika", "pas", "hari", "tahun", "bulan",
    "indonesia", "indonesiasadar", "sadardipalak", "sadardibakar", "sadardimiskinkan",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@[A-Za-z0-9_]{1,15}")
WORD_RE = re.compile(r"[a-zA-Z]{3,}")
CATEGORIES = ["Positif", "Netral", "Negatif"]

CODEBOOK_SYSTEM_PROMPT = """Kamu anotator analisis sentimen tweet Bahasa Indonesia isu gerakan sosial #IndonesiaSadar.
Labeli setiap tweet TEPAT SATU kategori sesuai codebook:
- "Negatif": kritik, keluhan, kemarahan, penolakan, atau sindiran terhadap pemerintah/pejabat/aparat/kebijakan (pajak, korupsi, ekonomi, penindasan), termasuk protes #SadarDipalak/#SadarDibakar/#SadarDimiskinkan.
- "Positif": dukungan moral, solidaritas, doa keselamatan ("stay safe"), ucapan terima kasih, apresiasi, semangat, atau optimisme gerakan.
- "Netral": berita/info faktual tanpa emosi memihak, pertanyaan netral, jadwal/lokasi, atau teks terlalu pendek/ambigu.

Output HANYA JSON object memetakan id string ke label, contoh: {"0":"Negatif","1":"Positif","2":"Netral"}."""


def load_env_files(proc_dir, root_dir):
    """Muat variabel dari Processing/.env atau root/.env ke os.environ."""
    for path in (os.path.join(proc_dir, ".env"), os.path.join(root_dir, ".env")):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                val_clean = val.strip().strip('"').strip("'")
                if val_clean and not os.environ.get(key.strip()):
                    os.environ[key.strip()] = val_clean


def norm_user(x):
    return str(x).strip().lstrip('@').lower()


def clean_text_for_sentiment(text):
    """Pembersihan teks ringan (hapus URL & rapikan spasi)."""
    t = URL_RE.sub("", str(text))
    t = re.sub(r"\s+", " ", t).strip()
    return t


def extract_top_keywords(texts, top_k=3):
    """Ekstrak top_k kata kunci dominan dari kumpulan teks komunitas."""
    counter = Counter()
    for t in texts:
        t_no_url = URL_RE.sub(" ", str(t).lower())
        t_no_mnt = MENTION_RE.sub(" ", t_no_url)
        for w in WORD_RE.findall(t_no_mnt):
            if w not in STOPWORDS_ID and len(w) >= 4:
                counter[w] += 1
    return ", ".join(f"{w} ({c})" for w, c in counter.most_common(top_k))


def resolve_3_llm_annotators():
    """
    Deteksi 3 API LLM independen yang sudah diisi key-nya di Processing/.env.
    Urutan prioritas: Groq (Llama 3.3), Google Gemini, dan penyedia ke-3 (Mistral / OpenRouter / Cerebras / OpenAI / DeepSeek).
    """
    candidates = [
        {
            "env": "GROQ_API_KEY",
            "label": f"Groq ({os.environ.get('GROQ_MODEL', 'qwen/qwen3.8-27b')})",
            "base_url": "https://api.groq.com/openai/v1",
            "model": os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b"),
            "batch_size": 25,   # Batch kecil (~1.400 token/req) agar cepat kebagian kuota TPD
            "delay": 10.0,
        },
        {
            "env": "GEMINI_API_KEY",
            "label": f"Google ({os.environ.get('GEMINI_MODEL', 'gemini-3.5-flash-lite')})",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "model": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            "fallback_models": [
                "gemini-3.1-flash-lite-preview",
                "gemini-3.1-flash-lite",
                "gemini-flash-lite-latest",
                "gemini-flash-latest",
                "gemini-3.5-flash",
                "gemma-4-31b-it",
                "gemma-4-26b-a4b-it",
            ],
            "batch_size": 40,   # Payload lebih kecil agar bebas timeout & 503
            "delay": 1.5,
        },
        {
            "env": "MISTRAL_API_KEY",
            "label": f"Mistral ({os.environ.get('MISTRAL_MODEL', 'mistral-small-latest')})",
            "base_url": "https://api.mistral.ai/v1",
            "model": os.environ.get("MISTRAL_MODEL", "mistral-small-latest"),
            "batch_size": 50,
            "delay": 1.5,
        },
        {
            "env": "OPENROUTER_API_KEY",
            "label": f"OpenRouter ({os.environ.get('OPENROUTER_MODEL', 'nvidia/nemotron-3.5-lightning:free')})",
            "base_url": "https://openrouter.ai/api/v1",
            "model": os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free"),
            "batch_size": 135,  # ~47 request untuk 6.342 teks unik (muat di batas 50 RPD gratis)
            "delay": 3.5,
        },
        {
            "env": "CEREBRAS_API_KEY",
            "label": f"Cerebras ({os.environ.get('CEREBRAS_MODEL', 'qwen-3-32b')})",
            "base_url": "https://api.cerebras.ai/v1",
            "model": os.environ.get("CEREBRAS_MODEL", "qwen-3-32b"),
            "batch_size": 50,
            "delay": 1.2,
        },
        {
            "env": "OPENAI_API_KEY",
            "label": f"OpenAI ({os.environ.get('OPENAI_MODEL', 'gpt-4o-mini')})",
            "base_url": "https://api.openai.com/v1",
            "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            "batch_size": 50,
            "delay": 0.6,
        },
        {
            "env": "DEEPSEEK_API_KEY",
            "label": f"DeepSeek ({os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')})",
            "base_url": "https://api.deepseek.com",
            "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
            "batch_size": 50,
            "delay": 0.8,
        },
    ]

    active = []
    for c in candidates:
        key = os.environ.get(c["env"], "").strip()
        if key and not key.startswith("isi_"):
            item = dict(c)
            item["api_key"] = key
            active.append(item)
            if len(active) == 3:
                break

    if len(active) < 3:
        found_names = [a["env"] for a in active] or ["(belum ada)"]
        raise SystemExit(
            f"\n[!] Dibutuhkan 3 API Key LLM yang berbeda di 'Processing/.env', baru terdeteksi {len(active)}: {', '.join(found_names)}.\n"
            "    Buka file 'Processing/.env' lalu isi GROQ_API_KEY, GEMINI_API_KEY, dan salah satu dari:\n"
            "    MISTRAL_API_KEY / OPENROUTER_API_KEY / CEREBRAS_API_KEY / OPENAI_API_KEY / DEEPSEEK_API_KEY."
        )
    return active


def normalize_sentiment_label(raw):
    s = str(raw).strip().lower()
    if "pos" in s:
        return "Positif"
    if "neg" in s:
        return "Negatif"
    if "neu" in s or "net" in s:
        return "Netral"
    return "Netral"


def parse_llm_batch_json(content, expected_ids):
    """Ekstrak array hasil sentimen dari output JSON LLM secara toleran."""
    txt = str(content or "").strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()

    parsed = None
    try:
        parsed = json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}|\[.*\]", txt, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except json.JSONDecodeError:
                parsed = None

    items = []
    if isinstance(parsed, dict):
        if all(str(k).isdigit() for k in parsed.keys()) and parsed:
            items = [{"id": int(k), "sentiment": v} for k, v in parsed.items()]
        else:
            for k in ("results", "data", "annotations", "items"):
                val = parsed.get(k)
                if isinstance(val, list):
                    items = val
                    break
                if isinstance(val, dict) and all(str(x).isdigit() for x in val.keys()):
                    items = [{"id": int(x), "sentiment": y} for x, y in val.items()]
                    break
    elif isinstance(parsed, list):
        items = parsed

    out = {}
    for it in items:
        if isinstance(it, dict) and "id" in it and "sentiment" in it:
            try:
                out[int(it["id"])] = normalize_sentiment_label(it["sentiment"])
            except (ValueError, TypeError):
                pass

    # Cek apakah seluruh id berhasil ter-parse
    if len(out) < len(expected_ids) * 0.8:
        raise ValueError(f"Output JSON tidak lengkap ({len(out)}/{len(expected_ids)} item terbaca)")
    return {eid: out.get(eid, "Netral") for eid in expected_ids}


def _parse_duration_sec(s):
    """Ubah string durasi seperti '1m26.4s' atau '577ms' menjadi detik (float)."""
    if not s:
        return 0.0
    s = str(s).strip().lower()
    if s.endswith("ms"):
        try:
            return float(s[:-2]) / 1000.0
        except ValueError:
            return 0.0
    m = re.search(r"(?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", s)
    if not m:
        return 0.0
    return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3) or 0)


def call_llm_batch(client, model_name, batch_texts, tag="", fallback_models=None, stop_event=None):
    """Panggil API LLM untuk 1 batch teks dengan pacing TPM/RPM, fallback 503, & retry otomatis."""
    payload = [{"id": i, "text": t if t else "."} for i, t in enumerate(batch_texts)]
    user_msg = (
        "Klasifikasikan sentimen setiap tweet berikut sesuai codebook.\n"
        f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
    )
    expected_ids = list(range(len(batch_texts)))
    model_pool = [model_name] + list(fallback_models or [])
    pool_idx = 0

    def _sleep(sec):
        if stop_event is not None:
            if stop_event.wait(sec):
                raise InterruptedError("Dihentikan oleh pengguna (Ctrl+C).")
        else:
            time.sleep(sec)

    for attempt in range(1, MAX_RETRIES + 1):
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Dihentikan oleh pengguna (Ctrl+C).")
        active_model = model_pool[pool_idx]
        try:
            kwargs = {
                "model": active_model,
                "messages": [
                    {"role": "system", "content": CODEBOOK_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
            }
            if "gpt-oss" in active_model.lower():
                kwargs["reasoning_effort"] = "low"

            try:
                raw_resp = client.chat.completions.with_raw_response.create(
                    **kwargs,
                    response_format={"type": "json_object"},
                )
            except Exception as e_rf:
                err_str = str(e_rf).lower()
                if "reasoning_effort" in err_str:
                    kwargs.pop("reasoning_effort", None)
                if "response_format" in err_str or "json_object" in err_str or "unsupported" in err_str or "reasoning_effort" in err_str:
                    raw_resp = client.chat.completions.with_raw_response.create(**kwargs)
                else:
                    raise

            headers = {k.lower(): v for k, v in raw_resp.headers.items()}
            resp = raw_resp.parse()
            content = resp.choices[0].message.content
            label_dict = parse_llm_batch_json(content, expected_ids)

            # Hitung pacing otomatis jika sisa kuota token per menit menipis (mis. Groq 8.000 TPM)
            rem_tok = headers.get("x-ratelimit-remaining-tokens", "")
            reset_tok = headers.get("x-ratelimit-reset-tokens", "")
            smart_sleep = 0.0
            if rem_tok.isdigit() and int(rem_tok) < 2800:
                smart_sleep = max(smart_sleep, min(65.0, _parse_duration_sec(reset_tok) + 2.0))

            return [label_dict[i] for i in expected_ids], smart_sleep

        except InterruptedError:
            raise
        except Exception as e:
            err_msg = str(e)
            err_low = err_msg.lower()

            # Error permanen (kecuali 404 pada fallback model -> coba model lain)
            if any(code in err_msg for code in ("Error code: 401", "Error code: 402")):
                raise RuntimeError(f"[{tag}] Error autentikasi/billing pada '{active_model}': {err_msg[:300]}")
            if "free-models-per-day" in err_low:
                raise RuntimeError(
                    f"[{tag}] Batas harian 50 request/hari OpenRouter tercapai. "
                    f"Progres sudah aman tersimpan di cache, lanjutkan lagi setelah reset harian."
                )
            if "Error code: 404" in err_msg:
                if len(model_pool) > 1:
                    model_pool.pop(pool_idx)
                    pool_idx = pool_idx % len(model_pool)
                    print(f"      [{tag}] '{active_model}' tidak tersedia (404) -> pindah ke '{model_pool[pool_idx]}'")
                    continue
                raise RuntimeError(f"[{tag}] Model '{active_model}' tidak ditemukan (404): {err_msg[:300]}")

            # Jika server sibuk (503) atau timeout dan punya daftar model cadangan, rotasi ke model berikutnya
            if ("503" in err_msg or "timed out" in err_low or "timeout" in err_low) and len(model_pool) > 1:
                pool_idx = (pool_idx + 1) % len(model_pool)
                wait_sec = 4 if pool_idx != 0 else 20
                print(f"      [{tag}] '{active_model}' sibuk/timeout -> rotasi ke '{model_pool[pool_idx]}' (tunggu {wait_sec}s)")
                _sleep(wait_sec)
                continue

            wait_sec = min(60, (2 ** min(attempt, 5)) + 2)
            m_wait = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", err_low)
            if m_wait:
                parsed_wait = int(
                    int(m_wait.group(1) or 0) * 3600
                    + int(m_wait.group(2) or 0) * 60
                    + float(m_wait.group(3) or 0)
                ) + 3
                if parsed_wait > 1800:
                    raise RuntimeError(
                        f"[{tag}] Batas harian (TPD/RPD) model '{active_model}' butuh tunggu > 30 menit ({parsed_wait}s). "
                        f"Progres aman di cache.\nDetail: {err_msg[:300]}"
                    )
                print(f"      [{tag}] Kuota sementara penuh -> otomatis menunggu {parsed_wait}s ({parsed_wait/60:.1f} menit)...")
                wait_sec = parsed_wait
            elif "429" in err_msg or "rate" in err_low or "503" in err_msg:
                wait_sec = max(wait_sec, 12 * min(attempt, 5))

            print(f"      [{tag} retry {attempt}/{MAX_RETRIES}] {err_msg[:220]} | tunggu {wait_sec}s...")
            _sleep(wait_sec)

    raise RuntimeError(f"[{tag}] Gagal memproses batch pada model '{model_name}' setelah {MAX_RETRIES} percobaan.")


def run_3_llm_annotators(texts, unique_cache_path, annotators, limit_unique=None):
    """
    Jalankan 3 API LLM independen secara paralel (1 thread per API provider)
    dengan batching, pacing header rate-limit, dan checkpoint thread-safe.
    """
    try:
        from openai import OpenAI
    except ImportError as e:
        raise SystemExit(f"[!] Library 'openai' belum terpasang ({e}). Jalankan: pip install openai")

    unique_texts = list(dict.fromkeys(t if t else "." for t in texts))
    if limit_unique is not None and limit_unique > 0:
        unique_texts = unique_texts[:limit_unique]
    total_u = len(unique_texts)

    cache_cols = ["clean_text", "Annotator_1", "Annotator_2", "Annotator_3"]
    if os.path.exists(unique_cache_path) and not FORCE_RERUN_SENTIMENT:
        df_u = pd.read_csv(unique_cache_path, dtype=str, keep_default_na=False)
        for c in cache_cols:
            if c not in df_u.columns:
                df_u[c] = ""
        existing = df_u.set_index("clean_text").to_dict("index")
    else:
        existing = {}

    records = {}
    for ut in unique_texts:
        row = existing.get(ut, {})
        records[ut] = {
            "clean_text": ut,
            "Annotator_1": row.get("Annotator_1", ""),
            "Annotator_2": row.get("Annotator_2", ""),
            "Annotator_3": row.get("Annotator_3", ""),
        }

    lock = threading.Lock()
    stop_event = threading.Event()

    def save_checkpoint():
        tmp = unique_cache_path + ".tmp"
        pd.DataFrame(list(records.values()), columns=cache_cols).to_csv(tmp, index=False, encoding="utf-8")
        os.replace(tmp, unique_cache_path)

    def worker(idx, cfg):
        col_name = f"Annotator_{idx}"
        with lock:
            todo = [ut for ut in unique_texts if records[ut][col_name] not in CATEGORIES]
        done_before = total_u - len(todo)
        print(f"  [*] Start {col_name}: {cfg['label']} | Tersisa: {len(todo):,}/{total_u:,} teks (batch={cfg['batch_size']})")

        if not todo:
            print(f"      -> {col_name} sudah lengkap di cache.")
            return

        client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"], max_retries=0, timeout=120.0)
        b_size = cfg.get("batch_size", BATCH_SIZE_LLM)
        t0 = time.time()

        for start in range(0, len(todo), b_size):
            if stop_event.is_set():
                return
            batch = todo[start:start + b_size]
            labels, smart_sleep = call_llm_batch(
                client,
                cfg["model"],
                batch,
                tag=col_name,
                fallback_models=cfg.get("fallback_models"),
                stop_event=stop_event,
            )
            with lock:
                for ut, lbl in zip(batch, labels):
                    records[ut][col_name] = lbl
                save_checkpoint()

            processed = min(start + b_size, len(todo))
            if processed % (b_size * 2) == 0 or processed == len(todo):
                elapsed = time.time() - t0
                rate = processed / elapsed if elapsed > 0 else 0
                print(f"    -> [{col_name}] {done_before + processed:,}/{total_u:,} selesai ({rate:.1f} teks/detik)")

            if stop_event.wait(max(cfg["delay"], smart_sleep)):
                return

    print("\n[*] Menjalankan ke-3 LLM secara paralel (tekan Ctrl+C kapan saja untuk berhenti cepat; progres aman)...")
    errors = []
    pool = ThreadPoolExecutor(max_workers=len(annotators))
    try:
        futs = {pool.submit(worker, idx, cfg): idx for idx, cfg in enumerate(annotators, 1)}
        while any(not f.done() for f in futs):
            time.sleep(0.5)
        for fut in futs:
            try:
                fut.result()
            except InterruptedError:
                pass
            except Exception as exc:
                errors.append(str(exc))
    except KeyboardInterrupt:
        stop_event.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise SystemExit("\n[!] Dihentikan oleh pengguna (Ctrl+C). Semua batch yang selesai sudah aman tersimpan di cache.")
    finally:
        pool.shutdown(wait=False)

    if errors:
        raise RuntimeError("\n".join(errors))

    ann1_list, ann2_list, ann3_list, final_list = [], [], [], []
    for orig_t in texts:
        key_t = orig_t if orig_t else "."
        rec = records.get(key_t)
        if not rec:
            ann1_list.append("")
            ann2_list.append("")
            ann3_list.append("")
            final_list.append("")
            continue
        a1 = rec["Annotator_1"] or "Netral"
        a2 = rec["Annotator_2"] or "Netral"
        a3 = rec["Annotator_3"] or "Netral"
        votes = [a1, a2, a3]
        counts = Counter(votes).most_common()
        fin = counts[0][0] if counts[0][1] >= 2 else a2

        ann1_list.append(a1)
        ann2_list.append(a2)
        ann3_list.append(a3)
        final_list.append(fin)

    return ann1_list, ann2_list, ann3_list, final_list


def compute_fleiss_kappa_metrics(df_sent):
    """
    Hitung nilai Fleiss' Kappa (Fleiss, 1971) dari 3 kolom anotator:
    Annotator_1, Annotator_2, Annotator_3 pada kategori ['Positif', 'Netral', 'Negatif'].
    """
    valid = df_sent[
        df_sent["Annotator_1"].isin(CATEGORIES)
        & df_sent["Annotator_2"].isin(CATEGORIES)
        & df_sent["Annotator_3"].isin(CATEGORIES)
    ]
    cat_to_idx = {c: i for i, c in enumerate(CATEGORIES)}
    n_items = len(valid)
    mat = np.zeros((n_items, len(CATEGORIES)), dtype=int)

    for r_idx, (a1, a2, a3) in enumerate(
        zip(valid["Annotator_1"], valid["Annotator_2"], valid["Annotator_3"])
    ):
        mat[r_idx, cat_to_idx[a1]] += 1
        mat[r_idx, cat_to_idx[a2]] += 1
        mat[r_idx, cat_to_idx[a3]] += 1

    kappa_val = float(fleiss_kappa(mat, method="fleiss")) if n_items > 0 else 0.0

    max_agree_per_item = mat.max(axis=1)
    unanimous_cnt = int((max_agree_per_item == 3).sum())
    partial_cnt = int((max_agree_per_item == 2).sum())
    split_cnt = int((max_agree_per_item == 1).sum())

    unanimous_pct = round((unanimous_cnt / n_items) * 100.0, 2) if n_items > 0 else 0.0
    majority_pct = round(((unanimous_cnt + partial_cnt) / n_items) * 100.0, 2) if n_items > 0 else 0.0

    p12 = round(float((valid["Annotator_1"] == valid["Annotator_2"]).mean() * 100.0), 2) if n_items else 0.0
    p13 = round(float((valid["Annotator_1"] == valid["Annotator_3"]).mean() * 100.0), 2) if n_items else 0.0
    p23 = round(float((valid["Annotator_2"] == valid["Annotator_3"]).mean() * 100.0), 2) if n_items else 0.0

    if kappa_val >= 0.81:
        interp_short = "Almost Perfect Agreement"
        interp = "Almost Perfect Agreement (0.81 - 1.00, Landis & Koch, 1977)"
    elif kappa_val >= 0.61:
        interp_short = "Substantial Agreement"
        interp = "Substantial Agreement (0.61 - 0.80, Landis & Koch, 1977)"
    elif kappa_val >= 0.41:
        interp_short = "Moderate Agreement"
        interp = "Moderate Agreement (0.41 - 0.60, Landis & Koch, 1977)"
    else:
        interp_short = "Fair/Slight Agreement"
        interp = "Fair/Slight Agreement (< 0.41, Landis & Koch, 1977)"

    return {
        "kappa": kappa_val,
        "kappa_pct": round(kappa_val * 100.0, 2),
        "n_items": n_items,
        "unanimous_cnt": unanimous_cnt,
        "unanimous_pct": unanimous_pct,
        "partial_cnt": partial_cnt,
        "split_cnt": split_cnt,
        "majority_pct": majority_pct,
        "p12": p12,
        "p13": p13,
        "p23": p23,
        "interp_short": interp_short,
        "interpretation": interp,
    }


def plot_temporal_evolution(df_temp, out_path):
    """
    Buat grafik kombinasi (Bar Chart untuk Nodes & Edges + Line Chart untuk Modularity Q)
    lengkap dengan anotasi nama Top KOL di setiap Window waktu.
    """
    labels = [
        "Window 1 (27–28 Okt)\nInisiasi & Ledakan Awal",
        "Window 2 (29–30 Okt)\nEkspansi Lintas Komunitas",
        "Window 3 (31 Okt–01 Nov)\nGelombang Kedua & Konsolidasi",
    ]
    x = np.arange(len(df_temp))
    width = 0.34

    nodes_vals = df_temp["Total_Nodes"].astype(int).tolist()
    edges_vals = df_temp["Total_Edges"].astype(int).tolist()
    mod_vals = df_temp["Modularity_Q"].astype(float).tolist()
    top_kols = df_temp["Top_1_KOL"].astype(str).tolist()
    top_indegs = df_temp["Top_1_In_Degree"].astype(int).tolist()
    top_np_kols = df_temp["Top_1_KOL_NonProxy"].astype(str).tolist()
    top_np_indegs = df_temp["Top_1_In_Degree_NonProxy"].astype(int).tolist()

    fig, ax1 = plt.subplots(figsize=(12, 6.8))

    bars_nodes = ax1.bar(
        x - width / 2, nodes_vals, width,
        label="Total Nodes (Akun Aktif)", color="#3498db", edgecolor="#21618c", alpha=0.9
    )
    bars_edges = ax1.bar(
        x + width / 2, edges_vals, width,
        label="Total Edges (Pasangan Relasi)", color="#1abc9c", edgecolor="#117864", alpha=0.9
    )

    ax1.set_ylabel("Jumlah Akun (Nodes) & Relasi (Edges)", fontsize=11, fontweight="bold", color="#1b4f72")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 35000)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    for b in bars_nodes:
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2, h + 400, f"{h:,}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1b4f72"
        )
    for b in bars_edges:
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2, h + 400, f"{h:,}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0e6251"
        )

    ax2 = ax1.twinx()
    ax2.plot(
        x, mod_vals, color="#e67e22", marker="o", linewidth=3, markersize=9,
        label="Skor Modularity Louvain (Q)", zorder=5
    )
    ax2.set_ylabel("Skor Modularity Louvain (Q)", fontsize=11, fontweight="bold", color="#ba4a00")
    ax2.set_ylim(0.30, 0.85)

    for i, q in enumerate(mod_vals):
        if i in (0, 1):
            q_offset = (-12, -16) if i == 1 else (0, -16)
            q_va = "top"
        else:
            q_offset = (0, 12)
            q_va = "bottom"

        ax2.annotate(
            f"Q = {q:.4f}",
            xy=(x[i], q),
            xytext=q_offset,
            textcoords="offset points",
            ha="center", va=q_va,
            fontsize=10, fontweight="bold", color="#ba4a00",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fef5e7", ec="#e67e22", lw=1),
            zorder=6,
        )

        top_box_y = max(nodes_vals[i], edges_vals[i]) + 2800
        ax1.text(
            x[i], top_box_y,
            f"Top Hub: @{top_kols[i]} (In-Deg: {top_indegs[i]:,})\n"
            f"Non-Proxy: @{top_np_kols[i]} ({top_np_indegs[i]:,})",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#2c3e50",
            bbox=dict(boxstyle="round,pad=0.35", fc="#ebf5fb", ec="#2980b9", lw=1.2),
            zorder=4,
        )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right", frameon=True, fontsize=9.5)

    plt.title(
        "Evolusi Jaringan & Modularitas Komunitas per Jendela Waktu (Equal 2-Day Windows)",
        fontsize=13, fontweight="bold", pad=16
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_community_sentiment(df_comm, kappa_info, out_path):
    """
    Buat Horizontal Stacked Bar Chart untuk 10 Komunitas Terbesar dari hasil
    Majority Voting 3 LLM API, lengkap dengan subjudul Fleiss' Kappa.
    """
    df_plot = df_comm.iloc[::-1].copy()

    def clean_kw_label(kw_str):
        words = [re.sub(r"\s*\(\d+\)", "", p).strip() for p in str(kw_str).split(",") if p.strip()]
        return ", ".join(words[:3])

    y_labels = [
        f"Komunitas {r.Community_ID} (@{r.Top_KOL_Leader}) - [{clean_kw_label(r.Top_3_Keywords)}]"
        for r in df_plot.itertuples()
    ]

    pos = df_plot["Positif_%"].astype(float).to_numpy()
    neu = df_plot["Netral_%"].astype(float).to_numpy()
    neg = df_plot["Negatif_%"].astype(float).to_numpy()
    y = np.arange(len(df_plot))

    fig, ax = plt.subplots(figsize=(13.8, 7.5))

    ax.barh(y, pos, color="#2ecc71", edgecolor="white", height=0.65, label="Positif (%)")
    ax.barh(y, neu, left=pos, color="#95a5a6", edgecolor="white", height=0.65, label="Netral (%)")
    ax.barh(y, neg, left=pos + neu, color="#e74c3c", edgecolor="white", height=0.65, label="Negatif (%)")

    for i in range(len(y)):
        if pos[i] >= 6.0:
            ax.text(pos[i] / 2, y[i], f"{pos[i]:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
        if neu[i] >= 6.0:
            ax.text(pos[i] + neu[i] / 2, y[i], f"{neu[i]:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
        if neg[i] >= 6.0:
            ax.text(pos[i] + neu[i] + neg[i] / 2, y[i], f"{neg[i]:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=9.8, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Proporsi Sentimen Tweet Asli (%)", fontsize=11, fontweight="bold")

    k_val = kappa_info["kappa"]
    k_pct = kappa_info["kappa_pct"]
    u_pct = kappa_info["unanimous_pct"]
    interp_s = kappa_info["interp_short"]
    ax.set_title(
        "Distribusi Sentimen (3-LLM Ensemble Majority Voting) & Topik Utama 10 Komunitas Terbesar\n"
        f"Fleiss' Kappa (\u03ba) = {k_val:.4f} ({k_pct:.2f}% — {interp_s}, 3/3 Setuju: {u_pct:.1f}%)",
        fontsize=12.2, fontweight="bold", pad=34
    )
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.07),
        ncol=3, frameon=False, fontsize=10.5
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def analyze_temporal_and_sentiment(test_limit=None):
    print("=" * 94)
    print("   SUB-TAHAP 3B: ANALISIS TEMPORAL (3x2 HARI) & SENTIMEN 3 LLM API (FLEISS' KAPPA)")
    print("=" * 94)

    sna_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(sna_dir)
    proc_dir = os.path.join(root_dir, "Processing")
    out_dir = os.path.join(root_dir, "Output")
    os.makedirs(out_dir, exist_ok=True)

    load_env_files(proc_dir, root_dir)

    raw_file = os.path.join(proc_dir, "raw_tweets_v3.csv")
    sent_unique_cache = os.path.join(proc_dir, "tweet_sentiments_3llm_unique_cache.csv")
    sent_cache_file = os.path.join(proc_dir, "tweet_sentiments_3llm_cache.csv")
    edges_temp_file = os.path.join(sna_dir, "edges_temporal.csv")
    edges_file = os.path.join(sna_dir, "edges.csv")
    nodes_file = os.path.join(sna_dir, "nodes.csv")
    output_excel = os.path.join(out_dir, "temporal_sentiment_result.xlsx")

    for fpath in (raw_file, edges_temp_file, edges_file, nodes_file):
        if not os.path.exists(fpath):
            raise SystemExit(f"[!] File tidak ditemukan: {fpath}")

    # Muat nodes.csv (sudah memiliki Community_ID dari 03_kol_detection.py)
    nodes_df = pd.read_csv(nodes_file, dtype=str, keep_default_na=False)
    nodes_df["Id_clean"] = nodes_df["Id"].map(norm_user)
    if "Community_ID" not in nodes_df.columns:
        raise SystemExit("[!] Kolom 'Community_ID' belum ada di SNA/nodes.csv. Jalankan 03_kol_detection.py dulu.")
    nodes_df["Community_ID"] = pd.to_numeric(nodes_df["Community_ID"], errors="coerce").fillna(-1).astype(int)
    comm_map = nodes_df.set_index("Id_clean")["Community_ID"].to_dict()
    comm_sizes = nodes_df["Community_ID"].value_counts().to_dict()

    # =========================================================================
    # BAGIAN 1: ANALISIS TEMPORAL EQUAL TIME-WINDOW (3 JENDELA @ 2 HARI PENUH)
    # =========================================================================
    print("\n[1/3] Menganalisis Dinamika Jaringan pada 3 Jendela Waktu Setara (masing-masing 2 hari)...")
    et_df = pd.read_csv(edges_temp_file, dtype=str, keep_default_na=False)
    et_df["Source"] = et_df["Source"].map(norm_user)
    et_df["Target"] = et_df["Target"].map(norm_user)
    et_df["date_str"] = et_df["date"].str.slice(0, 10)
    et_df["is_proxy"] = et_df["time_is_proxy"].astype(str).str.lower().eq("true")

    active_mask = (et_df["date_str"] >= "2026-10-27") & (et_df["date_str"] <= "2026-11-01")
    outside_edges_count = int((~active_mask).sum())
    et_active = et_df[active_mask].copy()

    windows = [
        ("Window 1: Fase Inisiasi & Ledakan Awal (2 Hari)", "2026-10-27", "2026-10-28"),
        ("Window 2: Fase Ekspansi Diskusi Lintas Komunitas (2 Hari)", "2026-10-29", "2026-10-30"),
        ("Window 3: Fase Gelombang Kedua & Konsolidasi (2 Hari)", "2026-10-31", "2026-11-01"),
    ]

    temporal_summary_rows = []
    phase_kol_rows = []

    for win_name, d_start, d_end in windows:
        sub_et = et_active[(et_active["date_str"] >= d_start) & (et_active["date_str"] <= d_end)]
        raw_interactions = len(sub_et)

        sub_nonproxy = sub_et[~sub_et["is_proxy"] & sub_et["Interaction"].isin(["reply", "quote", "mention"])]
        nonproxy_interactions = len(sub_nonproxy)
        indeg_nonproxy_map = (
            sub_nonproxy[sub_nonproxy["Source"] != sub_nonproxy["Target"]]
            .groupby("Target")
            .size()
            .to_dict()
        )

        pair_cnt = sub_et.groupby(["Source", "Target"]).size().reset_index(name="Weight")
        G_p = nx.DiGraph()
        for r in pair_cnt.itertuples():
            if r.Source and r.Target and r.Source != r.Target:
                w = float(r.Weight)
                G_p.add_edge(r.Source, r.Target, weight=w, distance=1.0 / w)

        n_nodes = G_p.number_of_nodes()
        n_edges = G_p.number_of_edges()

        if n_edges > 0:
            G_p_undir = G_p.to_undirected()
            p_comms = nx.community.louvain_communities(G_p_undir, weight="weight", seed=42)
            p_mod = nx.community.modularity(G_p_undir, p_comms, weight="weight")
            in_deg = dict(G_p.in_degree(weight="weight"))
            out_deg = dict(G_p.out_degree(weight="weight"))
            pr = nx.pagerank(G_p, weight="weight", max_iter=500)

            p_df = pd.DataFrame({
                "Username": list(G_p.nodes()),
                "In_Degree": [in_deg.get(u, 0.0) for u in G_p.nodes()],
                "In_Degree_NonProxy": [float(indeg_nonproxy_map.get(u, 0)) for u in G_p.nodes()],
                "Out_Degree": [out_deg.get(u, 0.0) for u in G_p.nodes()],
                "PageRank": [pr.get(u, 0.0) for u in G_p.nodes()],
                "Community_ID_Global": [comm_map.get(u, -1) for u in G_p.nodes()],
            }).sort_values(
                by=["In_Degree", "In_Degree_NonProxy", "PageRank"], ascending=[False, False, False]
            ).reset_index(drop=True)

            top5 = p_df.head(5).copy()
            top5.insert(0, "Rank_in_Window", range(1, len(top5) + 1))
            top5.insert(0, "Rentang_Tanggal", f"{d_start} s.d. {d_end}")
            top5.insert(0, "Window", win_name)
            phase_kol_rows.append(top5)

            top1_user = top5.iloc[0]["Username"]
            top1_indeg = int(top5.iloc[0]["In_Degree"])

            p_np_sorted = p_df.sort_values(
                by=["In_Degree_NonProxy", "PageRank"], ascending=[False, False]
            )
            top1_np_user = p_np_sorted.iloc[0]["Username"]
            top1_np_indeg = int(p_np_sorted.iloc[0]["In_Degree_NonProxy"])
        else:
            p_comms, p_mod = [], 0.0
            top1_user, top1_indeg, top1_np_user, top1_np_indeg = "-", 0, "-", 0

        temporal_summary_rows.append({
            "Fase": win_name,
            "Rentang_Tanggal": f"{d_start} s.d. {d_end}",
            "Interaksi_Mentah": raw_interactions,
            "Interaksi_NonProxy": nonproxy_interactions,
            "Total_Nodes": n_nodes,
            "Total_Edges": n_edges,
            "Jumlah_Komunitas_Louvain": len(p_comms),
            "Modularity_Q": round(p_mod, 4),
            "Top_1_KOL": top1_user,
            "Top_1_In_Degree": top1_indeg,
            "Top_1_KOL_NonProxy": top1_np_user,
            "Top_1_In_Degree_NonProxy": top1_np_indeg,
        })

    df_temporal_summary = pd.DataFrame(temporal_summary_rows)
    df_phase_kol = pd.concat(phase_kol_rows, ignore_index=True) if phase_kol_rows else pd.DataFrame()
    print(f"  -> Selesai: {len(windows)} windows dihitung ({len(et_active):,} interaksi aktif).")

    # =========================================================================
    # BAGIAN 2: ANALISIS SENTIMEN 3 API LLM TERPISAH + FLEISS' KAPPA
    # =========================================================================
    print("\n[2/3] Menjalankan Analisis Sentimen dengan 3 API LLM Terpisah & Fleiss' Kappa...")
    annotators = resolve_3_llm_annotators()
    for i, a in enumerate(annotators, 1):
        print(f"  - Anotator {i}: {a['label']}")

    tweets_df = pd.read_csv(raw_file, dtype=str, keep_default_na=False)
    is_rt = tweets_df["is_retweet"].astype(str).str.strip().str.lower().eq("true")
    orig_tweets = tweets_df[~is_rt].drop_duplicates(subset=["tweet_id"]).copy()
    orig_tweets["author_clean"] = orig_tweets["author_username"].map(norm_user)
    orig_tweets = orig_tweets[orig_tweets["author_clean"] != ""].reset_index(drop=True)
    orig_tweets["clean_text"] = orig_tweets["text"].map(clean_text_for_sentiment)

    if test_limit is not None and test_limit > 0:
        print(f"\n[MODE UJI] Hanya memproses {test_limit} teks unik pertama (tidak menimpa cache penuh/Excel).")
        a1, a2, a3, fin = run_3_llm_annotators(
            orig_tweets["clean_text"].tolist(),
            sent_unique_cache,
            annotators,
            limit_unique=test_limit,
        )
        orig_tweets["Annotator_1"] = a1
        orig_tweets["Annotator_2"] = a2
        orig_tweets["Annotator_3"] = a3
        orig_tweets["Final_Sentiment"] = fin
        k_test = compute_fleiss_kappa_metrics(orig_tweets)
        print(f"\n[HASIL UJI {k_test['n_items']} TWEET] Fleiss' Kappa = {k_test['kappa']:.4f} ({k_test['kappa_pct']}%) "
              f"| 3/3 Setuju: {k_test['unanimous_pct']}% | {k_test['interp_short']}")
        return

    a1, a2, a3, fin = run_3_llm_annotators(
        orig_tweets["clean_text"].tolist(),
        sent_unique_cache,
        annotators,
    )
    orig_tweets["Annotator_1"] = a1
    orig_tweets["Annotator_2"] = a2
    orig_tweets["Annotator_3"] = a3
    orig_tweets["Final_Sentiment"] = fin
    orig_tweets[["tweet_id", "Annotator_1", "Annotator_2", "Annotator_3", "Final_Sentiment"]].to_csv(
        sent_cache_file, index=False, encoding="utf-8"
    )

    kappa_info = compute_fleiss_kappa_metrics(orig_tweets)

    print("\n" + "-" * 94)
    print("   HASIL UJI RELIABILITAS ANTAR-ANOTATOR (3 API LLM TERPISAH / FLEISS' KAPPA)")
    print("-" * 94)
    print(f"  - Jumlah Tweet Asli Dianotasi          : {kappa_info['n_items']:,} tweet")
    print(f"  - Anotator 1                           : {annotators[0]['label']}")
    print(f"  - Anotator 2                           : {annotators[1]['label']}")
    print(f"  - Anotator 3                           : {annotators[2]['label']}")
    print(f"  - Kesepakatan Bulat (3/3 Setuju)       : {kappa_info['unanimous_cnt']:,} tweet ({kappa_info['unanimous_pct']:.2f}%)")
    print(f"  - Kesepakatan Mayoritas (>= 2/3 Setuju): {kappa_info['unanimous_cnt'] + kappa_info['partial_cnt']:,} tweet ({kappa_info['majority_pct']:.2f}%)")
    print(f"  - Pairwise Agreement (A1-A2 / A1-A3 / A2-A3): {kappa_info['p12']:.2f}% / {kappa_info['p13']:.2f}% / {kappa_info['p23']:.2f}%")
    print(f"  - Nilai Fleiss' Kappa (\u03ba)              : {kappa_info['kappa']:.4f} ({kappa_info['kappa_pct']:.2f}%)")
    print(f"  - Interpretasi (Landis & Koch, 1977)   : {kappa_info['interpretation']}")
    print("-" * 94)

    orig_tweets["Community_ID"] = orig_tweets["author_clean"].map(comm_map).fillna(-1).astype(int)

    kol_excel = os.path.join(out_dir, "kol_analysis_result.xlsx")
    comm_leader_map = {}
    if os.path.exists(kol_excel):
        try:
            kdf = pd.read_excel(kol_excel, sheet_name="KOL Ranking Global")
            for cid, grp in kdf.groupby("Community_ID"):
                comm_leader_map[int(cid)] = str(grp.iloc[0]["Username"])
        except Exception:
            pass

    comm_sentiment_rows = []
    comm_dominant_map = {}

    for cid in range(10):
        sub_t = orig_tweets[orig_tweets["Community_ID"] == cid]
        n_tweets = len(sub_t)
        val_cnt = sub_t["Final_Sentiment"].value_counts()
        n_pos = int(val_cnt.get("Positif", 0))
        n_neu = int(val_cnt.get("Netral", 0))
        n_neg = int(val_cnt.get("Negatif", 0))

        pct_pos = round((n_pos / n_tweets) * 100, 2) if n_tweets > 0 else 0.0
        pct_neu = round((n_neu / n_tweets) * 100, 2) if n_tweets > 0 else 0.0
        pct_neg = round((n_neg / n_tweets) * 100, 2) if n_tweets > 0 else 0.0

        if n_tweets > 0:
            dom_sent = max([("Negatif", n_neg), ("Netral", n_neu), ("Positif", n_pos)], key=lambda x: x[1])[0]
        else:
            dom_sent = "Netral"
        comm_dominant_map[cid] = dom_sent

        top_kw = extract_top_keywords(sub_t["text"].tolist(), top_k=3)
        comm_sentiment_rows.append({
            "Community_ID": cid,
            "Community_Size": int(comm_sizes.get(cid, 0)),
            "Top_KOL_Leader": comm_leader_map.get(cid, "-"),
            "Jumlah_Tweet_Asli": n_tweets,
            "Positif_Count": n_pos,
            "Netral_Count": n_neu,
            "Negatif_Count": n_neg,
            "Positif_%": pct_pos,
            "Netral_%": pct_neu,
            "Negatif_%": pct_neg,
            "Dominant_Sentiment": dom_sent,
            "Top_3_Keywords": top_kw,
        })

    for cid, grp in orig_tweets.groupby("Community_ID"):
        if cid not in comm_dominant_map and len(grp) > 0:
            comm_dominant_map[int(cid)] = grp["Final_Sentiment"].value_counts().index[0]

    df_comm_sentiment = pd.DataFrame(comm_sentiment_rows)
    user_sent_map = (
        orig_tweets.groupby("author_clean")["Final_Sentiment"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )

    print("\n" + "=" * 125)
    print("   DISTRIBUSI SENTIMEN (MAJORITY VOTING 3 LLM API) & TOPIK PADA 10 KOMUNITAS TERBESAR")
    print("=" * 125)
    print(df_comm_sentiment[[
        "Community_ID", "Community_Size", "Top_KOL_Leader", "Jumlah_Tweet_Asli",
        "Positif_%", "Netral_%", "Negatif_%", "Dominant_Sentiment", "Top_3_Keywords"
    ]].to_string(index=False))
    print("=" * 125)

    # =========================================================================
    # BAGIAN 3: EKSPOR EXCEL (4 SHEET), K-CORE GEPHI, DAN 2 GRAFIK VISUALISASI
    # =========================================================================
    print("\n[3/3] Menyimpan Laporan Excel (lengkap dengan sheet Fleiss' Kappa), K-Core, dan Grafik...")
    edges_main = pd.read_csv(edges_file, dtype=str, keep_default_na=False)
    edges_main["Source_clean"] = edges_main["Source"].map(norm_user)
    edges_main["Target_clean"] = edges_main["Target"].map(norm_user)
    edges_main["Weight_num"] = pd.to_numeric(edges_main["Weight"], errors="coerce").fillna(1.0)

    G_main = nx.DiGraph()
    for r in edges_main.itertuples():
        if r.Source_clean and r.Target_clean and r.Source_clean != r.Target_clean:
            G_main.add_edge(r.Source_clean, r.Target_clean, weight=float(r.Weight_num))

    G_undir_main = G_main.to_undirected()
    G_undir_main.remove_edges_from(nx.selfloop_edges(G_undir_main))
    kcore_graph = nx.k_core(G_undir_main, k=2)
    core_nodes_set = set(kcore_graph.nodes())

    nodes_core_path = os.path.join(sna_dir, "nodes_core.csv")
    edges_core_path = os.path.join(sna_dir, "edges_core.csv")

    nodes_core = nodes_df[nodes_df["Id_clean"].isin(core_nodes_set)].copy()
    nodes_core["Dominant_Sentiment"] = [
        user_sent_map.get(u, comm_dominant_map.get(c, "Netral"))
        for u, c in zip(nodes_core["Id_clean"], nodes_core["Community_ID"])
    ]
    nodes_core_cols = [c for c in nodes_core.columns if c != "Id_clean"]
    nodes_core[nodes_core_cols].to_csv(nodes_core_path, index=False, encoding="utf-8")

    edges_core = edges_main[
        edges_main["Source_clean"].isin(core_nodes_set) & edges_main["Target_clean"].isin(core_nodes_set)
    ].copy()
    edges_core_cols = [c for c in edges_main.columns if c not in ("Source_clean", "Target_clean", "Weight_num")]
    edges_core[edges_core_cols].to_csv(edges_core_path, index=False, encoding="utf-8")

    meta_temporal = pd.DataFrame([
        {
            "Fase": "INFO TOTAL (3 EQUAL WINDOWS)",
            "Rentang_Tanggal": "2026-10-27 s.d. 2026-11-01 (6 Hari Aktif)",
            "Interaksi_Mentah": len(et_active),
            "Interaksi_NonProxy": int((~et_active["is_proxy"]).sum()),
        },
        {
            "Fase": "INFO DI LUAR WINDOW",
            "Rentang_Tanggal": "Di luar 2026-10-27 s.d. 2026-11-01",
            "Interaksi_Mentah": outside_edges_count,
            "Interaksi_NonProxy": int((~et_df[~active_mask]["is_proxy"]).sum()),
        },
    ])
    df_temporal_out = pd.concat([df_temporal_summary, meta_temporal], ignore_index=True)

    df_kappa_summary = pd.DataFrame([
        {"Parameter Uji Reliabilitas": "Metode Uji Reliabilitas", "Nilai": "Fleiss' Kappa (Fleiss, 1971) - 3 LLM Raters (3 Kelas: Positif, Netral, Negatif)"},
        {"Parameter Uji Reliabilitas": "Jumlah Dokumen (Tweet Asli Unik)", "Nilai": kappa_info["n_items"]},
        {"Parameter Uji Reliabilitas": "Anotator 1", "Nilai": annotators[0]["label"]},
        {"Parameter Uji Reliabilitas": "Anotator 2", "Nilai": annotators[1]["label"]},
        {"Parameter Uji Reliabilitas": "Anotator 3", "Nilai": annotators[2]["label"]},
        {"Parameter Uji Reliabilitas": "Metode Keputusan Akhir (Final_Sentiment)", "Nilai": "Majority Voting (Minimal 2 dari 3 Anotator Setuju)"},
        {"Parameter Uji Reliabilitas": "Kesepakatan Bulat (3/3 Anotator Setuju)", "Nilai": f"{kappa_info['unanimous_cnt']} ({kappa_info['unanimous_pct']}%)"},
        {"Parameter Uji Reliabilitas": "Kesepakatan Mayoritas (2/3 Anotator Setuju)", "Nilai": f"{kappa_info['partial_cnt']} ({round(kappa_info['partial_cnt']/kappa_info['n_items']*100, 2)}%)"},
        {"Parameter Uji Reliabilitas": "Pairwise Agreement (A1-A2 / A1-A3 / A2-A3)", "Nilai": f"{kappa_info['p12']}% / {kappa_info['p13']}% / {kappa_info['p23']}%"},
        {"Parameter Uji Reliabilitas": "Nilai Fleiss' Kappa (Desimal)", "Nilai": round(kappa_info["kappa"], 4)},
        {"Parameter Uji Reliabilitas": "Nilai Fleiss' Kappa (Persentase)", "Nilai": f"{kappa_info['kappa_pct']}%"},
        {"Parameter Uji Reliabilitas": "Interpretasi Skala Landis & Koch (1977)", "Nilai": kappa_info["interpretation"]},
    ])

    re_ctrl = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    df_sample_annot = orig_tweets[[
        "tweet_id", "author_clean", "Community_ID", "text",
        "Annotator_1", "Annotator_2", "Annotator_3", "Final_Sentiment"
    ]].head(500).copy()
    df_sample_annot["text"] = df_sample_annot["text"].map(lambda s: re_ctrl.sub("", str(s)))

    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        df_temporal_out.to_excel(writer, sheet_name="Temporal Summary", index=False)
        df_phase_kol.to_excel(writer, sheet_name="Top KOL per Fase", index=False)
        df_comm_sentiment.to_excel(writer, sheet_name="Sentiment per Community", index=False)
        df_kappa_summary.to_excel(writer, sheet_name="Fleiss Kappa & Agreement", index=False, startrow=0)
        df_sample_annot.to_excel(
            writer, sheet_name="Fleiss Kappa & Agreement", index=False, startrow=len(df_kappa_summary) + 3
        )

    temp_chart_path = os.path.join(out_dir, "temporal_evolution_chart.png")
    sent_chart_path = os.path.join(out_dir, "community_sentiment_chart.png")
    plot_temporal_evolution(df_temporal_summary, temp_chart_path)
    plot_community_sentiment(df_comm_sentiment, kappa_info, sent_chart_path)

    print(f"  - Cache 3 LLM tersimpan di        : '{sent_cache_file}'")
    print(f"  - Laporan Excel (4 sheets) di     : '{output_excel}'")
    print(f"  - Grafik Sentimen Komunitas di    : '{sent_chart_path}'")
    print("\n[V] Selesai! Analisis Sentimen 3 API LLM & Fleiss' Kappa berhasil dijalankan.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=int, default=None, help="Uji cepat pada N teks unik pertama")
    args = parser.parse_args()
    analyze_temporal_and_sentiment(test_limit=args.test)
