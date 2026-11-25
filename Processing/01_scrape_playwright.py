"""
Scraper X v3 - SNA (KOL, komunitas, sentimen, temporal)

Playwright membuka & scroll x.com, lalu script "menguping" respons JSON dari
API internal x.com (GraphQL: SearchTimeline, TweetDetail, Retweeters).
Ini BUKAN API resmi, tidak perlu API key.

Tahapan:
1. Search per hari pakai since:YYYY-MM-DD until:YYYY-MM-DD (bisa dilewati: SKIP_SEARCH)
2. Buka thread terpopuler        -> reply  (edge reply)
3. Buka daftar quote terpopuler  -> quote  (edge quote)
4. Buka daftar retweeter         -> retweet (edge retweet)

Fitur resume: jika raw_tweets_v3.csv / users_v3.csv sudah ada, isinya dimuat dulu
lalu data baru DITAMBAHKAN (data lama tidak hilang).

Output (folder Processing/):
- raw_tweets_v3.csv : satu baris per tweet / retweet
- users_v3.csv      : profil akun (follower, following, dll) untuk analisis KOL
created_at disimpan dalam WIB (contoh: 2026-10-28T21:05:00+07:00).

Konfigurasi : config.py      | Token : .env (X_AUTH_TOKEN, X_CT0)
Cara pakai  : python Processing/01_scrape_playwright.py
"""

import asyncio
import html
import os
import random
import re
import sys
import time
import urllib.parse
from datetime import datetime, timedelta, timezone

import pandas as pd
from playwright.async_api import async_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (  # noqa: E402
    AUTH_TOKEN, CT0, QUERY, START_DATE, END_DATE, SEARCH_TABS,
    SKIP_SEARCH, RUN_THREADS, RUN_QUOTES, RUN_RETWEETERS,
    MAX_SCROLL_SEARCH, MAX_SCROLL_THREAD, MAX_SCROLL_LIST, MAX_NO_NEW,
    TOP_N_THREADS, TOP_N_QUOTES, TOP_N_RETWEETERS,
    OUTPUT_CSV, USERS_CSV, HEADLESS,
)

# Pastikan output UTF-8 di Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

WIB = timezone(timedelta(hours=7))
GRAPHQL_OPS = ("SearchTimeline", "TweetDetail", "Retweeters")
TARGET_TAGS = set(re.findall(r"#(\w+)", QUERY.lower()))
MENTION_RE = re.compile(r"@([A-Za-z0-9_]{1,15})")
HASHTAG_RE = re.compile(r"#(\w+)")
LEADING_MENTIONS_RE = re.compile(r"^(?:@[A-Za-z0-9_]{1,15}\s+)+")
RETRY_BTN_RE = re.compile(r"^(Retry|Coba lagi)$", re.IGNORECASE)
EXPAND_BTN_RE = re.compile(r"(Show|Tampilkan).*(repl|balasan|spam)", re.IGNORECASE)

TWEET_INT_COLS = ["reply_count", "retweet_count", "quote_count", "likes_count", "view_count"]
USER_INT_COLS = ["followers_count", "following_count", "tweet_count"]


# ----------------------- helper JSON -----------------------
def unwrap(res):
    """Tweet kadang dibungkus TweetWithVisibilityResults -> ambil isinya."""
    if isinstance(res, dict) and res.get("__typename") == "TweetWithVisibilityResults":
        res = res.get("tweet")
    return res if isinstance(res, dict) else {}


def user_of(tweet):
    return unwrap(((tweet.get("core") or {}).get("user_results") or {}).get("result"))


def screen_name(user):
    """Ambil screen_name dari user object. Prioritaskan legacy (lebih reliable)."""
    return (user.get("legacy") or {}).get("screen_name") or \
           (user.get("core") or {}).get("screen_name") or ""


def to_wib(created_at):
    """'Wed Oct 28 14:05:00 +0000 2026' -> '2026-10-28T21:05:00+07:00'."""
    try:
        return datetime.strptime(created_at, "%a %b %d %H:%M:%S %z %Y").astimezone(WIB).isoformat()
    except (TypeError, ValueError):
        return ""


def tweet_text(tweet):
    """Teks lengkap (termasuk tweet panjang/note_tweet), tanpa prefix '@a @b' reply."""
    note = ((((tweet.get("note_tweet") or {}).get("note_tweet_results") or {}).get("result")) or {}).get("text")
    legacy = tweet.get("legacy") or {}
    text = html.unescape(note or legacy.get("full_text", ""))
    if legacy.get("in_reply_to_status_id_str"):
        text = LEADING_MENTIONS_RE.sub("", text)
    return text.strip()


def safe_int(val):
    """Parse integer dari API/CSV yang mungkin string, berkoma, atau kosong."""
    if val is None:
        return 0
    s = str(val).replace(",", "").strip()
    if s.endswith(".0"):
        s = s[:-2]
    return int(s) if s.isdigit() else 0


def to_bool(val):
    return str(val).strip().lower() == "true"


def save_csv_atomic(records, path):
    """Tulis ke file sementara dulu lalu ganti -> CSV lama tidak rusak kalau script terhenti."""
    tmp = path + ".tmp"
    pd.DataFrame(records).to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


# ----------------------- collector -----------------------
class Collector:
    def __init__(self):
        self.rows = {}           # (tweet_id, author_username) -> row
        self.users = {}          # username -> profil
        self.label = ""          # sumber data saat ini (search_/thread_/quotes_/retweeters_)
        self.rt_target = None    # tweet (row) yang sedang dibuka daftar retweeter-nya
        self.new_count = 0       # bertambah setiap ada baris baru
        self.pause_until = 0.0   # epoch detik; > now berarti sedang kena rate limit
        self._resume()

    # ---------- RESUME: muat data lama ----------
    def _resume(self):
        if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 10:
            df = pd.read_csv(OUTPUT_CSV, dtype=str, keep_default_na=False)
            for c in TWEET_INT_COLS:
                if c in df.columns:
                    df[c] = df[c].map(safe_int)
            if "is_retweet" in df.columns:
                df["is_retweet"] = df["is_retweet"].map(to_bool)
            for row in df.to_dict("records"):
                self.rows[(row["tweet_id"], row["author_username"])] = row
            print(f"[resume] {len(self.rows)} baris dimuat dari {os.path.basename(OUTPUT_CSV)}")

        if os.path.exists(USERS_CSV) and os.path.getsize(USERS_CSV) > 10:
            du = pd.read_csv(USERS_CSV, dtype=str, keep_default_na=False)
            for c in USER_INT_COLS:
                if c in du.columns:
                    du[c] = du[c].map(safe_int)
            if "verified" in du.columns:
                du["verified"] = du["verified"].map(to_bool)
            for u in du.to_dict("records"):
                self.users[u["username"]] = u
            print(f"[resume] {len(self.users)} akun dimuat dari {os.path.basename(USERS_CSV)}")

    # dipanggil Playwright untuk SETIAP respons jaringan
    async def on_response(self, resp):
        try:
            if "/i/api/graphql/" not in resp.url:
                return
            op = next((o for o in GRAPHQL_OPS if f"/{o}" in resp.url), None)
            if not op:
                return
            self._check_rate_limit(resp)
            if resp.status != 200:
                return
            self.walk(await resp.json(), op)
        except Exception:
            pass  # respons yang gagal dibaca dilewati saja

    def _check_rate_limit(self, resp):
        h = resp.headers
        remaining = h.get("x-rate-limit-remaining", "")
        reset = h.get("x-rate-limit-reset", "")
        if resp.status == 429 or (remaining.isdigit() and int(remaining) <= 1):
            until = float(reset) if reset.isdigit() else time.time() + 15 * 60
            self.pause_until = max(self.pause_until, until + 5)

    def walk(self, node, op):
        """Telusuri JSON secara rekursif, ambil semua objek Tweet & User."""
        if isinstance(node, dict):
            legacy = node.get("legacy")
            if isinstance(legacy, dict) and "rest_id" in node and "full_text" in legacy:
                self.add_tweet(node)
            elif "rest_id" in node and (
                node.get("__typename") == "User"
                or isinstance(node.get("relationship_counts"), dict)
                or (isinstance(legacy, dict) and "followers_count" in legacy)
            ):
                self.add_user(node, op)
            for v in node.values():
                self.walk(v, op)
        elif isinstance(node, list):
            for v in node:
                self.walk(v, op)

    def _put(self, row):
        key = (row["tweet_id"], row["author_username"])
        if key in self.rows:
            return
        row["source"] = self.label
        self.rows[key] = row
        self.new_count += 1

    def add_user(self, u, op):
        name = screen_name(u)
        if not name:
            return
        legacy = u.get("legacy") or {}
        core = u.get("core") or {}
        rel = u.get("relationship_counts") or {}
        t_cnt = u.get("tweet_counts") or {}
        bio = u.get("profile_bio") or {}
        loc = u.get("location") or {}
        ver = u.get("verification") or {}

        self.users[name] = {
            "username": name,
            "user_id": u.get("rest_id", ""),
            "display_name": core.get("name") or legacy.get("name", ""),
            "followers_count": safe_int(rel.get("followers", legacy.get("followers_count", 0))),
            "following_count": safe_int(rel.get("following", legacy.get("friends_count", 0))),
            "tweet_count": safe_int(t_cnt.get("tweets", legacy.get("statuses_count", 0))),
            "verified": bool(u.get("is_blue_verified") or ver.get("verified") or legacy.get("verified")),
            "account_created": to_wib(core.get("created_at") or legacy.get("created_at")),
            "location": (loc.get("location") if isinstance(loc, dict) else "") or legacy.get("location", ""),
            "description": bio.get("description") or legacy.get("description", ""),
        }
        # Di halaman /retweets, setiap user yang muncul = retweeter tweet target.
        # X tidak memberi waktu retweet -> pakai waktu tweet asli (proxy temporal).
        if op == "Retweeters" and self.rt_target:
            t = self.rt_target
            self._put(self._retweet_row(name, u.get("rest_id", ""), t, created_at=t["created_at"]))

    def _retweet_row(self, retweeter, retweeter_id, orig, created_at):
        return {
            "tweet_id": orig["tweet_id"],
            "url": orig["url"],
            "author_username": retweeter,
            "author_id": retweeter_id,
            "text": orig["text"],
            "created_at": created_at,
            "lang": orig["lang"],
            "is_retweet": True,
            "retweeted_username": orig["author_username"],
            "in_reply_to_username": "",
            "in_reply_to_tweet_id": "",
            "conversation_id": orig["conversation_id"],
            "quoted_username": "",
            "quoted_tweet_id": "",
            "mentioned_username": orig["mentioned_username"],
            "hashtags": orig["hashtags"],
            # metrik 0 supaya engagement tweet asli tidak ikut terhitung ke retweeter
            "reply_count": 0, "retweet_count": 0, "quote_count": 0,
            "likes_count": 0, "view_count": 0,
        }

    def tweet_row(self, t):
        legacy = t["legacy"]
        user = user_of(t)
        author = screen_name(user)
        if not author:
            return None
        self.add_user(user, "Tweet")  # simpan profil penulis -> users_v3.csv
        text = tweet_text(t)
        quoted = unwrap((t.get("quoted_status_result") or {}).get("result"))
        # Exclude author sendiri DAN reply target dari daftar mention
        reply_target = (legacy.get("in_reply_to_screen_name") or "").lower()
        mentions = [m for m in MENTION_RE.findall(text)
                    if m.lower() != author.lower() and m.lower() != reply_target]
        views = (t.get("views") or {}).get("count") or 0
        return {
            "tweet_id": t["rest_id"],
            "url": f"https://x.com/{author}/status/{t['rest_id']}",
            "author_username": author,
            "author_id": user.get("rest_id", ""),
            "text": text,
            "created_at": to_wib(legacy.get("created_at")),
            "lang": legacy.get("lang", ""),
            "is_retweet": False,
            "retweeted_username": "",
            "in_reply_to_username": legacy.get("in_reply_to_screen_name") or "",
            "in_reply_to_tweet_id": legacy.get("in_reply_to_status_id_str") or "",
            "conversation_id": legacy.get("conversation_id_str", ""),
            "quoted_username": screen_name(user_of(quoted)) if quoted else "",
            "quoted_tweet_id": legacy.get("quoted_status_id_str") or "",
            "mentioned_username": ",".join(dict.fromkeys(mentions)),
            "hashtags": ",".join(dict.fromkeys(h.lower() for h in HASHTAG_RE.findall(text))),
            "reply_count": legacy.get("reply_count", 0),
            "retweet_count": legacy.get("retweet_count", 0),
            "quote_count": legacy.get("quote_count", 0),
            "likes_count": legacy.get("favorite_count", 0),
            "view_count": safe_int(views),
        }

    def add_tweet(self, t):
        rt = unwrap((t["legacy"].get("retweeted_status_result") or {}).get("result"))
        if rt.get("legacy"):
            # Ini retweet: tweet aslinya akan ikut tersimpan lewat rekursi walk()
            orig = self.tweet_row(rt)
            retweeter = user_of(t)
            if orig and screen_name(retweeter):
                self.add_user(retweeter, "Tweet")
                self._put(self._retweet_row(screen_name(retweeter), retweeter.get("rest_id", ""),
                                            orig, to_wib(t["legacy"].get("created_at"))))
            return
        row = self.tweet_row(t)
        if row:
            self._put(row)

    def candidates(self, metric, n):
        """Tweet asli dengan metric tertinggi (untuk tahap 2-4).
        Jika QUERY memakai hashtag, hanya tweet yang memuat hashtag target.
        Jika QUERY kata kunci biasa (TARGET_TAGS kosong), filter hashtag dilewati."""
        rows = []
        for r in self.rows.values():
            if r["is_retweet"] or safe_int(r.get(metric)) <= 0:
                continue
            if TARGET_TAGS and not (TARGET_TAGS & set(str(r.get("hashtags", "")).split(","))):
                continue
            rows.append(r)
        return sorted(rows, key=lambda r: safe_int(r.get(metric)), reverse=True)[:n]

    def save(self):
        save_csv_atomic(list(self.rows.values()), OUTPUT_CSV)
        save_csv_atomic(list(self.users.values()), USERS_CSV)


# ----------------------- browser -----------------------
async def click_retry(page):
    btn = page.get_by_role("button", name=RETRY_BTN_RE)
    if await btn.count() > 0:
        try:
            await btn.first.click(timeout=3000)
            await asyncio.sleep(random.uniform(3, 5))
            return True
        except Exception:
            pass
    return False


async def click_expanders(page):
    """Di thread: klik 'Show more replies' / 'Show probable spam' / dll."""
    btns = page.get_by_role("button", name=EXPAND_BTN_RE)
    for i in range(min(await btns.count(), 3)):
        try:
            await btns.nth(i).click(timeout=3000)
            await asyncio.sleep(random.uniform(1.5, 2.5))
        except Exception:
            pass


async def wait_rate_limit(col, page=None):
    wait = col.pause_until - time.time()
    if wait <= 0:
        return
    print(f"  ...kena rate limit, tunggu {wait / 60:.1f} menit "
          f"(sampai {datetime.fromtimestamp(col.pause_until, WIB):%H:%M} WIB)")
    await asyncio.sleep(wait)
    if page is not None:
        await click_retry(page)


async def crawl(page, col, url, label, max_scroll, expand_replies=False):
    """Buka url, scroll sampai tidak ada data baru. Data ditangkap oleh col.on_response."""
    col.label = label
    start_count = col.new_count
    await wait_rate_limit(col)
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=60000)
    except Exception as e:
        print(f"[{label}] gagal membuka halaman: {e}")
        return 0
    await asyncio.sleep(random.uniform(4, 6))

    no_new = 0
    for _ in range(max_scroll):
        await wait_rate_limit(col, page)
        before = col.new_count
        if expand_replies:
            await click_expanders(page)
        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await asyncio.sleep(random.uniform(2.5, 4.0))
        if col.new_count > before:
            no_new = 0
            continue
        if col.pause_until > time.time() or await click_retry(page):
            continue  # kosong karena rate limit / error, bukan karena habis
        no_new += 1
        if no_new >= MAX_NO_NEW:
            break

    got = col.new_count - start_count
    print(f"[{label}] +{got} baris (total {len(col.rows)})")
    return got


async def main():
    if not AUTH_TOKEN or not CT0:
        raise SystemExit("X_AUTH_TOKEN / X_CT0 belum diisi. Buat file Processing/.env (lihat .env.example).")

    col = Collector()
    if SKIP_SEARCH and not col.rows:
        raise SystemExit(f"SKIP_SEARCH=True tapi {os.path.basename(OUTPUT_CSV)} belum ada/kosong. "
                         "Set SKIP_SEARCH=False di config.py untuk menjalankan Tahap 1.")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=HEADLESS)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
        await context.add_cookies([
            {"name": n, "value": v, "domain": d, "path": "/", "secure": True}
            for n, v in (("auth_token", AUTH_TOKEN), ("ct0", CT0))
            for d in (".x.com", ".twitter.com")
        ])
        page = await context.new_page()
        page.on("response", col.on_response)

        # ---------- TAHAP 1: search per hari ----------
        if not SKIP_SEARCH:
            current = START_DATE
            while current < END_DATE:
                nxt = current + timedelta(days=1)
                q = f"{QUERY} since:{current} until:{nxt}"
                for tab in SEARCH_TABS:
                    url = f"https://x.com/search?q={urllib.parse.quote(q)}&src=typed_query&f={tab}"
                    print(f"\n[*] Searching: {current} (tab={tab})  Query: {q}")
                    await crawl(page, col, url, f"search_{current}_{tab}", MAX_SCROLL_SEARCH)
                    col.save()
                    await asyncio.sleep(random.uniform(3, 6))
                current = nxt
        else:
            print("[*] Tahap 1 (search) dilewati (SKIP_SEARCH=True)")

        # ---------- TAHAP 2: reply dari thread terpopuler ----------
        if RUN_THREADS:
            targets = col.candidates("reply_count", TOP_N_THREADS)
            print(f"\nTahap 2: reply dari {len(targets)} thread")
            for i, r in enumerate(targets, 1):
                print(f"  [{i}/{len(targets)}] {r['url']} (reply_count={r['reply_count']})")
                await crawl(page, col, r["url"], f"thread_{r['tweet_id']}", MAX_SCROLL_THREAD,
                            expand_replies=True)
                col.save()
                await asyncio.sleep(random.uniform(3, 6))

        # ---------- TAHAP 3: quote tweet ----------
        if RUN_QUOTES:
            targets = col.candidates("quote_count", TOP_N_QUOTES)
            print(f"\nTahap 3: quote dari {len(targets)} tweet")
            for i, r in enumerate(targets, 1):
                print(f"  [{i}/{len(targets)}] {r['url']} (quote_count={r['quote_count']})")
                await crawl(page, col, r["url"] + "/quotes", f"quotes_{r['tweet_id']}", MAX_SCROLL_LIST)
                col.save()
                await asyncio.sleep(random.uniform(3, 6))

        # ---------- TAHAP 4: retweeter ----------
        if RUN_RETWEETERS:
            targets = col.candidates("retweet_count", TOP_N_RETWEETERS)
            print(f"\nTahap 4: retweeter dari {len(targets)} tweet")
            for i, r in enumerate(targets, 1):
                print(f"  [{i}/{len(targets)}] {r['url']} (retweet_count={r['retweet_count']})")
                col.rt_target = r
                await crawl(page, col, r["url"] + "/retweets", f"retweeters_{r['tweet_id']}", MAX_SCROLL_LIST)
                col.rt_target = None
                col.save()
                await asyncio.sleep(random.uniform(3, 6))

        await browser.close()

    col.save()
    out = pd.DataFrame(list(col.rows.values()))
    print(f"\n{'=' * 60}")
    print(f"Selesai: {len(out)} baris -> {OUTPUT_CSV}\n         {len(col.users)} akun  -> {USERS_CSV}")
    if not out.empty:
        print("\nSebaran per hari (WIB):")
        print(out[out["created_at"] != ""].groupby(out["created_at"].str[:10]).size().to_string())
        print("\nPerkiraan edge:")
        print(f"  reply   : {(out['in_reply_to_username'] != '').sum()}")
        print(f"  quote   : {(out['quoted_username'] != '').sum()}")
        print(f"  retweet : {out['is_retweet'].sum()}")
        print(f"  mention : {(out['mentioned_username'] != '').sum()} tweet")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    asyncio.run(main())
