import os
import re
import pandas as pd

# ================= KONFIGURASI =================
PROC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PROC_DIR)
SNA_DIR = os.path.join(ROOT_DIR, "SNA")
OUT_DIR = os.path.join(ROOT_DIR, "Output")
os.makedirs(SNA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

RAW_CSV = os.path.join(PROC_DIR, "raw_tweets_v3.csv")
USERS_CSV = os.path.join(PROC_DIR, "users_v3.csv")

# Konvensi arah (tulis juga di BAB 3): panah = dari yang MELAKUKAN ke yang DITUJU
#   retweet: retweeter -> penulis asli | reply: pembalas -> penulis yang dibalas
#   quote  : pengutip  -> penulis yang dikutip | mention: penulis -> akun di-mention
TYPE_WEIGHT = {"retweet": 1, "reply": 1, "quote": 1, "mention": 1}  # ubah kalau mau beda bobot
# ===============================================

def norm_user(x):
    return str(x).strip().lstrip("@").lower()

def clean(s):  # buang karakter kontrol yang bikin Excel error
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(s))

# 1. Baca data (semua string dulu, supaya ID panjang tidak rusak)
if not os.path.exists(RAW_CSV) or os.path.getsize(RAW_CSV) <= 10:
    raise SystemExit(f"[!] File {RAW_CSV} tidak ditemukan atau kosong. Jalankan 01_scrape_playwright.py dulu.")

df = pd.read_csv(RAW_CSV, dtype=str, keep_default_na=False)
for c in ["reply_count", "retweet_count", "quote_count", "likes_count", "view_count"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    else:
        df[c] = 0

df["is_retweet"] = df["is_retweet"].str.lower().eq("true")
df["created_dt"] = pd.to_datetime(df["created_at"], format="ISO8601", errors="coerce")
df = df[df["author_username"].str.strip() != ""].copy()
df = df.drop_duplicates(subset=["tweet_id", "author_username"], keep="first").copy()

# Retweet dari daftar retweeter memakai waktu tweet asli (ditandai proxy)
orig_time = (df[~df["is_retweet"]].drop_duplicates("tweet_id")
               .set_index("tweet_id")["created_dt"])
from_retweeters = df["source"].str.startswith("retweeters_", na=False) if "source" in df.columns else False
miss = df["is_retweet"] & df["created_dt"].isna()
df.loc[miss, "created_dt"] = df.loc[miss, "tweet_id"].map(orig_time)
df["time_is_proxy"] = miss | (df["is_retweet"] & from_retweeters)

# 2. Ekstrak edge: satu baris per interaksi (belum diagregasi, masih ada waktunya)
rows = []
def add(src, tgt, kind, r):
    s, t = norm_user(src), norm_user(tgt)
    if s and t and s != t:                      # buang kosong dan self-loop
        rows.append((s, t, kind, r.created_dt, r.time_is_proxy, r.tweet_id))

for r in df.itertuples():
    if r.is_retweet:
        add(r.author_username, getattr(r, "retweeted_username", ""), "retweet", r)
        continue                                # baris retweet hanya jadi edge retweet
    add(r.author_username, getattr(r, "in_reply_to_username", ""), "reply", r)
    add(r.author_username, getattr(r, "quoted_username", ""), "quote", r)
    mentioned = getattr(r, "mentioned_username", "")
    for m in filter(None, str(mentioned).split(",")):
        add(r.author_username, m, "mention", r)

edges_t = pd.DataFrame(rows, columns=["Source", "Target", "Interaction",
                                      "created_at", "time_is_proxy", "tweet_id"])
edges_t["date"] = pd.to_datetime(edges_t["created_at"], errors="coerce").dt.date

# 3. Agregasi: bobot = jumlah interaksi (dikali bobot jenis)
cnt = (edges_t.groupby(["Source", "Target", "Interaction"]).size()
       .unstack(fill_value=0).reindex(columns=list(TYPE_WEIGHT), fill_value=0))
cnt.columns = [f"n_{c}" for c in cnt.columns]
edges = cnt.reset_index()
edges["Weight"] = sum(edges[f"n_{k}"] * w for k, w in TYPE_WEIGHT.items())
edges["Type"] = "Directed"

net = edges_t.groupby(["Source", "Target", "Interaction"]).size().reset_index(name="n")
net["Weight"] = net["n"] * net["Interaction"].map(TYPE_WEIGHT)
net["Label"] = net["Source"] + " -> " + net["Target"]
net["Dimensi Relasi"] = net["Interaction"].str.capitalize()
net["Direction"], net["Bipartite"] = "Directed", "No"
net = net[["Label", "Source", "Target", "Dimensi Relasi", "Weight", "Direction", "Bipartite"]]

# 4. Node + atribut akun (untuk analisis KOL)
if os.path.exists(USERS_CSV) and os.path.getsize(USERS_CSV) > 10:
    try:
        users = pd.read_csv(USERS_CSV, dtype=str, keep_default_na=False)
        users["Id"] = users["username"].map(norm_user)
        for c in ["followers_count", "following_count", "tweet_count"]:
            if c in users.columns:
                users[c] = pd.to_numeric(users[c], errors="coerce").fillna(0).astype(int)
        users = users.drop_duplicates("Id")
    except Exception:
        users = pd.DataFrame(columns=["Id", "display_name", "followers_count", "following_count", "tweet_count", "verified"])
else:
    users = pd.DataFrame(columns=["Id", "display_name", "followers_count", "following_count", "tweet_count", "verified"])

ids = pd.Index(pd.concat([edges["Source"], edges["Target"]]).unique(), name="Id")
cols_to_merge = [c for c in ["Id", "display_name", "followers_count", "following_count", "tweet_count", "verified"] if c in users.columns]
nodes = ids.to_frame(index=False).merge(users[cols_to_merge], on="Id", how="left")
nodes["Label"] = nodes["Id"]

# 5. Raw data post vs comment (hanya tweet asli, retweet tidak dihitung)
orig = df[~df["is_retweet"]]
in_reply_id = orig["in_reply_to_tweet_id"] if "in_reply_to_tweet_id" in orig.columns else ""
is_reply = in_reply_id != ""
p, c = orig[~is_reply], orig[is_reply]

conv_id = c["conversation_id"] if "conversation_id" in c.columns else c["tweet_id"]

posts = pd.DataFrame({"PostId": p["tweet_id"], "TextPost": p["text"].map(clean),
                      "UserNamePost": p["author_username"], "CreatedDate": p["created_at"],
                      "NumberLike": p["likes_count"], "NumberComment": p["reply_count"],
                      "NumberRepost": p["retweet_count"]})
comments = pd.DataFrame({"CommentId": c["tweet_id"], "PostId": conv_id,
                         "TextComment": c["text"].map(clean),
                         "UserNameComment": c["author_username"], "CommentDate": c["created_at"],
                         "NumberLike": c["likes_count"], "NumberReply": c["reply_count"]})

# 6. Ekspor
nodes.to_csv(os.path.join(SNA_DIR, "nodes.csv"), index=False, encoding="utf-8")
edges.to_csv(os.path.join(SNA_DIR, "edges.csv"), index=False, encoding="utf-8")          # untuk Gephi
edges_t.to_csv(os.path.join(SNA_DIR, "edges_temporal.csv"), index=False, encoding="utf-8")  # untuk jendela waktu
with pd.ExcelWriter(os.path.join(OUT_DIR, "deliverable_sna.xlsx"), engine="openpyxl") as w:
    net.to_excel(w, sheet_name="Network Data", index=False)
    posts.to_excel(w, sheet_name="Raw Data Post", index=False)
    comments.to_excel(w, sheet_name="Raw Data Comment", index=False)

# 7. Ringkasan cepat
print(f"Baris mentah: {len(df)} (retweet: {df['is_retweet'].sum()})")
print(f"Node: {len(nodes)} | pasangan edge: {len(edges)} | akun tanpa profil: {nodes['followers_count'].isna().sum()}")
print("Interaksi per jenis:", edges_t["Interaction"].value_counts().to_dict())
print("Retweet dengan waktu proxy:", int(edges_t.loc[edges_t["Interaction"] == "retweet", "time_is_proxy"].sum()))
print("\nTop 10 akun paling banyak dirujuk (bobot):")
print(edges.groupby("Target")["Weight"].sum().nlargest(10).to_string())
