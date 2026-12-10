import os
import sys
import time
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Pastikan encoding console Windows mendukung karakter UTF-8
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Pastikan folder konfigurasi matplotlib tidak bermasalah di Windows
os.environ['MPLCONFIGDIR'] = os.path.join(os.environ.get('TEMP', '.'), 'matplotlib_cache')


def norm_user(x):
    """Normalisasi username menjadi lowercase tanpa @."""
    return str(x).strip().lstrip('@').lower()


def compute_ewm_topsis(df, cols):
    """
    Hitung bobot objektif menggunakan Shannon Information Entropy (EWM)
    dan skor kedekatan relatif menggunakan TOPSIS (skala 0 - 100).
    """
    X = df[cols].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.maximum(X, 0.0)
    m, n = X.shape

    # 1. Min-Max scaling untuk proporsi Shannon Entropy
    col_min = X.min(axis=0)
    col_max = X.max(axis=0)
    denom = np.where((col_max - col_min) == 0, 1.0, col_max - col_min)
    X_norm = (X - col_min) / denom

    col_sum = X_norm.sum(axis=0)
    col_sum = np.where(col_sum == 0, 1.0, col_sum)
    P = X_norm / col_sum

    # 2. Shannon Information Entropy: E_j = - (1 / ln(m)) * sum(p_ij * ln(p_ij))
    k = 1.0 / np.log(m) if m > 1 else 1.0
    with np.errstate(divide='ignore', invalid='ignore'):
        p_ln_p = np.where(P > 0, P * np.log(P), 0.0)
    E = -k * p_ln_p.sum(axis=0)
    E = np.clip(E, 0.0, 1.0)

    # 3. Derajat divergensi (d_j = 1 - E_j) & Bobot Entropy (w_j)
    d = 1.0 - E
    d_sum = d.sum()
    weights = (d / d_sum) if d_sum > 0 else np.ones(n) / n

    # 4. TOPSIS Vector Normalization
    vec_norm = np.sqrt((X ** 2).sum(axis=0))
    vec_norm = np.where(vec_norm == 0, 1.0, vec_norm)
    R = X / vec_norm

    # 5. Matriks Ternormalisasi Terbobot (V = R * w)
    V = R * weights

    # 6. Solusi Ideal Positif (A+) & Solusi Ideal Negatif (A-)
    ideal_pos = V.max(axis=0)
    ideal_neg = V.min(axis=0)

    # 7. Jarak Euclidean (D+ dan D-) & Skor Kedekatan Relatif (0 - 100)
    d_pos = np.sqrt(((V - ideal_pos) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - ideal_neg) ** 2).sum(axis=1))
    denom_topsis = d_pos + d_neg
    closeness = np.where(denom_topsis == 0, 0.0, (d_neg / denom_topsis) * 100.0)

    weights_df = pd.DataFrame({
        'Metrik': cols,
        'Shannon_Entropy_E': np.round(E, 6),
        'Divergence_d': np.round(d, 6),
        'Bobot_EWM': np.round(weights, 6),
        'Bobot_Persen': np.round(weights * 100, 2),
    })
    return closeness, weights_df


def calculate_kol_metrics():
    print("=" * 75)
    print("   SUB-TAHAP 3A: LOUVAIN COMMUNITY DETECTION & EWM-TOPSIS KOL DETECTION")
    print("=" * 75)

    # 1. TENTUKAN FILE INPUT & OUTPUT
    sna_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(sna_dir)
    proc_dir = os.path.join(root_dir, 'Processing')
    out_dir = os.path.join(root_dir, 'Output')
    os.makedirs(out_dir, exist_ok=True)

    edges_file = os.path.join(sna_dir, 'edges.csv')
    nodes_file = os.path.join(sna_dir, 'nodes.csv')
    raw_file = os.path.join(proc_dir, 'raw_tweets_v3.csv')

    if not os.path.exists(edges_file) or not os.path.exists(nodes_file):
        print("[!] Error: File 'SNA/edges.csv' atau 'SNA/nodes.csv' tidak ditemukan.")
        print("Pastikan kamu sudah menjalankan 'Processing/02_gephi_process.py' terlebih dahulu.")
        return
    if not os.path.exists(raw_file):
        print(f"[!] Error: File tweet mentah ('{raw_file}') tidak ditemukan.")
        return

    print(f"[*] Membaca 'SNA/edges.csv', 'SNA/nodes.csv', dan 'Processing/raw_tweets_v3.csv'...")
    edges_df = pd.read_csv(edges_file, dtype=str, keep_default_na=False)
    nodes_df = pd.read_csv(nodes_file, dtype=str, keep_default_na=False)
    tweets_df = pd.read_csv(raw_file, dtype=str, keep_default_na=False)

    # Filter HANYA tweet asli (is_retweet == False) dan buang duplikat tweet_id
    is_rt = tweets_df['is_retweet'].astype(str).str.strip().str.lower().eq('true')
    orig_tweets = tweets_df[~is_rt].drop_duplicates(subset=['tweet_id']).copy()

    for col in ['likes_count', 'retweet_count', 'reply_count']:
        if col in orig_tweets.columns:
            orig_tweets[col] = pd.to_numeric(orig_tweets[col], errors='coerce').fillna(0).astype(int)
        else:
            orig_tweets[col] = 0

    orig_tweets['author_clean'] = orig_tweets['author_username'].map(norm_user)
    orig_tweets = orig_tweets[orig_tweets['author_clean'] != '']

    # Hitung keaktifan post asli & engagement yang diterima
    author_counts = orig_tweets['author_clean'].value_counts().to_dict()
    author_likes = orig_tweets.groupby('author_clean')['likes_count'].sum().to_dict()
    author_rts = orig_tweets.groupby('author_clean')['retweet_count'].sum().to_dict()

    # Siapkan profil dari SNA/nodes.csv (followers_count & verified)
    nodes_df['Id_clean'] = nodes_df['Id'].map(norm_user)
    nodes_df['followers_num'] = pd.to_numeric(nodes_df.get('followers_count', 0), errors='coerce')
    followers_map = nodes_df.set_index('Id_clean')['followers_num'].to_dict()
    verified_map = nodes_df.set_index('Id_clean')['verified'].to_dict() if 'verified' in nodes_df.columns else {}

    # 2. BANGUN GRAF JARINGAN BERARAH (DIRECTED GRAPH) DENGAN WEIGHT & DISTANCE
    print("[*] Membangun Directed Graph dengan atribut weight dan distance = 1/weight...")
    G = nx.DiGraph()

    for r in edges_df.itertuples():
        src = norm_user(r.Source)
        tgt = norm_user(r.Target)
        try:
            w = float(r.Weight)
        except (ValueError, TypeError):
            w = 1.0
        if src and tgt and src != tgt and w > 0:
            G.add_edge(src, tgt, weight=w, distance=1.0 / w)

    for nid in nodes_df['Id_clean']:
        if nid and not G.has_node(nid):
            G.add_node(nid)

    total_nodes = G.number_of_nodes()
    total_edges = G.number_of_edges()
    print(f"[*] Jaringan terbentuk: {total_nodes:,} Node | {total_edges:,} Pasangan Edge\n")

    if total_edges == 0:
        print("[!] Tidak ada edges dalam jaringan untuk dihitung.")
        return

    # 3. DETEKSI KOMUNITAS LOUVAIN & MODULARITY
    t0 = time.time()
    print("[*] Menjalankan Louvain Community Detection (seed=42)...", end="", flush=True)
    G_undir = G.to_undirected()
    raw_comms = nx.community.louvain_communities(G_undir, weight='weight', seed=42)
    mod_score = nx.community.modularity(G_undir, raw_comms, weight='weight')

    # Urutkan komunitas dari ukuran terbesar (0 = terbesar, dst.)
    sorted_comms = sorted(raw_comms, key=len, reverse=True)
    comm_map = {}
    comm_size_map = {}
    for cid, members in enumerate(sorted_comms):
        comm_size_map[cid] = len(members)
        for m in members:
            comm_map[m] = cid
    print(f" selesai ({time.time() - t0:.2f}s)")
    print(f"    -> Terdeteksi {len(sorted_comms):,} komunitas | Skor Modularity Q = {mod_score:.4f}")

    # Simpan kembali Community_ID ke SNA/nodes.csv untuk pewarnaan di Gephi
    nodes_df['Community_ID'] = nodes_df['Id_clean'].map(comm_map).fillna(-1).astype(int)
    cols_export_nodes = [c for c in nodes_df.columns if c not in ('Id_clean', 'followers_num')]
    nodes_df[cols_export_nodes].to_csv(nodes_file, index=False, encoding='utf-8')
    print(f"    -> Kolom 'Community_ID' berhasil disimpan ke '{nodes_file}'\n")

    # 4. HITUNG METRIK SENTRALITAS SNA
    print("[*] Menghitung metrik sentralitas SNA:")

    t0 = time.time()
    in_degrees = dict(G.in_degree(weight='weight'))
    out_degrees = dict(G.out_degree(weight='weight'))
    print(f"  - In-Degree & Out-Degree (weighted) selesai ({time.time() - t0:.2f}s)")

    t0 = time.time()
    print("  - PageRank (weight='weight')...", end="", flush=True)
    pagerank = nx.pagerank(G, weight='weight', max_iter=500)
    print(f" selesai ({time.time() - t0:.2f}s)")

    k_sample = min(500, total_nodes)
    t0 = time.time()
    print(f"  - Betweenness Centrality (k={k_sample}, weight='distance', seed=42)...", end="", flush=True)
    betweenness = nx.betweenness_centrality(G, k=k_sample, weight='distance', seed=42)
    print(f" selesai ({time.time() - t0:.2f}s)")

    t0 = time.time()
    print("  - Eigenvector Centrality (weight='weight')...", end="", flush=True)
    try:
        eigenvector = nx.eigenvector_centrality_numpy(G, weight='weight')
        eigenvector = {k: max(0.0, float(v)) for k, v in eigenvector.items()}
    except Exception:
        eigenvector = nx.eigenvector_centrality(G, weight='weight', max_iter=1000, tol=1e-04)
    print(f" selesai ({time.time() - t0:.2f}s)")

    # 5. GABUNGKAN METRIK KE DATAFRAME
    data = []
    for node in G.nodes():
        cid = comm_map.get(node, -1)
        f_val = followers_map.get(node, np.nan)
        ver_val = verified_map.get(node, "")
        data.append({
            'Username': node,
            'Community_ID': cid,
            'Community_Size': comm_size_map.get(cid, 0),
            'In_Degree': float(in_degrees.get(node, 0.0)),
            'Out_Degree': float(out_degrees.get(node, 0.0)),
            'PageRank': float(pagerank.get(node, 0.0)),
            'Betweenness': float(betweenness.get(node, 0.0)),
            'Eigenvector': float(eigenvector.get(node, 0.0)),
            'Post_Count': int(author_counts.get(node, 0)),
            'Total_Likes': int(author_likes.get(node, 0)),
            'Total_Retweets': int(author_rts.get(node, 0)),
            'followers_count': int(f_val) if pd.notna(f_val) else np.nan,
            'verified': ver_val,
        })

    df_metrics = pd.DataFrame(data)

    # 6. PERHITUNGAN BOBOT OBJEKTIF EWM & SKOR TOPSIS
    criteria_cols = ['In_Degree', 'PageRank', 'Betweenness', 'Eigenvector', 'Post_Count']
    kol_scores, weights_df = compute_ewm_topsis(df_metrics, criteria_cols)
    df_metrics['KOL_Score'] = np.round(kol_scores, 2)

    print("\n" + "-" * 75)
    print("   BOBOT OBJEKTIF METRIK HASIL SHANNON INFORMATION ENTROPY (EWM)")
    print("-" * 75)
    print(weights_df.to_string(index=False))
    print("-" * 75)

    # 7. URUTKAN BERDASARKAN KOL_SCORE TERTINGGI & KLASIFIKASI BERBASIS TOP-N
    df_sorted = df_metrics.sort_values(
        by=['KOL_Score', 'In_Degree', 'PageRank'], ascending=[False, False, False]
    ).reset_index(drop=True)
    df_sorted.insert(0, 'Rank_KOL', range(1, len(df_sorted) + 1))

    top10_comm_ids = list(range(min(10, len(sorted_comms))))
    comm_leader_usernames = set()
    for cid in top10_comm_ids:
        sub_c = df_sorted[df_sorted['Community_ID'] == cid]
        if not sub_c.empty:
            comm_leader_usernames.add(sub_c.iloc[0]['Username'])

    def tentukan_peran(row):
        if row['Rank_KOL'] <= 15:
            return "Top 15 Global KOL"
        if row['Username'] in comm_leader_usernames:
            return "Community Leader"
        return "Regular Node / Participant"

    df_sorted['Peran_KOL'] = df_sorted.apply(tentukan_peran, axis=1)

    role_counts = df_sorted['Peran_KOL'].value_counts()
    print("\n[*] Ringkasan Klasifikasi Peran KOL (Top-N, Community Leader khusus C0-C9):")
    for lbl in ("Top 15 Global KOL", "Community Leader", "Regular Node / Participant"):
        print(f"    - {lbl:<26}: {int(role_counts.get(lbl, 0)):,} akun")

    # 8. TAMPILKAN HASIL TOP 15 KOL GLOBAL
    print("\n" + "=" * 130)
    print("                                   TOP 15 KEY OPINION LEADERS (EWM-TOPSIS RANKING)")
    print("=" * 130)
    show_cols = [
        'Rank_KOL', 'Username', 'Community_ID', 'KOL_Score', 'In_Degree', 'PageRank',
        'Betweenness', 'Eigenvector', 'Post_Count', 'followers_count', 'Peran_KOL'
    ]
    print(df_sorted.head(15)[show_cols].to_string(index=False))
    print("=" * 130)

    # Siapkan Sheet 2: Top 5 KOL di masing-masing dari 10 komunitas terbesar
    top_comm_rows = []
    for cid in top10_comm_ids:
        sub = df_sorted[df_sorted['Community_ID'] == cid].head(5).copy()
        sub.insert(0, 'Rank_in_Community', range(1, len(sub) + 1))
        top_comm_rows.append(sub)
    df_top_per_comm = pd.concat(top_comm_rows, ignore_index=True) if top_comm_rows else pd.DataFrame()

    # Tampilkan ringkasan Top 1 KOL tiap 10 komunitas terbesar di terminal
    print("\n[*] Top 1 KOL per Komunitas (10 Komunitas Terbesar C0-C9):")
    if not df_top_per_comm.empty:
        leaders = df_top_per_comm[df_top_per_comm['Rank_in_Community'] == 1][
            ['Community_ID', 'Community_Size', 'Rank_KOL', 'Username', 'KOL_Score', 'In_Degree', 'Peran_KOL']
        ]
        print(leaders.to_string(index=False))

    # 9. EKSPOR KE EXCEL (3 SHEETS)
    output_excel = os.path.join(out_dir, 'kol_analysis_result.xlsx')
    summary_df = pd.DataFrame([
        {'Parameter / Metrik': 'Total Nodes (Akun)', 'Nilai': total_nodes},
        {'Parameter / Metrik': 'Total Edges (Pasangan Relasi)', 'Nilai': total_edges},
        {'Parameter / Metrik': 'Jumlah Tweet Asli (Non-Retweet)', 'Nilai': len(orig_tweets)},
        {'Parameter / Metrik': 'Jumlah Komunitas (Louvain)', 'Nilai': len(sorted_comms)},
        {'Parameter / Metrik': 'Skor Modularity Louvain (Q)', 'Nilai': round(mod_score, 4)},
        {'Parameter / Metrik': 'Ukuran Komunitas Terbesar (#0)', 'Nilai': comm_size_map.get(0, 0)},
        {'Parameter / Metrik': 'Top 1 KOL Global', 'Nilai': df_sorted.iloc[0]['Username']},
        {'Parameter / Metrik': 'Skor EWM-TOPSIS Tertinggi', 'Nilai': df_sorted.iloc[0]['KOL_Score']},
    ])

    with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
        df_sorted.to_excel(writer, sheet_name='KOL Ranking Global', index=False)
        df_top_per_comm.to_excel(writer, sheet_name='Top KOL per Community', index=False)
        summary_df.to_excel(writer, sheet_name='Summary & Weights', index=False, startrow=0)
        weights_df.to_excel(
            writer, sheet_name='Summary & Weights', index=False, startrow=len(summary_df) + 3
        )

    print(f"\n[+] Laporan Excel (3 sheets) tersimpan di: '{output_excel}'")

    # 10. BUAT GRAFIK VISUALISASI TOP 10 KOL
    try:
        top10 = df_sorted.head(10).iloc[::-1]

        plt.figure(figsize=(11, 6))
        bars = plt.barh(top10['Username'], top10['KOL_Score'], color='#1DA1F2', edgecolor='#0c85d0')
        plt.xlabel('EWM-TOPSIS Relative Closeness Score (0 - 100)', fontsize=11, fontweight='bold')
        plt.title('Top 10 Key Opinion Leaders (EWM-TOPSIS) - Isu #IndonesiaSadar', fontsize=13, fontweight='bold', pad=15)
        plt.grid(axis='x', linestyle='--', alpha=0.6)

        max_val = max(float(top10['KOL_Score'].max()), 10.0)
        for bar in bars:
            w = bar.get_width()
            plt.text(w + 1, bar.get_y() + bar.get_height() / 2, f'{w:.2f}', va='center', ha='left', fontsize=9, fontweight='bold')

        plt.xlim(0, max_val + 15)
        plt.tight_layout()
        chart_file = os.path.join(out_dir, 'top_kol_chart.png')
        plt.savefig(chart_file, dpi=300)
        plt.close()
        print(f"[+] Grafik visualisasi tersimpan di: '{chart_file}'")
    except Exception as e:
        print(f"[!] Gagal membuat grafik: {e}")

    print("\n[V] Selesai! Sub-Tahap 3A (Louvain & EWM-TOPSIS) berhasil dijalankan.")


if __name__ == '__main__':
    calculate_kol_metrics()
