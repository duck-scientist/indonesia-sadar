import os
import re
import sys
import math
import time
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Pastikan encoding console Windows mendukung karakter UTF-8
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Pastikan folder konfigurasi matplotlib tidak bermasalah di Windows
os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "."), "matplotlib_cache")

# Palet 10 warna kontras tinggi untuk Komunitas 0 s.d. 9
COMMUNITY_COLORS = {
    0: "#1f77b4",  # Biru Royal
    1: "#ff7f0e",  # Oranye Terang
    2: "#2ca02c",  # Hijau Zamrud
    3: "#d62728",  # Merah Crimson
    4: "#9467bd",  # Ungu Amethyst
    5: "#8c564b",  # Cokelat Terakota
    6: "#e377c2",  # Magenta / Pink Tua
    7: "#17becf",  # Teal / Cyan Terang
    8: "#bcbd22",  # Olive / Kuning Emas
    9: "#393b79",  # Indigo / Navy
}


def norm_user(x):
    return str(x).strip().lstrip("@").lower()


def hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def clean_keywords(kw_str):
    words = [re.sub(r"\s*\(\d+\)", "", p).strip() for p in str(kw_str).split(",") if p.strip()]
    return ", ".join(words[:3])


def compute_galaxy_layout(G_gal, node_comm, top1_per_comm, seed=42):
    """
    Hitung koordinat organik bergaya ForceAtlas2 Galaxy untuk ribuan node (~4.200 node)
    dan belasan ribu edge dengan pendekatan Multi-Scale Force-Directed:
    1. Posisi pusat komunitas diatur secara organik berdasarkan kekuatan relasi antar-komunitas.
    2. Anchor nodes (hub & bridge berderajat tinggi) dihitung dengan spring_layout berbobot
       (intra-komunitas kuat, lintas-komunitas 0.15).
    3. Ribuan node partisipan/pengamplifikasi ditempatkan secara barycentric di sekitar
       tetangga/hub mereka dengan sebaran nebula organik (golden-angle + Gaussian jitter)
       sehingga membentuk gugus galaksi padat yang alami.
    """
    rng = np.random.default_rng(seed)

    # Posisi awal pusat gravitasi 10 komunitas (menyebar organik seperti gugus galaksi)
    comm_centers = {
        0: np.array([0.00, 0.02]),     # Pusat utama (@poconggaib)
        1: np.array([-0.78, 0.58]),    # Kiri atas (@oqforwhat)
        2: np.array([0.74, 0.56]),     # Kanan atas (@bemuiofficial)
        3: np.array([-0.98, -0.15]),   # Kiri tengah (@haniogys)
        4: np.array([0.92, -0.08]),    # Kanan tengah (@ccaramelh2h)
        5: np.array([-0.68, -0.76]),   # Kiri bawah (@trunkszoldyck)
        6: np.array([0.70, -0.74]),    # Kanan bawah (@namelesid)
        7: np.array([-0.08, 0.84]),    # Atas tengah (@olivssketch)
        8: np.array([-0.04, -0.86]),   # Bawah tengah (@inipiian_)
        9: np.array([0.36, 0.22]),     # Tengah kanan (@heniunique - dekat C0 & C2)
    }

    G_undir = G_gal.to_undirected()
    degrees = dict(G_undir.degree())

    # 1) Pilih anchor nodes (hub utama + akun dengan degree >= 3 di graf galaksi)
    anchors = [
        u for u in G_gal.nodes()
        if degrees.get(u, 0) >= 3 or G_gal.nodes[u].get("KOL_Score", 0.0) >= 5.0
    ]
    anchor_set = set(anchors)

    # Inisialisasi posisi anchor di sekitar comm_centers masing-masing
    init_anchor_pos = {}
    fixed_leaders = []
    for u in anchors:
        cid = node_comm.get(u, 0)
        c_pt = comm_centers.get(cid, np.array([0.0, 0.0]))
        if top1_per_comm.get(cid) == u:
            init_anchor_pos[u] = c_pt.copy()
            fixed_leaders.append(u)
        else:
            init_anchor_pos[u] = c_pt + rng.normal(0.0, 0.14, size=2)

    G_anchor = G_undir.subgraph(anchors).copy()
    # Pastikan tiap anchor terhubung ke leader komunitasnya agar tidak terlempar jauh
    for u in anchors:
        cid = node_comm.get(u, 0)
        leader = top1_per_comm.get(cid)
        if leader and leader in anchor_set and u != leader and not G_anchor.has_edge(u, leader):
            G_anchor.add_edge(u, leader, weight=1.2)

    anchor_pos = nx.spring_layout(
        G_anchor,
        k=0.38 / math.sqrt(max(1, len(anchors))),
        pos=init_anchor_pos,
        fixed=fixed_leaders if fixed_leaders else None,
        weight="weight",
        iterations=90,
        seed=seed,
    )

    # Tarik lembut anchor ke arah pusat komunitasnya agar pulau komunitas tetap terpisah jelas
    pos = {}
    for u, p in anchor_pos.items():
        cid = node_comm.get(u, 0)
        c_pt = comm_centers.get(cid, np.array([0.0, 0.0]))
        pos[u] = 0.62 * p + 0.38 * c_pt

    # 2) Tempatkan ribuan leaf/peripheral nodes di sekitar hub/tetangga mereka (nebula organik)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    hub_leaf_counter = {}

    remaining_nodes = [u for u in G_gal.nodes() if u not in pos]
    for u in remaining_nodes:
        cid = node_comm.get(u, 0)
        c_pt = comm_centers.get(cid, np.array([0.0, 0.0]))
        nbrs = [v for v in G_undir.neighbors(u) if v in pos]

        if not nbrs:
            pos[u] = c_pt + rng.normal(0.0, 0.16, size=2)
        elif len(nbrs) == 1:
            hub = nbrs[0]
            idx = hub_leaf_counter.get(hub, 0)
            hub_leaf_counter[hub] = idx + 1
            # Spiral phyllotaxis + jitter organik di sekitar hub (membentuk awan bintang padat)
            angle = idx * golden_angle + rng.normal(0.0, 0.18)
            rad = (0.022 + 0.0085 * math.sqrt(idx)) * rng.uniform(0.75, 1.25)
            rad = min(rad, 0.28)
            # Arahkan sedikit menjauhi titik (0,0) agar kipas/awan terlihat mekar alami
            outward_bias = pos[hub] - c_pt
            norm_b = np.linalg.norm(outward_bias)
            bias_vec = (outward_bias / norm_b * 0.018) if norm_b > 1e-4 else np.zeros(2)
            pos[u] = pos[hub] + np.array([ rad * math.cos(angle), rad * math.sin(angle) ]) + bias_vec
        else:
            # Node yang terhubung ke beberapa anchor (bridge lokal / amplifier aktif):
            # posisi di barycenter (rata-rata tertimbang) para tetangganya + sedikit jitter
            weights = np.array([G_undir[u][v].get("weight", 1.0) for v in nbrs], dtype=float)
            w_sum = weights.sum()
            weights = weights / w_sum if w_sum > 0 else np.ones(len(nbrs)) / len(nbrs)
            bary = sum(w * pos[v] for w, v in zip(weights, nbrs))
            pos[u] = 0.85 * bary + 0.15 * c_pt + rng.normal(0.0, 0.032, size=2)

    return pos


def build_galaxy_and_backbone():
    t_start = time.time()
    print("=" * 90)
    print("   TAHAP 5: GENERATOR GALAXY NETWORK RIBUAN NODE (.GEXF & HIGH-RES PNG)")
    print("=" * 90)

    sna_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(sna_dir)
    out_dir = os.path.join(root_dir, "Output")
    os.makedirs(out_dir, exist_ok=True)

    edges_file = os.path.join(sna_dir, "edges.csv")
    nodes_file = os.path.join(sna_dir, "nodes.csv")
    kol_excel = os.path.join(out_dir, "kol_analysis_result.xlsx")
    sent_excel = os.path.join(out_dir, "temporal_sentiment_result.xlsx")
    nodes_core_file = os.path.join(sna_dir, "nodes_core.csv")

    for fpath in (edges_file, nodes_file, kol_excel, sent_excel):
        if not os.path.exists(fpath):
            raise SystemExit(f"[!] File tidak ditemukan: {fpath}")

    print("[1/3] Memuat data jaringan & menyaring ~4.200 Node Teraktif dari 10 Komunitas Terbesar...")
    kol_df = pd.read_excel(kol_excel, sheet_name="KOL Ranking Global")
    sent_df = pd.read_excel(sent_excel, sheet_name="Sentiment per Community")
    edges_df = pd.read_csv(edges_file, dtype=str, keep_default_na=False)

    sent_user_map = {}
    if os.path.exists(nodes_core_file):
        nc_df = pd.read_csv(nodes_core_file, dtype=str, keep_default_na=False)
        if "Dominant_Sentiment" in nc_df.columns:
            sent_user_map = dict(zip(nc_df["Id"].map(norm_user), nc_df["Dominant_Sentiment"]))

    kol_df["Username"] = kol_df["Username"].map(norm_user)
    kol_df["Community_ID"] = pd.to_numeric(kol_df["Community_ID"], errors="coerce").fillna(-1).astype(int)
    kol_df["total_activity"] = (
        kol_df["In_Degree"].astype(float)
        + kol_df["Out_Degree"].astype(float)
        + kol_df["Post_Count"].astype(float) * 2.0
    )
    user_comm_map = kol_df.set_index("Username")["Community_ID"].to_dict()

    edges_df["Source"] = edges_df["Source"].map(norm_user)
    edges_df["Target"] = edges_df["Target"].map(norm_user)
    for col in ("Weight", "n_retweet", "n_reply", "n_quote", "n_mention"):
        if col in edges_df.columns:
            edges_df[col] = pd.to_numeric(edges_df[col], errors="coerce").fillna(0.0)
        else:
            edges_df[col] = 0.0
    edges_df["non_proxy_w"] = edges_df["n_reply"] + edges_df["n_quote"] + edges_df["n_mention"]
    edges_df["src_comm"] = edges_df["Source"].map(user_comm_map).fillna(-1).astype(int)
    edges_df["tgt_comm"] = edges_df["Target"].map(user_comm_map).fillna(-1).astype(int)

    # Filter edge di antara 10 komunitas terbesar (Community_ID 0..9)
    edges_top10 = edges_df[
        edges_df["src_comm"].between(0, 9) & edges_df["tgt_comm"].between(0, 9)
    ].copy()

    # Cari seluruh node di 10 komunitas terbesar yang memiliki degree >= 2 (k-core / multi-edge)
    G_top10_all = nx.Graph()
    for r in edges_top10.itertuples():
        if r.Source != r.Target:
            G_top10_all.add_edge(r.Source, r.Target)
    deg_top10 = dict(G_top10_all.degree())

    # Kuota per komunitas proporsional (total target ~4.200 node)
    comm_quotas = {
        0: 680,
        1: 540,
        2: 450,
        3: 420,
        4: 400,
        5: 380,
        6: 370,
        7: 360,
        8: 330,
        9: 320,
    }

    selected_galaxy_nodes = set()
    top1_per_comm = {}

    for cid in range(10):
        sub_k = kol_df[kol_df["Community_ID"] == cid].copy()
        if sub_k.empty:
            continue
        sub_k["deg_top10"] = sub_k["Username"].map(deg_top10).fillna(0).astype(int)
        sub_k = sub_k.sort_values(
            by=["KOL_Score", "In_Degree", "deg_top10", "Betweenness", "total_activity"],
            ascending=[False, False, False, False, False],
        )
        top1_per_comm[cid] = sub_k.iloc[0]["Username"]
        quota = comm_quotas.get(cid, 350)
        picked = set(sub_k.head(quota)["Username"].tolist())
        selected_galaxy_nodes.update(picked)

    # Ambil seluruh edge di antara selected_galaxy_nodes
    gal_edges = edges_top10[
        edges_top10["Source"].isin(selected_galaxy_nodes)
        & edges_df.loc[edges_top10.index, "Target"].isin(selected_galaxy_nodes)
    ].copy()

    # Bangun DiGraph G_gal dengan pengaturan weight khusus ForceAtlas2:
    # - Intra-komunitas (satu komunitas): weight diperkuat (raw_weight * 3.5, min 3.0)
    # - Lintas-komunitas (beda komunitas): weight diperkecil menjadi 0.15 agar pulau memisah alami di Gephi
    G_gal = nx.DiGraph()
    kol_lookup = kol_df.set_index("Username").to_dict("index")
    comm_dom_sent = dict(zip(sent_df["Community_ID"].astype(int), sent_df["Dominant_Sentiment"]))

    for r in gal_edges.itertuples():
        if r.Source != r.Target and r.Weight > 0:
            same_comm = (r.src_comm == r.tgt_comm)
            fa2_weight = float(max(3.0, r.Weight * 3.5)) if same_comm else 0.15
            G_gal.add_edge(
                r.Source,
                r.Target,
                weight=fa2_weight,
                raw_weight=float(r.Weight),
                non_proxy=int(r.non_proxy_w),
                is_bridge=bool(not same_comm),
            )

    # Hanya simpan node yang memiliki minimal 1 edge di G_gal
    connected_gal = [u for u in G_gal.nodes() if G_gal.degree(u) > 0]
    G_gal = G_gal.subgraph(connected_gal).copy()

    for u in G_gal.nodes():
        info = kol_lookup.get(u, {})
        cid = int(info.get("Community_ID", 0))
        G_gal.nodes[u]["Label"] = f"@{u}"
        G_gal.nodes[u]["Community_ID"] = cid
        G_gal.nodes[u]["KOL_Score"] = float(info.get("KOL_Score", 0.0))
        G_gal.nodes[u]["In_Degree"] = float(info.get("In_Degree", 0.0))
        G_gal.nodes[u]["Out_Degree"] = float(info.get("Out_Degree", 0.0))
        G_gal.nodes[u]["PageRank"] = float(info.get("PageRank", 0.0))
        G_gal.nodes[u]["Betweenness"] = float(info.get("Betweenness", 0.0))
        G_gal.nodes[u]["Peran_KOL"] = str(info.get("Peran_KOL", "Regular Node / Participant"))
        G_gal.nodes[u]["Dominant_Sentiment"] = str(
            sent_user_map.get(u, comm_dom_sent.get(cid, "Negatif"))
        )
        G_gal.nodes[u]["is_top_hub"] = bool(top1_per_comm.get(cid) == u)

    n_gal_nodes = G_gal.number_of_nodes()
    n_gal_edges = G_gal.number_of_edges()
    n_intra = sum(1 for _, _, d in G_gal.edges(data=True) if not d.get("is_bridge"))
    n_inter = n_gal_edges - n_intra
    print(f"  -> Galaxy Network terbentuk: {n_gal_nodes:,} Nodes | {n_gal_edges:,} Edges "
          f"({n_intra:,} Intra-Komunitas [weight >= 3.0], {n_inter:,} Lintas-Komunitas [weight = 0.15])")

    # =========================================================================
    # BAGIAN 2: HITUNG KOORDINAT GALAXY & SIMPAN GEXF (SNA/gephi_galaxy_ribuan.gexf)
    # =========================================================================
    print("[2/3] Menghitung koordinat organik Galaxy & mengekspor 'SNA/gephi_galaxy_ribuan.gexf'...")
    node_comm = {u: G_gal.nodes[u]["Community_ID"] for u in G_gal.nodes()}
    pos_gal = compute_galaxy_layout(G_gal, node_comm, top1_per_comm, seed=42)

    node_list = list(G_gal.nodes())
    gephi_sizes = []
    plot_sizes = []
    plot_colors = []

    for u in node_list:
        score = G_gal.nodes[u]["KOL_Score"]
        indeg = G_gal.nodes[u]["In_Degree"]
        cid = G_gal.nodes[u]["Community_ID"]

        # Ukuran Gephi viz:size dari 8.0 s.d. 90.0 berdasarkan KOL_Score & In_Degree
        raw_sz = 8.0 + (score * 0.52) + (math.sqrt(indeg) * 0.42)
        g_sz = round(float(min(90.0, max(8.0, raw_sz))), 2)
        gephi_sizes.append(g_sz)

        # Ukuran titik di PNG (agar ribuan titik terlihat jelas tanpa menutupi kanvas)
        p_sz = 6.0 + (score * 6.8) + (math.sqrt(indeg) * 4.5)
        plot_sizes.append(p_sz)
        plot_colors.append(COMMUNITY_COLORS.get(cid, "#1f77b4"))

        r_c, g_c, b_c = hex_to_rgb(COMMUNITY_COLORS.get(cid, "#1f77b4"))
        x_p, y_p = pos_gal[u]
        G_gal.nodes[u]["viz"] = {
            "size": g_sz,
            "color": {"r": r_c, "g": g_c, "b": b_c, "a": 1.0},
            "position": {
                "x": round(float(x_p * 1800.0), 2),
                "y": round(float(y_p * 1800.0), 2),
                "z": 0.0,
            },
        }

    galaxy_gexf_path = os.path.join(sna_dir, "gephi_galaxy_ribuan.gexf")
    nx.write_gexf(G_gal, galaxy_gexf_path, encoding="utf-8", prettyprint=True)
    print(f"  -> File Gephi Galaxy tersimpan di : '{galaxy_gexf_path}'")

    # =========================================================================
    # BAGIAN 3: RENDER GAMBAR HIGH-RES (Output/network_galaxy_full.png)
    # =========================================================================
    print("[3/3] Merender gambar resolusi tinggi 'Output/network_galaxy_full.png'...")
    fig, ax = plt.subplots(figsize=(17.5, 11.2), dpi=300)
    fig.patch.set_facecolor("#0d1117")  # Latar gelap khas Gephi Galaxy agar ribuan titik & filamen menyala kontras
    ax.set_facecolor("#0d1117")

    # 1) Gambar edge lintas-komunitas (filamen jembatan tipis di latar belakang)
    inter_segments_x = []
    inter_segments_y = []
    for u, v, d in G_gal.edges(data=True):
        if d.get("is_bridge"):
            x1, y1 = pos_gal[u]
            x2, y2 = pos_gal[v]
            inter_segments_x.extend([x1, x2, None])
            inter_segments_y.extend([y1, y2, None])
    ax.plot(
        inter_segments_x, inter_segments_y,
        color="#8b949e", alpha=0.07, lw=0.35, zorder=1
    )

    # 2) Gambar edge intra-komunitas per warna komunitas
    for cid in range(10):
        seg_x = []
        seg_y = []
        for u, v, d in G_gal.edges(data=True):
            if not d.get("is_bridge") and node_comm[u] == cid:
                x1, y1 = pos_gal[u]
                x2, y2 = pos_gal[v]
                seg_x.extend([x1, x2, None])
                seg_y.extend([y1, y2, None])
        if seg_x:
            ax.plot(
                seg_x, seg_y,
                color=COMMUNITY_COLORS[cid], alpha=0.18, lw=0.45, zorder=2
            )

    # 3) Gambar ribuan node partisipan dulu, lalu node hub di atasnya (z-order bertingkat)
    order_idx = np.argsort(plot_sizes)
    xs_sorted = [pos_gal[node_list[i]][0] for i in order_idx]
    ys_sorted = [pos_gal[node_list[i]][1] for i in order_idx]
    sz_sorted = [plot_sizes[i] for i in order_idx]
    col_sorted = [plot_colors[i] for i in order_idx]
    lw_sorted = [1.3 if plot_sizes[i] > 80 else 0.15 for i in order_idx]
    ec_sorted = ["#ffffff" if plot_sizes[i] > 80 else col_sorted[idx] for idx, i in enumerate(order_idx)]

    ax.scatter(
        xs_sorted, ys_sorted,
        s=sz_sorted, c=col_sorted,
        edgecolors=ec_sorted, linewidths=lw_sorted,
        alpha=0.88, zorder=4
    )

    # 4) Label Top 15 KOL (10 Leader Komunitas + 5 Top KOL/Bridge Global)
    labeled_nodes = list(dict.fromkeys(top1_per_comm.values()))
    top_extra = kol_df[kol_df["Username"].isin(G_gal.nodes())].sort_values(
        by=["KOL_Score", "Betweenness"], ascending=[False, False]
    )["Username"].tolist()
    for u in top_extra:
        if len(labeled_nodes) >= 15:
            break
        if u not in labeled_nodes:
            labeled_nodes.append(u)

    placed_boxes = []
    for u in labeled_nodes:
        if u not in pos_gal:
            continue
        x_u, y_u = pos_gal[u]
        cid = G_gal.nodes[u]["Community_ID"]
        is_leader = (top1_per_comm.get(cid) == u)

        dy = 0.055 if is_leader else -0.052
        dx = 0.0
        for px, py in placed_boxes:
            if abs((x_u + dx) - px) < 0.24 and abs((y_u + dy) - py) < 0.07:
                dy = -dy if dy > 0 else dy - 0.06
        placed_boxes.append((x_u + dx, y_u + dy))

        lbl_text = f"@{u} (C{cid})" if is_leader else f"@{u}"
        ax.text(
            x_u + dx, y_u + dy, lbl_text,
            fontsize=9.0 if is_leader else 8.2,
            fontweight="bold",
            color="#0d1117",
            ha="center", va="center",
            bbox=dict(
                boxstyle="round,pad=0.24",
                fc="#ffffff",
                ec=COMMUNITY_COLORS.get(cid, "#ffffff"),
                lw=1.6 if is_leader else 1.1,
                alpha=0.94,
            ),
            zorder=6,
        )

    # 5) Kotak Legenda 10 Komunitas di Samping Kanan
    legend_handles = []
    for r in sent_df.sort_values("Community_ID").itertuples():
        cid = int(r.Community_ID)
        if cid not in COMMUNITY_COLORS:
            continue
        kw = clean_keywords(r.Top_3_Keywords)
        n_in_gal = sum(1 for u in G_gal.nodes() if node_comm[u] == cid)
        lbl = (
            f"Komunitas {cid} ({int(r.Community_Size):,} akun | {n_in_gal} inti)\n"
            f"   KOL: @{r.Top_KOL_Leader}\n"
            f"   Topik: [{kw}]"
        )
        legend_handles.append(Patch(facecolor=COMMUNITY_COLORS[cid], edgecolor="white", label=lbl))

    legend_handles.append(
        Line2D([0], [0], color="#2ecc71", lw=1.8, label="Edge Intra-Komunitas (weight >= 3.0)")
    )
    legend_handles.append(
        Line2D([0], [0], color="#8b949e", lw=1.2, ls="--", label="Edge Lintas-Komunitas (weight = 0.15)")
    )

    leg = ax.legend(
        handles=legend_handles,
        title="GALAKSI 10 KOMUNITAS TERBESAR (LOUVAIN)\n& KEY OPINION LEADER (EWM-TOPSIS)",
        title_fontsize=10.2,
        fontsize=8.4,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="white",
        labelspacing=0.82,
    )
    leg.get_title().set_color("white")
    leg.get_title().set_fontweight("bold")

    ax.set_title(
        f"Peta Galaksi Jaringan Sosial #IndonesiaSadar ({n_gal_nodes:,} Nodes Teraktif & {n_gal_edges:,} Relasi)\n"
        "Klasterisasi Komunitas Louvain (Q = 0.4763) & Identifikasi KOL EWM-TOPSIS",
        fontsize=13.5, fontweight="bold", pad=14, color="white"
    )
    ax.set_xlim(-1.42, 1.38)
    ax.set_ylim(-1.22, 1.20)
    ax.axis("off")

    galaxy_png_path = os.path.join(out_dir, "network_galaxy_full.png")
    plt.tight_layout()
    plt.savefig(galaxy_png_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  -> Gambar Galaxy Full tersimpan di: '{galaxy_png_path}'")
    print(f"\n[V] Selesai dalam {time.time() - t_start:.1f} detik!")


if __name__ == "__main__":
    build_galaxy_and_backbone()
