#!/usr/bin/env python3
"""
Aggregates all project outputs (SNA, KOL, Temporal, Multi-LLM Sentiment, Raw Tweets, Users)
into a single self-contained JS/JSON payload (`dashboard/data.js`) using Python stdlib only.
"""

import csv
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT_DIR, "Processing")
SNA_DIR = os.path.join(ROOT_DIR, "SNA")
OUT_DIR = os.path.join(ROOT_DIR, "Output")
DASH_DIR = os.path.join(ROOT_DIR, "dashboard")

WIB = timezone(timedelta(hours=7))


def norm_user(x):
    return str(x or "").strip().lstrip("@").lower()


def to_int(val, default=0):
    try:
        if val in ("", None, "nan", "NaN"):
            return default
        return int(float(val))
    except (ValueError, TypeError):
        return default


def to_float(val, default=0.0):
    try:
        if val in ("", None, "nan", "NaN"):
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


def col_letters_to_idx(ref):
    letters = "".join(ch for ch in ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def read_xlsx_sheets(path):
    """Read all sheets from an .xlsx file using zipfile + ElementTree (handles inlineStr & sharedStrings)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    sheets = {}
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rel_map = {el.attrib["Id"]: el.attrib["Target"] for el in rels}
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in ss.findall("m:si", ns):
                shared.append(
                    "".join(
                        t.text or ""
                        for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                )
        for sh in wb.findall(".//m:sheet", ns):
            name = sh.attrib["name"]
            rid = sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rel_map[rid].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            ws = ET.fromstring(z.read(target))
            rows = []
            for row in ws.findall(".//m:row", ns):
                row_vals = {}
                max_c = -1
                for c in row.findall("m:c", ns):
                    ref = c.attrib.get("r", "")
                    c_idx = col_letters_to_idx(ref) if ref else (max_c + 1)
                    max_c = max(max_c, c_idx)
                    t = c.attrib.get("t", "")
                    if t == "inlineStr":
                        is_el = c.find("m:is", ns)
                        val = (
                            "".join(
                                x.text or ""
                                for x in is_el.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                            )
                            if is_el is not None
                            else ""
                        )
                    else:
                        v = c.find("m:v", ns)
                        val = v.text if v is not None else ""
                        if t == "s" and val != "":
                            val = shared[int(val)]
                    row_vals[c_idx] = val
                if row_vals:
                    arr = [row_vals.get(i, "") for i in range(max_c + 1)]
                    rows.append(arr)
                else:
                    rows.append([])
            sheets[name] = rows
    return sheets


def sheet_to_dicts(rows):
    if not rows:
        return []
    headers = rows[0]
    out = []
    for r in rows[1:]:
        if not any(str(x).strip() for x in r):
            continue
        d = {}
        for i, h in enumerate(headers):
            if h:
                d[h] = r[i] if i < len(r) else ""
        out.append(d)
    return out


def parse_gexf(path, compact_galaxy=False):
    """Parse Gephi .gexf file including viz:position, viz:color, viz:size, and attributes."""
    ns = {
        "g": "http://www.gexf.net/1.2draft",
        "viz": "http://www.gexf.net/1.2draft/viz",
    }
    tree = ET.parse(path)
    root = tree.getroot()
    graph = root.find("g:graph", ns)

    node_attr_map = {}
    edge_attr_map = {}
    for attrs in graph.findall("g:attributes", ns):
        cls = attrs.attrib.get("class")
        target_map = node_attr_map if cls == "node" else edge_attr_map
        for attr in attrs.findall("g:attribute", ns):
            target_map[attr.attrib["id"]] = attr.attrib["title"]

    nodes = []
    for n in graph.findall("g:nodes/g:node", ns):
        nid = n.attrib["id"]
        pos = n.find("viz:position", ns)
        col = n.find("viz:color", ns)
        sz = n.find("viz:size", ns)
        x = round(float(pos.attrib["x"]), 2) if pos is not None else 0.0
        y = round(float(pos.attrib["y"]), 2) if pos is not None else 0.0
        size = round(float(sz.attrib["value"]), 2) if sz is not None else 5.0
        color = (
            f"rgb({col.attrib['r']},{col.attrib['g']},{col.attrib['b']})"
            if col is not None
            else "#64748b"
        )
        avals = {}
        for av in n.findall("g:attvalues/g:attvalue", ns):
            k = node_attr_map.get(av.attrib["for"], av.attrib["for"])
            avals[k] = av.attrib["value"]

        if compact_galaxy:
            nodes.append({
                "id": nid,
                "x": x,
                "y": y,
                "s": size,
                "c": to_int(avals.get("Community_ID"), -1),
                "k": round(to_float(avals.get("KOL_Score")), 2),
                "d": to_int(avals.get("In_Degree")),
                "st": avals.get("Dominant_Sentiment", "Netral"),
                "h": avals.get("is_top_hub", "false").lower() == "true",
            })
        else:
            nodes.append({
                "id": nid,
                "label": avals.get("Label", "@" + nid),
                "x": x,
                "y": y,
                "size": size,
                "color": color,
                "comm": to_int(avals.get("Community_ID"), -1),
                "kol_score": round(to_float(avals.get("KOL_Score")), 2),
                "in_deg": to_int(avals.get("In_Degree")),
                "out_deg": to_int(avals.get("Out_Degree")),
                "pagerank": round(to_float(avals.get("PageRank")), 6),
                "betweenness": round(to_float(avals.get("Betweenness")), 6),
                "role": avals.get("Peran_KOL", "Regular Node / Participant"),
                "sentiment": avals.get("Dominant_Sentiment", "Netral"),
                "is_top_hub": avals.get("is_top_hub", "false").lower() == "true",
            })

    edges = []
    for e in graph.findall("g:edges/g:edge", ns):
        avals = {}
        for av in e.findall("g:attvalues/g:attvalue", ns):
            k = edge_attr_map.get(av.attrib["for"], av.attrib["for"])
            avals[k] = av.attrib["value"]
        w = to_float(e.attrib.get("weight", 1.0), 1.0)
        is_bridge = avals.get("is_bridge", "false").lower() == "true"
        if compact_galaxy:
            edges.append({
                "s": e.attrib["source"],
                "t": e.attrib["target"],
                "w": round(w, 1),
                "b": 1 if is_bridge else 0,
            })
        else:
            edges.append({
                "source": e.attrib["source"],
                "target": e.attrib["target"],
                "weight": round(w, 1),
                "is_bridge": is_bridge,
                "non_proxy": to_int(avals.get("non_proxy"), 0),
            })

    if compact_galaxy and len(edges) > 4500:
        # Keep all bridge/strong edges + top weighted edges so Canvas renders smoothly
        edges.sort(key=lambda r: (r["b"], r["w"]), reverse=True)
        edges = edges[:4500]

    return {"nodes": nodes, "edges": edges}


def parse_dt_wib(s):
    if not s:
        return None
    s = s.strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=WIB)
        return dt.astimezone(WIB)
    except Exception:
        return None


def main():
    print("[1/6] Reading Excel reports...")
    kol_sheets = read_xlsx_sheets(os.path.join(OUT_DIR, "kol_analysis_result.xlsx"))
    temp_sheets = read_xlsx_sheets(os.path.join(OUT_DIR, "temporal_sentiment_result.xlsx"))

    kol_global = sheet_to_dicts(kol_sheets["KOL Ranking Global"])
    kol_per_comm = sheet_to_dicts(kol_sheets["Top KOL per Community"])

    # Parse Summary & Weights (two stacked tables in one sheet)
    sw_rows = kol_sheets["Summary & Weights"]
    summary_kv = {}
    ewm_weights = []
    in_weights = False
    weights_headers = []
    for r in sw_rows[1:]:
        if not r or not any(str(x).strip() for x in r):
            continue
        if r[0] == "Metrik":
            in_weights = True
            weights_headers = r
            continue
        if not in_weights and len(r) >= 2:
            summary_kv[r[0]] = r[1]
        elif in_weights:
            d = {weights_headers[i]: (r[i] if i < len(r) else "") for i in range(len(weights_headers))}
            ewm_weights.append({
                "metric": d.get("Metrik", ""),
                "entropy": round(to_float(d.get("Shannon_Entropy_E")), 4),
                "divergence": round(to_float(d.get("Divergence_d")), 4),
                "weight": round(to_float(d.get("Bobot_EWM")), 4),
                "pct": round(to_float(d.get("Bobot_Persen")), 2),
            })

    temporal_rows = sheet_to_dicts(temp_sheets["Temporal Summary"])
    temporal_windows = [r for r in temporal_rows if str(r.get("Fase", "")).startswith("Window")]
    top_kol_phase = sheet_to_dicts(temp_sheets["Top KOL per Fase"])
    sent_per_comm = sheet_to_dicts(temp_sheets["Sentiment per Community"])

    # Parse Fleiss' Kappa summary table
    fk_rows = temp_sheets["Fleiss Kappa & Agreement"]
    kappa_kv = {}
    for r in fk_rows[1:]:
        if not r or not any(str(x).strip() for x in r):
            continue
        if r[0] == "tweet_id":
            break
        if len(r) >= 2:
            kappa_kv[r[0]] = r[1]

    print("[2/6] Reading SNA nodes & edges for community matrix and interaction breakdown...")
    node_comm = {}
    comm_counts = Counter()
    with open(os.path.join(SNA_DIR, "nodes.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            u = norm_user(r["Id"])
            cid = to_int(r.get("Community_ID"), -1)
            node_comm[u] = cid
            if cid >= 0:
                comm_counts[cid] += 1

    interaction_totals = Counter()
    comm_matrix = [[0] * 10 for _ in range(10)]
    comm_matrix_nonproxy = [[0] * 10 for _ in range(10)]
    total_edges_csv = 0
    with open(os.path.join(SNA_DIR, "edges.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            total_edges_csv += 1
            n_rt = to_int(r.get("n_retweet"))
            n_rp = to_int(r.get("n_reply"))
            n_qt = to_int(r.get("n_quote"))
            n_mn = to_int(r.get("n_mention"))
            w = to_int(r.get("Weight"), 1)
            interaction_totals["retweet"] += n_rt
            interaction_totals["reply"] += n_rp
            interaction_totals["quote"] += n_qt
            interaction_totals["mention"] += n_mn

            cs = node_comm.get(norm_user(r["Source"]), -1)
            ct = node_comm.get(norm_user(r["Target"]), -1)
            if 0 <= cs < 10 and 0 <= ct < 10:
                comm_matrix[cs][ct] += w
                comm_matrix_nonproxy[cs][ct] += (n_rp + n_qt + n_mn)

    print("[3/6] Parsing GEXF network layouts (backbone & galaxy)...")
    backbone_graph = parse_gexf(os.path.join(SNA_DIR, "backbone_gephi.gexf"), compact_galaxy=False)
    galaxy_graph = parse_gexf(os.path.join(SNA_DIR, "gephi_galaxy_ribuan.gexf"), compact_galaxy=True)

    print("[4/6] Reading 3-LLM sentiment cache & raw_tweets_v3.csv...")
    sent_cache = {}
    with open(os.path.join(PROC_DIR, "tweet_sentiments_3llm_cache.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sent_cache[str(r["tweet_id"]).strip()] = {
                "a1": r["Annotator_1"].strip(),
                "a2": r["Annotator_2"].strip(),
                "a3": r["Annotator_3"].strip(),
                "final": r["Final_Sentiment"].strip(),
            }

    seen_orig = set()
    seen_all = set()
    orig_tweets = []
    daily_tweet_counts = defaultdict(lambda: {"orig": 0, "rt": 0})
    hourly_tweet_counts = defaultdict(lambda: {"orig": 0, "rt": 0})
    daily_sentiment = defaultdict(lambda: {"Positif": 0, "Netral": 0, "Negatif": 0})
    hashtag_stats = defaultdict(lambda: {"total": 0, "orig": 0, "Positif": 0, "Netral": 0, "Negatif": 0})
    other_hashtags = Counter()

    target_hashtags = {
        "indonesiasadar": "#IndonesiaSadar",
        "sadardipalak": "#SadarDipalak",
        "sadardibakar": "#SadarDibakar",
        "sadardimiskinkan": "#SadarDimiskinkan",
    }

    total_raw_rows = 0
    total_rt_rows = 0

    with open(os.path.join(PROC_DIR, "raw_tweets_v3.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            total_raw_rows += 1
            tid = str(r.get("tweet_id", "")).strip()
            is_rt = str(r.get("is_retweet", "")).strip().lower() == "true"
            dt = parse_dt_wib(r.get("created_at", ""))
            day_key = dt.strftime("%Y-%m-%d") if dt else "unknown"
            hour_key = dt.strftime("%Y-%m-%d %H:00") if dt else "unknown"

            # Count target hashtags across all rows (orig + rt)
            raw_tags = str(r.get("hashtags", "") or "")
            tags = [t.strip().lstrip("#").lower() for t in re.split(r"[,;\s|]+", raw_tags) if t.strip()]
            for tg in set(tags):
                if tg in target_hashtags:
                    hashtag_stats[target_hashtags[tg]]["total"] += 1

            if is_rt:
                total_rt_rows += 1
                if dt:
                    daily_tweet_counts[day_key]["rt"] += 1
                    if "2026-10-27" <= day_key <= "2026-11-01":
                        hourly_tweet_counts[hour_key]["rt"] += 1
                continue

            author = norm_user(r.get("author_username"))
            if not author or tid in seen_orig:
                continue
            seen_orig.add(tid)
            seen_all.add(tid)

            sc = sent_cache.get(tid, {"a1": "", "a2": "", "a3": "", "final": "Netral"})
            fin = sc["final"] or "Netral"
            comm_id = node_comm.get(author, -1)

            if dt:
                daily_tweet_counts[day_key]["orig"] += 1
                if fin in ("Positif", "Netral", "Negatif"):
                    daily_sentiment[day_key][fin] += 1
                if "2026-10-27" <= day_key <= "2026-11-01":
                    hourly_tweet_counts[hour_key]["orig"] += 1

            for tg in set(tags):
                if tg in target_hashtags:
                    lbl = target_hashtags[tg]
                    hashtag_stats[lbl]["orig"] += 1
                    if fin in ("Positif", "Netral", "Negatif"):
                        hashtag_stats[lbl][fin] += 1
                elif len(tg) > 2:
                    other_hashtags[tg] += 1

            orig_tweets.append({
                "id": tid,
                "u": author,
                "c": comm_id,
                "t": (r.get("text") or "").strip(),
                "dt": dt.strftime("%Y-%m-%d %H:%M") if dt else "",
                "d": day_key,
                "a1": sc["a1"],
                "a2": sc["a2"],
                "a3": sc["a3"],
                "f": fin,
                "l": to_int(r.get("likes_count")),
                "rt": to_int(r.get("retweet_count")),
                "rp": to_int(r.get("reply_count")),
                "v": to_int(r.get("view_count")),
            })

    # Compute sentiment global, agreement stats, and pairwise confusion matrices
    cats = ["Positif", "Netral", "Negatif"]
    global_sent = Counter()
    ann_dist = {k: Counter() for k in ("a1", "a2", "a3")}
    pairwise = {
        "a1_a2": [[0] * 3 for _ in range(3)],
        "a1_a3": [[0] * 3 for _ in range(3)],
        "a2_a3": [[0] * 3 for _ in range(3)],
    }
    cat_idx = {c: i for i, c in enumerate(cats)}
    agree_counts = {"unanimous": 0, "majority": 0, "tie": 0}
    tie_tweets = []

    for tw in orig_tweets:
        fin = tw["f"]
        if fin in cat_idx:
            global_sent[fin] += 1
        a1, a2, a3 = tw["a1"], tw["a2"], tw["a3"]
        if a1 in cat_idx and a2 in cat_idx and a3 in cat_idx:
            ann_dist["a1"][a1] += 1
            ann_dist["a2"][a2] += 1
            ann_dist["a3"][a3] += 1
            pairwise["a1_a2"][cat_idx[a1]][cat_idx[a2]] += 1
            pairwise["a1_a3"][cat_idx[a1]][cat_idx[a3]] += 1
            pairwise["a2_a3"][cat_idx[a2]][cat_idx[a3]] += 1
            uniq = len({a1, a2, a3})
            if uniq == 1:
                agree_counts["unanimous"] += 1
            elif uniq == 2:
                agree_counts["majority"] += 1
            else:
                agree_counts["tie"] += 1
                tie_tweets.append(tw)

    print("[5/6] Reading edges_temporal.csv & users_v3.csv...")
    daily_interactions = defaultdict(lambda: {"reply": 0, "quote": 0, "mention": 0, "retweet": 0, "non_proxy": 0})
    with open(os.path.join(SNA_DIR, "edges_temporal.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = str(r.get("date", ""))[:10]
            itype = str(r.get("Interaction", "")).strip().lower()
            is_proxy = str(r.get("time_is_proxy", "")).strip().lower() == "true"
            if d:
                if itype in ("reply", "quote", "mention", "retweet"):
                    daily_interactions[d][itype] += 1
                if not is_proxy:
                    daily_interactions[d]["non_proxy"] += 1

    # Users profile breakdown (account creation year & verified across Top 10 communities)
    acc_years = Counter()
    comm_verified = defaultdict(lambda: {"verified": 0, "unverified": 0})
    with open(os.path.join(PROC_DIR, "users_v3.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            u = norm_user(r.get("username"))
            cid = node_comm.get(u, -1)
            if cid < 0:
                continue
            ver = str(r.get("verified", "")).strip().lower() == "true"
            if 0 <= cid < 10:
                comm_verified[cid]["verified" if ver else "unverified"] += 1
            ac = str(r.get("account_created", "")).strip()
            if len(ac) >= 4 and ac[:4].isdigit():
                yr = int(ac[:4])
                if 2006 <= yr <= 2026:
                    acc_years[yr] += 1

    print("[6/6] Assembling dashboard payload...")
    # Prepare compact KOL list & stratified scatter sample
    role_counts = Counter()
    kol_top100 = []
    scatter_nodes = []
    for idx, r in enumerate(kol_global):
        role = r.get("Peran_KOL", "Regular Node / Participant")
        role_counts[role] += 1
        item = {
            "rank": to_int(r.get("Rank_KOL")),
            "username": r.get("Username", ""),
            "comm": to_int(r.get("Community_ID"), -1),
            "comm_size": to_int(r.get("Community_Size")),
            "in_deg": to_int(r.get("In_Degree")),
            "out_deg": to_int(r.get("Out_Degree")),
            "pagerank": round(to_float(r.get("PageRank")), 6),
            "betweenness": round(to_float(r.get("Betweenness")), 6),
            "eigenvector": round(to_float(r.get("Eigenvector")), 4),
            "posts": to_int(r.get("Post_Count")),
            "likes": to_int(r.get("Total_Likes")),
            "retweets": to_int(r.get("Total_Retweets")),
            "followers": to_int(r.get("followers_count"), -1),
            "verified": str(r.get("verified", "")).lower() == "true",
            "score": round(to_float(r.get("KOL_Score")), 2),
            "role": role,
        }
        if idx < 100:
            kol_top100.append(item)
        if idx < 250 or (idx % 120 == 0 and item["followers"] >= 0):
            scatter_nodes.append({
                "u": item["username"],
                "c": item["comm"],
                "f": item["followers"],
                "s": item["score"],
                "l": item["likes"],
                "id": item["in_deg"],
                "v": item["verified"],
                "r": item["role"],
            })

    # Viral tweets top 60
    viral_tweets = sorted(orig_tweets, key=lambda x: (x["l"] + x["rt"] * 2), reverse=True)[:60]

    # Tweet inspector dataset: keep all 90 tie tweets + top 1200 by engagement/recency across communities
    # Actually let's check size: 7,575 original tweets is ~1.8MB total, super fine, or top 2,000 is ~500KB.
    # Let's include ALL 7,575 original tweets with trimmed text (max 300 chars) so search & community filters are 100% exact!
    inspector_tweets = []
    for tw in orig_tweets:
        inspector_tweets.append({
            "id": tw["id"],
            "u": tw["u"],
            "c": tw["c"],
            "t": tw["t"][:320],
            "dt": tw["dt"],
            "a1": tw["a1"],
            "a2": tw["a2"],
            "a3": tw["a3"],
            "f": tw["f"],
            "l": tw["l"],
            "rt": tw["rt"],
            "v": tw["v"],
            "tie": 1 if len({tw["a1"], tw["a2"], tw["a3"]}) == 3 else 0,
        })

    # Sort daily keys
    all_days = sorted(d for d in daily_tweet_counts.keys() if d != "unknown" and d >= "2026-10-20")
    daily_series = []
    for d in all_days:
        di = daily_interactions[d]
        ds = daily_sentiment[d]
        daily_series.append({
            "date": d,
            "orig": daily_tweet_counts[d]["orig"],
            "rt": daily_tweet_counts[d]["rt"],
            "reply": di["reply"],
            "quote": di["quote"],
            "mention": di["mention"],
            "non_proxy": di["non_proxy"],
            "pos": ds["Positif"],
            "neu": ds["Netral"],
            "neg": ds["Negatif"],
        })

    all_hours = sorted(h for h in hourly_tweet_counts.keys() if h != "unknown")
    hourly_series = [
        {"hour": h, "orig": hourly_tweet_counts[h]["orig"], "rt": hourly_tweet_counts[h]["rt"]}
        for h in all_hours
    ]

    payload = {
        "meta": {
            "generated_at": datetime.now(WIB).strftime("%Y-%m-%d %H:%M WIB"),
            "project": "Analisis Jaringan Sosial & Sentimen #IndonesiaSadar",
        },
        "summary": {
            "total_rows": total_raw_rows,
            "unique_tweets": len(seen_all),
            "orig_tweets": len(orig_tweets),
            "rt_tweets": total_rt_rows,
            "total_nodes": to_int(summary_kv.get("Total Nodes (Akun)"), len(node_comm)),
            "total_edges": to_int(summary_kv.get("Total Edges (Pasangan Relasi)"), total_edges_csv),
            "num_communities": to_int(summary_kv.get("Jumlah Komunitas (Louvain)"), len(comm_counts)),
            "modularity_q": round(to_float(summary_kv.get("Skor Modularity Louvain (Q)")), 4),
            "top_kol": summary_kv.get("Top 1 KOL Global", "poconggaib"),
            "top_kol_score": round(to_float(summary_kv.get("Skor EWM-TOPSIS Tertinggi")), 2),
            "ewm_weights": ewm_weights,
            "interaction_totals": dict(interaction_totals),
        },
        "network": {
            "backbone": backbone_graph,
            "galaxy": galaxy_graph,
            "community_sizes": [
                {"cid": cid, "size": cnt}
                for cid, cnt in sorted(comm_counts.items(), key=lambda x: x[1], reverse=True)
            ],
            "community_matrix": comm_matrix,
            "community_matrix_nonproxy": comm_matrix_nonproxy,
        },
        "kol": {
            "top100": kol_top100,
            "per_comm": [
                {
                    "rank_comm": to_int(r.get("Rank_in_Community")),
                    "rank_global": to_int(r.get("Rank_KOL")),
                    "username": r.get("Username", ""),
                    "comm": to_int(r.get("Community_ID")),
                    "score": round(to_float(r.get("KOL_Score")), 2),
                    "in_deg": to_int(r.get("In_Degree")),
                    "betweenness": round(to_float(r.get("Betweenness")), 6),
                    "pagerank": round(to_float(r.get("PageRank")), 6),
                    "likes": to_int(r.get("Total_Likes")),
                    "followers": to_int(r.get("followers_count"), -1),
                }
                for r in kol_per_comm
            ],
            "role_counts": dict(role_counts),
            "scatter": scatter_nodes,
        },
        "temporal": {
            "windows": [
                {
                    "fase": r.get("Fase", ""),
                    "range": r.get("Rentang_Tanggal", ""),
                    "raw_interactions": to_int(r.get("Interaksi_Mentah")),
                    "nonproxy_interactions": to_int(r.get("Interaksi_NonProxy")),
                    "nodes": to_int(r.get("Total_Nodes")),
                    "edges": to_int(r.get("Total_Edges")),
                    "communities": to_int(r.get("Jumlah_Komunitas_Louvain")),
                    "modularity": round(to_float(r.get("Modularity_Q")), 4),
                    "top_kol": r.get("Top_1_KOL", ""),
                    "top_indeg": to_int(r.get("Top_1_In_Degree")),
                    "top_kol_np": r.get("Top_1_KOL_NonProxy", ""),
                    "top_indeg_np": to_int(r.get("Top_1_In_Degree_NonProxy")),
                }
                for r in temporal_windows
            ],
            "top_kol_phase": [
                {
                    "window": r.get("Window", ""),
                    "rank": to_int(r.get("Rank_in_Window")),
                    "username": r.get("Username", ""),
                    "in_deg": to_int(r.get("In_Degree")),
                    "in_deg_np": to_int(r.get("In_Degree_NonProxy")),
                    "pagerank": round(to_float(r.get("PageRank")), 5),
                    "comm": to_int(r.get("Community_ID_Global"), -1),
                }
                for r in top_kol_phase
            ],
            "daily": daily_series,
            "hourly": hourly_series,
        },
        "sentiment": {
            "global": dict(global_sent),
            "kappa": {
                "value": round(to_float(kappa_kv.get("Nilai Fleiss' Kappa (Desimal)")), 4),
                "pct": kappa_kv.get("Nilai Fleiss' Kappa (Persentase)", ""),
                "interpretation": kappa_kv.get("Interpretasi Skala Landis & Koch (1977)", ""),
                "a1_label": kappa_kv.get("Anotator 1", "Groq (qwen/qwen3.8-27b)"),
                "a2_label": kappa_kv.get("Anotator 2", "Google (gemini-3.5-flash-lite)"),
                "a3_label": kappa_kv.get("Anotator 3", "OpenRouter (nvidia/nemotron-3.5-lightning:free)"),
                "pairwise_str": kappa_kv.get("Pairwise Agreement (A1-A2 / A1-A3 / A2-A3)", ""),
                "agree_counts": agree_counts,
            },
            "annotator_dist": {k: dict(v) for k, v in ann_dist.items()},
            "pairwise_matrices": pairwise,
            "per_community": [
                {
                    "cid": to_int(r.get("Community_ID")),
                    "size": to_int(r.get("Community_Size")),
                    "leader": r.get("Top_KOL_Leader", ""),
                    "tweets": to_int(r.get("Jumlah_Tweet_Asli")),
                    "pos": to_int(r.get("Positif_Count")),
                    "neu": to_int(r.get("Netral_Count")),
                    "neg": to_int(r.get("Negatif_Count")),
                    "pos_pct": round(to_float(r.get("Positif_%")), 2),
                    "neu_pct": round(to_float(r.get("Netral_%")), 2),
                    "neg_pct": round(to_float(r.get("Negatif_%")), 2),
                    "dominant": r.get("Dominant_Sentiment", ""),
                    "keywords": r.get("Top_3_Keywords", ""),
                }
                for r in sent_per_comm
            ],
            "tweets": inspector_tweets,
        },
        "topics_users": {
            "hashtags": [
                {"tag": k, **v}
                for k, v in sorted(hashtag_stats.items(), key=lambda x: x[1]["total"], reverse=True)
            ],
            "other_hashtags": [
                {"tag": "#" + k, "count": v} for k, v in other_hashtags.most_common(15)
            ],
            "viral_tweets": viral_tweets,
            "account_years": [
                {"year": yr, "count": cnt} for yr, cnt in sorted(acc_years.items())
            ],
            "comm_verified": [
                {"cid": cid, **comm_verified[cid]} for cid in range(10)
            ],
        },
    }

    os.makedirs(DASH_DIR, exist_ok=True)
    out_js = os.path.join(DASH_DIR, "data.js")
    with open(out_js, "w", encoding="utf-8") as f:
        f.write("window.DASHBOARD_DATA = ")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")

    size_mb = os.path.getsize(out_js) / (1024 * 1024)
    print(f"[DONE] Generated '{out_js}' ({size_mb:.2f} MB)")
    print(f"       Orig tweets: {len(orig_tweets)} | Backbone nodes: {len(backbone_graph['nodes'])} | Galaxy nodes: {len(galaxy_graph['nodes'])}")


if __name__ == "__main__":
    main()
