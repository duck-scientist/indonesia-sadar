(function () {
  "use strict";

  const D = window.DASHBOARD_DATA;
  if (!D) {
    document.body.innerHTML = "<h2 style='padding:24px;color:#bc1107'>data.js tidak ditemukan. Jalankan python3 dashboard/build_data.py terlebih dahulu.</h2>";
    return;
  }

  // Color palette extracted directly from user's attached palette image
  const PALETTE = {
    green: "#09742e",
    greenDark: "#09471f",
    navy: "#0b2a86",
    blue: "#167ace",
    teal: "#047688",
    red: "#bc1107",
    redDeep: "#a31007",
    plum: "#641d46",
    violet: "#8b5cf6",
    slate: "#6b7280",
    ink: "#020304",
    muted: "#4b5563",
    border: "#e1e3e6",
    surface: "#f5f5f5",
    white: "#ffffff",
  };

  const COMM_COLORS = {
    0: PALETTE.navy,
    1: PALETTE.green,
    2: PALETTE.teal,
    3: PALETTE.red,
    4: PALETTE.violet,
    5: PALETTE.plum,
    6: PALETTE.blue,
    7: PALETTE.greenDark,
    8: PALETTE.redDeep,
    9: "#223a87",
  };

  const SENT_COLORS = {
    Positif: PALETTE.green,
    Netral: PALETTE.slate,
    Negatif: PALETTE.red,
  };

  const fmt = (n) => Number(n || 0).toLocaleString("id-ID");
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const tooltip = document.getElementById("tooltip");
  function showTip(evt, html) {
    tooltip.innerHTML = html;
    tooltip.style.display = "block";
    const pad = 14;
    const x = Math.min(window.innerWidth - tooltip.offsetWidth - pad, evt.clientX + pad);
    const y = Math.min(window.innerHeight - tooltip.offsetHeight - pad, evt.clientY + pad);
    tooltip.style.left = Math.max(8, x) + "px";
    tooltip.style.top = Math.max(8, y) + "px";
  }
  function hideTip() {
    tooltip.style.display = "none";
  }

  function sentBadge(s) {
    const cls = s === "Positif" ? "badge-pos" : s === "Negatif" ? "badge-neg" : "badge-neu";
    return `<span class="badge ${cls}">${esc(s)}</span>`;
  }

  document.getElementById("metaSubtitle").textContent =
    `Dataset: ${fmt(D.summary.total_rows)} baris (${fmt(D.summary.orig_tweets)} tweet asli) • ${fmt(D.summary.total_nodes)} akun • ${fmt(D.summary.total_edges)} relasi • Diperbarui ${D.meta.generated_at}`;

  // =========================================================================
  // SVG HELPERS
  // =========================================================================
  function createSvg(w, h) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    return svg;
  }

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text !== null) el.textContent = text;
    return el;
  }

  function drawDonut(containerId, items, centerLabel, centerVal, size = "md") {
    const box = document.getElementById(containerId);
    box.innerHTML = "";
    const isSm = size === "sm";
    const w = isSm ? 260 : 440;
    const h = isSm ? 235 : 230;
    const svg = createSvg(w, h);
    const cx = isSm ? 130 : 120;
    const cy = isSm ? 86 : 115;
    const r = isSm ? 68 : 84;
    const ir = isSm ? 42 : 52;
    const total = items.reduce((s, d) => s + d.value, 0) || 1;
    let angle = -Math.PI / 2;

    items.forEach((d, idx) => {
      const slice = (d.value / total) * Math.PI * 2;
      const a1 = angle, a2 = angle + slice;
      angle = a2;
      const large = slice > Math.PI ? 1 : 0;
      const x1 = cx + r * Math.cos(a1), y1 = cy + r * Math.sin(a1);
      const x2 = cx + r * Math.cos(a2), y2 = cy + r * Math.sin(a2);
      const ix1 = cx + ir * Math.cos(a2), iy1 = cy + ir * Math.sin(a2);
      const ix2 = cx + ir * Math.cos(a1), iy2 = cy + ir * Math.sin(a1);
      const pathD = `M ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2} L ${ix1} ${iy1} A ${ir} ${ir} 0 ${large} 0 ${ix2} ${iy2} Z`;
      const p = svgEl("path", { d: pathD, fill: d.color, stroke: PALETTE.white, "stroke-width": 2, style: "cursor:pointer" });
      p.addEventListener("mousemove", (e) => {
        const pct = ((d.value / total) * 100).toFixed(2);
        showTip(e, `<strong>${esc(d.label)}</strong><br/>Jumlah: ${fmt(d.value)} (${pct}%)`);
      });
      p.addEventListener("mouseleave", hideTip);
      svg.appendChild(p);

      const pct = ((d.value / total) * 100).toFixed(1);
      if (isSm) {
        const ly = 174 + idx * 20;
        svg.appendChild(svgEl("rect", { x: 24, y: ly - 9, width: 10, height: 10, rx: 2, fill: d.color }));
        svg.appendChild(svgEl("text", { x: 40, y: ly, fill: PALETTE.ink, "font-size": 11, "font-weight": 600 }, `${d.label}: ${fmt(d.value)} (${pct}%)`));
      } else {
        const ly = 44 + idx * 38;
        svg.appendChild(svgEl("rect", { x: 235, y: ly - 10, width: 12, height: 12, rx: 3, fill: d.color }));
        svg.appendChild(svgEl("text", { x: 254, y: ly, fill: PALETTE.ink, "font-size": 12.5, "font-weight": 700 }, d.label));
        svg.appendChild(svgEl("text", { x: 254, y: ly + 15, fill: PALETTE.muted, "font-size": 11.5 }, `${fmt(d.value)} (${pct}%)`));
      }
    });

    svg.appendChild(svgEl("text", { x: cx, y: cy - 4, "text-anchor": "middle", fill: PALETTE.muted, "font-size": 10.5, "font-weight": 600 }, centerLabel));
    svg.appendChild(svgEl("text", { x: cx, y: cy + 15, "text-anchor": "middle", fill: PALETTE.ink, "font-size": 15.5, "font-weight": 800 }, centerVal));
    box.appendChild(svg);
  }

  function drawHBar(containerId, items, { maxVal = null, suffix = "", height = 260, labelW = 165 } = {}) {
    const box = document.getElementById(containerId);
    box.innerHTML = "";
    const w = 560, h = Math.max(height, items.length * 26 + 24);
    const svg = createSvg(w, h);
    const padR = 65, padT = 8, padB = 14;
    const plotW = w - labelW - padR;
    const mx = maxVal || Math.max(...items.map((d) => d.value), 1);
    const rowH = (h - padT - padB) / Math.max(items.length, 1);

    items.forEach((d, i) => {
      const y = padT + i * rowH;
      const barH = Math.min(19, rowH * 0.68);
      const by = y + (rowH - barH) / 2;
      const bw = Math.max(2, (d.value / mx) * plotW);

      svg.appendChild(svgEl("text", {
        x: labelW - 8, y: by + barH / 2 + 4, "text-anchor": "end",
        fill: PALETTE.ink, "font-size": 11.5, "font-weight": 600
      }, d.label.length > 24 ? d.label.slice(0, 23) + "…" : d.label));

      const rect = svgEl("rect", {
        x: labelW, y: by, width: bw, height: barH, rx: 4, fill: d.color || PALETTE.navy
      });
      rect.addEventListener("mousemove", (e) => {
        showTip(e, d.tip || `<strong>${esc(d.label)}</strong><br/>Nilai: ${fmt(d.value)}${suffix}`);
      });
      rect.addEventListener("mouseleave", hideTip);
      svg.appendChild(rect);

      svg.appendChild(svgEl("text", {
        x: labelW + bw + 6, y: by + barH / 2 + 4,
        fill: PALETTE.muted, "font-size": 11, "font-weight": 700
      }, `${Number.isInteger(d.value) ? fmt(d.value) : d.value}${suffix}`));
    });
    box.appendChild(svg);
  }

  // =========================================================================
  // 1. OVERVIEW
  // =========================================================================
  function renderOverview() {
    const s = D.summary;
    const kpis = [
      { label: "Total Data Tweet", val: fmt(s.total_rows), sub: `${fmt(s.orig_tweets)} asli • ${fmt(s.rt_tweets)} retweet` },
      { label: "Komunitas Louvain", val: `${s.num_communities} Klaster`, sub: `Modularity Q = ${s.modularity_q}` },
      { label: "Top 1 KOL Global", val: `@${s.top_kol}`, sub: `Skor EWM-TOPSIS = ${s.top_kol_score}` },
      { label: "Reliabilitas 3-LLM", val: `κ = ${D.sentiment.kappa.value}`, sub: `${D.sentiment.kappa.pct} — Substantial Agreement` },
      { label: "Sentimen Dominan", val: `${((D.sentiment.global.Negatif / s.orig_tweets) * 100).toFixed(1)}% Negatif`, sub: `Netral ${((D.sentiment.global.Netral / s.orig_tweets) * 100).toFixed(1)}% • Positif ${((D.sentiment.global.Positif / s.orig_tweets) * 100).toFixed(1)}%` },
    ];
    document.getElementById("overviewKpis").innerHTML = kpis
      .map((k) => `<div class="kpi-card"><div class="kpi-label">${esc(k.label)}</div><div class="kpi-val">${esc(k.val)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`)
      .join("");

    const it = s.interaction_totals;
    const totalIt = (it.retweet || 0) + (it.reply || 0) + (it.quote || 0) + (it.mention || 0);
    drawDonut("chartInteractionDonut", [
      { label: "Retweet", value: it.retweet || 0, color: PALETTE.navy },
      { label: "Reply", value: it.reply || 0, color: PALETTE.green },
      { label: "Quote", value: it.quote || 0, color: PALETTE.teal },
      { label: "Mention", value: it.mention || 0, color: PALETTE.violet },
    ], "Total Interaksi", fmt(totalIt));

    const sg = D.sentiment.global;
    drawDonut("chartGlobalSentiment", [
      { label: "Negatif", value: sg.Negatif || 0, color: SENT_COLORS.Negatif },
      { label: "Netral", value: sg.Netral || 0, color: SENT_COLORS.Netral },
      { label: "Positif", value: sg.Positif || 0, color: SENT_COLORS.Positif },
    ], "Tweet Asli", fmt(s.orig_tweets));
  }

  // =========================================================================
  // 2. NETWORK & KOMUNITAS
  // =========================================================================
  const netState = {
    mode: "backbone",
    colorBy: "comm",
    commFilter: "all",
    bridgeOnly: false,
    search: "",
    zoom: 1,
    panX: 0,
    panY: 0,
    selectedNode: null,
    computedPositions: {},
  };

  function getNetData() {
    return D.network[netState.mode];
  }

  function prepareNetBounds(mode) {
    if (netState.computedPositions[mode]) return netState.computedPositions[mode];
    const g = D.network[mode];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    g.nodes.forEach((n) => {
      if (n.x < minX) minX = n.x;
      if (n.x > maxX) maxX = n.x;
      if (n.y < minY) minY = n.y;
      if (n.y > maxY) maxY = n.y;
    });
    const nodeMap = new Map();
    g.nodes.forEach((n) => nodeMap.set(n.id, n));
    const res = { minX, maxX, minY, maxY, nodeMap };
    netState.computedPositions[mode] = res;
    return res;
  }

  function initNetwork() {
    const sel = document.getElementById("netCommFilter");
    D.sentiment.per_community.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = String(c.cid);
      opt.textContent = `C${c.cid} (@${c.leader} — ${fmt(c.size)} node)`;
      sel.appendChild(opt);
    });

    document.querySelectorAll("#netModeGroup .pill-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#netModeGroup .pill-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        netState.mode = b.dataset.mode;
        netState.selectedNode = null;
        netState.zoom = 1;
        netState.panX = 0;
        netState.panY = 0;
        drawNetwork();
      })
    );

    document.querySelectorAll("#netColorGroup .pill-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#netColorGroup .pill-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        netState.colorBy = b.dataset.color;
        renderNetLegend();
        drawNetwork();
      })
    );

    sel.addEventListener("change", () => {
      netState.commFilter = sel.value;
      drawNetwork();
    });
    document.getElementById("netBridgeOnly").addEventListener("change", (e) => {
      netState.bridgeOnly = e.target.checked;
      drawNetwork();
    });
    document.getElementById("netSearch").addEventListener("input", (e) => {
      netState.search = e.target.value.trim().toLowerCase().replace(/^@/, "");
      drawNetwork();
    });
    document.getElementById("netResetBtn").addEventListener("click", () => {
      netState.zoom = 1;
      netState.panX = 0;
      netState.panY = 0;
      drawNetwork();
    });
    document.getElementById("netZoomIn").addEventListener("click", () => {
      netState.zoom *= 1.3;
      drawNetwork();
    });
    document.getElementById("netZoomOut").addEventListener("click", () => {
      netState.zoom = Math.max(0.3, netState.zoom / 1.3);
      drawNetwork();
    });

    setupCanvasEvents();
    renderNetLegend();
    drawNetwork();
  }

  function renderNetLegend() {
    const leg = document.getElementById("netLegend");
    if (netState.colorBy === "sent") {
      leg.innerHTML = Object.entries(SENT_COLORS)
        .map(([k, c]) => `<span class="legend-item"><span class="dot" style="background:${c}"></span>${k}</span>`)
        .join("");
    } else {
      leg.innerHTML = D.sentiment.per_community
        .map((c) => `<span class="legend-item" data-cid="${c.cid}"><span class="dot" style="background:${COMM_COLORS[c.cid] || PALETTE.slate}"></span>C${c.cid}: @${esc(c.leader)}</span>`)
        .join("");
      leg.querySelectorAll(".legend-item").forEach((el) => {
        el.addEventListener("click", () => {
          const cid = el.dataset.cid;
          const sel = document.getElementById("netCommFilter");
          sel.value = sel.value === cid ? "all" : cid;
          netState.commFilter = sel.value;
          drawNetwork();
        });
      });
    }
  }

  function worldToScreen(x, y, bounds, cw, ch) {
    const spanX = bounds.maxX - bounds.minX || 1;
    const spanY = bounds.maxY - bounds.minY || 1;
    const scale = Math.min((cw - 80) / spanX, (ch - 80) / spanY) * netState.zoom;
    const cx = (bounds.minX + bounds.maxX) / 2;
    const cy = (bounds.minY + bounds.maxY) / 2;
    return [
      cw / 2 + (x - cx) * scale + netState.panX,
      ch / 2 - (y - cy) * scale + netState.panY,
    ];
  }

  function drawNetwork() {
    const canvas = document.getElementById("networkCanvas");
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(300, rect.width);
    const ch = Math.max(300, rect.height);
    canvas.width = cw * dpr;
    canvas.height = ch * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const g = getNetData();
    const bounds = prepareNetBounds(netState.mode);
    const isGalaxy = netState.mode === "galaxy";
    const cf = netState.commFilter;

    const posMap = new Map();
    g.nodes.forEach((n) => {
      posMap.set(n.id, worldToScreen(n.x, n.y, bounds, cw, ch));
    });

    // Edges
    g.edges.forEach((e) => {
      const srcId = isGalaxy ? e.s : e.source;
      const tgtId = isGalaxy ? e.t : e.target;
      const isBridge = isGalaxy ? e.b === 1 : e.is_bridge;
      if (netState.bridgeOnly && !isBridge) return;
      const sn = bounds.nodeMap.get(srcId);
      const tn = bounds.nodeMap.get(tgtId);
      if (!sn || !tn) return;
      if (cf !== "all") {
        const sc = isGalaxy ? sn.c : sn.comm;
        const tc = isGalaxy ? tn.c : tn.comm;
        if (String(sc) !== cf && String(tc) !== cf) return;
      }
      const p1 = posMap.get(srcId);
      const p2 = posMap.get(tgtId);
      if (!p1 || !p2) return;
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      if (netState.selectedNode && (srcId === netState.selectedNode.id || tgtId === netState.selectedNode.id)) {
        ctx.strokeStyle = "rgba(11, 42, 134, 0.85)";
        ctx.lineWidth = 1.6;
      } else if (isBridge) {
        ctx.strokeStyle = isGalaxy ? "rgba(139, 92, 246, 0.25)" : "rgba(139, 92, 246, 0.48)";
        ctx.lineWidth = isGalaxy ? 0.8 : 1.1;
      } else {
        ctx.strokeStyle = isGalaxy ? "rgba(100, 116, 139, 0.10)" : "rgba(100, 116, 139, 0.22)";
        ctx.lineWidth = 0.65;
      }
      ctx.stroke();
    });

    // Nodes
    g.nodes.forEach((n) => {
      const comm = isGalaxy ? n.c : n.comm;
      const sent = isGalaxy ? n.st : n.sentiment;
      const isHub = isGalaxy ? n.h : n.is_top_hub;
      const kolScore = isGalaxy ? n.k : n.kol_score;
      const [sx, sy] = posMap.get(n.id);
      if (sx < -30 || sx > cw + 30 || sy < -30 || sy > ch + 30) return;

      const matchComm = cf === "all" || String(comm) === cf;
      const matchSearch = !netState.search || n.id.includes(netState.search);
      const dimmed = !matchComm || (netState.search && !matchSearch);

      const baseR = isGalaxy
        ? Math.max(1.8, Math.min(13, (n.s || 2) * 0.42))
        : Math.max(3.2, Math.min(18, (n.size || 6) * 0.25));
      const r = baseR * Math.sqrt(Math.min(netState.zoom, 3));

      const fill = netState.colorBy === "sent"
        ? (SENT_COLORS[sent] || PALETTE.slate)
        : (COMM_COLORS[comm] || PALETTE.slate);

      ctx.globalAlpha = dimmed ? 0.14 : 0.92;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();

      if ((isHub || kolScore >= 12 || (netState.search && matchSearch)) && !dimmed) {
        ctx.lineWidth = netState.search && matchSearch ? 2.6 : 1.4;
        ctx.strokeStyle = netState.search && matchSearch ? PALETTE.violet : PALETTE.ink;
        ctx.stroke();
      }

      if (netState.selectedNode && netState.selectedNode.id === n.id) {
        ctx.lineWidth = 3;
        ctx.strokeStyle = PALETTE.violet;
        ctx.stroke();
      }

      if (!dimmed && (isHub || (netState.search && matchSearch) || (!isGalaxy && kolScore >= 8 && netState.zoom >= 1.1))) {
        ctx.globalAlpha = 0.98;
        ctx.font = "700 11px Inter, sans-serif";
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText("@" + n.id, sx + r + 4, sy + 3);
      }
    });
    ctx.globalAlpha = 1;
  }

  function setupCanvasEvents() {
    const canvas = document.getElementById("networkCanvas");
    let dragging = false, moved = false, lastX = 0, lastY = 0;

    function findNodeAt(mx, my) {
      const rect = canvas.getBoundingClientRect();
      const g = getNetData();
      const bounds = prepareNetBounds(netState.mode);
      let best = null, bestDist = 14;
      for (const n of g.nodes) {
        const [sx, sy] = worldToScreen(n.x, n.y, bounds, rect.width, rect.height);
        const dist = Math.hypot(sx - mx, sy - my);
        if (dist < bestDist) {
          bestDist = dist;
          best = n;
        }
      }
      return best;
    }

    canvas.addEventListener("mousedown", (e) => {
      dragging = true;
      moved = false;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener("mouseup", () => { dragging = false; });
    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      if (dragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
        netState.panX += dx;
        netState.panY += dy;
        lastX = e.clientX;
        lastY = e.clientY;
        drawNetwork();
        hideTip();
        return;
      }
      const n = findNodeAt(e.clientX - rect.left, e.clientY - rect.top);
      if (n) {
        const isGal = netState.mode === "galaxy";
        const comm = isGal ? n.c : n.comm;
        const score = isGal ? n.k : n.kol_score;
        const indeg = isGal ? n.d : n.in_deg;
        const sent = isGal ? n.st : n.sentiment;
        showTip(e, `<strong>@${esc(n.id)}</strong><br/>Komunitas: C${comm} • Sentimen: ${esc(sent)}<br/>KOL Score: ${score} • In-Degree: ${fmt(indeg)}`);
      } else {
        hideTip();
      }
    });
    canvas.addEventListener("mouseleave", hideTip);
    canvas.addEventListener("click", (e) => {
      if (moved) return;
      const rect = canvas.getBoundingClientRect();
      const n = findNodeAt(e.clientX - rect.left, e.clientY - rect.top);
      if (n) {
        netState.selectedNode = n;
        drawNetwork();
        showNodeDetails(n);
      }
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 0.87;
      netState.zoom = Math.max(0.3, Math.min(12, netState.zoom * factor));
      drawNetwork();
    }, { passive: false });
  }

  function showNodeDetails(n) {
    const isGal = netState.mode === "galaxy";
    const id = n.id;
    const comm = isGal ? n.c : n.comm;
    const score = isGal ? n.k : n.kol_score;
    const indeg = isGal ? n.d : n.in_deg;
    const sent = isGal ? n.st : n.sentiment;
    const kolMatch = D.kol.top100.find((k) => k.username === id);

    const g = getNetData();
    const neighbors = [];
    g.edges.forEach((e) => {
      const s = isGal ? e.s : e.source;
      const t = isGal ? e.t : e.target;
      const w = isGal ? e.w : e.weight;
      if (s === id) neighbors.push({ peer: t, dir: "→", w });
      else if (t === id) neighbors.push({ peer: s, dir: "←", w });
    });
    neighbors.sort((a, b) => b.w - a.w);

    const insp = document.getElementById("nodeInspector");
    insp.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <h3 style="margin:0;font-size:15px;">@${esc(id)}</h3>
        ${sentBadge(sent)}
      </div>
      <div style="margin-top:6px;">
        <span class="badge badge-info">Komunitas C${comm}</span>
        ${kolMatch ? `<span class="badge badge-warn">Rank #${kolMatch.rank}</span>` : ""}
      </div>
      <div class="kv-list">
        <div class="kv-k">KOL Score</div><div class="kv-v">${score}</div>
        <div class="kv-k">In-Degree</div><div class="kv-v">${fmt(indeg)}</div>
        ${!isGal ? `<div class="kv-k">Out-Degree</div><div class="kv-v">${fmt(n.out_deg)}</div>` : ""}
        ${!isGal ? `<div class="kv-k">PageRank</div><div class="kv-v">${n.pagerank}</div>` : ""}
        ${!isGal ? `<div class="kv-k">Betweenness</div><div class="kv-v">${n.betweenness}</div>` : ""}
        ${!isGal ? `<div class="kv-k">Peran Top-N</div><div class="kv-v">${esc(n.role)}</div>` : ""}
        ${kolMatch ? `<div class="kv-k">Followers</div><div class="kv-v">${fmt(kolMatch.followers)}</div>` : ""}
        ${kolMatch ? `<div class="kv-k">Total Likes</div><div class="kv-v">${fmt(kolMatch.likes)}</div>` : ""}
      </div>
      <h4 style="margin:14px 0 6px;font-size:12px;color:var(--text-muted);">Koneksi Terkuat di Subgraf (${neighbors.length})</h4>
      <div style="display:flex;flex-direction:column;gap:4px;font-size:12px;">
        ${neighbors.slice(0, 11).map((nb) => `
          <div style="display:flex;justify-content:space-between;padding:4px 8px;background:#ffffff;border-radius:6px;border:1px solid var(--border);">
            <span>${nb.dir} @${esc(nb.peer)}</span>
            <strong>w=${nb.w}</strong>
          </div>
        `).join("") || "<span style='color:var(--text-muted)'>Tidak ada edge di tampilan aktif</span>"}
      </div>
    `;
  }

  // =========================================================================
  // 3. KOL & CENTRALITY
  // =========================================================================
  let kolSort = { col: "rank", asc: true };

  function initKol() {
    document.querySelectorAll("#kolTopNGroup .pill-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#kolTopNGroup .pill-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        drawTopKolChart(Number(b.dataset.n));
      })
    );

    const cSel = document.getElementById("kolCommSelect");
    D.sentiment.per_community.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = String(c.cid);
      opt.textContent = `Top 5 Komunitas C${c.cid} (@${c.leader})`;
      cSel.appendChild(opt);
    });
    cSel.addEventListener("change", renderKolGlobalTable);
    document.getElementById("kolSearch").addEventListener("input", renderKolGlobalTable);
    document.getElementById("kolRoleFilter").addEventListener("change", renderKolGlobalTable);

    drawTopKolChart(10);
    renderKolGlobalTable();
  }

  function drawTopKolChart(n) {
    const list = D.kol.top100.slice(0, n);
    drawHBar("chartTopKol", list.map((k) => ({
      label: `@${k.username} (C${k.comm})`,
      value: k.score,
      color: COMM_COLORS[k.comm] || PALETTE.navy,
      tip: `<strong>#${k.rank} @${esc(k.username)}</strong><br/>KOL Score: ${k.score}<br/>In-Degree: ${fmt(k.in_deg)} • Betweenness: ${k.betweenness}<br/>Likes: ${fmt(k.likes)} • Followers: ${fmt(k.followers)}`,
    })), { maxVal: 105, height: Math.max(280, n * 23), labelW: 168 });
  }

  function renderKolGlobalTable() {
    const cf = document.getElementById("kolCommSelect").value;
    const q = document.getElementById("kolSearch").value.trim().toLowerCase().replace(/^@/, "");
    const rf = document.getElementById("kolRoleFilter").value;

    let rows;
    if (cf !== "all") {
      rows = D.kol.per_comm
        .filter((r) => String(r.comm) === cf)
        .map((r) => ({
          rank: r.rank_global,
          username: r.username,
          comm: r.comm,
          score: r.score,
          in_deg: r.in_deg,
          betweenness: r.betweenness,
          pagerank: r.pagerank,
          likes: r.likes,
          followers: r.followers,
          role: r.rank_global <= 15 ? "Top 15 Global KOL" : r.rank_comm === 1 ? "Community Leader" : "Regular Node / Participant",
        }));
    } else {
      rows = D.kol.top100;
    }

    rows = rows.filter((r) => {
      if (rf !== "all" && r.role !== rf) return false;
      if (q && !r.username.includes(q) && !String(r.comm).includes(q)) return false;
      return true;
    });

    rows = [...rows].sort((a, b) => {
      const av = a[kolSort.col], bv = b[kolSort.col];
      if (typeof av === "string") return kolSort.asc ? av.localeCompare(bv) : bv.localeCompare(av);
      return kolSort.asc ? av - bv : bv - av;
    });

    const cols = [
      ["rank", "Rank"], ["username", "Username"], ["comm", "Comm"], ["score", "Score"],
      ["in_deg", "In-Deg"], ["betweenness", "Betw"], ["likes", "Likes"], ["role", "Peran Top-N"]
    ];
    const wrap = document.getElementById("kolGlobalTable");
    wrap.innerHTML = `
      <table>
        <thead><tr>${cols.map(([k, lbl]) => `<th data-col="${k}">${lbl}${kolSort.col === k ? (kolSort.asc ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead>
        <tbody>
          ${rows.map((r) => `
            <tr>
              <td>#${r.rank}</td>
              <td><strong>@${esc(r.username)}</strong></td>
              <td><span class="badge badge-info">C${r.comm}</span></td>
              <td><strong>${r.score}</strong></td>
              <td>${fmt(r.in_deg)}</td>
              <td>${r.betweenness}</td>
              <td>${fmt(r.likes)}</td>
              <td>${esc(r.role)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
    wrap.querySelectorAll("th").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.col;
        if (kolSort.col === col) kolSort.asc = !kolSort.asc;
        else { kolSort.col = col; kolSort.asc = col === "rank" || col === "username"; }
        renderKolGlobalTable();
      });
    });
  }

  // =========================================================================
  // 4. TEMPORAL
  // =========================================================================
  function initTemporal() {
    document.querySelectorAll("#timeGranGroup .pill-btn").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#timeGranGroup .pill-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        drawTimeline(b.dataset.gran);
      })
    );
    drawTimeline("daily");
    drawWindowEvo();
    drawBumpKol();
    drawDailySentiment();
  }

  function drawTimeline(gran) {
    const box = document.getElementById("chartTimeline");
    box.innerHTML = "";
    const rows = gran === "hourly" ? D.temporal.hourly : D.temporal.daily;
    const w = 1040, h = 270;
    const svg = createSvg(w, h);
    const padL = 58, padR = 24, padT = 26, padB = 42;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxVal = Math.max(...rows.map((r) => r.orig + r.rt), 10);

    for (let g = 0; g <= 4; g++) {
      const y = padT + (ph * g) / 4;
      const val = Math.round(maxVal * (1 - g / 4));
      svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: padL + pw, y2: y, stroke: PALETTE.border, "stroke-dasharray": "3 3" }));
      svg.appendChild(svgEl("text", { x: padL - 8, y: y + 4, "text-anchor": "end", fill: PALETTE.muted, "font-size": 10.5 }, fmt(val)));
    }

    const step = pw / Math.max(rows.length, 1);
    const bw = Math.max(2, step * 0.72);
    rows.forEach((r, i) => {
      const x = padL + i * step + (step - bw) / 2;
      const hRt = (r.rt / maxVal) * ph;
      const hOrig = (r.orig / maxVal) * ph;

      const r1 = svgEl("rect", { x, y: padT + ph - hRt - hOrig, width: bw, height: hOrig, fill: PALETTE.green });
      const r2 = svgEl("rect", { x, y: padT + ph - hRt, width: bw, height: hRt, fill: PALETTE.navy, "fill-opacity": 0.85 });
      const lbl = gran === "hourly" ? r.hour : r.date;
      const tipHtml = `<strong>${esc(lbl)}</strong><br/>Tweet Asli: ${fmt(r.orig)}<br/>Retweet: ${fmt(r.rt)}<br/>Total: ${fmt(r.orig + r.rt)}`;
      [r1, r2].forEach((el) => {
        el.addEventListener("mousemove", (e) => showTip(e, tipHtml));
        el.addEventListener("mouseleave", hideTip);
        svg.appendChild(el);
      });

      const showEvery = gran === "hourly" ? 12 : 1;
      if (i % showEvery === 0) {
        const shortLbl = gran === "hourly" ? r.hour.slice(5, 13) + "h" : r.date.slice(5);
        svg.appendChild(svgEl("text", { x: x + bw / 2, y: padT + ph + 16, "text-anchor": "middle", fill: PALETTE.muted, "font-size": 10 }, shortLbl));
      }
    });

    svg.appendChild(svgEl("rect", { x: padL, y: 6, width: 10, height: 10, fill: PALETTE.green }));
    svg.appendChild(svgEl("text", { x: padL + 14, y: 15, fill: PALETTE.ink, "font-size": 11, "font-weight": 600 }, "Tweet Asli"));
    svg.appendChild(svgEl("rect", { x: padL + 95, y: 6, width: 10, height: 10, fill: PALETTE.navy }));
    svg.appendChild(svgEl("text", { x: padL + 109, y: 15, fill: PALETTE.ink, "font-size": 11, "font-weight": 600 }, "Retweet"));
    box.appendChild(svg);
  }

  function drawWindowEvo() {
    const wins = D.temporal.windows;
    const box = document.getElementById("chartWindowEvo");
    box.innerHTML = "";
    const w = 540, h = 280;
    const svg = createSvg(w, h);
    const padL = 55, padR = 45, padT = 34, padB = 46;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxNE = Math.max(...wins.map((x) => Math.max(x.nodes, x.edges)), 1000);
    const seg = pw / wins.length;

    [0, 0.5, 1].forEach((f) => {
      const y = padT + ph * (1 - f);
      svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: padL + pw, y2: y, stroke: PALETTE.border, "stroke-dasharray": "3 3" }));
      svg.appendChild(svgEl("text", { x: padL - 6, y: y + 4, "text-anchor": "end", fill: PALETTE.muted, "font-size": 10 }, fmt(Math.round(maxNE * f))));
    });

    // Legend
    svg.appendChild(svgEl("rect", { x: padL, y: 8, width: 10, height: 10, fill: PALETTE.navy }));
    svg.appendChild(svgEl("text", { x: padL + 14, y: 17, fill: PALETTE.ink, "font-size": 10.5, "font-weight": 600 }, "Nodes"));
    svg.appendChild(svgEl("rect", { x: padL + 68, y: 8, width: 10, height: 10, fill: PALETTE.green }));
    svg.appendChild(svgEl("text", { x: padL + 82, y: 17, fill: PALETTE.ink, "font-size": 10.5, "font-weight": 600 }, "Edges"));
    svg.appendChild(svgEl("circle", { cx: padL + 140, cy: 13, r: 4.5, fill: PALETTE.red }));
    svg.appendChild(svgEl("text", { x: padL + 149, y: 17, fill: PALETTE.ink, "font-size": 10.5, "font-weight": 600 }, "Modularity Q"));

    const linePts = [];
    wins.forEach((win, i) => {
      const cx = padL + i * seg + seg / 2;
      const bw = 34;
      const hn = (win.nodes / maxNE) * ph;
      const he = (win.edges / maxNE) * ph;

      const bn = svgEl("rect", { x: cx - bw - 3, y: padT + ph - hn, width: bw, height: hn, rx: 4, fill: PALETTE.navy });
      const be = svgEl("rect", { x: cx + 3, y: padT + ph - he, width: bw, height: he, rx: 4, fill: PALETTE.green });
      const tip = `<strong>Window ${i + 1} (${esc(win.range)})</strong><br/>Nodes: ${fmt(win.nodes)} • Edges: ${fmt(win.edges)}<br/>Modularity Q: ${win.modularity} (${win.communities} komunitas)<br/>Top Hub: @${esc(win.top_kol)} (${fmt(win.top_indeg)})<br/>Non-Proxy Hub: @${esc(win.top_kol_np)} (${fmt(win.top_indeg_np)})`;
      [bn, be].forEach((el) => {
        el.addEventListener("mousemove", (e) => showTip(e, tip));
        el.addEventListener("mouseleave", hideTip);
        svg.appendChild(el);
      });

      const qy = padT + ph - ((win.modularity - 0.3) / 0.55) * ph;
      linePts.push([cx, qy, win.modularity]);
      svg.appendChild(svgEl("text", { x: cx, y: padT + ph + 16, "text-anchor": "middle", fill: PALETTE.ink, "font-size": 11, "font-weight": 700 }, `Window ${i + 1}`));
      svg.appendChild(svgEl("text", { x: cx, y: padT + ph + 30, "text-anchor": "middle", fill: PALETTE.muted, "font-size": 10 }, win.range.replace("2026-", "").replace(" s.d. 2026-", "–")));
    });

    svg.appendChild(svgEl("polyline", { points: linePts.map((p) => `${p[0]},${p[1]}`).join(" "), fill: "none", stroke: PALETTE.red, "stroke-width": 2.6 }));
    linePts.forEach(([x, y, q]) => {
      svg.appendChild(svgEl("circle", { cx: x, cy: y, r: 5, fill: PALETTE.red, stroke: PALETTE.white, "stroke-width": 1.5 }));
      svg.appendChild(svgEl("text", { x, y: y - 10, "text-anchor": "middle", fill: PALETTE.redDeep, "font-size": 11, "font-weight": 800 }, `Q=${q}`));
    });
    box.appendChild(svg);
  }

  function drawBumpKol() {
    const rows = D.temporal.top_kol_phase;
    const box = document.getElementById("chartBumpKol");
    box.innerHTML = "";
    const w = 540, h = 280;
    const svg = createSvg(w, h);
    const padL = 62, padR = 115, padT = 28, padB = 34;
    const pw = w - padL - padR, ph = h - padT - padB;
    const winNames = [...new Set(rows.map((r) => r.window))];
    const xs = winNames.map((_, i) => padL + (i * pw) / Math.max(winNames.length - 1, 1));
    const yForRank = (r) => padT + ((r - 1) / 4) * ph;

    [1, 2, 3, 4, 5].forEach((rk) => {
      const y = yForRank(rk);
      svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: padL + pw, y2: y, stroke: PALETTE.border, "stroke-dasharray": "3 3" }));
      svg.appendChild(svgEl("text", { x: padL - 12, y: y + 4, "text-anchor": "end", fill: PALETTE.muted, "font-size": 11, "font-weight": 700 }, `#${rk}`));
    });

    xs.forEach((x, i) => {
      svg.appendChild(svgEl("text", { x, y: h - 10, "text-anchor": "middle", fill: PALETTE.ink, "font-size": 11, "font-weight": 700 }, `Window ${i + 1}`));
    });

    const users = [...new Set(rows.map((r) => r.username))];
    const palette = [PALETTE.navy, PALETTE.green, PALETTE.red, PALETTE.violet, PALETTE.teal, PALETTE.plum, PALETTE.blue, PALETTE.greenDark, PALETTE.redDeep];
    users.forEach((u, idx) => {
      const col = palette[idx % palette.length];
      const uPts = [];
      winNames.forEach((wn, wi) => {
        const hit = rows.find((r) => r.window === wn && r.username === u);
        if (hit) uPts.push({ x: xs[wi], y: yForRank(hit.rank), hit, wi });
      });
      if (uPts.length >= 2) {
        svg.appendChild(svgEl("polyline", { points: uPts.map((p) => `${p.x},${p.y}`).join(" "), fill: "none", stroke: col, "stroke-width": 2.4 }));
      }
      uPts.forEach((p) => {
        const c = svgEl("circle", { cx: p.x, cy: p.y, r: 5.2, fill: col, stroke: PALETTE.white, "stroke-width": 1.3 });
        c.addEventListener("mousemove", (e) => {
          showTip(e, `<strong>@${esc(u)}</strong> — Window ${p.wi + 1}<br/>Rank #${p.hit.rank} • In-Deg: ${fmt(p.hit.in_deg)} (Non-Proxy: ${fmt(p.hit.in_deg_np)})`);
        });
        c.addEventListener("mouseleave", hideTip);
        svg.appendChild(c);
        svg.appendChild(svgEl("text", { x: p.x + 8, y: p.y + 4, fill: PALETTE.ink, "font-size": 10.2, "font-weight": 700 }, `@${u}`));
      });
    });
    box.appendChild(svg);
  }

  function drawDailySentiment() {
    const rows = D.temporal.daily;
    const box = document.getElementById("chartDailySentiment");
    box.innerHTML = "";
    const w = 1040, h = 250;
    const svg = createSvg(w, h);
    const padL = 55, padR = 24, padT = 26, padB = 34;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxV = Math.max(...rows.map((r) => Math.max(r.pos, r.neu, r.neg)), 10);

    [0, 0.5, 1].forEach((f) => {
      const y = padT + ph * (1 - f);
      svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: padL + pw, y2: y, stroke: PALETTE.border, "stroke-dasharray": "3 3" }));
      svg.appendChild(svgEl("text", { x: padL - 8, y: y + 4, "text-anchor": "end", fill: PALETTE.muted, "font-size": 10.5 }, fmt(Math.round(maxV * f))));
    });

    const series = [
      { key: "neg", label: "Negatif", color: SENT_COLORS.Negatif },
      { key: "neu", label: "Netral", color: SENT_COLORS.Netral },
      { key: "pos", label: "Positif", color: SENT_COLORS.Positif },
    ];
    series.forEach((s, si) => {
      const pts = rows.map((r, i) => {
        const x = padL + (i * pw) / Math.max(rows.length - 1, 1);
        const y = padT + ph - (r[s.key] / maxV) * ph;
        return [x, y, r];
      });
      svg.appendChild(svgEl("polyline", { points: pts.map((p) => `${p[0]},${p[1]}`).join(" "), fill: "none", stroke: s.color, "stroke-width": 2.4 }));
      pts.forEach(([x, y, r]) => {
        const c = svgEl("circle", { cx: x, cy: y, r: 4, fill: s.color, stroke: PALETTE.white, "stroke-width": 1 });
        c.addEventListener("mousemove", (e) => {
          showTip(e, `<strong>${esc(r.date)}</strong><br/>Negatif: ${fmt(r.neg)} • Netral: ${fmt(r.neu)} • Positif: ${fmt(r.pos)}`);
        });
        c.addEventListener("mouseleave", hideTip);
        svg.appendChild(c);
      });
      svg.appendChild(svgEl("rect", { x: padL + si * 95, y: 6, width: 10, height: 10, fill: s.color }));
      svg.appendChild(svgEl("text", { x: padL + si * 95 + 14, y: 15, fill: PALETTE.ink, "font-size": 11, "font-weight": 600 }, s.label));
    });

    rows.forEach((r, i) => {
      const x = padL + (i * pw) / Math.max(rows.length - 1, 1);
      svg.appendChild(svgEl("text", { x, y: padT + ph + 18, "text-anchor": "middle", fill: PALETTE.muted, "font-size": 10 }, r.date.slice(5)));
    });
    box.appendChild(svg);
  }

  // =========================================================================
  // 5. SENTIMENT & MULTI-LLM + AUDIT TWEET
  // =========================================================================
  function initSentimentAndInspector() {
    const cSel = document.getElementById("twCommFilter");
    D.sentiment.per_community.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = String(c.cid);
      opt.textContent = `C${c.cid} (@${c.leader})`;
      cSel.appendChild(opt);
    });

    ["twCommFilter", "twSentFilter", "twAgreeFilter", "twSort"].forEach((id) =>
      document.getElementById(id).addEventListener("change", renderTweetInspector)
    );
    document.getElementById("twSearch").addEventListener("input", renderTweetInspector);

    drawCommSentimentChart();
    renderTweetInspector();
  }

  function drawCommSentimentChart() {
    const rows = D.sentiment.per_community;
    const box = document.getElementById("chartCommSentiment");
    box.innerHTML = "";
    const w = 1040, h = 340;
    const svg = createSvg(w, h);
    const padL = 210, padR = 16, padT = 24, padB = 20;
    const pw = w - padL - padR, rh = (h - padT - padB) / rows.length;

    [["Positif", SENT_COLORS.Positif], ["Netral", SENT_COLORS.Netral], ["Negatif", SENT_COLORS.Negatif]].forEach(([lbl, col], idx) => {
      svg.appendChild(svgEl("rect", { x: padL + idx * 85, y: 4, width: 10, height: 10, rx: 2, fill: col }));
      svg.appendChild(svgEl("text", { x: padL + idx * 85 + 14, y: 13, fill: PALETTE.ink, "font-size": 11, "font-weight": 600 }, lbl));
    });

    rows.forEach((r, i) => {
      const y = padT + i * rh;
      const bh = rh * 0.68;
      const by = y + (rh - bh) / 2;

      const lbl = svgEl("text", {
        x: padL - 8, y: by + bh / 2 + 4, "text-anchor": "end",
        fill: PALETTE.ink, "font-size": 11, "font-weight": 700, style: "cursor:pointer"
      }, `C${r.cid} @${r.leader} (${r.tweets})`);
      lbl.addEventListener("click", () => {
        document.getElementById("twCommFilter").value = String(r.cid);
        renderTweetInspector();
        document.getElementById("sec-inspector").scrollIntoView({ behavior: "smooth" });
      });
      svg.appendChild(lbl);

      const segs = [
        { val: r.pos_pct, cnt: r.pos, col: SENT_COLORS.Positif, name: "Positif" },
        { val: r.neu_pct, cnt: r.neu, col: SENT_COLORS.Netral, name: "Netral" },
        { val: r.neg_pct, cnt: r.neg, col: SENT_COLORS.Negatif, name: "Negatif" },
      ];
      let curX = padL;
      segs.forEach((s) => {
        const sw = (s.val / 100) * pw;
        const rect = svgEl("rect", { x: curX, y: by, width: sw, height: bh, fill: s.col, style: "cursor:pointer" });
        rect.addEventListener("mousemove", (e) => {
          showTip(e, `<strong>Komunitas ${r.cid} (@${esc(r.leader)})</strong><br/>${s.name}: ${s.val}% (${fmt(s.cnt)} tweet)<br/>Topik: ${esc(r.keywords)}`);
        });
        rect.addEventListener("mouseleave", hideTip);
        rect.addEventListener("click", () => {
          document.getElementById("twCommFilter").value = String(r.cid);
          document.getElementById("twSentFilter").value = s.name;
          renderTweetInspector();
          document.getElementById("sec-inspector").scrollIntoView({ behavior: "smooth" });
        });
        svg.appendChild(rect);
        if (s.val >= 11) {
          svg.appendChild(svgEl("text", {
            x: curX + sw / 2, y: by + bh / 2 + 3.5, "text-anchor": "middle",
            fill: "#ffffff", "font-size": 9.5, "font-weight": 700, "pointer-events": "none"
          }, `${s.val.toFixed(0)}%`));
        }
        curX += sw;
      });
    });
    box.appendChild(svg);
  }

  function renderTweetInspector() {
    const cf = document.getElementById("twCommFilter").value;
    const sf = document.getElementById("twSentFilter").value;
    const af = document.getElementById("twAgreeFilter").value;
    const sortBy = document.getElementById("twSort").value;
    const q = document.getElementById("twSearch").value.trim().toLowerCase();

    let rows = D.sentiment.tweets.filter((t) => {
      if (cf !== "all" && String(t.c) !== cf) return false;
      if (sf !== "all" && t.f !== sf) return false;
      if (af === "tie" && t.tie !== 1) return false;
      if (af === "unanimous" && !(t.a1 === t.a2 && t.a2 === t.a3)) return false;
      if (af === "disagree" && (t.a1 === t.a2 && t.a2 === t.a3)) return false;
      if (q && !t.t.toLowerCase().includes(q) && !t.u.includes(q.replace(/^@/, ""))) return false;
      return true;
    });

    rows.sort((a, b) => {
      if (sortBy === "likes") return b.l - a.l;
      if (sortBy === "rt") return b.rt - a.rt;
      if (sortBy === "views") return b.v - a.v;
      return b.dt.localeCompare(a.dt);
    });

    document.getElementById("twCountInfo").textContent =
      `Menampilkan ${Math.min(rows.length, 150)} dari ${fmt(rows.length)} tweet asli yang cocok (total korpus: ${fmt(D.sentiment.tweets.length)})`;

    const shown = rows.slice(0, 150);
    document.getElementById("tweetInspectorTable").innerHTML = `
      <table>
        <thead><tr><th>Waktu</th><th>Penulis</th><th>Comm</th><th>Teks Tweet</th><th>A1 (Groq)</th><th>A2 (Google)</th><th>A3 (OpenR)</th><th>Final</th><th>Likes</th><th>RT</th></tr></thead>
        <tbody>
          ${shown.map((t) => `
            <tr>
              <td style="white-space:nowrap">${esc(t.dt)}</td>
              <td><strong>@${esc(t.u)}</strong></td>
              <td>${t.c >= 0 ? `<span class="badge badge-info">C${t.c}</span>` : "-"}</td>
              <td style="min-width:260px">${esc(t.t)}${t.tie ? ` <span class="badge badge-warn">Seri 1-1-1</span>` : ""}</td>
              <td>${sentBadge(t.a1)}</td>
              <td>${sentBadge(t.a2)}</td>
              <td>${sentBadge(t.a3)}</td>
              <td>${sentBadge(t.f)}</td>
              <td>${fmt(t.l)}</td>
              <td>${fmt(t.rt)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
  }

  // Render everything onto the single page
  renderOverview();
  initNetwork();
  initKol();
  initTemporal();
  initSentimentAndInspector();
})();
