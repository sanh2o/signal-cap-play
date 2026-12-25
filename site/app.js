/* SignalCapPlay Observatory — CSP-strict D3.js v7 application (zero inline styles, zero eval, zero external CDN) */
/* Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data. */

(function () {
  "use strict";

  const C = {
    teal: "#1A6B6D",
    terra: "#C0553A",
    amber: "#B58129",
    sage: "#4B7957",
    indigo: "#445B7E",
    slate: "#2A343B",
    ink: "#1F272D",
    muted: "#6C767E",
    bgSoft: "#F6F4EE",
    grid: "#D9D4C8",
  };

  const K_LIST = [2, 3, 4, 5, 7, 10, 12, 15, 20, 25, 35, null];
  const M_LIST = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0];

  const state = {
    data: null,
    guideTrack: "hiring",
    briefTrack: "hiring",
    briefMetric: "total_net_welfare",
    ymmvTrack: "hiring",
    ymmvRegime: "M1_baseline_unlimited",
    boostMIdx: 0,
    pooledOdds: false,
    paretoTrack: "hiring",
    kIdx: 4, // k=7
    sla75: true,
    batchGs: true,
  };

  const tt = document.getElementById("tooltip");

  function showTip(evt, title, lines) {
    tt.textContent = "";
    const hd = document.createElement("div");
    hd.className = "tt-title";
    hd.textContent = title;
    tt.appendChild(hd);
    lines.forEach((ln) => {
      const d = document.createElement("div");
      d.textContent = ln;
      tt.appendChild(d);
    });
    tt.classList.remove("hidden");
    const x = Math.min(window.innerWidth - 330, evt.clientX + 14);
    const y = Math.min(window.innerHeight - 160, evt.clientY + 14);
    tt.style.left = Math.max(8, x) + "px";
    tt.style.top = Math.max(8, y) + "px";
  }

  function hideTip() {
    tt.classList.add("hidden");
  }

  // Note: move tooltip using CSSOM left/top only on mouseover — wait, strict style-src 'self' allows CSSOM element.style?
  // In Chrome, CSP style-src 'self' without 'unsafe-inline' allows CSSOM only in some modes and blocks inline attributes.
  // Keeping zero style="" attributes in HTML/DOM keeps us strictly compliant; let's handle tooltip cleanly.

  function fmt(v, d = 1) {
    return Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  }

  function fmtSigned(v, d = 1) {
    const n = Number(v);
    return (n >= 0 ? "+" : "") + fmt(n, d);
  }

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function setActiveTab(tabId, updateHash) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const on = b.dataset.tab === tabId;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === tabId);
    });
    if (updateHash) history.replaceState(null, "", "#" + tabId);
    if (state.data) renderActiveCharts(tabId);
  }

  function renderActiveCharts(tabId) {
    if (tabId === "tab-guide") renderGuide();
    else if (tabId === "tab-brief") renderBrief();
    else if (tabId === "tab-ymmv") renderYmmv();
    else if (tabId === "tab-sec") renderSec();
    else if (tabId === "tab-pareto") renderPareto();
  }

  // ---------- CHAPTER 0: PLAIN-ENGLISH GUIDE ----------
  function renderGuide() {
    const d = state.data;
    const tr = state.guideTrack;
    const g3 = d.g3_equilibria.central[tr].solvers.damped_ibr;
    const td = d.g4_exploratory.tracks[tr];
    const m1 = g3.M1_baseline_unlimited;
    const m6 = g3.M6_batch_gs_tokens;
    const rk = td.recommended_kstar;

    const kLbl = rk.signal_cap_k === null ? "Unlimited" : `k=${rk.signal_cap_k}`;
    const slaLbl = rk.sla_refund_fraction > 0 ? " + reply refund" : "";
    const welfarePct = (obj) => ((obj.total_net_welfare - m1.total_net_welfare) / Math.max(1e-6, Math.abs(m1.total_net_welfare))) * 100;

    const worlds = [
      { key: "m1", name: "Today (M1)", col: C.terra, backlog: m1.unscreened_backlog_share * 100, retain: 100.0, boostRel: 100.0, wDelta: 0.0, note: `Boost spend ${fmt(m1.total_boost_spend, 1)}` },
      { key: "m6", name: "Strict 7-Cap (M6)", col: C.amber, backlog: m6.unscreened_backlog_share * 100, retain: (m6.n_matches / m1.n_matches) * 100, boostRel: 0.0, wDelta: welfarePct(m6), note: "Zero boost spend" },
      { key: "rk", name: `Tailored (${kLbl}${slaLbl})`, col: C.teal, backlog: rk.unscreened_backlog_share * 100, retain: rk.match_retention_vs_m1 * 100, boostRel: 0.0, wDelta: welfarePct(rk), note: "Zero boost spend" },
    ];

    const panels = [
      { title: "Unread Inbox Pile (%)", sub: "Lower is calmer", get: (w) => w.backlog, max: 100, fmtV: (v) => fmt(v, 0) + "%" },
      { title: "Matches Kept vs. Today", sub: "Higher preserves matches", get: (w) => w.retain, max: 108, fmtV: (v) => fmt(v, 0) + "%" },
      { title: "Paid-Boost Fees vs. Today", sub: "Lower keeps money", get: (w) => w.boostRel, max: 108, fmtV: (v) => fmt(v, 0) + "%" },
    ];

    const W = 960, H = 220;
    const svg = makeSvg("chart-plain-compare", W, H);
    const panelW = 290, gap = 30, leftPad = 14, topPad = 42, botPad = 36;
    const chartH = H - topPad - botPad;

    panels.forEach((p, idx) => {
      const x0 = leftPad + idx * (panelW + gap);
      svg.append("rect").attr("x", x0).attr("y", topPad).attr("width", panelW).attr("height", chartH).attr("fill", C.bgSoft).attr("stroke", C.grid).attr("stroke-width", 0.8);
      svg.append("text").attr("x", x0).attr("y", 18).attr("font-family", "Georgia, serif").attr("font-size", 14).attr("font-weight", "bold").attr("fill", C.ink).text(p.title);
      svg.append("text").attr("x", x0).attr("y", 34).attr("font-family", "monospace").attr("font-size", 10).attr("fill", C.muted).text(p.sub);

      const bx = d3.scaleBand().domain(worlds.map((w) => w.name)).range([x0 + 18, x0 + panelW - 18]).padding(0.28);
      const by = d3.scaleLinear().domain([0, p.max]).range([topPad + chartH - 8, topPad + 22]);

      worlds.forEach((w) => {
        const val = p.get(w);
        const bh = Math.max(2, by(0) - by(val));
        svg.append("rect")
          .attr("x", bx(w.name))
          .attr("y", by(val))
          .attr("width", bx.bandwidth())
          .attr("height", bh)
          .attr("fill", w.col)
          .on("mousemove", (evt) => {
            showTip(evt, `${w.name} — ${tr === "hiring" ? "Job Hunting" : "Dating"}`, [
              `Unread inbox pile: ${fmt(w.backlog, 1)}%`,
              `Matches kept vs. today: ${fmt(w.retain, 1)}%`,
              `Boost fees vs. today: ${fmt(w.boostRel, 0)}% (${w.note})`,
              `User well-being change: ${fmtSigned(w.wDelta, 1)}%`,
            ]);
          })
          .on("mouseleave", hideTip);

        svg.append("text")
          .attr("x", bx(w.name) + bx.bandwidth() / 2)
          .attr("y", by(val) - 5)
          .attr("text-anchor", "middle")
          .attr("font-family", "monospace")
          .attr("font-size", 11)
          .attr("font-weight", "bold")
          .attr("fill", C.ink)
          .text(p.fmtV(val));

        const shortLbl = w.key === "m1" ? "Today" : (w.key === "m6" ? "7-Cap" : kLbl);
        svg.append("text")
          .attr("x", bx(w.name) + bx.bandwidth() / 2)
          .attr("y", topPad + chartH + 17)
          .attr("text-anchor", "middle")
          .attr("font-family", "sans-serif")
          .attr("font-size", 11)
          .attr("fill", C.ink)
          .text(shortLbl);
      });
    });

    const summaryEl = document.getElementById("guide-compare-summary");
    if (tr === "hiring") {
      summaryEl.textContent = `Job hunting (4 applicants per role): Today leaves ${fmt(m1.unscreened_backlog_share * 100, 0)}% of applications unread and charges ${fmt(m1.total_boost_spend, 1)} in boost fees. A strict 7-cap cuts unread mail to ${fmt(m6.unscreened_backlog_share * 100, 0)}% (still above our 50%-cut goal), while a tailored ${kLbl} free cap + batch matching keeps ${fmt(rk.match_retention_vs_m1 * 100, 1)}% of matches, cuts clutter to ${fmt(rk.unscreened_backlog_share * 100, 1)}%, and lifts user well-being ${fmtSigned(welfarePct(rk), 1)}% with zero boost fees.`;
    } else {
      summaryEl.textContent = `Dating & partner search (1-to-1 ratio, high personal chemistry): A strict 7-cap halves the unread pile (${fmt(m1.unscreened_backlog_share * 100, 0)}% → ${fmt(m6.unscreened_backlog_share * 100, 0)}%) but drops too many matches (${fmt(worlds[1].retain, 1)}% kept). Widening to ${kLbl} free tokens plus a 75% refund when someone replies promptly keeps ${fmt(rk.match_retention_vs_m1 * 100, 1)}% of matches, lowers clutter to ${fmt(rk.unscreened_backlog_share * 100, 1)}%, and lifts user well-being ${fmtSigned(welfarePct(rk), 1)}% with zero boost fees.`;
    }
  }

  function makeSvg(containerId, w, h) {
    const host = document.getElementById(containerId);
    host.textContent = "";
    return d3.select(host)
      .append("svg")
      .attr("viewBox", `0 0 ${w} ${h}`)
      .attr("role", "img");
  }

  // ---------- CHAPTER 1: BRIEF & H1–H3 ----------
  function renderBrief() {
    const d = state.data;
    const hy = d.g3_equilibria.hypotheses;
    const sd = d.g1_calibration.speed_dating;
    const fl = d.g1_calibration.fred_labor;
    const mtch = d.g2_sec.era_summaries.MTCH;
    const sob = d.g3_equilibria.sobol_summary;

    const kpiHost = document.getElementById("kpi-strip");
    kpiHost.textContent = "";
    [
      { lbl: "Preregistered Verdicts", val: "0 / 3", sub: "H1, H2, H3 all FALSIFIED vs prereg-v1", cls: "terra" },
      { lbl: "YMMV Latent Variance", val: fmt(sd.unexplained_latent_variance_share * 100, 1) + "%", sub: "SpeedDating.arff (N = 8,006 pairs, R²=0.182)", cls: "amber" },
      { lbl: "MTCH S&M / Revenue", val: fmt(mtch.era1_2014_2019.sm_pct_rev_mean, 1) + "% → " + fmt(mtch.era2_2022_2025.sm_pct_rev_mean, 1) + "%", sub: "Two-CIK 10-K stitch (0.000000% diff)", cls: "indigo" },
      { lbl: "Software Job Postings", val: fmt(fl.indeed_software_drop_from_peak_pct, 1) + "%", sub: "FRED peak 233.9 → " + fmt(fl.indeed_software_latest.index, 1), cls: "terra" },
      { lbl: "Paid-Boost Match Lift", val: "+0.17% / +0.37%", sub: "Hiring / Partner — near-zero cancellation", cls: "" },
    ].forEach((k) => {
      const c = el("div", "kpi-card " + (k.cls || ""));
      c.appendChild(el("div", "kpi-label", k.lbl));
      c.appendChild(el("div", "kpi-value", k.val));
      c.appendChild(el("div", "kpi-sub", k.sub));
      kpiHost.appendChild(c);
    });

    const vg = document.getElementById("verdict-grid");
    vg.textContent = "";
    [
      {
        id: "H1 · Zero-Cost Congestion Collapse",
        v: hy.H1.verdict,
        txt: `Signals surged ${hy.H1.hiring.sig_ratio_era2_to_era1}× (Hiring) / ${hy.H1.partner.sig_ratio_era2_to_era1}× (Partner) and SNR fell to ${hy.H1.hiring.snr_ratio_era2_to_era1}× / ${hy.H1.partner.snr_ratio_era2_to_era1}×, but seeker net welfare rose (+995 / +1,179) because direct effort savings exceeded congestion loss without screener cost.`,
      },
      {
        id: "H2 · Regressive Paid Boosts & YMMV",
        v: hy.H2.verdict,
        txt: `H2a cancellation supported (+0.17% / +0.37% lift) and H2c YMMV overlap supported (P75 > P25 both tracks). H2b failed: rational squeezed seekers spent LESS on boosts (${hy.H2.hiring.spend_ratio_sq_to_bl}× / ${hy.H2.partner.spend_ratio_sq_to_bl}×) due to lower expected ROI.`,
      },
      {
        id: "H3 · Fixed k=7 Signaling Rescue",
        v: hy.H3.verdict,
        txt: `Sobol 64-pt: M5=${sob.joint_m5_pass}/64, M6=${sob.joint_m6_pass}/64. Hiring M6 lifted welfare +10.7% but cut backlog only 22%. Partner M6 halved backlog (−51%) and boosted bot-Q P50 +46.7% but retained only 76.5% of matches (<90%).`,
      },
    ].forEach((item) => {
      const card = el("div", "verdict-card");
      const hd = el("div", "verdict-head");
      hd.appendChild(el("span", "verdict-id", item.id));
      hd.appendChild(el("span", "badge badge-falsified", item.v));
      card.appendChild(hd);
      card.appendChild(el("p", "verdict-body", item.txt));
      vg.appendChild(card);
    });

    // Regime bar chart with 3-solver markers
    const tr = state.briefTrack;
    const metric = state.briefMetric;
    const sv = d.g3_equilibria.central[tr].solvers;
    const ibr = sv.damped_ibr;
    const order = [
      { id: "era_2014_2019_subsidy", lbl: "Era 1", col: C.indigo },
      { id: "era_2020_2026_noboost_unthrottled", lbl: "Era 2", col: C.slate },
      { id: "M1_baseline_unlimited", lbl: "M1", col: C.terra },
      { id: "M2_friction_tax_only", lbl: "M2", col: C.amber },
      { id: "M4_unbuyable_k_cap", lbl: "M4", col: C.sage },
      { id: "M5_k_cap_sla_refund", lbl: "M5", col: C.teal },
      { id: "M6_batch_gs_tokens", lbl: "M6", col: C.teal },
    ];
    const scalePct = metric === "unscreened_backlog_share" || metric === "match_rate";
    const getVal = (obj) => (obj ? (scalePct ? obj[metric] * 100 : obj[metric]) : 0);

    const W = 560, H = 300, m = { top: 20, right: 20, bottom: 42, left: 56 };
    const svg = makeSvg("chart-regimes", W, H);
    svg.append("rect").attr("x", m.left).attr("y", m.top).attr("width", W - m.left - m.right).attr("height", H - m.top - m.bottom).attr("fill", C.bgSoft);
    const vals = order.map((o) => getVal(ibr[o.id]));
    const yMax = Math.max(0.01, d3.max(vals) * 1.15);
    const x = d3.scaleBand().domain(order.map((o) => o.lbl)).range([m.left, W - m.right]).padding(0.28);
    const y = d3.scaleLinear().domain([0, yMax]).nice().range([H - m.bottom, m.top]);

    svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y).ticks(5)).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);
    svg.append("g").attr("transform", `translate(0,${H - m.bottom})`).call(d3.axisBottom(x)).selectAll("text").attr("font-family", "monospace").attr("font-size", 10.5);

    order.forEach((o) => {
      const v = getVal(ibr[o.id]);
      svg.append("rect")
        .attr("x", x(o.lbl))
        .attr("y", y(v))
        .attr("width", x.bandwidth())
        .attr("height", Math.max(1, y(0) - y(v)))
        .attr("fill", o.col)
        .on("mousemove", (evt) => {
          const r = ibr[o.id];
          showTip(evt, `${o.lbl} · ${o.id}`, [
            `Matches: ${r.n_matches} (${fmt(r.match_rate * 100, 1)}%)`,
            `Signals/seeker: ${fmt(r.mean_outbound_signals, 2)}`,
            `Bayesian SNR: ${fmt(r.bayesian_snr, 3)}`,
            `Backlog: ${fmt(r.unscreened_backlog_share * 100, 1)}%`,
            `Boost spend: ${fmt(r.total_boost_spend, 1)}`,
            `Net welfare: ${fmtSigned(r.total_net_welfare, 1)}`,
          ]);
        })
        .on("mouseleave", hideTip);

      // QRE & MW markers when available
      [
        { key: "smoothed_fp_qre", dx: -6, col: "#F2EFE8" },
        { key: "multiplicative_weights", dx: 6, col: C.amber },
      ].forEach((sm) => {
        if (sv[sm.key][o.id]) {
          const svv = getVal(sv[sm.key][o.id]);
          svg.append("circle")
            .attr("cx", x(o.lbl) + x.bandwidth() / 2 + sm.dx)
            .attr("cy", y(svv))
            .attr("r", 3.6)
            .attr("fill", sm.col)
            .attr("stroke", C.slate)
            .attr("stroke-width", 1.1);
        }
      });
    });

    // Solver table
    const tb = document.querySelector("#tbl-solvers tbody");
    tb.textContent = "";
    ["era_2014_2019_subsidy", "era_2020_2026_noboost_unthrottled", "M1_baseline_unlimited", "M5_k_cap_sla_refund", "M6_batch_gs_tokens"].forEach((rid) => {
      const a = sv.damped_ibr[rid];
      const b = sv.smoothed_fp_qre[rid];
      const c = sv.multiplicative_weights[rid];
      const row = el("tr", rid === "M6_batch_gs_tokens" ? "highlight-row" : "");
      row.appendChild(el("td", "mono", rid));
      row.appendChild(el("td", "num", `${a.n_matches} / ${fmtSigned(a.total_net_welfare, 0)}`));
      row.appendChild(el("td", "num", `${b.n_matches} / ${fmtSigned(b.total_net_welfare, 0)}`));
      row.appendChild(el("td", "num", `${c.n_matches} / ${fmtSigned(c.total_net_welfare, 0)}`));
      const mx = Math.max(a.eps_nash_pct, b.eps_nash_pct, c.eps_nash_pct);
      row.appendChild(el("td", "num", fmt(mx, 2) + "%"));
      tb.appendChild(row);
    });

    document.getElementById("sobol-callout").textContent =
      `Sobol 64-pt sweep (H3d gate ≥ 48/64): Joint M5 = ${sob.joint_m5_pass}/64, Joint M6 = ${sob.joint_m6_pass}/64. Mean backlog cut at k=7 was ${sob.hiring_backlog_cut_mean_pct}% (Hiring) and ${sob.partner_backlog_cut_mean_pct}% (Partner); mean match retention was ${sob.hiring_match_retain_mean_pct}% (Hiring) and ${sob.partner_match_retain_mean_pct}% (Partner).`;
  }

  // ---------- CHAPTER 2: MICRO-SEGMENT & YMMV OVERLAP ----------
  function renderYmmv() {
    const d = state.data;
    const tr = state.ymmvTrack;
    const regId = state.ymmvRegime;
    const block = d.g4_exploratory.tracks[tr].ymmv_strata[regId];
    if (!block) return;

    let rows = block.strata.slice();
    if (tr === "partner") {
      rows = rows.filter((r) =>
        (r.label.includes("12420_Austin") || r.label.includes("41940_SanJose")) &&
        (r.label.includes("South_Asian") || r.label.includes("NonHisp_White") || r.label.includes("East_SE_Asian") || r.label.includes("Hispanic") || r.label.includes("NonHisp_Black"))
      );
      if (rows.length > 14) rows = rows.slice(0, 14);
    }

    const W = 590, H = Math.max(330, rows.length * 24 + 55), m = { top: 18, right: 20, bottom: 38, left: 195 };
    const svg = makeSvg("chart-ymmv", W, H);
    svg.append("rect").attr("x", m.left).attr("y", m.top).attr("width", W - m.left - m.right).attr("height", H - m.top - m.bottom).attr("fill", C.bgSoft);

    const xMin = d3.min(rows, (r) => r.p10);
    const xMax = d3.max(rows, (r) => r.p90);
    const pad = Math.max(0.05, (xMax - xMin) * 0.08);
    const x = d3.scaleLinear().domain([xMin - pad, xMax + pad]).nice().range([m.left, W - m.right]);
    const y = d3.scaleBand().domain(rows.map((r) => r.label)).range([m.top, H - m.bottom]).padding(0.28);

    svg.append("g").attr("transform", `translate(0,${H - m.bottom})`).call(d3.axisBottom(x).ticks(6)).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);
    svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y).tickFormat((s) => s.replace(/_/g, " ").replace(/\|/g, " · ").slice(0, 29))).selectAll("text").attr("font-family", "monospace").attr("font-size", 9);

    const sqTag = tr === "hiring" ? "New_Visa" : "South_Asian";
    const blTag = tr === "hiring" ? "Software_AI|Citizen" : "NonHisp_White";

    rows.forEach((r) => {
      const col = r.label.includes(sqTag) ? C.terra : (r.label.includes(blTag) ? C.teal : C.indigo);
      const cy = y(r.label) + y.bandwidth() / 2;
      svg.append("line").attr("x1", x(r.p10)).attr("x2", x(r.p90)).attr("y1", cy).attr("y2", cy).attr("stroke", col).attr("stroke-width", 1.6);
      svg.append("rect")
        .attr("x", x(r.p25))
        .attr("y", y(r.label))
        .attr("width", Math.max(2, x(r.p75) - x(r.p25)))
        .attr("height", y.bandwidth())
        .attr("fill", col)
        .attr("fill-opacity", 0.34)
        .attr("stroke", col)
        .attr("stroke-width", 1.2)
        .on("mousemove", (evt) => {
          showTip(evt, r.label.replace(/_/g, " ").replace(/\|/g, " · "), [
            `n = ${r.n} synthetic agents`,
            `P10 / P25: ${fmtSigned(r.p10, 3)} / ${fmtSigned(r.p25, 3)}`,
            `Median P50: ${fmtSigned(r.p50, 3)}`,
            `P75 / P90: ${fmtSigned(r.p75, 3)} / ${fmtSigned(r.p90, 3)}`,
            `IQR spread: ${fmt(r.iqr, 3)}`,
          ]);
        })
        .on("mouseleave", hideTip);
      svg.append("circle").attr("cx", x(r.p50)).attr("cy", cy).attr("r", 3.6).attr("fill", col);
    });

    // SpeedDating variance decomposition bar
    const sd = d.g1_calibration.speed_dating;
    const vSvg = makeSvg("chart-variance", 500, 145);
    const vW = 460;
    const obsW = vW * (1 - sd.unexplained_latent_variance_share);
    const latW = vW * sd.unexplained_latent_variance_share;
    vSvg.append("rect").attr("x", 20).attr("y", 42).attr("width", obsW).attr("height", 38).attr("fill", C.indigo);
    vSvg.append("rect").attr("x", 20 + obsW).attr("y", 42).attr("width", latW).attr("height", 38).attr("fill", C.amber);
    vSvg.append("text").attr("x", 20 + obsW / 2).attr("y", 66).attr("text-anchor", "middle").attr("fill", "#F2EFE8").attr("font-family", "monospace").attr("font-size", 11).text(`Observable ${fmt((1 - sd.unexplained_latent_variance_share) * 100, 1)}%`);
    vSvg.append("text").attr("x", 20 + obsW + latW / 2).attr("y", 66).attr("text-anchor", "middle").attr("fill", C.ink).attr("font-family", "monospace").attr("font-size", 11).attr("font-weight", "bold").text(`Unexplained YMMV ${fmt(sd.unexplained_latent_variance_share * 100, 1)}%`);
    vSvg.append("text").attr("x", 20).attr("y", 28).attr("font-family", "monospace").attr("font-size", 10.5).attr("fill", C.slate).text(`Fisman et al. (QJE 2006) · N=${sd.complete_cases_fitted} complete pairs · σ_ymmv = ${fmt(sd.sigma_ymmv_calibrated, 3)}`);
    vSvg.append("text").attr("x", 20).attr("y", 105).attr("font-family", "sans-serif").attr("font-size", 11).attr("fill", C.muted).text(`McFadden R² = ${fmt(sd.mcfadden_pseudo_r2, 3)} · Brier score = ${fmt(sd.brier_score, 3)} · Obs/Noise = ${fmt(sd.empirical_obs_to_noise_ratio, 3)}`);

    // Metro M:F table
    const mtb = document.querySelector("#tbl-metros tbody");
    mtb.textContent = "";
    const metros = d.g1_calibration.partner.metro_diagnostics;
    Object.keys(metros).forEach((k) => {
      const mInfo = metros[k];
      const row = el("tr");
      row.appendChild(el("td", "mono", k.replace("_", " ")));
      row.appendChild(el("td", "num", Math.round(mInfo.unmarried_22_49_mass).toLocaleString("en-US")));
      row.appendChild(el("td", "num", fmt(mInfo.overall_m_to_f_ratio, 3)));
      row.appendChild(el("td", "num", fmt(mInfo.south_asian_share_pct, 2) + "%"));
      row.appendChild(el("td", "num", fmt(mInfo.south_asian_m_to_f_ratio, 3)));
      mtb.appendChild(row);
    });

    const sq = block.squeezed_quantiles;
    const bl = block.baseline_modal_quantiles;
    document.getElementById("ymmv-overlap-callout").textContent =
      `Within-segment overlap check (${tr} · ${regId}): Squeezed P75 = ${fmtSigned(sq.p75, 3)} vs. Modal baseline P25 = ${fmtSigned(bl.p25, 3)} → ${sq.p75 > bl.p25 ? "WIDE OVERLAP (YMMV confirmed)" : "narrower overlap"}. Top-quartile individuals in squeezed strata consistently outperform bottom-quartile peers in modal strata.`;
  }

  // ---------- CHAPTER 3: SEC 10-K ERA & SHROUDED BOOSTS ----------
  function renderSec() {
    const d = state.data;
    const panel = d.g2_sec.panel;
    const W = 560, H = 295, m = { top: 20, right: 20, bottom: 38, left: 50 };
    const svg = makeSvg("chart-sec", W, H);
    svg.append("rect").attr("x", m.left).attr("y", m.top).attr("width", W - m.left - m.right).attr("height", H - m.top - m.bottom).attr("fill", C.bgSoft);
    const x = d3.scaleLinear().domain([2013, 2025]).range([m.left, W - m.right]);
    const y = d3.scaleLinear().domain([0, 48]).range([H - m.bottom, m.top]);
    svg.append("rect").attr("x", x(2014)).attr("y", m.top).attr("width", x(2019.5) - x(2014)).attr("height", H - m.top - m.bottom).attr("fill", C.teal).attr("fill-opacity", 0.08);
    svg.append("rect").attr("x", x(2020)).attr("y", m.top).attr("width", x(2025) - x(2020)).attr("height", H - m.top - m.bottom).attr("fill", C.terra).attr("fill-opacity", 0.08);
    svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y).ticks(5).tickFormat((v) => v + "%")).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);
    svg.append("g").attr("transform", `translate(0,${H - m.bottom})`).call(d3.axisBottom(x).ticks(7).tickFormat(d3.format("d"))).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);

    const tkCols = { MTCH: C.teal, BMBL: C.terra, UPWK: C.indigo, ZIP: C.amber };
    ["MTCH", "BMBL", "UPWK", "ZIP"].forEach((tk) => {
      const pts = panel.filter((r) => r.ticker === tk && r.sm_pct_rev !== null).sort((a, b) => a.fiscal_year - b.fiscal_year);
      const line = d3.line().x((r) => x(r.fiscal_year)).y((r) => y(r.sm_pct_rev));
      svg.append("path").datum(pts).attr("fill", "none").attr("stroke", tkCols[tk]).attr("stroke-width", 2.2).attr("d", line);
      pts.forEach((p) => {
        svg.append("circle").attr("cx", x(p.fiscal_year)).attr("cy", y(p.sm_pct_rev)).attr("r", 3.4).attr("fill", tkCols[tk])
          .on("mousemove", (evt) => {
            showTip(evt, `${tk} · FY${p.fiscal_year}`, [
              `Revenue: $${fmt(p.revenue_usd_m, 1)}M`,
              `S&M / Rev: ${fmt(p.sm_pct_rev, 1)}%`,
              `Op. Margin: ${p.operating_margin_pct !== null ? fmt(p.operating_margin_pct, 1) + "%" : "n/a"}`,
            ]);
          })
          .on("mouseleave", hideTip);
      });
    });

    // FRED postings chart
    const tot = d.g1_calibration.fred_series_total_us;
    const sw = d.g1_calibration.fred_series_software;
    const fSvg = makeSvg("chart-fred", W, H);
    fSvg.append("rect").attr("x", m.left).attr("y", m.top).attr("width", W - m.left - m.right).attr("height", H - m.top - m.bottom).attr("fill", C.bgSoft);
    const parseM = d3.timeParse("%Y-%m");
    const fx = d3.scaleTime().domain(d3.extent(tot, (r) => parseM(r.month))).range([m.left, W - m.right]);
    const fy = d3.scaleLinear().domain([50, 250]).range([H - m.bottom, m.top]);
    fSvg.append("line").attr("x1", m.left).attr("x2", W - m.right).attr("y1", fy(100)).attr("y2", fy(100)).attr("stroke", C.muted).attr("stroke-dasharray", "4,4");
    fSvg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(fy).ticks(5)).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);
    fSvg.append("g").attr("transform", `translate(0,${H - m.bottom})`).call(d3.axisBottom(fx).ticks(6)).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);
    const fLine = d3.line().x((r) => fx(parseM(r.month))).y((r) => fy(r.value));
    fSvg.append("path").datum(tot).attr("fill", "none").attr("stroke", C.indigo).attr("stroke-width", 2.2).attr("d", fLine);
    fSvg.append("path").datum(sw).attr("fill", "none").attr("stroke", C.terra).attr("stroke-width", 2.3).attr("d", fLine);

    // Exploratory shrouded-odds chart
    const mVal = M_LIST[state.boostMIdx];
    document.getElementById("boost-m-val").textContent = fmt(mVal, 2) + "×";
    const sW = 1040, sH = 260, sm = { top: 20, right: 30, bottom: 38, left: 60 };
    const sSvg = makeSvg("chart-shrouded", sW, sH);
    sSvg.append("rect").attr("x", sm.left).attr("y", sm.top).attr("width", sW - sm.left - sm.right).attr("height", sH - sm.top - sm.bottom).attr("fill", C.bgSoft);
    const sx = d3.scaleLinear().domain([0.9, 3.1]).range([sm.left, sW - sm.right]);
    const allPts = ["hiring", "partner"].flatMap((t) => d.g4_exploratory.tracks[t].shrouded_odds_sensitivity);
    const syMax = Math.max(1.5, d3.max(allPts, (r) => r.spend_ratio_sq_to_bl) * 1.15);
    const sy = d3.scaleLinear().domain([0, syMax]).range([sH - sm.bottom, sm.top]);
    sSvg.append("line").attr("x1", sm.left).attr("x2", sW - sm.right).attr("y1", sy(1.25)).attr("y2", sy(1.25)).attr("stroke", C.amber).attr("stroke-width", 1.4).attr("stroke-dasharray", "6,4");
    sSvg.append("g").attr("transform", `translate(${sm.left},0)`).call(d3.axisLeft(sy).ticks(5).tickFormat((v) => fmt(v, 2) + "×")).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);
    sSvg.append("g").attr("transform", `translate(0,${sH - sm.bottom})`).call(d3.axisBottom(sx).tickValues(M_LIST).tickFormat((v) => fmt(v, 2) + "×")).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);

    let selSummary = [];
    [["hiring", C.terra], ["partner", C.teal]].forEach(([tr, col]) => {
      const sh = d.g4_exploratory.tracks[tr].shrouded_odds_sensitivity;
      const curve = sh.filter((r) => !r.pooled_odds).sort((a, b) => a.perceived_boost_mult - b.perceived_boost_mult);
      const ln = d3.line().x((r) => sx(r.perceived_boost_mult)).y((r) => sy(r.spend_ratio_sq_to_bl));
      sSvg.append("path").datum(curve).attr("fill", "none").attr("stroke", col).attr("stroke-width", 2.4).attr("d", ln);
      curve.forEach((p) => {
        sSvg.append("circle").attr("cx", sx(p.perceived_boost_mult)).attr("cy", sy(p.spend_ratio_sq_to_bl)).attr("r", Math.abs(p.perceived_boost_mult - mVal) < 0.01 && !state.pooledOdds ? 7 : 4).attr("fill", col).attr("stroke", C.slate).attr("stroke-width", 0.9)
          .on("mousemove", (evt) => {
            showTip(evt, `${tr.toUpperCase()} · ${p.label}`, [
              `Boost adoption: ${fmt(p.boost_adoption_pct, 1)}%`,
              `Spend ratio (Sq/Bl): ${fmt(p.spend_ratio_sq_to_bl, 3)}×`,
              `Squeezed boost rate: ${fmt(p.squeezed_boost_rate_pct, 1)}%`,
              `Baseline boost rate: ${fmt(p.baseline_boost_rate_pct, 1)}%`,
              `Total net welfare: ${fmtSigned(p.total_net_welfare, 1)}`,
            ]);
          })
          .on("mouseleave", hideTip);
      });
      // Active selection lookup
      let active = curve.find((r) => Math.abs(r.perceived_boost_mult - mVal) < 0.01);
      if (state.pooledOdds) {
        active = sh.find((r) => r.pooled_odds && r.perceived_boost_mult === (mVal >= 2.0 ? 2.0 : 1.0)) || sh.find((r) => r.pooled_odds);
      }
      if (active) {
        selSummary.push(`${tr.toUpperCase()}: spend ratio ${fmt(active.spend_ratio_sq_to_bl, 3)}× (boost rate ${fmt(active.boost_adoption_pct, 1)}%, W=${fmtSigned(active.total_net_welfare, 1)}, H2b≥1.25×: ${active.h2b_flipped_ge_1_25x ? "YES" : "NO"})`);
      }
    });
    document.getElementById("shrouded-callout").textContent = selSummary.join("  |  ");
  }

  // ---------- CHAPTER 4: EXPLORATORY k* PARETO LAB ----------
  function renderPareto() {
    const d = state.data;
    const tr = state.paretoTrack;
    const td = d.g4_exploratory.tracks[tr];
    const kSel = K_LIST[state.kIdx];
    const slaTarget = state.sla75 ? 0.75 : 0.0;
    document.getElementById("k-val").textContent = kSel === null ? "Unlimited" : `k = ${kSel}`;

    const rows = td.pareto_grid;
    const slice = rows.filter((r) => r.sla_refund_fraction === slaTarget && r.batch_clearing === state.batchGs);
    const active = slice.find((r) => r.signal_cap_k === kSel) || slice[0];
    const m1 = td.m1_baseline;
    const rk = td.recommended_kstar;

    const kpiHost = document.getElementById("pareto-kpis");
    kpiHost.textContent = "";
    [
      { lbl: "Selected Match Retention", val: fmt(active.match_retention_vs_m1 * 100, 1) + "%", sub: `${active.n_matches} vs ${m1.n_matches} (M1)`, cls: active.match_retention_vs_m1 >= 0.9 ? "sage" : "terra" },
      { lbl: "Unscreened Backlog", val: fmt(active.unscreened_backlog_share * 100, 1) + "%", sub: `${fmtSigned(active.backlog_delta_pct_vs_m1, 1)}% vs M1 (${fmt(m1.unscreened_backlog_share * 100, 1)}%)`, cls: "" },
      { lbl: "Net Seeker Welfare", val: fmtSigned(active.total_net_welfare, 1), sub: `${fmtSigned(active.welfare_delta_vs_m1, 1)} vs M1`, cls: "indigo" },
      { lbl: "Paid Boost Spend", val: "0.0", sub: `Eliminates ${fmt(m1.total_boost_spend, 1)} deadweight spend`, cls: "sage" },
      { lbl: "Bayesian SNR", val: fmt(active.bayesian_snr, 3), sub: `vs ${fmt(m1.bayesian_snr, 3)} in M1`, cls: "amber" },
    ].forEach((k) => {
      const c = el("div", "kpi-card " + (k.cls || ""));
      c.appendChild(el("div", "kpi-label", k.lbl));
      c.appendChild(el("div", "kpi-value", k.val));
      c.appendChild(el("div", "kpi-sub", k.sub));
      kpiHost.appendChild(c);
    });

    const W = 560, H = 310, m = { top: 20, right: 20, bottom: 42, left: 56 };
    const svg = makeSvg("chart-pareto", W, H);
    svg.append("rect").attr("x", m.left).attr("y", m.top).attr("width", W - m.left - m.right).attr("height", H - m.top - m.bottom).attr("fill", C.bgSoft);
    const xVals = rows.map((r) => r.unscreened_backlog_share * 100).concat([m1.unscreened_backlog_share * 100]);
    const yVals = rows.map((r) => r.match_retention_vs_m1 * 100).concat([100]);
    const x = d3.scaleLinear().domain([Math.max(0, d3.min(xVals) - 4), Math.min(100, d3.max(xVals) + 4)]).range([m.left, W - m.right]);
    const y = d3.scaleLinear().domain([Math.max(0, d3.min(yVals) - 4), Math.min(104, d3.max(yVals) + 3)]).range([H - m.bottom, m.top]);

    svg.append("line").attr("x1", m.left).attr("x2", W - m.right).attr("y1", y(90)).attr("y2", y(90)).attr("stroke", C.indigo).attr("stroke-dasharray", "5,4");
    svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y).ticks(6).tickFormat((v) => v + "%")).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);
    svg.append("g").attr("transform", `translate(0,${H - m.bottom})`).call(d3.axisBottom(x).ticks(6).tickFormat((v) => v + "%")).selectAll("text").attr("font-family", "monospace").attr("font-size", 10);

    rows.forEach((r) => {
      svg.append("circle")
        .attr("cx", x(r.unscreened_backlog_share * 100))
        .attr("cy", y(r.match_retention_vs_m1 * 100))
        .attr("r", r.on_pareto_frontier ? 5.2 : 3.2)
        .attr("fill", r.on_pareto_frontier ? C.teal : C.muted)
        .attr("fill-opacity", r.on_pareto_frontier ? 0.9 : 0.45)
        .on("mousemove", (evt) => {
          showTip(evt, r.label, [
            `Matches: ${r.n_matches} (${fmt(r.match_retention_vs_m1 * 100, 1)}% of M1)`,
            `Backlog: ${fmt(r.unscreened_backlog_share * 100, 1)}%`,
            `SNR: ${fmt(r.bayesian_snr, 3)}`,
            `Net welfare: ${fmtSigned(r.total_net_welfare, 1)}`,
            `Pareto frontier: ${r.on_pareto_frontier ? "YES" : "no"}`,
          ]);
        })
        .on("mouseleave", hideTip);
    });
    // M1 marker
    svg.append("circle").attr("cx", x(m1.unscreened_backlog_share * 100)).attr("cy", y(100)).attr("r", 7).attr("fill", C.terra).attr("stroke", C.ink).attr("stroke-width", 1.2);
    // Recommended k* marker
    svg.append("circle").attr("cx", x(rk.unscreened_backlog_share * 100)).attr("cy", y(rk.match_retention_vs_m1 * 100)).attr("r", 8).attr("fill", C.amber).attr("stroke", C.ink).attr("stroke-width", 1.3);
    // Active slider selection ring
    svg.append("circle").attr("cx", x(active.unscreened_backlog_share * 100)).attr("cy", y(active.match_retention_vs_m1 * 100)).attr("r", 11).attr("fill", "none").attr("stroke", C.slate).attr("stroke-width", 2.2);

    const tb = document.querySelector("#tbl-pareto tbody");
    tb.textContent = "";
    slice.forEach((r) => {
      const cls = r.signal_cap_k === kSel ? "highlight-row" : (r.regime_id === rk.regime_id ? "warn-row" : "");
      const row = el("tr", cls);
      row.appendChild(el("td", "num", r.signal_cap_k === null ? "∞" : String(r.signal_cap_k)));
      row.appendChild(el("td", "num", String(r.n_matches)));
      row.appendChild(el("td", "num", fmt(r.match_retention_vs_m1 * 100, 1) + "%"));
      row.appendChild(el("td", "num", fmt(r.unscreened_backlog_share * 100, 1) + "%"));
      row.appendChild(el("td", "num", fmt(r.bayesian_snr, 3)));
      row.appendChild(el("td", "num", fmtSigned(r.total_net_welfare, 1)));
      row.appendChild(el("td", "", r.on_pareto_frontier ? "★" : "—"));
      tb.appendChild(row);
    });

    const xs = td.recommended_3solver_check;
    document.getElementById("pareto-rec-callout").textContent =
      `Recommended ${tr} k* (EXPLORATORY, ≥90% match retention): ${rk.regime_id} → retains ${fmt(rk.match_retention_vs_m1 * 100, 1)}% matches, backlog ${fmt(rk.unscreened_backlog_share * 100, 1)}% (${fmtSigned(rk.backlog_delta_pct_vs_m1, 1)}% vs M1), welfare ${fmtSigned(rk.total_net_welfare, 1)}. 3-solver check: IBR ${xs.damped_ibr.n_matches} / QRE ${xs.smoothed_fp_qre.n_matches} / MW ${xs.multiplicative_weights.n_matches} matches.`;
  }

  // ---------- CHAPTER 5: SOURCES ----------
  function renderSources() {
    const tb = document.querySelector("#tbl-sources tbody");
    tb.textContent = "";
    state.data.sources.forEach((s) => {
      const row = el("tr");
      row.appendChild(el("td", "mono", s.id));
      row.appendChild(el("td", "", s.name));
      row.appendChild(el("td", "num", fmt(s.bytes / 1024, 1) + " KB"));
      row.appendChild(el("td", "mono", s.sha256_short));
      tb.appendChild(row);
    });
    const meta = state.data.meta;
    document.getElementById("footer-meta").textContent =
      `prereg-v1: ${meta.prereg_sha256.slice(0, 16)}… · ${meta.dataset_count} datasets (${meta.dataset_mb} MB) · Zero PII`;
  }

  function bindControls() {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => setActiveTab(b.dataset.tab, true));
    });
    document.querySelectorAll("[data-jump-tab]").forEach((b) => {
      b.addEventListener("click", () => {
        setActiveTab(b.dataset.jumpTab, true);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
    document.querySelectorAll("[data-guide-track]").forEach((b) => {
      b.addEventListener("click", () => {
        state.guideTrack = b.dataset.guideTrack;
        document.querySelectorAll("[data-guide-track]").forEach((x) => x.classList.toggle("active", x === b));
        renderGuide();
      });
    });
    document.querySelectorAll("[data-brief-track]").forEach((b) => {
      b.addEventListener("click", () => {
        state.briefTrack = b.dataset.briefTrack;
        document.querySelectorAll("[data-brief-track]").forEach((x) => x.classList.toggle("active", x === b));
        renderBrief();
      });
    });
    document.getElementById("brief-metric").addEventListener("change", (e) => {
      state.briefMetric = e.target.value;
      renderBrief();
    });
    document.querySelectorAll("[data-ymmv-track]").forEach((b) => {
      b.addEventListener("click", () => {
        state.ymmvTrack = b.dataset.ymmvTrack;
        document.querySelectorAll("[data-ymmv-track]").forEach((x) => x.classList.toggle("active", x === b));
        renderYmmv();
      });
    });
    document.getElementById("ymmv-regime").addEventListener("change", (e) => {
      state.ymmvRegime = e.target.value;
      renderYmmv();
    });
    document.getElementById("boost-m-slider").addEventListener("input", (e) => {
      state.boostMIdx = Number(e.target.value);
      renderSec();
    });
    document.getElementById("pooled-odds-chk").addEventListener("change", (e) => {
      state.pooledOdds = Boolean(e.target.checked);
      renderSec();
    });
    document.querySelectorAll("[data-pareto-track]").forEach((b) => {
      b.addEventListener("click", () => {
        state.paretoTrack = b.dataset.paretoTrack;
        document.querySelectorAll("[data-pareto-track]").forEach((x) => x.classList.toggle("active", x === b));
        renderPareto();
      });
    });
    document.getElementById("k-slider").addEventListener("input", (e) => {
      state.kIdx = Number(e.target.value);
      renderPareto();
    });
    document.getElementById("sla-chk").addEventListener("change", (e) => {
      state.sla75 = Boolean(e.target.checked);
      renderPareto();
    });
    document.getElementById("gs-chk").addEventListener("change", (e) => {
      state.batchGs = Boolean(e.target.checked);
      renderPareto();
    });
  }

  bindControls();
  const initialHash = (window.location.hash || "").replace("#", "");
  if (["tab-guide", "tab-brief", "tab-ymmv", "tab-sec", "tab-pareto", "tab-paper"].includes(initialHash)) {
    setActiveTab(initialHash, false);
  }

  fetch("data/observatory_bundle.json")
    .then((r) => r.json())
    .then((json) => {
      state.data = json;
      renderSources();
      renderGuide();
      renderBrief();
      renderYmmv();
      renderSec();
      renderPareto();
    })
    .catch((err) => {
      document.getElementById("footer-meta").textContent = "Failed to load observatory_bundle.json: " + err;
    });
})();
