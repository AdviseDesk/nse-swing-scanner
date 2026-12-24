from datetime import datetime, timedelta, timezone
import io
import json
import time
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------- CONFIG ----------------
MIN_PRICE = 25.0
MIN_DAY_CHG_PCT = 1.5  # Minimum +1.5% daily green close
MIN_TURNOVER_CR = 5.0  # Minimum ₹5 Cr daily turnover (liquidity filter)
MIN_DELIVERY_PCT = 35.0  # Filters out 3%-9% intraday operator churn
MIN_VOL_RATIO = 1.5  # Minimum 1.5x of 20-day avg volume
MAX_CANDIDATES = 140  # Top liquid movers to run full SMC/BB/RS scan on
CHUNK_SIZE = 35  # Batch size for fast yfinance downloads
CHART_BARS = 110  # Number of daily candles embedded per stock chart
# ----------------------------------------


def fetch_latest_nse_bhavcopy():
  """Downloads latest NSE full Bhavcopy with Delivery % and verifies true DATE1."""
  headers = {
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
          "AppleWebKit/537.36 (KHTML, like Gecko) "
          "Chrome/124.0.0.0 Safari/537.36"
      ),
      "Accept": "*/*",
      "Referer": "https://www.nseindia.com/",
  }
  ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)

  for offset in range(8):
    dt = ist_now - timedelta(days=offset)
    if dt.weekday() >= 5:
      continue
    date_str = dt.strftime("%d%m%Y")
    url = (
        "https://nsearchives.nseindia.com/products/content/"
        f"sec_bhavdata_full_{date_str}.csv"
    )
    try:
      r = requests.get(url, headers=headers, timeout=25)
      if r.status_code == 200 and "SYMBOL" in r.text[:250]:
        df = pd.read_csv(io.StringIO(r.text), dtype=str)
        df.columns = [c.strip() for c in df.columns]
        for col in df.columns:
          df[col] = df[col].astype(str).str.strip()

        scan_date = (
            df["DATE1"].dropna().iloc[0]
            if "DATE1" in df.columns and not df["DATE1"].dropna().empty
            else dt.strftime("%d-%b-%Y")
        )

        df = df[df["SERIES"] == "EQ"].copy()
        num_cols = [
            "PREV_CLOSE",
            "OPEN_PRICE",
            "HIGH_PRICE",
            "LOW_PRICE",
            "CLOSE_PRICE",
            "TTL_TRD_QNTY",
            "TURNOVER_LACS",
            "DELIV_PER",
        ]
        for col in num_cols:
          df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["PREV_CLOSE", "CLOSE_PRICE", "DELIV_PER"])
        df = df[df["PREV_CLOSE"] > 0].copy()
        df["DAY_CHG"] = (
            (df["CLOSE_PRICE"] - df["PREV_CLOSE"]) / df["PREV_CLOSE"]
        ) * 100.0
        df["TURNOVER_CR"] = df["TURNOVER_LACS"] / 100.0
        return df, scan_date
    except Exception as exc:
      print(f"Skipping {date_str}: {exc}")
    time.sleep(1.2)

  raise RuntimeError("Could not download NSE Bhavcopy from the last 8 days.")


def detect_smc_signals(df):
  """Detects internal Bullish BOS/CHoCH and Bullish Order Block (OB) bounces."""
  highs = df["High"].values
  lows = df["Low"].values
  closes = df["Close"].values
  opens = df["Open"].values
  dates = df.index

  tags = []
  reasons = []
  ob_zone = None

  # 1. Identify 5-bar swing highs (excluding latest bar)
  swing_highs = []
  for i in range(5, len(df) - 1):
    if highs[i] == np.max(highs[i - 5 : i + 6]):
      swing_highs.append((i, float(highs[i])))

  # Internal BOS / CHoCH on latest bar
  if swing_highs:
    _, last_sh_val = swing_highs[-1]
    prev_sh_val = swing_highs[-2][1] if len(swing_highs) >= 2 else last_sh_val
    if closes[-1] > last_sh_val and closes[-2] <= last_sh_val:
      struct = "BOS" if last_sh_val >= prev_sh_val else "CHoCH"
      tags.append(f"Bullish {struct}")
      reasons.append(
          f"Bullish {struct} (internal) on {dates[-1].strftime('%Y-%m-%d')}, "
          f"pivot ₹{last_sh_val:.2f}"
      )

  # 2. Bullish Order Block: last red candle before a +2.5% impulsive pop, retested today
  start_idx = max(0, len(df) - 18)
  for i in range(len(df) - 3, start_idx - 1, -1):
    if closes[i] < opens[i]:
      window_high = np.max(highs[i + 1 : min(i + 5, len(df) - 1)])
      if window_high > highs[i] * 1.025:
        if lows[-1] <= highs[i] * 1.015 and closes[-1] > highs[i]:
          ob_zone = (round(float(lows[i]), 2), round(float(highs[i]), 2))
          tags.append("Order Block")
          reasons.append(
              f"Bounced from Bullish OB (₹{ob_zone[0]:.2f}–₹{ob_zone[1]:.2f})"
          )
          break

  return tags, reasons, ob_zone


def download_history_batched(symbols):
  """Batch-downloads 6-month daily OHLCV via yfinance."""
  history = {}
  tickers = [f"{s}.NS" for s in symbols]

  for i in range(0, len(tickers), CHUNK_SIZE):
    chunk = tickers[i : i + CHUNK_SIZE]
    try:
      data = yf.download(
          chunk,
          period="6mo",
          interval="1d",
          group_by="ticker",
          auto_adjust=True,
          progress=False,
          threads=True,
      )
      if data.empty:
        continue

      if len(chunk) == 1:
        sub = data.copy()
        if isinstance(sub.columns, pd.MultiIndex):
          sub.columns = sub.columns.get_level_values(0)
        sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
        sub = sub[~sub.index.duplicated(keep="last")].sort_index()
        history[chunk[0].replace(".NS", "")] = sub
      else:
        available = set(data.columns.get_level_values(0))
        for t in chunk:
          if t in available:
            sub = data[t].dropna(subset=["Open", "High", "Low", "Close"]).copy()
            sub = sub[~sub.index.duplicated(keep="last")].sort_index()
            if not sub.empty:
              history[t.replace(".NS", "")] = sub
    except Exception as exc:
      print(f"Batch download error: {exc}")
    time.sleep(0.5)

  return history


def build_chart_series(df, ema20, bb_upper):
  """Converts latest CHART_BARS rows into clean Lightweight Charts JSON arrays."""
  tail = df.tail(CHART_BARS)
  ema_tail = ema20.reindex(tail.index)
  bbu_tail = bb_upper.reindex(tail.index)

  candles = []
  volumes = []
  ema_pts = []
  bbu_pts = []

  for idx, row in tail.iterrows():
    t = idx.strftime("%Y-%m-%d")
    o = round(float(row["Open"]), 2)
    h = round(float(row["High"]), 2)
    l = round(float(row["Low"]), 2)
    c = round(float(row["Close"]), 2)
    v = int(row["Volume"]) if pd.notna(row["Volume"]) else 0

    candles.append({"time": t, "open": o, "high": h, "low": l, "close": c})
    volumes.append({
        "time": t,
        "value": v,
        "color": (
            "rgba(22, 163, 74, 0.35)"
            if c >= o
            else "rgba(220, 38, 38, 0.35)"
        ),
    })

    ev = ema_tail.loc[idx]
    if pd.notna(ev):
      ema_pts.append({"time": t, "value": round(float(ev), 2)})

    bv = bbu_tail.loc[idx]
    if pd.notna(bv):
      bbu_pts.append({"time": t, "value": round(float(bv), 2)})

  return {
      "candles": candles,
      "volumes": volumes,
      "ema20": ema_pts,
      "bbUpper": bbu_pts,
  }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NSE Swing Command Center — __SCAN_DATE__</title>
<script src="https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {
    --bg: #f1f5f9; --card: #ffffff; --border: #e2e8f0;
    --text: #0f172a; --muted: #64748b;
    --green: #15803d; --green-bg: #dcfce7;
    --red: #dc2626; --red-bg: #fee2e2;
    --blue: #0284c7; --blue-bg: #e0f2fe;
    --amber: #b45309; --amber-bg: #fef3c7;
  }
  * { box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 16px; background: var(--bg); color: var(--text); }
  .container { max-width: 1440px; margin: 0 auto; }

  /* Header & KPI Strip */
  .topbar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }
  .title h1 { margin: 0; font-size: 21px; letter-spacing: -0.02em; }
  .title .sub { font-size: 12.5px; color: var(--muted); margin-top: 3px; }
  .regime { padding: 8px 14px; border-radius: 10px; font-size: 12.5px; font-weight: 700; display: inline-flex; align-items: center; gap: 8px; }
  .regime.bull { background: var(--green-bg); color: var(--green); border: 1px solid #86efac; }
  .regime.caution { background: var(--amber-bg); color: var(--amber); border: 1px solid #fcd34d; }
  .regime.bear { background: var(--red-bg); color: var(--red); border: 1px solid #fca5a5; }

  /* Position Sizer Bar */
  .sizer-bar { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
  .sizer-group { display: flex; align-items: center; gap: 8px; }
  .sizer-group label { font-size: 12px; font-weight: 600; color: var(--muted); white-space: nowrap; }
  .sizer-group input { width: 115px; padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13px; font-weight: 600; color: var(--text); }
  .sizer-group input.small { width: 70px; }
  .kpi-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-left: auto; }
  .kpi-pill { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; font-size: 12px; }
  .kpi-pill b { color: var(--text); }

  /* Interactive Chart + Trade Plan Workspace */
  .workspace { display: grid; grid-template-columns: 1.65fr 1fr; gap: 16px; margin-bottom: 18px; }
  @media (max-width: 1024px) { .workspace { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }

  .chart-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }
  .chart-title { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .chart-title h2 { margin: 0; font-size: 18px; }
  .tv-link { font-size: 12px; color: var(--blue); text-decoration: none; font-weight: 600; background: var(--blue-bg); padding: 4px 10px; border-radius: 6px; }
  .tv-link:hover { background: #bae6fd; }
  .chart-legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: var(--muted); margin-bottom: 8px; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
  #chartBox { width: 100%; height: 420px; border-radius: 8px; overflow: hidden; border: 1px solid #f1f5f9; }

  /* Trade Plan Card */
  .plan-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px; }
  .metric-box { border-radius: 10px; padding: 10px 12px; border: 1px solid var(--border); background: #f8fafc; }
  .metric-box.entry { background: #eff6ff; border-color: #bfdbfe; }
  .metric-box.sl { background: #fef2f2; border-color: #fecaca; }
  .metric-box.t1 { background: #f0fdf4; border-color: #bbf7d0; }
  .metric-box.t2 { background: #ecfdf5; border-color: #6ee7b7; }
  .metric-label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted); }
  .metric-val { font-size: 17px; font-weight: 800; margin-top: 2px; }
  .metric-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .entry .metric-val { color: #1d4ed8; }
  .sl .metric-val { color: var(--red); }
  .t1 .metric-val, .t2 .metric-val { color: var(--green); }

  .sizing-card { background: #0f172a; color: #f8fafc; border-radius: 10px; padding: 11px 14px; margin-bottom: 12px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; text-align: center; }
  .sizing-card .s-lbl { font-size: 10.5px; color: #94a3b8; text-transform: uppercase; }
  .sizing-card .s-val { font-size: 15px; font-weight: 700; margin-top: 2px; }
  .sizing-card .s-val.gain { color: #4ade80; }
  .sizing-card .s-val.loss { color: #f87171; }

  .rules-box { background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; font-size: 12.5px; line-height: 1.5; margin-bottom: 10px; }
  .rules-box h4 { margin: 0 0 5px 0; font-size: 12.5px; color: var(--text); }
  .rules-box ul { margin: 0; padding-left: 16px; }
  .rules-box li { margin-bottom: 4px; }
  .copy-btn { width: 100%; padding: 9px; border: none; border-radius: 8px; background: #0f172a; color: #fff; font-size: 12.5px; font-weight: 600; cursor: pointer; }
  .copy-btn:hover { background: #1e293b; }

  /* Controls & Table */
  .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }
  input[type="search"] { padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13px; min-width: 220px; background: #fff; }
  .btn { padding: 6px 12px; border: 1px solid #cbd5e1; background: #fff; border-radius: 20px; font-size: 12px; cursor: pointer; font-weight: 600; color: var(--text); }
  .btn.active { background: #0f172a; color: #fff; border-color: #0f172a; }
  .wrap { overflow-x: auto; background: var(--card); border-radius: 12px; border: 1px solid var(--border); box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { padding: 10px 11px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }
  th { background: #f8fafc; font-weight: 700; white-space: nowrap; color: #334155; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.02em; }
  tbody tr { cursor: pointer; transition: background 0.12s; }
  tbody tr:hover td { background: #f1f5f9; }
  tbody tr.selected td { background: #eff6ff; }
  .sym-btn { font-weight: 800; color: var(--blue); font-size: 13.5px; }
  .badge { display: inline-block; background: var(--blue-bg); color: var(--blue); padding: 2px 7px; border-radius: 12px; font-size: 11px; margin: 2px 3px 2px 0; white-space: nowrap; font-weight: 700; }
  .badge.aplus { background: var(--green-bg); color: var(--green); }
  .badge.sq { background: var(--amber-bg); color: var(--amber); }
  .badge.ob { background: #f3e8ff; color: #7e22ce; }
  .pos { color: var(--green); font-weight: 700; }
  .neg { color: var(--red); font-weight: 700; }
  .view-pill { background: #0f172a; color: #fff; border: none; border-radius: 6px; padding: 5px 9px; font-size: 11.5px; font-weight: 600; cursor: pointer; white-space: nowrap; }
  .empty { padding: 36px; text-align: center; color: var(--muted); font-size: 14px; }
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div class="title">
      <h1>NSE Institutional Swing Command Center</h1>
      <div class="sub">EOD Data: <b>__SCAN_DATE__</b> &bull; Updated: __RUN_TIME__ IST &bull; Nifty 50: <b>__NIFTY_CLOSE__</b></div>
    </div>
    <div class="regime __REGIME_CLASS__">__REGIME_TEXT__</div>
  </div>

  <div class="sizer-bar">
    <div class="sizer-group">
      <label for="capInput">Swing Capital (₹)</label>
      <input type="number" id="capInput" value="200000" step="10000" min="10000">
    </div>
    <div class="sizer-group">
      <label for="riskInput">Max Risk / Trade (%)</label>
      <input type="number" id="riskInput" class="small" value="1.5" step="0.25" min="0.25" max="5">
    </div>
    <div class="kpi-pills">
      <div class="kpi-pill">Setups Found: <b id="totalCount">0</b></div>
      <div class="kpi-pill">A+ Setups: <b id="aplusCount">0</b></div>
      <div class="kpi-pill">Max Risk ₹/Trade: <b id="maxRiskRs">₹3,000</b></div>
    </div>
  </div>

  <!-- Interactive Chart & Trade Plan -->
  <div class="workspace" id="workspace" style="display:none;">
    <div class="panel">
      <div class="chart-head">
        <div class="chart-title">
          <h2 id="cSym">—</h2>
          <span id="cBadges"></span>
        </div>
        <a id="cTvLink" class="tv-link" href="#" target="_blank">Open in TradingView &nearr;</a>
      </div>
      <div class="chart-legend">
        <span><span class="dot" style="background:#0284c7"></span>Entry Trigger</span>
        <span><span class="dot" style="background:#dc2626"></span>Hard SL</span>
        <span><span class="dot" style="background:#16a34a"></span>T1 (1:2) &amp; T2 (1:3)</span>
        <span><span class="dot" style="background:#f59e0b"></span>20 EMA</span>
        <span><span class="dot" style="background:#6366f1"></span>BB Upper (20,2)</span>
      </div>
      <div id="chartBox"></div>
    </div>

    <div class="panel">
      <div class="plan-grid">
        <div class="metric-box entry">
          <div class="metric-label">Buy Entry Trigger</div>
          <div class="metric-val" id="pEntry">—</div>
          <div class="metric-sub" id="pGap">Skip if gap &gt; —</div>
        </div>
        <div class="metric-box sl">
          <div class="metric-label">Hard Stop-Loss (GTT)</div>
          <div class="metric-val" id="pSl">—</div>
          <div class="metric-sub" id="pSlSub">Risk: —</div>
        </div>
        <div class="metric-box t1">
          <div class="metric-label">Target 1 (Book 50%)</div>
          <div class="metric-val" id="pT1">—</div>
          <div class="metric-sub" id="pT1Sub">1:2 R:R</div>
        </div>
        <div class="metric-box t2">
          <div class="metric-label">Target 2 (Trail Rest)</div>
          <div class="metric-val" id="pT2">—</div>
          <div class="metric-sub" id="pT2Sub">1:3 R:R</div>
        </div>
      </div>

      <div class="sizing-card">
        <div>
          <div class="s-lbl">Exact Qty</div>
          <div class="s-val" id="sQty">—</div>
        </div>
        <div>
          <div class="s-lbl">Capital Needed</div>
          <div class="s-val" id="sDeploy">—</div>
        </div>
        <div>
          <div class="s-lbl">Profit @ T1 / T2</div>
          <div class="s-val gain" id="sProfit">—</div>
        </div>
      </div>

      <div class="rules-box">
        <h4>When to Enter (Next Trading Day)</h4>
        <ul id="enterRules"></ul>
      </div>

      <div class="rules-box">
        <h4>When to Exit (Profit &amp; Protection)</h4>
        <ul id="exitRules"></ul>
      </div>

      <button class="copy-btn" id="copyBtn">Copy Trade Plan (Entry / SL / T1 / T2 / Qty)</button>
    </div>
  </div>

  <!-- Filter Bar -->
  <div class="controls">
    <input type="search" id="searchBox" placeholder="Search symbol or signal...">
    <button class="btn active" data-filter="ALL">All Setups</button>
    <button class="btn" data-filter="A+">A+ Grade</button>
    <button class="btn" data-filter="Squeeze">Squeeze</button>
    <button class="btn" data-filter="Order Block">Order Block</button>
    <button class="btn" data-filter="High Delivery">Delivery 50%+</button>
  </div>

  <!-- Stocks Table -->
  <div class="wrap">
    <div id="tableWrap"></div>
  </div>
</div>

<script id="scanner-data" type="application/json">__DATA_JSON__</script>
<script>
  const STOCKS = JSON.parse(document.getElementById('scanner-data').textContent || '[]');
  let selectedIdx = -1;
  let activeFilter = 'ALL';
  let currentChart = null;
  let resizeObs = null;

  const capInput = document.getElementById('capInput');
  const riskInput = document.getElementById('riskInput');
  const searchBox = document.getElementById('searchBox');

  // Restore saved capital & risk preferences
  if (localStorage.getItem('swing_cap')) capInput.value = localStorage.getItem('swing_cap');
  if (localStorage.getItem('swing_risk')) riskInput.value = localStorage.getItem('swing_risk');

  function fmtINR(n) {
    return '₹' + Math.round(n).toLocaleString('en-IN');
  }

  function calcSizing(stock) {
    const cap = Math.max(10000, parseFloat(capInput.value) || 200000);
    const riskPct = Math.max(0.25, Math.min(5, parseFloat(riskInput.value) || 1.5));
    const maxRiskRs = cap * (riskPct / 100);
    const riskPerShare = Math.max(0.5, stock.entry - stock.sl);
    // Cap position size so a single stock never exceeds 30% of swing capital
    const qtyByRisk = Math.floor(maxRiskRs / riskPerShare);
    const qtyByCap = Math.floor((cap * 0.30) / stock.entry);
    const qty = Math.max(1, Math.min(qtyByRisk, qtyByCap));
    const deployed = qty * stock.entry;
    const actualRisk = qty * riskPerShare;
    const profitT1 = qty * (stock.t1 - stock.entry);
    const profitT2 = qty * (stock.t2 - stock.entry);
    return { qty, deployed, actualRisk, profitT1, profitT2, maxRiskRs };
  }

  function badgeHTML(tags) {
    return tags.map(t => {
      let cls = 'badge';
      if (t === 'A+') cls += ' aplus';
      else if (t === 'Squeeze') cls += ' sq';
      else if (t === 'Order Block') cls += ' ob';
      return `<span class="${cls}">${t}</span>`;
    }).join('');
  }

  function renderTable() {
    const q = (searchBox.value || '').toLowerCase();
    const wrap = document.getElementById('tableWrap');
    const maxRisk = (parseFloat(capInput.value) || 200000) * ((parseFloat(riskInput.value) || 1.5) / 100);
    document.getElementById('maxRiskRs').textContent = fmtINR(maxRisk);
    document.getElementById('totalCount').textContent = STOCKS.length;
    document.getElementById('aplusCount').textContent = STOCKS.filter(s => s.tags.includes('A+')).length;

    if (!STOCKS.length) {
      wrap.innerHTML = '<div class="empty">No NSE stocks passed all strict Breakout + Volume + Delivery criteria today. Capital preserved!</div>';
      return;
    }

    const filtered = STOCKS.map((s, idx) => ({ s, idx })).filter(({ s }) => {
      const blob = (s.symbol + ' ' + s.tags.join(' ') + ' ' + s.reasons.join(' ')).toLowerCase();
      const tagOk = activeFilter === 'ALL' || blob.includes(activeFilter.toLowerCase());
      const qOk = !q || blob.includes(q);
      return tagOk && qOk;
    });

    if (!filtered.length) {
      wrap.innerHTML = '<div class="empty">No stocks match your current filter. Click "All Setups" to reset.</div>';
      return;
    }

    const rowsHtml = filtered.map(({ s, idx }) => {
      const sz = calcSizing(s);
      const sel = idx === selectedIdx ? 'selected' : '';
      return `
        <tr class="${sel}" onclick="selectStock(${idx})">
          <td><span class="sym-btn">${s.symbol}</span><br><span style="font-size:11px;color:#64748b">Close ₹${s.close.toFixed(2)}</span></td>
          <td>${badgeHTML(s.tags)}</td>
          <td class="pos">+${s.day_chg.toFixed(2)}%</td>
          <td><b>₹${s.entry.toFixed(2)}</b></td>
          <td class="neg">₹${s.sl.toFixed(2)}<br><span style="font-size:11px">(-${s.risk_pct.toFixed(1)}%)</span></td>
          <td class="pos">₹${s.t1.toFixed(2)}<br><span style="font-size:11px">(+${s.t1_pct.toFixed(1)}%)</span></td>
          <td class="pos">₹${s.t2.toFixed(2)}<br><span style="font-size:11px">(+${s.t2_pct.toFixed(1)}%)</span></td>
          <td><b>${sz.qty} sh</b><br><span style="font-size:11px;color:#64748b">${fmtINR(sz.deployed)}</span></td>
          <td>${s.vol_ratio.toFixed(1)}x</td>
          <td><b>${s.deliv_pct.toFixed(1)}%</b></td>
          <td class="${s.rs_3m > 0 ? 'pos' : ''}">${s.rs_3m > 0 ? '+' : ''}${s.rs_3m.toFixed(1)}%</td>
          <td><button class="view-pill" onclick="event.stopPropagation(); selectStock(${idx}, true);">Chart &amp; Plan</button></td>
        </tr>
      `;
    }).join('');

    wrap.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Symbol</th><th>Signals</th><th>Day Chg</th>
            <th>Buy Entry</th><th>Hard SL</th><th>Target 1</th><th>Target 2</th>
            <th>Auto Qty</th><th>Vol vs 20d</th><th>NSE Deliv %</th><th>3M RS</th><th>Action</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;
  }

  function renderChart(stock) {
    const container = document.getElementById('chartBox');
    if (resizeObs) { resizeObs.disconnect(); resizeObs = null; }
    if (currentChart) { currentChart.remove(); currentChart = null; }
    container.innerHTML = '';

    const chart = LightweightCharts.createChart(container, {
      width: container.clientWidth,
      height: 420,
      layout: { background: { type: 'solid', color: '#ffffff' }, textColor: '#334155', fontSize: 11.5 },
      grid: { vertLines: { color: '#f1f5f9' }, horzLines: { color: '#f1f5f9' } },
      crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
      rightPriceScale: { borderColor: '#e2e8f0' },
      timeScale: { borderColor: '#e2e8f0', timeVisible: false }
    });
    currentChart = chart;

    const candleSeries = chart.addCandlestickSeries({
      upColor: '#16a34a', downColor: '#dc2626',
      borderVisible: false,
      wickUpColor: '#16a34a', wickDownColor: '#dc2626',
      autoscaleInfoProvider: (original) => {
        const res = original();
        if (res !== null && res.priceRange) {
          res.priceRange.minValue = Math.min(res.priceRange.minValue, stock.sl * 0.985);
          res.priceRange.maxValue = Math.max(res.priceRange.maxValue, stock.t2 * 1.015);
        }
        return res;
      }
    });
    candleSeries.setData(stock.chart.candles);

    const volSeries = chart.addHistogramSeries({
      priceFormat: { type: 'volume' },
      priceScaleId: ''
    });
    volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
    volSeries.setData(stock.chart.volumes);

    const emaSeries = chart.addLineSeries({ color: '#f59e0b', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
    emaSeries.setData(stock.chart.ema20);

    const bbSeries = chart.addLineSeries({ color: '#6366f1', lineWidth: 1.2, lineStyle: LightweightCharts.LineStyle.Dashed, priceLineVisible: false, lastValueVisible: false });
    bbSeries.setData(stock.chart.bbUpper);

    // Plot Entry, SL, T1, T2 Price Lines directly on the candlestick chart
    candleSeries.createPriceLine({
      price: stock.t2, color: '#15803d', lineWidth: 2,
      lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true,
      title: `T2 (+${stock.t2_pct.toFixed(1)}%)`
    });
    candleSeries.createPriceLine({
      price: stock.t1, color: '#16a34a', lineWidth: 2,
      lineStyle: LightweightCharts.LineStyle.Solid, axisLabelVisible: true,
      title: `T1 (+${stock.t1_pct.toFixed(1)}%)`
    });
    candleSeries.createPriceLine({
      price: stock.entry, color: '#0284c7', lineWidth: 2,
      lineStyle: LightweightCharts.LineStyle.Solid, axisLabelVisible: true,
      title: 'BUY ENTRY'
    });
    candleSeries.createPriceLine({
      price: stock.sl, color: '#dc2626', lineWidth: 2,
      lineStyle: LightweightCharts.LineStyle.Solid, axisLabelVisible: true,
      title: `HARD SL (-${stock.risk_pct.toFixed(1)}%)`
    });

    if (stock.ob_low) {
      candleSeries.createPriceLine({
        price: stock.ob_low, color: '#7e22ce', lineWidth: 1,
        lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true,
        title: 'OB FLOOR'
      });
    }

    chart.timeScale().fitContent();

    resizeObs = new ResizeObserver(entries => {
      if (entries.length && currentChart) {
        currentChart.applyOptions({ width: entries[0].contentRect.width });
      }
    });
    resizeObs.observe(container);
  }

  function updatePlanPanel(stock) {
    const sz = calcSizing(stock);
    document.getElementById('workspace').style.display = 'grid';
    document.getElementById('cSym').textContent = `${stock.symbol} (₹${stock.close.toFixed(2)})`;
    document.getElementById('cBadges').innerHTML = badgeHTML(stock.tags);
    document.getElementById('cTvLink').href = `https://www.tradingview.com/chart/?symbol=NSE%3A${stock.symbol}`;

    document.getElementById('pEntry').textContent = `> ₹${stock.entry.toFixed(2)}`;
    document.getElementById('pGap').textContent = `No-Chase Limit: ₹${stock.max_chase.toFixed(2)} (+2.5%)`;
    document.getElementById('pSl').textContent = `₹${stock.sl.toFixed(2)}`;
    document.getElementById('pSlSub').textContent = `Risk: -${stock.risk_pct.toFixed(1)}% (${stock.sl_note})`;
    document.getElementById('pT1').textContent = `₹${stock.t1.toFixed(2)}`;
    document.getElementById('pT1Sub').textContent = `+${stock.t1_pct.toFixed(1)}% upside (1:2 R:R)`;
    document.getElementById('pT2').textContent = `₹${stock.t2.toFixed(2)}`;
    document.getElementById('pT2Sub').textContent = `+${stock.t2_pct.toFixed(1)}% upside (1:3 R:R)`;

    document.getElementById('sQty').textContent = `${sz.qty} shares`;
    document.getElementById('sDeploy').textContent = fmtINR(sz.deployed);
    document.getElementById('sProfit').textContent = `+${fmtINR(sz.profitT1)} / +${fmtINR(sz.profitT2)}`;

    document.getElementById('enterRules').innerHTML = `
      <li><b>Wait till 9:30 AM IST:</b> Buy only if price crosses &amp; holds above <b>₹${stock.entry.toFixed(2)}</b> on a 15-min candle close.</li>
      <li><b>Gap-Up Rule:</b> If it opens above <b>₹${stock.max_chase.toFixed(2)}</b>, do NOT chase — wait for a pullback near <b>₹${stock.close.toFixed(2)}–₹${stock.entry.toFixed(2)}</b>.</li>
      <li><b>Setup Trigger:</b> ${stock.reasons.join(' &bull; ')}</li>
    `;

    document.getElementById('exitRules').innerHTML = `
      <li><b>Immediate Protection:</b> Place an Upstox GTT Stop-Loss at <b>₹${stock.sl.toFixed(2)}</b> right after entry (Max risk: ${fmtINR(sz.actualRisk)}).</li>
      <li><b>At Target 1 (₹${stock.t1.toFixed(2)}):</b> Book <b>50% (${Math.max(1, Math.floor(sz.qty/2))} sh)</b> and shift GTT SL on the rest to cost (<b>₹${stock.entry.toFixed(2)}</b>).</li>
      <li><b>At Target 2 (₹${stock.t2.toFixed(2)}):</b> Book remaining shares or trail below the daily <b>20 EMA</b>. Exit near cost if sideways for 6+ sessions.</li>
    `;

    document.getElementById('copyBtn').onclick = () => {
      const txt = `${stock.symbol} Swing Plan\nEntry: > ₹${stock.entry.toFixed(2)} (after 9:30 AM 15m hold)\nHard SL (GTT): ₹${stock.sl.toFixed(2)} (-${stock.risk_pct.toFixed(1)}%)\nTarget 1 (50% book): ₹${stock.t1.toFixed(2)} (+${stock.t1_pct.toFixed(1)}%)\nTarget 2 (Trail): ₹${stock.t2.toFixed(2)} (+${stock.t2_pct.toFixed(1)}%)\nQty: ${sz.qty} shares (${fmtINR(sz.deployed)}) | Max Risk: ${fmtINR(sz.actualRisk)}`;
      navigator.clipboard.writeText(txt).then(() => {
        const b = document.getElementById('copyBtn');
        b.textContent = 'Copied to Clipboard!';
        setTimeout(() => b.textContent = 'Copy Trade Plan (Entry / SL / T1 / T2 / Qty)', 1600);
      });
    };
  }

  function selectStock(idx, scrollTop = false) {
    if (idx < 0 || idx >= STOCKS.length) return;
    selectedIdx = idx;
    const stock = STOCKS[idx];
    updatePlanPanel(stock);
    renderChart(stock);
    renderTable();
    if (scrollTop) {
      document.getElementById('workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  function onSizerChange() {
    localStorage.setItem('swing_cap', capInput.value);
    localStorage.setItem('swing_risk', riskInput.value);
    renderTable();
    if (selectedIdx >= 0) updatePlanPanel(STOCKS[selectedIdx]);
  }

  capInput.addEventListener('input', onSizerChange);
  riskInput.addEventListener('input', onSizerChange);
  searchBox.addEventListener('input', renderTable);

  document.querySelectorAll('.btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeFilter = btn.dataset.filter;
      renderTable();
    });
  });

  renderTable();
  if (STOCKS.length > 0) selectStock(0);
</script>
</body>
</html>"""


def run_scanner():
  bhav, scan_date = fetch_latest_nse_bhavcopy()
  print(f"Loaded NSE Bhavcopy for {scan_date} ({len(bhav)} EQ stocks)")

  filtered = (
      bhav[
          (bhav["CLOSE_PRICE"] >= MIN_PRICE)
          & (bhav["DAY_CHG"] >= MIN_DAY_CHG_PCT)
          & (bhav["TURNOVER_CR"] >= MIN_TURNOVER_CR)
          & (bhav["DELIV_PER"] >= MIN_DELIVERY_PCT)
      ]
      .sort_values(by="TURNOVER_CR", ascending=False)
      .head(MAX_CANDIDATES)
  )

  # Benchmark Nifty 50 + Market Regime Check
  nifty = yf.download(
      "^NSEI", period="6mo", interval="1d", auto_adjust=True, progress=False
  )
  if isinstance(nifty.columns, pd.MultiIndex):
    nifty.columns = nifty.columns.get_level_values(0)
  nifty = nifty.dropna(subset=["Close"])
  nifty_close = float(nifty["Close"].iloc[-1])
  nifty_ema20 = float(nifty["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
  nifty_ema50 = float(nifty["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
  nifty_3m = (nifty_close / float(nifty["Close"].iloc[-63]) - 1) * 100.0

  if nifty_close > nifty_ema20 and nifty_ema20 > nifty_ema50:
    regime_cls = "bull"
    regime_txt = "BULLISH REGIME (Nifty > 20 & 50 EMA) • Full Swing Size OK"
  elif nifty_close > nifty_ema50:
    regime_cls = "caution"
    regime_txt = "CHOPPY / CAUTION (Nifty < 20 EMA) • Use Half Size / A+ Only"
  else:
    regime_cls = "bear"
    regime_txt = "DEFENSIVE REGIME (Nifty < 50 EMA) • Protect Cash / Strict SL"

  symbols = filtered["SYMBOL"].tolist()
  history_map = download_history_batched(symbols)

  payload = []
  for _, brow in filtered.iterrows():
    sym = brow["SYMBOL"]
    df = history_map.get(sym)
    if df is None or len(df) < 65:
      continue

    sma20 = df["Close"].rolling(20).mean()
    std20 = df["Close"].rolling(20).std()
    ema20 = df["Close"].ewm(span=20, adjust=False).mean()
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    bb_width = (bb_upper - bb_lower) / sma20

    # ATR(14) for clean stop-loss guardrails
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"] - df["Close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])

    vol_20d = float(df["Volume"].rolling(20).mean().iloc[-1])
    vol_now = float(df["Volume"].iloc[-1])
    vol_ratio = vol_now / vol_20d if vol_20d > 0 else 0.0
    avg_turn_20d = (
        float((df["Close"] * df["Volume"]).rolling(20).mean().iloc[-1]) / 1e7
    )

    close_now = float(df["Close"].iloc[-1])
    high_now = float(df["High"].iloc[-1])
    low_now = float(df["Low"].iloc[-1])
    bb_up_now = float(bb_upper.iloc[-1])

    ret_20d = (close_now / float(df["Close"].iloc[-21]) - 1) * 100.0
    ret_3m = (close_now / float(df["Close"].iloc[-63]) - 1) * 100.0
    rs_vs_nifty = ret_3m - nifty_3m

    smc_tags, reasons, ob_zone = detect_smc_signals(df)
    bb_breakout = close_now > bb_up_now

    if not (vol_ratio >= MIN_VOL_RATIO and (bb_breakout or smc_tags)):
      continue

    tags = list(smc_tags)
    if float(bb_width.iloc[-2]) < 0.16:
      tags.insert(0, "Squeeze")
    tags.append(f"{vol_ratio:.1f}x Vol")
    if brow["DELIV_PER"] >= 50.0:
      tags.append("High Delivery")
    if close_now >= float(df["High"].max()) * 0.96:
      tags.append("Near 6m High")

    is_aplus = (
        rs_vs_nifty > 0
        and brow["DELIV_PER"] >= 45.0
        and vol_ratio >= 1.8
        and bb_breakout
    )
    if is_aplus:
      tags.insert(0, "A+")

    if bb_breakout:
      reasons.append(
          f"Close ₹{close_now:.2f} broke BB Upper (20,2) ₹{bb_up_now:.2f}"
      )
    reasons.append(
        f"NSE Delivery {brow['DELIV_PER']:.1f}% | 3M RS vs Nifty"
        f" {rs_vs_nifty:+.1f}%"
    )

    # Smart Entry, Structural SL (with ATR guardrail), T1 (1:2) & T2 (1:3)
    entry = round(high_now * 1.001, 2)
    ob_low = ob_zone[0] if ob_zone else None
    raw_sl = min(low_now, ob_low) if ob_low else low_now
    raw_risk_pct = ((entry - raw_sl) / entry) * 100.0

    if raw_risk_pct < 2.5:
      sl = round(entry - max(atr14 * 1.25, entry * 0.03), 2)
      sl_note = "ATR-buffered SL"
    elif raw_risk_pct > 8.0:
      sl = round(entry - min(atr14 * 1.5, entry * 0.07), 2)
      sl_note = "Tightened ATR SL"
    else:
      sl = round(raw_sl, 2)
      sl_note = "OB / Candle Low"

    risk_amt = max(0.5, entry - sl)
    risk_pct = (risk_amt / entry) * 100.0
    t1 = round(entry + risk_amt * 2.0, 2)
    t2 = round(entry + risk_amt * 3.0, 2)
    t1_pct = ((t1 - entry) / entry) * 100.0
    t2_pct = ((t2 - entry) / entry) * 100.0
    max_chase = round(entry * 1.025, 2)

    payload.append({
        "symbol": sym,
        "tags": tags,
        "reasons": reasons,
        "close": round(close_now, 2),
        "day_chg": round(float(brow["DAY_CHG"]), 2),
        "avg_turn_cr": round(avg_turn_20d, 1),
        "ret_20d": round(ret_20d, 1),
        "rs_3m": round(rs_vs_nifty, 1),
        "vol_ratio": round(vol_ratio, 2),
        "deliv_pct": round(float(brow["DELIV_PER"]), 1),
        "entry": entry,
        "max_chase": max_chase,
        "sl": sl,
        "sl_note": sl_note,
        "risk_pct": round(risk_pct, 2),
        "t1": t1,
        "t1_pct": round(t1_pct, 2),
        "t2": t2,
        "t2_pct": round(t2_pct, 2),
        "ob_low": ob_low,
        "score": rs_vs_nifty + (20 if is_aplus else 0),
        "chart": build_chart_series(df, ema20, bb_upper),
    })

  payload.sort(key=lambda x: x["score"], reverse=True)

  run_time = (
      datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
  ).strftime("%d-%b-%Y %I:%M %p")
  safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

  final_html = (
      HTML_TEMPLATE.replace("__SCAN_DATE__", scan_date)
      .replace("__RUN_TIME__", run_time)
      .replace("__NIFTY_CLOSE__", f"{nifty_close:,.2f}")
      .replace("__REGIME_CLASS__", regime_cls)
      .replace("__REGIME_TEXT__", regime_txt)
      .replace("__DATA_JSON__", safe_json)
  )

  with open("index.html", "w", encoding="utf-8") as f:
    f.write(final_html)
  print(f"Saved Pro Dashboard index.html with {len(payload)} setups.")


if __name__ == "__main__":
  run_scanner()
