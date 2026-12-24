from datetime import datetime, timedelta, timezone
import io
import time
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------- CONFIG ----------------
MIN_PRICE = 25.0
MIN_DAY_CHG_PCT = 1.5  # Minimum +1.5% daily green close
MIN_TURNOVER_CR = 5.0  # Minimum ₹5 Cr daily turnover (liquidity filter)
MIN_DELIVERY_PCT = 35.0  # Blocks 3%-9% intraday operator churn traps
MIN_VOL_RATIO = 1.5  # Minimum 1.5x of 20-day avg volume
MAX_CANDIDATES = 140  # Top liquid movers to run full SMC/BB/RS scan on
CHUNK_SIZE = 35  # Batch size for fast yfinance downloads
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
        # Read all columns as text first to strip NSE whitespace safely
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
  ob_low = None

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
          f"level ₹{last_sh_val:.2f}"
      )

  # 2. Bullish Order Block: last red candle before a +2.5% impulsive pop, retested today
  start_idx = max(0, len(df) - 18)
  for i in range(len(df) - 3, start_idx - 1, -1):
    if closes[i] < opens[i]:
      window_high = np.max(highs[i + 1 : min(i + 5, len(df) - 1)])
      if window_high > highs[i] * 1.025:
        if lows[-1] <= highs[i] * 1.015 and closes[-1] > highs[i]:
          ob_low = float(lows[i])
          tags.append("Order Block")
          reasons.append(
              f"Bounced from bullish OB (₹{lows[i]:.2f}–₹{highs[i]:.2f}) on"
              " latest bar"
          )
          break

  return tags, reasons, ob_low


def download_history_batched(symbols):
  """Batch-downloads 6-month daily OHLCV via yfinance to stay fast and avoid throttling."""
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
        history[chunk[0].replace(".NS", "")] = sub.dropna(subset=["Close"])
      else:
        available = set(data.columns.get_level_values(0))
        for t in chunk:
          if t in available:
            sub = data[t].dropna(subset=["Close"]).copy()
            if not sub.empty:
              history[t.replace(".NS", "")] = sub
    except Exception as exc:
      print(f"Batch download error: {exc}")
    time.sleep(0.5)

  return history


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NSE Institutional Swing Scanner — __SCAN_DATE__</title>
<style>
  :root { --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --text: #0f172a; --muted: #64748b; --green: #15803d; --blue: #0369a1; }
  * { box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 18px; background: var(--bg); color: var(--text); }
  .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 12px; margin-bottom: 14px; }
  h1 { font-size: 20px; margin: 0 0 4px 0; }
  .sub { font-size: 12.5px; color: var(--muted); }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; align-items: center; }
  input[type="search"] { padding: 8px 12px; border: 1px solid var(--border); border-radius: 8px; font-size: 13px; min-width: 220px; background: #fff; }
  .btn { padding: 6px 11px; border: 1px solid var(--border); background: #fff; border-radius: 20px; font-size: 12px; cursor: pointer; font-weight: 500; color: var(--text); }
  .btn.active { background: #0f172a; color: #fff; border-color: #0f172a; }
  .wrap { overflow-x: auto; background: var(--card); border-radius: 10px; border: 1px solid var(--border); box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { padding: 11px 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
  th { background: #f1f5f9; font-weight: 600; white-space: nowrap; color: #334155; font-size: 12px; }
  tr:hover td { background: #f8fafc; }
  a.sym { font-weight: 700; color: var(--blue); text-decoration: none; }
  a.sym:hover { text-decoration: underline; }
  ul { margin: 0; padding-left: 16px; line-height: 1.45; }
  li { margin-bottom: 2px; }
  .badge { display: inline-block; background: #e0f2fe; color: #0369a1; padding: 2px 7px; border-radius: 12px; font-size: 11px; margin: 2px 3px 2px 0; white-space: nowrap; font-weight: 600; }
  .badge.aplus { background: #dcfce7; color: #166534; }
  .badge.sq { background: #fef3c7; color: #92400e; }
  .pos { color: var(--green); font-weight: 600; }
  .plan { font-size: 12px; line-height: 1.45; white-space: nowrap; }
  .empty { padding: 32px; text-align: center; color: var(--muted); }
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>NSE Institutional Swing Breakout Scanner</h1>
      <div class="sub">EOD Data: <b>__SCAN_DATE__</b> &bull; Updated: __RUN_TIME__ IST &bull; Matches: <b id="count">__MATCH_COUNT__</b> &bull; Click any symbol to open TradingView</div>
    </div>
  </div>

  <div class="controls">
    <input type="search" id="searchBox" placeholder="Filter symbol or signal...">
    <button class="btn active" data-filter="ALL">All Setups</button>
    <button class="btn" data-filter="A+">A+ Grade</button>
    <button class="btn" data-filter="Squeeze">Squeeze</button>
    <button class="btn" data-filter="Order Block">Order Block</button>
    <button class="btn" data-filter="High Delivery">Delivery 50%+</button>
  </div>

  <div class="wrap">
    __TABLE_CONTENT__
  </div>

<script>
  const searchBox = document.getElementById('searchBox');
  const buttons = document.querySelectorAll('.btn');
  let activeTag = 'ALL';

  function applyFilters() {
    const q = (searchBox.value || '').toLowerCase();
    const rows = document.querySelectorAll('tbody tr');
    let visible = 0;
    rows.forEach(row => {
      const txt = row.innerText.toLowerCase();
      const tagOk = activeTag === 'ALL' || txt.includes(activeTag.toLowerCase());
      const searchOk = !q || txt.includes(q);
      const show = tagOk && searchOk;
      row.style.display = show ? '' : 'none';
      if (show) visible++;
    });
    document.getElementById('count').innerText = visible;
  }

  searchBox.addEventListener('input', applyFilters);
  buttons.forEach(btn => {
    btn.addEventListener('click', () => {
      buttons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeTag = btn.dataset.filter;
      applyFilters();
    });
  });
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

  # Benchmark Nifty 50 3-month return
  nifty = yf.download(
      "^NSEI", period="6mo", interval="1d", auto_adjust=True, progress=False
  )
  if isinstance(nifty.columns, pd.MultiIndex):
    nifty.columns = nifty.columns.get_level_values(0)
  nifty = nifty.dropna(subset=["Close"])
  nifty_3m = (
      float(nifty["Close"].iloc[-1]) / float(nifty["Close"].iloc[-63]) - 1
  ) * 100.0

  symbols = filtered["SYMBOL"].tolist()
  history_map = download_history_batched(symbols)

  rows = []
  for _, brow in filtered.iterrows():
    sym = brow["SYMBOL"]
    df = history_map.get(sym)
    if df is None or len(df) < 65:
      continue

    sma20 = df["Close"].rolling(20).mean()
    std20 = df["Close"].rolling(20).std()
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    bb_width = (bb_upper - bb_lower) / sma20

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

    smc_tags, reasons, ob_low = detect_smc_signals(df)
    bb_breakout = close_now > bb_up_now

    # Keep stocks with institutional volume surge AND (BB breakout OR SMC trigger)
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
          f"Daily close ₹{close_now:.2f} above Bollinger upper (20, 2)"
          f" ₹{bb_up_now:.2f}"
      )
    reasons.append(
        f"NSE Delivery {brow['DELIV_PER']:.1f}% &bull; 3M RS vs Nifty:"
        f" {rs_vs_nifty:+.1f}%"
    )

    # Next-day execution pivot & structural stop-loss
    sl_level = min(low_now, ob_low) if ob_low else low_now
    risk_pct = (
        ((high_now - sl_level) / high_now) * 100.0 if high_now > 0 else 0.0
    )

    badge_html = []
    for t in tags:
      cls = "badge"
      if t == "A+":
        cls += " aplus"
      elif t == "Squeeze":
        cls += " sq"
      badge_html.append(f"<span class='{cls}'>{t}</span>")

    tv_url = f"https://www.tradingview.com/chart/?symbol=NSE%3A{sym}"
    rows.append({
        "rs_sort": rs_vs_nifty + (15 if is_aplus else 0),
        "html": (
            f"<tr>"
            f"<td><a class='sym' href='{tv_url}' target='_blank'>{sym}</a></td>"
            f"<td>{''.join(badge_html)}</td>"
            f"<td><ul>{''.join(f'<li>{r}</li>' for r in reasons)}</ul></td>"
            f"<td>₹{close_now:.2f}</td>"
            f"<td class='pos'>{brow['DAY_CHG']:+.2f}%</td>"
            f"<td>₹{avg_turn_20d:.1f} Cr</td>"
            f"<td>{ret_20d:+.1f}%</td>"
            f"<td class='{'pos' if rs_vs_nifty > 0 else ''}'>{rs_vs_nifty:+.1f}%</td>"
            f"<td>{vol_ratio:.1f}x</td>"
            f"<td><b>{brow['DELIV_PER']:.1f}%</b></td>"
            f"<td class='plan'><b>Buy:</b> &gt; ₹{high_now:.2f}<br><b>SL:</b> ₹{sl_level:.2f} ({risk_pct:.1f}%)</td>"
            f"</tr>"
        ),
    })

  rows.sort(key=lambda x: x["rs_sort"], reverse=True)

  if rows:
    table_html = (
        "<table><thead><tr>"
        "<th>Symbol</th><th>Signals</th><th>Why (Conditions Met)</th>"
        "<th>Close</th><th>Chg %</th><th>20d Avg Turn.</th><th>20d %</th>"
        "<th>3M RS vs Nifty</th><th>Vol vs 20d</th><th>NSE Deliv %</th>"
        "<th>Next-Day Plan</th>"
        "</tr></thead><tbody>"
        + "".join(r["html"] for r in rows)
        + "</tbody></table>"
    )
  else:
    table_html = (
        "<div class='empty'>No NSE stocks passed all institutional breakout "
        "filters today. Capital preserved.</div>"
    )

  run_time = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime(
      "%d-%b-%Y %I:%M %p"
  )
  final_html = (
      HTML_TEMPLATE.replace("__SCAN_DATE__", scan_date)
      .replace("__RUN_TIME__", run_time)
      .replace("__MATCH_COUNT__", str(len(rows)))
      .replace("__TABLE_CONTENT__", table_html)
  )

  with open("index.html", "w", encoding="utf-8") as f:
    f.write(final_html)
  print(f"Saved index.html with {len(rows)} setups for {scan_date}.")


if __name__ == "__main__":
  run_scanner()
