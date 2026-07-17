"""
EQX + Gold Quant Decision System
==================================
สิ่งที่ระบบนี้ทำ:
  - ดึงข้อมูลราคา EQX และ GLD (Gold ETF) ผ่าน yfinance
  - คำนวณ Technical Signals: RSI, MACD, Moving Averages
  - คำนวณ Statistical Signals: Z-score, Mean Reversion
  - คำนวณ Correlation Analysis: Gold vs EQX rolling correlation
  - คำนวณ Momentum Signals: Rate of Change, Trend Strength
  - ดึง News Sentiment (ผ่าน Yahoo Finance RSS)
  - Backtest strategy แบบ simple composite signal
  - พิมพ์ Summary Report + Export ผล CSV

ติดตั้ง dependencies ก่อน:
  pip install yfinance pandas numpy matplotlib seaborn feedparser requests beautifulsoup4

รัน:
  python eqx_gold_quant_system.py
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
import json

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
CONFIG = {
    "tickers": {
        "stock": "EQX",
        "gold_etf": "GLD",   # SPDR Gold ETF — proxy ราคาทอง
        "gold_futures": "GC=F",  # Gold Futures
    },
    "period": "2y",          # ดึงข้อมูล 2 ปีย้อนหลัง
    "rsi_period": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "ma_short": 20,
    "ma_long": 50,
    "zscore_window": 60,     # lookback สำหรับ z-score
    "corr_window": 30,       # rolling correlation window
    "momentum_period": 20,   # Rate of Change period
    "initial_capital": 100_000,  # USD สำหรับ backtest
    "position_size": 0.95,   # % ของ capital ที่ใช้ต่อ trade
    "output_dir": "quant_output",
}

os.makedirs(CONFIG["output_dir"], exist_ok=True)


# ============================================================
# 1. DATA FETCHING
# ============================================================
def fetch_data(tickers: dict, period: str) -> dict:
    print("📡 Fetching market data...")
    data = {}
    for name, ticker in tickers.items():
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if df.empty:
            print(f"  ⚠️  ไม่สามารถดึงข้อมูล {ticker}")
            continue
        # Flatten multi-index columns ถ้ามี
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        data[name] = df
        print(f"  ✅ {ticker}: {len(df)} rows ({df.index[0].date()} → {df.index[-1].date()})")
    return data


# ============================================================
# 2. TECHNICAL SIGNALS
# ============================================================
def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_technical_signals(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    close = df["Close"].squeeze()
    df = df.copy()

    # Moving Averages
    df["MA_short"] = close.rolling(cfg["ma_short"]).mean()
    df["MA_long"] = close.rolling(cfg["ma_long"]).mean()
    # During the rolling-window warm-up, MA_short/MA_long can be NaN; a naive
    # `>` comparison against NaN is always False, which silently forced a SELL
    # (-1) for every warm-up row. Guard explicitly and use a neutral 0 instead.
    df["MA_signal"] = np.select(
        [df["MA_short"].isna() | df["MA_long"].isna(), df["MA_short"] > df["MA_long"]],
        [0, 1],
        default=-1,
    )

    # RSI
    df["RSI"] = compute_rsi(close, cfg["rsi_period"])
    df["RSI_signal"] = 0
    df.loc[df["RSI"] < 30, "RSI_signal"] = 1    # oversold → BUY
    df.loc[df["RSI"] > 70, "RSI_signal"] = -1   # overbought → SELL

    # MACD
    df["MACD"], df["MACD_signal_line"], df["MACD_hist"] = compute_macd(
        close, cfg["macd_fast"], cfg["macd_slow"], cfg["macd_signal"]
    )
    # Same NaN guard as MA_signal above, in case MACD/MACD_signal_line are
    # ever NaN (e.g. a gappy input series) -- avoid a silent forced SELL.
    df["MACD_signal"] = np.select(
        [df["MACD"].isna() | df["MACD_signal_line"].isna(), df["MACD"] > df["MACD_signal_line"]],
        [0, 1],
        default=-1,
    )

    return df


# ============================================================
# 3. STATISTICAL SIGNALS
# ============================================================
def compute_statistical_signals(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    close = df["Close"].squeeze()
    df = df.copy()

    # Z-score of price vs rolling mean
    roll_mean = close.rolling(cfg["zscore_window"]).mean()
    roll_std = close.rolling(cfg["zscore_window"]).std()
    df["Zscore"] = (close - roll_mean) / roll_std.replace(0, np.nan)

    # Mean reversion signal
    df["MeanRev_signal"] = 0
    df.loc[df["Zscore"] < -1.5, "MeanRev_signal"] = 1   # ถูกกว่าค่าเฉลี่ยมาก → BUY
    df.loc[df["Zscore"] > 1.5, "MeanRev_signal"] = -1   # แพงกว่าค่าเฉลี่ยมาก → SELL

    # Bollinger Bands
    df["BB_upper"] = roll_mean + 2 * roll_std
    df["BB_lower"] = roll_mean - 2 * roll_std
    df["BB_mid"] = roll_mean

    return df


# ============================================================
# 4. MOMENTUM SIGNALS
# ============================================================
def compute_momentum_signals(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    close = df["Close"].squeeze()
    df = df.copy()

    # Rate of Change (ROC)
    df["ROC"] = close.pct_change(cfg["momentum_period"]) * 100

    # Trend Strength (ADX-like: slope of MA)
    df["MA_slope"] = df["MA_short"].diff(5) / df["MA_short"].shift(5) * 100

    # Momentum signal
    df["Momentum_signal"] = 0
    df.loc[df["ROC"] > 5, "Momentum_signal"] = 1    # strong upward momentum
    df.loc[df["ROC"] < -5, "Momentum_signal"] = -1  # strong downward momentum

    return df


# ============================================================
# 5. CORRELATION ANALYSIS (Gold vs EQX)
# ============================================================
def compute_correlation(eqx_df: pd.DataFrame, gold_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    eqx_ret = eqx_df["Close"].squeeze().pct_change()
    gold_ret = gold_df["Close"].squeeze().pct_change()

    combined = pd.DataFrame({"EQX": eqx_ret, "Gold": gold_ret}).dropna()
    combined["Rolling_Corr"] = combined["EQX"].rolling(cfg["corr_window"]).corr(combined["Gold"])

    # Gold lead signal: ถ้าทองขึ้น และ correlation สูง → EQX น่าจะตาม
    combined["Gold_lead_signal"] = 0
    high_corr = combined["Rolling_Corr"] > 0.5
    gold_up = gold_ret.rolling(5).mean() > 0
    gold_down = gold_ret.rolling(5).mean() < 0
    combined.loc[high_corr & gold_up, "Gold_lead_signal"] = 1
    combined.loc[high_corr & gold_down, "Gold_lead_signal"] = -1

    return combined


# ============================================================
# 6. NEWS SENTIMENT (Yahoo Finance RSS)
# ============================================================
def fetch_news_sentiment(ticker: str) -> dict:
    """ดึง headlines จาก Yahoo Finance RSS และทำ keyword-based sentiment"""
    try:
        import feedparser
        url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
        feed = feedparser.parse(url)

        positive_words = ["surge", "rally", "record", "beat", "upgrade", "buy", "outperform",
                          "growth", "profit", "strong", "gold", "bullish", "rise", "gain"]
        negative_words = ["fall", "drop", "miss", "downgrade", "sell", "underperform",
                          "loss", "weak", "bearish", "decline", "cut", "risk", "debt"]

        scores = []
        headlines = []
        for entry in feed.entries[:10]:
            title = entry.title.lower()
            headlines.append(entry.title)
            score = 0
            for w in positive_words:
                if w in title:
                    score += 1
            for w in negative_words:
                if w in title:
                    score -= 1
            scores.append(score)

        avg_score = np.mean(scores) if scores else 0
        sentiment = "BULLISH 📈" if avg_score > 0 else ("BEARISH 📉" if avg_score < 0 else "NEUTRAL ➖")

        return {
            "score": round(avg_score, 2),
            "sentiment": sentiment,
            "headlines": headlines[:5],
            "num_articles": len(scores),
        }
    except Exception as e:
        return {
            "score": 0,
            "sentiment": "N/A (ติดตั้ง feedparser: pip install feedparser)",
            "headlines": [],
            "num_articles": 0,
        }


# ============================================================
# 7. COMPOSITE SIGNAL
# ============================================================
def compute_composite_signal(df: pd.DataFrame, corr_df: pd.DataFrame) -> pd.DataFrame:
    """รวม signals ทั้งหมดเป็น composite score (-3 ถึง +3)"""
    df = df.copy()

    # Align correlation signals
    gold_lead = corr_df["Gold_lead_signal"].reindex(df.index).fillna(0)

    # Weighted composite
    df["Composite"] = (
        df["MA_signal"] * 1.0 +
        df["RSI_signal"] * 1.5 +
        df["MACD_signal"] * 1.0 +
        df["MeanRev_signal"] * 1.5 +
        df["Momentum_signal"] * 1.0 +
        gold_lead * 2.0          # Gold correlation ให้น้ำหนักสูงสุดสำหรับ EQX
    )

    # Normalize to -3, +3 range
    df["Composite_norm"] = df["Composite"].clip(-4, 4) / 4 * 3

    # Final signal
    df["Signal"] = "HOLD"
    df.loc[df["Composite"] >= 3, "Signal"] = "STRONG BUY"
    df.loc[(df["Composite"] >= 1.5) & (df["Composite"] < 3), "Signal"] = "BUY"
    df.loc[(df["Composite"] <= -3), "Signal"] = "STRONG SELL"
    df.loc[(df["Composite"] <= -1.5) & (df["Composite"] > -3), "Signal"] = "SELL"

    return df


# ============================================================
# 8. BACKTEST
# ============================================================
def backtest(df: pd.DataFrame, initial_capital: float, position_size: float) -> dict:
    close = df["Close"].squeeze()
    cash = initial_capital
    shares = 0
    portfolio_values = []
    trades = []

    prev_signal = "HOLD"

    for i, (date, row) in enumerate(df.iterrows()):
        price = float(close.iloc[i]) if hasattr(close, 'iloc') else float(row["Close"])
        signal = row["Signal"]
        portfolio_val = cash + shares * price

        # Execute trades on signal change
        if signal in ["BUY", "STRONG BUY"] and prev_signal not in ["BUY", "STRONG BUY"]:
            if cash > 0:
                invest = cash * position_size
                shares_bought = invest / price
                shares += shares_bought
                cash -= invest
                trades.append({"date": date, "action": "BUY", "price": price, "shares": shares_bought})

        elif signal in ["SELL", "STRONG SELL"] and prev_signal not in ["SELL", "STRONG SELL"]:
            if shares > 0:
                proceeds = shares * price
                cash += proceeds
                trades.append({"date": date, "action": "SELL", "price": price, "shares": shares})
                shares = 0

        portfolio_values.append({"date": date, "value": cash + shares * price})
        prev_signal = signal

    # Close position at end
    final_price = float(close.iloc[-1])
    final_value = cash + shares * final_price

    pv_df = pd.DataFrame(portfolio_values).set_index("date")
    returns = pv_df["value"].pct_change().dropna()

    # Buy & Hold comparison
    bh_shares = initial_capital / float(close.iloc[0])
    bh_final = bh_shares * final_price
    bh_return = (bh_final / initial_capital - 1) * 100

    # Metrics
    total_return = (final_value / initial_capital - 1) * 100
    annual_return = (1 + total_return / 100) ** (252 / len(df)) - 1
    sharpe = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0

    rolling_max = pv_df["value"].cummax()
    drawdown = (pv_df["value"] - rolling_max) / rolling_max * 100
    max_drawdown = drawdown.min()

    win_trades = [t for i, t in enumerate(trades) if t["action"] == "SELL" and
                  i > 0 and trades[i-1]["action"] == "BUY" and
                  t["price"] > trades[i-1]["price"]]

    sell_trades = [t for t in trades if t["action"] == "SELL"]
    win_rate = len(win_trades) / len(sell_trades) * 100 if sell_trades else 0

    return {
        "portfolio_df": pv_df,
        "drawdown": drawdown,
        "trades": pd.DataFrame(trades) if trades else pd.DataFrame(),
        "metrics": {
            "initial_capital": initial_capital,
            "final_value": round(final_value, 2),
            "total_return_pct": round(total_return, 2),
            "annual_return_pct": round(annual_return * 100, 2),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown_pct": round(max_drawdown, 2),
            "num_trades": len(trades),
            "win_rate_pct": round(win_rate, 2),
            "buy_hold_return_pct": round(bh_return, 2),
        }
    }


# ============================================================
# 9. VISUALIZATION
# ============================================================
def plot_dashboard(eqx_df: pd.DataFrame, corr_df: pd.DataFrame,
                   backtest_result: dict, news: dict, cfg: dict):
    close = eqx_df["Close"].squeeze()

    fig = plt.figure(figsize=(20, 24), facecolor="#0d1117")
    fig.suptitle("EQX + GOLD QUANT DECISION SYSTEM", fontsize=22,
                 fontweight="bold", color="#ffd700", y=0.98)

    gs = gridspec.GridSpec(5, 2, figure=fig, hspace=0.5, wspace=0.35)

    text_color = "#e6edf3"
    grid_color = "#21262d"
    accent_gold = "#ffd700"
    accent_green = "#3fb950"
    accent_red = "#f85149"
    accent_blue = "#58a6ff"

    def style_ax(ax, title):
        ax.set_facecolor("#161b22")
        ax.set_title(title, color=accent_gold, fontsize=11, fontweight="bold", pad=8)
        ax.tick_params(colors=text_color, labelsize=8)
        ax.spines[["top", "right", "bottom", "left"]].set_color(grid_color)
        ax.grid(True, color=grid_color, linewidth=0.5, alpha=0.8)
        ax.yaxis.label.set_color(text_color)
        ax.xaxis.label.set_color(text_color)

    # --- 1. Price + MA + Bollinger ---
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(close.index, close.values, color=accent_gold, linewidth=1.2, label="EQX Price")
    ax1.plot(eqx_df["MA_short"].index, eqx_df["MA_short"].values,
             color=accent_blue, linewidth=1, linestyle="--", label=f"MA{cfg['ma_short']}", alpha=0.8)
    ax1.plot(eqx_df["MA_long"].index, eqx_df["MA_long"].values,
             color="#e8b86d", linewidth=1, linestyle="--", label=f"MA{cfg['ma_long']}", alpha=0.8)
    ax1.fill_between(eqx_df.index, eqx_df["BB_upper"].values, eqx_df["BB_lower"].values,
                     alpha=0.08, color=accent_gold)

    # Plot BUY/SELL signals
    buy_mask = eqx_df["Signal"].isin(["BUY", "STRONG BUY"])
    sell_mask = eqx_df["Signal"].isin(["SELL", "STRONG SELL"])
    ax1.scatter(eqx_df.index[buy_mask], close[buy_mask], marker="^",
                color=accent_green, s=60, zorder=5, label="BUY Signal")
    ax1.scatter(eqx_df.index[sell_mask], close[sell_mask], marker="v",
                color=accent_red, s=60, zorder=5, label="SELL Signal")

    style_ax(ax1, "📈 EQX Price + Moving Averages + Bollinger Bands + Signals")
    ax1.legend(loc="upper left", facecolor="#161b22", edgecolor=grid_color,
               labelcolor=text_color, fontsize=8)
    ax1.set_ylabel("Price (USD)")

    # --- 2. RSI ---
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(eqx_df.index, eqx_df["RSI"].values, color=accent_blue, linewidth=1)
    ax2.axhline(70, color=accent_red, linestyle="--", linewidth=0.8, alpha=0.8)
    ax2.axhline(30, color=accent_green, linestyle="--", linewidth=0.8, alpha=0.8)
    ax2.fill_between(eqx_df.index, eqx_df["RSI"].values, 70,
                     where=(eqx_df["RSI"] > 70), alpha=0.2, color=accent_red)
    ax2.fill_between(eqx_df.index, eqx_df["RSI"].values, 30,
                     where=(eqx_df["RSI"] < 30), alpha=0.2, color=accent_green)
    ax2.set_ylim(0, 100)
    style_ax(ax2, "📊 RSI (14)")
    ax2.set_ylabel("RSI")

    # --- 3. MACD ---
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(eqx_df.index, eqx_df["MACD"].values, color=accent_blue, linewidth=1, label="MACD")
    ax3.plot(eqx_df.index, eqx_df["MACD_signal_line"].values, color=accent_gold,
             linewidth=1, label="Signal")
    colors = [accent_green if v >= 0 else accent_red for v in eqx_df["MACD_hist"].values]
    ax3.bar(eqx_df.index, eqx_df["MACD_hist"].values, color=colors, alpha=0.5, width=1)
    style_ax(ax3, "📊 MACD (12,26,9)")
    ax3.legend(loc="upper left", facecolor="#161b22", edgecolor=grid_color,
               labelcolor=text_color, fontsize=8)

    # --- 4. Z-Score ---
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.plot(eqx_df.index, eqx_df["Zscore"].values, color="#a371f7", linewidth=1)
    ax4.axhline(1.5, color=accent_red, linestyle="--", linewidth=0.8)
    ax4.axhline(-1.5, color=accent_green, linestyle="--", linewidth=0.8)
    ax4.axhline(0, color=text_color, linestyle="-", linewidth=0.3, alpha=0.5)
    ax4.fill_between(eqx_df.index, eqx_df["Zscore"].values, 0,
                     where=(eqx_df["Zscore"] > 1.5), alpha=0.2, color=accent_red)
    ax4.fill_between(eqx_df.index, eqx_df["Zscore"].values, 0,
                     where=(eqx_df["Zscore"] < -1.5), alpha=0.2, color=accent_green)
    style_ax(ax4, f"📐 Z-Score (Mean Reversion, window={cfg['zscore_window']})")
    ax4.set_ylabel("Z-Score")

    # --- 5. Gold-EQX Rolling Correlation ---
    ax5 = fig.add_subplot(gs[2, 1])
    corr_aligned = corr_df["Rolling_Corr"].reindex(eqx_df.index)
    ax5.plot(corr_aligned.index, corr_aligned.values, color=accent_gold, linewidth=1)
    ax5.axhline(0.5, color=accent_green, linestyle="--", linewidth=0.8, alpha=0.8,
                label="High corr threshold")
    ax5.axhline(0, color=text_color, linewidth=0.3, alpha=0.5)
    ax5.fill_between(corr_aligned.index, corr_aligned.values, 0.5,
                     where=(corr_aligned > 0.5), alpha=0.15, color=accent_green)
    ax5.set_ylim(-1, 1)
    style_ax(ax5, f"🔗 Gold-EQX Rolling Correlation ({cfg['corr_window']}d)")
    ax5.set_ylabel("Correlation")
    ax5.legend(loc="lower left", facecolor="#161b22", edgecolor=grid_color,
               labelcolor=text_color, fontsize=8)

    # --- 6. Composite Signal ---
    ax6 = fig.add_subplot(gs[3, 0])
    comp = eqx_df["Composite"].values
    colors = [accent_green if v > 0 else accent_red for v in comp]
    ax6.bar(eqx_df.index, comp, color=colors, alpha=0.7, width=1)
    ax6.axhline(3, color=accent_green, linestyle="--", linewidth=0.8)
    ax6.axhline(-3, color=accent_red, linestyle="--", linewidth=0.8)
    ax6.axhline(0, color=text_color, linewidth=0.3)
    style_ax(ax6, "🎯 Composite Signal Score")
    ax6.set_ylabel("Score")

    # --- 7. Backtest Portfolio Value ---
    ax7 = fig.add_subplot(gs[3, 1])
    pv = backtest_result["portfolio_df"]["value"]
    initial = CONFIG["initial_capital"]
    bh_shares = initial / float(close.iloc[0])
    bh_values = close * bh_shares

    ax7.plot(pv.index, pv.values, color=accent_green, linewidth=1.5, label="Strategy")
    ax7.plot(bh_values.index, bh_values.values, color=accent_gold,
             linewidth=1, linestyle="--", label="Buy & Hold", alpha=0.7)
    ax7.fill_between(pv.index, pv.values, initial, alpha=0.1,
                     color=accent_green if pv.iloc[-1] > initial else accent_red)
    style_ax(ax7, "💰 Backtest: Strategy vs Buy & Hold")
    ax7.legend(loc="upper left", facecolor="#161b22", edgecolor=grid_color,
               labelcolor=text_color, fontsize=8)
    ax7.set_ylabel("Portfolio Value (USD)")

    # --- 8. Drawdown ---
    ax8 = fig.add_subplot(gs[4, 0])
    dd = backtest_result["drawdown"]
    ax8.fill_between(dd.index, dd.values, 0, color=accent_red, alpha=0.4)
    ax8.plot(dd.index, dd.values, color=accent_red, linewidth=0.8)
    style_ax(ax8, "📉 Drawdown (%)")
    ax8.set_ylabel("Drawdown %")

    # --- 9. Metrics Summary Table ---
    ax9 = fig.add_subplot(gs[4, 1])
    ax9.set_facecolor("#161b22")
    ax9.axis("off")
    ax9.set_title("📋 Performance Metrics", color=accent_gold, fontsize=11,
                  fontweight="bold", pad=8)

    metrics = backtest_result["metrics"]
    last_signal = eqx_df["Signal"].iloc[-1]
    last_rsi = round(float(eqx_df["RSI"].iloc[-1]), 1)
    last_zscore = round(float(eqx_df["Zscore"].iloc[-1]), 2)
    last_comp = round(float(eqx_df["Composite"].iloc[-1]), 1)
    last_corr = round(float(corr_df["Rolling_Corr"].iloc[-1]), 2)

    signal_color = accent_green if "BUY" in last_signal else (
        accent_red if "SELL" in last_signal else "#ffa657")

    rows = [
        ["🔮 CURRENT SIGNAL", last_signal],
        ["📊 RSI", f"{last_rsi}"],
        ["📐 Z-Score", f"{last_zscore}"],
        ["🎯 Composite Score", f"{last_comp}"],
        ["🔗 Gold Correlation", f"{last_corr}"],
        ["📰 News Sentiment", news["sentiment"]],
        ["", ""],
        ["💵 Final Value", f"${metrics['final_value']:,.0f}"],
        ["📈 Total Return", f"{metrics['total_return_pct']:+.1f}%"],
        ["📈 B&H Return", f"{metrics['buy_hold_return_pct']:+.1f}%"],
        ["⚡ Sharpe Ratio", f"{metrics['sharpe_ratio']}"],
        ["📉 Max Drawdown", f"{metrics['max_drawdown_pct']:.1f}%"],
        ["🔄 Num Trades", f"{metrics['num_trades']}"],
        ["✅ Win Rate", f"{metrics['win_rate_pct']:.0f}%"],
    ]

    y_start = 0.95
    for key, val in rows:
        if key == "":
            y_start -= 0.04
            continue
        color = signal_color if key == "🔮 CURRENT SIGNAL" else text_color
        val_color = (accent_green if "BUY" in str(val) or "+" in str(val)
                     else (accent_red if "SELL" in str(val) or "-" in str(val)
                           else text_color))
        ax9.text(0.02, y_start, key, color=text_color, fontsize=9,
                 transform=ax9.transAxes, fontweight="bold")
        ax9.text(0.6, y_start, str(val), color=val_color, fontsize=9,
                 transform=ax9.transAxes)
        y_start -= 0.065

    plt.savefig(f"{cfg['output_dir']}/eqx_dashboard.png", dpi=150,
                bbox_inches="tight", facecolor="#0d1117")
    print(f"  💾 Dashboard saved → {cfg['output_dir']}/eqx_dashboard.png")
    plt.show()


# ============================================================
# 10. REPORT
# ============================================================
def print_report(eqx_df: pd.DataFrame, corr_df: pd.DataFrame,
                 backtest_result: dict, news: dict):
    metrics = backtest_result["metrics"]
    last_signal = eqx_df["Signal"].iloc[-1]
    last_price = float(eqx_df["Close"].iloc[-1])
    last_rsi = float(eqx_df["RSI"].iloc[-1])
    last_zscore = float(eqx_df["Zscore"].iloc[-1])
    last_comp = float(eqx_df["Composite"].iloc[-1])
    last_corr = float(corr_df["Rolling_Corr"].iloc[-1])

    signal_icon = {"STRONG BUY": "🟢🟢", "BUY": "🟢", "HOLD": "🟡",
                   "SELL": "🔴", "STRONG SELL": "🔴🔴"}.get(last_signal, "⚪")

    print("\n" + "="*60)
    print("  EQX + GOLD QUANT DECISION SYSTEM — REPORT")
    print("="*60)
    print(f"  Date         : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  EQX Price    : ${last_price:.2f}")
    print(f"\n  {'─'*50}")
    print(f"  CURRENT SIGNAL  :  {signal_icon} {last_signal}")
    print(f"  {'─'*50}")
    print(f"\n  📊 TECHNICAL")
    print(f"     RSI (14)       : {last_rsi:.1f}  {'[Overbought]' if last_rsi > 70 else '[Oversold]' if last_rsi < 30 else '[Neutral]'}")
    print(f"     MA Signal      : {'Bullish (Short > Long)' if eqx_df['MA_signal'].iloc[-1] == 1 else 'Bearish'}")
    print(f"     MACD           : {'Bullish' if eqx_df['MACD_signal'].iloc[-1] == 1 else 'Bearish'}")

    print(f"\n  📐 STATISTICAL")
    print(f"     Z-Score        : {last_zscore:.2f}  {'[Overbought zone]' if last_zscore > 1.5 else '[Oversold zone]' if last_zscore < -1.5 else '[Normal]'}")

    print(f"\n  🔗 CORRELATION")
    print(f"     Gold-EQX Corr  : {last_corr:.2f}  ({'High' if last_corr > 0.5 else 'Low'})")
    gold_lead = corr_df["Gold_lead_signal"].iloc[-1]
    print(f"     Gold Lead Sig  : {'Buy (Gold trending up)' if gold_lead == 1 else 'Sell (Gold trending down)' if gold_lead == -1 else 'Neutral'}")

    print(f"\n  ⚡ MOMENTUM")
    print(f"     ROC (20d)      : {eqx_df['ROC'].iloc[-1]:.2f}%")

    print(f"\n  📰 NEWS SENTIMENT ({news['num_articles']} articles)")
    print(f"     Score          : {news['score']}  → {news['sentiment']}")
    for h in news["headlines"][:3]:
        print(f"     • {h[:70]}")

    print(f"\n  🎯 COMPOSITE SCORE : {last_comp:.1f} / 8.0")

    print(f"\n  💰 BACKTEST RESULTS (2 years)")
    print(f"     Strategy Return : {metrics['total_return_pct']:+.1f}%")
    print(f"     Buy&Hold Return : {metrics['buy_hold_return_pct']:+.1f}%")
    print(f"     Sharpe Ratio    : {metrics['sharpe_ratio']}")
    print(f"     Max Drawdown    : {metrics['max_drawdown_pct']:.1f}%")
    print(f"     Trades          : {metrics['num_trades']}")
    print(f"     Win Rate        : {metrics['win_rate_pct']:.0f}%")
    print("\n" + "="*60)
    print("  ⚠️  นี่คือเครื่องมือช่วยคิด ไม่ใช่คำแนะนำการลงทุน")
    print("="*60 + "\n")


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n🚀 EQX + Gold Quant Decision System Starting...\n")

    # Fetch data
    data = fetch_data(CONFIG["tickers"], CONFIG["period"])

    if "stock" not in data:
        print("❌ ไม่สามารถดึงข้อมูล EQX ได้")
        return

    eqx_df = data["stock"].copy()
    gold_df = data.get("gold_etf") if "gold_etf" in data else data.get("gold_futures")

    if gold_df is None:
        print("❌ ไม่สามารถดึงข้อมูลทองคำได้")
        return

    # Compute signals
    print("\n⚙️  Computing signals...")
    eqx_df = compute_technical_signals(eqx_df, CONFIG)
    print("  ✅ Technical signals (RSI, MACD, MA)")

    eqx_df = compute_statistical_signals(eqx_df, CONFIG)
    print("  ✅ Statistical signals (Z-Score, Bollinger)")

    eqx_df = compute_momentum_signals(eqx_df, CONFIG)
    print("  ✅ Momentum signals (ROC)")

    corr_df = compute_correlation(eqx_df, gold_df, CONFIG)
    print("  ✅ Correlation analysis (Gold vs EQX)")

    eqx_df = compute_composite_signal(eqx_df, corr_df)
    print("  ✅ Composite signal computed")

    # News
    print("\n📰 Fetching news sentiment for EQX...")
    news = fetch_news_sentiment(CONFIG["tickers"]["stock"])
    print(f"  ✅ Sentiment: {news['sentiment']} (score: {news['score']})")

    # Backtest
    print("\n🧪 Running backtest...")
    eqx_df_clean = eqx_df.dropna(subset=["Signal"])
    bt_result = backtest(eqx_df_clean, CONFIG["initial_capital"], CONFIG["position_size"])
    print(f"  ✅ Backtest complete: {bt_result['metrics']['num_trades']} trades")

    # Export CSV
    export_cols = ["Close", "MA_short", "MA_long", "RSI", "MACD", "Zscore",
                   "ROC", "Composite", "Signal"]
    export_df = eqx_df[[c for c in export_cols if c in eqx_df.columns]]
    csv_path = f"{CONFIG['output_dir']}/eqx_signals.csv"
    export_df.to_csv(csv_path)
    print(f"  💾 Signals exported → {csv_path}")

    # Report + Dashboard
    print_report(eqx_df, corr_df, bt_result, news)

    print("📊 Generating dashboard...")
    plot_dashboard(eqx_df, corr_df, bt_result, news, CONFIG)

    print("\n✅ Done! ดู dashboard ที่ quant_output/eqx_dashboard.png\n")


if __name__ == "__main__":
    main()