import yfinance as yf
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
import warnings
warnings.filterwarnings("ignore")

# ── Black-Scholes
def bs_price(S, K, T, r, sigma, kind):
    if T <= 0 or sigma <= 0:
        return max(S-K,0) if kind=="call" else max(K-S,0)
    d1 = (np.log(S/K) + (r+0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if kind == "call":
        return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)

def get_iv(mid, S, K, T, r, kind, fallback):
    if T<=0 or mid<=0: return fallback
    try:
        return brentq(lambda s: bs_price(S,K,T,r,s,kind)-mid, 0.001, 10, maxiter=100)
    except:
        return fallback

# ── ดึงข้อมูล 
def analyze(ticker):
    print(f"\n📡 กำลังดึงข้อมูล {ticker.upper()}...")
    stk = yf.Ticker(ticker)
    hist = stk.history(period="3mo")
    if hist.empty:
        print("❌ ไม่พบข้อมูล กรุณาตรวจสอบชื่อหุ้น")
        return

    S = float(hist["Close"].iloc[-1])
    ret = np.log(hist["Close"]/hist["Close"].shift(1)).dropna()
    hv = float(ret.std() * np.sqrt(252))
    ma20 = float(hist["Close"].tail(20).mean())
    ma50 = float(hist["Close"].tail(50).mean())
    rsi_val = rsi(hist["Close"])
    ret20 = float((hist["Close"].iloc[-1]/hist["Close"].iloc[-20]-1)*100)

    # ── ตัดสินใจ strategy ──
    bear_score = 0
    bull_score = 0
    if S > ma20 > ma50: bull_score += 2
    elif S < ma20 < ma50: bear_score += 2
    if rsi_val > 65: bear_score += 2
    elif rsi_val < 40: bull_score += 1
    if ret20 > 10: bear_score += 1
    elif ret20 < -8: bull_score += 1

    strategy = "BEAR CALL SPREAD" if bear_score >= bull_score else "BULL CALL SPREAD"

    # ── หา options chain ──
    exps = stk.options
    if not exps:
        print("❌ ไม่มี options data สำหรับหุ้นนี้")
        return

    from datetime import datetime
    today = datetime.now().date()
    best_chain = None
    best_dte = None

    for exp in exps:
        dte = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
        if 21 <= dte <= 55:
            best_chain = stk.option_chain(exp)
            best_dte = dte
            best_exp = exp
            break

    if best_chain is None:
        print("❌ ไม่พบ options chain ในช่วง 21–55 DTE")
        return

    T = best_dte / 365
    r = 0.05
    calls = best_chain.calls.copy()
    calls["mid"] = (calls["bid"] + calls["ask"]) / 2
    calls = calls[(calls["mid"] > 0.05) & (calls["openInterest"] > 5)].copy()

    # คำนวณ delta
    deltas = []
    for _, row in calls.iterrows():
        iv = get_iv(row["mid"], S, row["strike"], T, r, "call", hv)
        d1 = (np.log(S/row["strike"]) + (r+0.5*iv**2)*T) / (iv*np.sqrt(T))
        deltas.append(norm.cdf(d1))
    calls["delta"] = deltas

    # ── หา spread ที่ดีที่สุด ──
    best = None
    best_score = -999

    if strategy == "BEAR CALL SPREAD":
        # short: delta ~0.35–0.45, long: delta ~0.15–0.25
        shorts = calls[(calls["delta"] >= 0.30) & (calls["delta"] <= 0.50)]
        longs  = calls[(calls["delta"] >= 0.10) & (calls["delta"] <= 0.30)]
        for _, s in shorts.iterrows():
            for _, l in longs.iterrows():
                if l["strike"] <= s["strike"]: continue
                credit = float(s["mid"]) - float(l["mid"])
                if credit <= 0: continue
                width = float(l["strike"]) - float(s["strike"])
                max_profit = credit * 100
                max_loss = (width - credit) * 100
                if max_loss <= 0: continue
                rr = max_profit / max_loss
                pop = 1 - float(s["delta"])
                score = rr * 0.4 + pop * 0.6
                if score > best_score:
                    best_score = score
                    best = {"short": s, "long": l, "credit": credit,
                            "width": width, "max_profit": max_profit,
                            "max_loss": max_loss, "rr": rr, "pop": pop,
                            "breakeven": float(s["strike"]) + credit}

    else:  # BULL CALL SPREAD
        longs  = calls[(calls["delta"] >= 0.40) & (calls["delta"] <= 0.60)]
        shorts = calls[(calls["delta"] >= 0.20) & (calls["delta"] <= 0.35)]
        for _, l in longs.iterrows():
            for _, s in shorts.iterrows():
                if s["strike"] <= l["strike"]: continue
                debit = float(l["mid"]) - float(s["mid"])
                if debit <= 0: continue
                width = float(s["strike"]) - float(l["strike"])
                max_profit = (width - debit) * 100
                max_loss = debit * 100
                if max_profit <= 0 or max_loss <= 0: continue
                rr = max_profit / max_loss
                pop = float(l["delta"])
                score = rr * 0.4 + pop * 0.6
                if score > best_score:
                    best_score = score
                    best = {"long": l, "short": s, "debit": debit,
                            "width": width, "max_profit": max_profit,
                            "max_loss": max_loss, "rr": rr, "pop": pop,
                            "breakeven": float(l["strike"]) + debit}

    # ── พิมพ์ผล ──
    print("\n" + "═"*48)
    print(f"  {ticker.upper()}  |  ราคาปัจจุบัน ${S:.2f}")
    print("═"*48)
    print(f"  RSI      : {rsi_val:.1f}  |  20d Return: {ret20:+.1f}%")
    trend_txt = "Bullish ↑" if S>ma20>ma50 else ("Bearish ↓" if S<ma20<ma50 else "Sideways →")
    print(f"  Trend    : {trend_txt}  |  HV: {hv:.0%}")

    print(f"\n  ─────────────────────────────────────────────")
    strat_icon = "🔴" if "BEAR" in strategy else "🟢"
    print(f"  {strat_icon}  แนะนำ: {strategy}")
    reason = []
    if bear_score > bull_score:
        if rsi_val > 65: reason.append(f"RSI {rsi_val:.0f} overbought")
        if ret20 > 10:   reason.append(f"ราคาขึ้นมา {ret20:.0f}% ใน 20 วัน")
        if S > ma20:     reason.append("ราคาเหนือ MA20/MA50")
    else:
        if rsi_val < 40: reason.append(f"RSI {rsi_val:.0f} oversold")
        if ret20 < -8:   reason.append(f"ราคาลงมา {abs(ret20):.0f}% ใน 20 วัน")
        if S > ma20:     reason.append("trend ยังเป็นขาขึ้น")
    if reason:
        print(f"     เหตุผล: {', '.join(reason)}")
    print(f"  ─────────────────────────────────────────────")

    if not best:
        print("\n  ⚠️  ไม่พบ spread ที่เหมาะสม")
        print("═"*48 + "\n")
        return

    if strategy == "BEAR CALL SPREAD":
        print(f"\n  📋 Spread ที่แนะนำ  ({best_exp} | {best_dte} DTE)")
        print(f"     SELL Call ${best['short']['strike']:.2f}  @ ${best['short']['mid']:.2f}")
        print(f"     BUY  Call ${best['long']['strike']:.2f}  @ ${best['long']['mid']:.2f}")
        print(f"\n     รับ Premium  : ${best['credit']:.2f} /share  (${best['credit']*100:.0f} /contract)")
        print(f"     Max Profit   : ${best['max_profit']:.0f}  (ถ้าราคา ≤ ${best['short']['strike']:.2f})")
        print(f"     Max Loss     : -${best['max_loss']:.0f}  (ถ้าราคา ≥ ${best['long']['strike']:.2f})")
        print(f"     Breakeven    : ${best['breakeven']:.2f}")
        print(f"     R/R Ratio    : {best['rr']:.2f}x")
        print(f"     Prob. Profit : {best['pop']:.0%}")
    else:
        print(f"\n  📋 Spread ที่แนะนำ  ({best_exp} | {best_dte} DTE)")
        print(f"     BUY  Call ${best['long']['strike']:.2f}  @ ${best['long']['mid']:.2f}")
        print(f"     SELL Call ${best['short']['strike']:.2f}  @ ${best['short']['mid']:.2f}")
        print(f"\n     จ่าย Debit   : ${best['debit']:.2f} /share  (${best['debit']*100:.0f} /contract)")
        print(f"     Max Profit   : ${best['max_profit']:.0f}  (ถ้าราคา ≥ ${best['short']['strike']:.2f})")
        print(f"     Max Loss     : -${best['max_loss']:.0f}  (ถ้าราคา ≤ ${best['long']['strike']:.2f})")
        print(f"     Breakeven    : ${best['breakeven']:.2f}")
        print(f"     R/R Ratio    : {best['rr']:.2f}x")
        print(f"     Prob. Profit : {best['pop']:.0%}")


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return float((100 - 100/(1+rs)).iloc[-1])

# ── Main ───────────────────────────────────────────────────
if __name__ == "__main__":
    while True:
        ticker = input("\nใส่ชื่อหุ้น (หรือ q เพื่อออก): ").strip()
        if ticker.lower() == "q":
            break
        if ticker:
            analyze(ticker)