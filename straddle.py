import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")


class QuantStraddleAnalyzer:

    def __init__(self, ticker):
        self.ticker = ticker.upper()
        self.stk = yf.Ticker(ticker)
        self.r = self._risk_free_rate()

    # ─────────────────────────────────────────────
    # Risk Free
    def _risk_free_rate(self):
        try:
            return yf.Ticker("^TNX").history(period="1d")["Close"].iloc[-1] / 100
        except:
            return 0.045

    # ─────────────────────────────────────────────
    # Black-Scholes
    @staticmethod
    def bs_price(S, K, T, r, sigma, kind):
        if T <= 0 or sigma <= 0:
            return max(S-K,0) if kind=="call" else max(K-S,0)

        d1 = (np.log(S/K)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
        d2 = d1 - sigma*np.sqrt(T)

        if kind=="call":
            return S*norm.cdf(d1)-K*np.exp(-r*T)*norm.cdf(d2)
        return K*np.exp(-r*T)*norm.cdf(-d2)-S*norm.cdf(-d1)

    def solve_iv(self, price, S, K, T, kind, fallback):
        try:
            return brentq(
                lambda x: self.bs_price(S,K,T,self.r,x,kind)-price,
                0.001, 5
            )
        except:
            return fallback

    # ─────────────────────────────────────────────
    def get_market_data(self):

        hist = self.stk.history(period="1y")
        S = hist["Close"].iloc[-1]

        logret = np.log(hist["Close"]/hist["Close"].shift(1)).dropna()
        hv = logret.std()*np.sqrt(252)

        # ใช้ ATM IV ล่าสุด
        first_exp = self.stk.options[0]
        chain = self.stk.option_chain(first_exp).calls
        iv_current = chain["impliedVolatility"].mean()

        # IV Rank แบบ 52-week proxy
        iv_hist = chain["impliedVolatility"]
        iv_low = iv_hist.min()
        iv_high = iv_hist.max()

        if iv_high - iv_low > 0:
            iv_rank = (iv_current - iv_low) / (iv_high - iv_low)
        else:
            iv_rank = 0.5

        return S, hv, iv_rank, iv_current

    # ─────────────────────────────────────────────
    def find_best_straddle(self):

        S, hv, iv_rank, iv_current = self.get_market_data()

        exps = self.stk.options
        today = datetime.now().date()

        for exp in exps:
            dte = (datetime.strptime(exp,"%Y-%m-%d").date()-today).days
            if 25 <= dte <= 55:
                chain = self.stk.option_chain(exp)
                calls = chain.calls.copy()
                puts = chain.puts.copy()
                break
        else:
            print("No suitable expiration.")
            return

        T = dte/365

        # หา ATM
        calls["dist"] = abs(calls["strike"]-S)
        atm_strike = calls.sort_values("dist").iloc[0]["strike"]

        call = calls[calls["strike"]==atm_strike].iloc[0]
        put  = puts[puts["strike"]==atm_strike].iloc[0]

        call_mid = (call["bid"]+call["ask"])/2
        put_mid  = (put["bid"]+put["ask"])/2

        if call_mid<=0 or put_mid<=0:
            print("Liquidity issue.")
            return

        call_iv = self.solve_iv(call_mid,S,atm_strike,T,"call",hv)
        put_iv  = self.solve_iv(put_mid,S,atm_strike,T,"put",hv)
        iv = (call_iv + put_iv)/2

        total_debit = call_mid + put_mid
        max_loss = total_debit*100

        # Expected Move
        expected_move_pct = total_debit / S

        # Realized Move
        realized_move_pct = hv*np.sqrt(T)

        vol_edge = realized_move_pct - expected_move_pct

        # Breakevens
        upper_be = atm_strike + total_debit
        lower_be = atm_strike - total_debit

        # Proper risk-neutral probability (non-overlapping)
        # P(S_T > upper_be) = N(d_up); P(S_T < lower_be) = N(-d_down) = 1 - N(d_down).
        d_up = (np.log(S/upper_be)+(self.r-0.5*iv**2)*T)/(iv*np.sqrt(T))
        prob_up = norm.cdf(d_up)

        d_down = (np.log(S/lower_be)+(self.r-0.5*iv**2)*T)/(iv*np.sqrt(T))
        prob_down = 1 - norm.cdf(d_down)

        pop_total = min(prob_up + prob_down, 1.0)

        # ─────────────────────────────
        print("\n"+"═"*60)
        print(f"{self.ticker} | Price ${S:.2f}")
        print(f"HV: {hv:.1%} | IV Rank: {iv_rank:.2f}")
        print("Strategy: LONG STRADDLE")
        print("═"*60)

        print(f"\n📌 ATM Strike: {atm_strike} ({exp} | {dte} DTE)")
        print(f"Total Debit: ${total_debit:.2f}")
        print(f"Max Loss: ${max_loss:.0f}")
        print(f"Breakeven: {lower_be:.2f} / {upper_be:.2f}")
        print(f"Market Expected Move: ±{expected_move_pct:.1%}")
        print(f"Realized Move Est.: ±{realized_move_pct:.1%}")
        print(f"Vol Edge: {vol_edge:.2%}")
        print(f"Risk-neutral POP: {pop_total:.1%}")

        # Decision Filter
        if vol_edge <= 0 or iv_rank > 0.7:
            print("\n❌ No volatility edge. Avoid long straddle.")
            print("═"*60)
            return

        # Kelly
        edge = pop_total - (1-pop_total)
        kelly = max(min(edge,0.15),0)

        print(f"Suggested Position Size: {kelly:.1%} of capital")
        print("═"*60)


if __name__=="__main__":
    t=input("Ticker: ")
    QuantStraddleAnalyzer(t).find_best_straddle()