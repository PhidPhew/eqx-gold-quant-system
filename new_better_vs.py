import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")


class QuantSpreadAnalyzer:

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
            return brentq(lambda x: self.bs_price(S,K,T,self.r,x,kind)-price,
                          0.001, 5)
        except:
            return fallback

    # ─────────────────────────────────────────────
    # Greeks
    @staticmethod
    def delta(S,K,T,r,sigma):
        d1 = (np.log(S/K)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
        return norm.cdf(d1)

    @staticmethod
    def theta(S,K,T,r,sigma):
        d1 = (np.log(S/K)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
        d2 = d1 - sigma*np.sqrt(T)
        return (-S*norm.pdf(d1)*sigma/(2*np.sqrt(T))
                - r*K*np.exp(-r*T)*norm.cdf(d2))

    # ─────────────────────────────────────────────
    def get_market_data(self):
        hist = self.stk.history(period="6mo")
        S = hist["Close"].iloc[-1]

        logret = np.log(hist["Close"]/hist["Close"].shift(1)).dropna()
        hv = logret.std()*np.sqrt(252)

        iv_mean = self.stk.option_chain(self.stk.options[0]).calls["impliedVolatility"].mean()
        iv_rank = (iv_mean - hv) / hv

        ma20 = hist["Close"].rolling(20).mean().iloc[-1]
        ma50 = hist["Close"].rolling(50).mean().iloc[-1]

        return S, hv, iv_rank, ma20, ma50

    # ─────────────────────────────────────────────
    def expected_move(self, S, iv, T):
        return S * iv * np.sqrt(T)

    # ─────────────────────────────────────────────
    def find_best_spread(self):

        S, hv, iv_rank, ma20, ma50 = self.get_market_data()

        strategy = "BULL" if S > ma20 > ma50 else "BEAR"

        exps = self.stk.options
        best_trade = None
        best_score = -999

        today = datetime.now().date()

        for exp in exps:
            dte = (datetime.strptime(exp,"%Y-%m-%d").date()-today).days
            if 25 <= dte <= 55:
                chain = self.stk.option_chain(exp).calls.copy()
                break
        else:
            print("No suitable expiration.")
            return

        T = dte/365

        chain["mid"] = (chain["bid"]+chain["ask"])/2
        chain = chain[(chain["mid"]>0.1)&(chain["openInterest"]>10)].copy()

        deltas = []
        thetas = []
        ivs = []

        for _,row in chain.iterrows():
            iv = self.solve_iv(row["mid"],S,row["strike"],T,"call",hv)
            ivs.append(iv)
            deltas.append(self.delta(S,row["strike"],T,self.r,iv))
            thetas.append(self.theta(S,row["strike"],T,self.r,iv))

        chain["iv"]=ivs
        chain["delta"]=deltas
        chain["theta"]=thetas

        if strategy=="BULL":
            longs = chain[(chain["delta"]>=0.45)&(chain["delta"]<=0.65)]
            shorts = chain[(chain["delta"]>=0.20)&(chain["delta"]<=0.35)]
        else:
            shorts = chain[(chain["delta"]>=0.30)&(chain["delta"]<=0.50)]
            longs = chain[(chain["delta"]>=0.10)&(chain["delta"]<=0.25)]

        if strategy=="BULL":
            # Debit spread: pay net premium, long strike < short strike.
            for _,l in longs.iterrows():
                for _,s in shorts.iterrows():

                    if s["strike"]<=l["strike"]: continue

                    debit = l["mid"]-s["mid"]
                    width = s["strike"]-l["strike"]

                    if debit<=0 or debit>=width: continue

                    max_profit = (width-debit)*100
                    max_loss = debit*100

                    # Risk-neutral POP: prob price ends above the long strike.
                    d2 = (np.log(S/l["strike"])+(self.r-0.5*l["iv"]**2)*T)/(l["iv"]*np.sqrt(T))
                    pop = norm.cdf(d2)

                    theta_eff = abs(s["theta"]-l["theta"])
                    sharpe_like = (max_profit/max_loss)*pop

                    score = sharpe_like + theta_eff*0.001 - abs(iv_rank)

                    if score>best_score:
                        best_score=score
                        best_trade=(exp,dte,l["strike"],s["strike"],
                                    debit,max_profit,max_loss,pop)
        else:
            # BEAR CALL SPREAD is a credit spread: SELL the lower (near-money,
            # higher-delta) strike, BUY the higher (further-OTM, lower-delta)
            # strike as protection. Premium is received up front, not paid —
            # this must not reuse the BULL debit-spread math above.
            for _,s in shorts.iterrows():
                for _,l in longs.iterrows():

                    if l["strike"]<=s["strike"]: continue

                    credit = s["mid"]-l["mid"]
                    width = l["strike"]-s["strike"]

                    if credit<=0 or credit>=width: continue

                    max_profit = credit*100
                    max_loss = (width-credit)*100

                    # Risk-neutral POP: prob price stays below the short strike
                    # (the short leg expires OTM and the credit is kept).
                    d2 = (np.log(S/s["strike"])+(self.r-0.5*s["iv"]**2)*T)/(s["iv"]*np.sqrt(T))
                    pop = 1 - norm.cdf(d2)

                    theta_eff = abs(s["theta"]-l["theta"])
                    sharpe_like = (max_profit/max_loss)*pop

                    score = sharpe_like + theta_eff*0.001 - abs(iv_rank)

                    if score>best_score:
                        best_score=score
                        best_trade=(exp,dte,s["strike"],l["strike"],
                                    credit,max_profit,max_loss,pop)

        print("\n"+"═"*55)
        print(f"{self.ticker} | Price ${S:.2f}")
        print(f"HV: {hv:.1%} | IV Rank: {iv_rank:.2f}")
        print(f"Strategy Bias: {strategy}")
        print("═"*55)

        if not best_trade:
            print("No optimal spread found.")
            return

        exp,dte,leg1,leg2,net_price,mp,ml,pop=best_trade

        print(f"\n📌 Best Spread ({exp} | {dte} DTE)")
        if strategy=="BULL":
            print(f"BUY  Call {leg1}")
            print(f"SELL Call {leg2}")
            print(f"Debit: ${net_price:.2f}")
        else:
            print(f"SELL Call {leg1}")
            print(f"BUY  Call {leg2}")
            print(f"Credit: ${net_price:.2f}")
        print(f"Max Profit: ${mp:.0f}")
        print(f"Max Loss: ${ml:.0f}")
        print(f"Risk-neutral POP: {pop:.1%}")

        # Kelly sizing (capped)
        # Kelly fraction is f* = p - q/b (b = reward:risk ratio), not p*b - q
        # (that's the EV per unit risked, i.e. b times too large).
        b = mp/ml
        edge = pop-(1-pop)/b
        kelly = max(min(edge,0.2),0)
        print(f"Suggested Position Size: {kelly:.1%} of capital")
        print("═"*55)


if __name__=="__main__":
    t=input("Ticker: ")
    QuantSpreadAnalyzer(t).find_best_spread()