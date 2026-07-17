import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import norm
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

class OptionsPro:
    def __init__(self, ticker):
        self.ticker_name = ticker.upper()
        self.stk = yf.Ticker(ticker)
        self.r = self._get_risk_free_rate()

    def _get_risk_free_rate(self):
        try:
            tnx = yf.Ticker("^TNX").history(period="1d")["Close"].iloc[-1] / 100
            return tnx if tnx > 0 else 0.04
        except:
            return 0.04

    @staticmethod
    def bs_delta_vectorized(S, K, T, r, sigma, kind="call"):
        """คำนวณ Delta แบบ Vectorized (รองรับ Array)"""
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        if kind == "call":
            return norm.cdf(d1)
        return norm.cdf(d1) - 1

    def get_data(self):
        hist = self.stk.history(period="6mo")
        if hist.empty: return None
        
        S = hist["Close"].iloc[-1]
        # Technical Indicators
        ma20 = hist["Close"].rolling(20).mean().iloc[-1]
        ma50 = hist["Close"].rolling(50).mean().iloc[-1]
        
        # RSI Calculation
        delta = hist["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = 100 - (100 / (1 + (gain / loss.replace(0, np.nan)))).iloc[-1]
        
        # Volatility (Annualized)
        hv = hist["Close"].pct_change().std() * np.sqrt(252)
        
        return {"S": S, "ma20": ma20, "ma50": ma50, "rsi": rsi, "hv": hv}

    def find_best_spread(self):
        data = self.get_data()
        if not data: return print("❌ ไม่พบข้อมูลหุ้น")

        S, hv, rsi = data['S'], data['hv'], data['rsi']
        
        # 1. Determine Strategy based on Trend & Mean Reversion
        # ผสม Trend Following และ RSI Overbought/Oversold
        if S > data['ma20'] > data['ma50'] and rsi < 70:
            strategy = "BULL_CALL_SPREAD"
        elif S < data['ma20'] < data['ma50'] and rsi > 30:
            strategy = "BEAR_CALL_SPREAD"
        else:
            strategy = "BULL_CALL_SPREAD" if rsi < 40 else "BEAR_CALL_SPREAD"

        # 2. Get Options Chain (21-55 DTE)
        exps = self.stk.options
        target_exp = None
        for exp in exps:
            dte = (datetime.strptime(exp, "%Y-%m-%d").date() - datetime.now().date()).days
            if 21 <= dte <= 60:
                target_exp = exp
                break
        
        if not target_exp: return print("❌ ไม่พบ Options ในช่วง DTE ที่ต้องการ")
        
        opt_chain = self.stk.option_chain(target_exp).calls
        T = dte / 365
        
        # Clean Data & Vectorized Greeks
        df = opt_chain[(opt_chain['bid'] > 0) & (opt_chain['openInterest'] > 5)].copy()
        df['mid'] = (df['bid'] + df['ask']) / 2
        # ใช้ IV จาก YFinance (ถ้าไม่มีใช้ HV แทน)
        df['iv_val'] = df['impliedVolatility'].replace(0, hv)
        df['delta'] = self.bs_delta_vectorized(S, df['strike'], T, self.r, df['iv_val'])

        # 3. Spread Selection Logic
        best_trade = None
        best_score = -1

        if strategy == "BULL_CALL_SPREAD":
            longs = df[(df['delta'] >= 0.45) & (df['delta'] <= 0.65)]
            shorts = df[(df['delta'] >= 0.20) & (df['delta'] <= 0.35)]
            
            for _, l in longs.iterrows():
                for _, s in shorts.iterrows():
                    if s['strike'] <= l['strike']: continue
                    cost = l['mid'] - s['mid']
                    width = s['strike'] - l['strike']
                    if cost <= 0 or cost >= width: continue
                    
                    max_profit = (width - cost) * 100
                    max_loss = cost * 100
                    rr = max_profit / max_loss
                    pop = l['delta'] # Probability of Profit estimate
                    
                    score = (rr * 0.5) + (pop * 0.5)
                    if score > best_score:
                        best_score = score
                        best_trade = {'type': 'BULL CALL', 'l_s': l['strike'], 's_s': s['strike'], 
                                      'cost': cost, 'max_p': max_profit, 'max_l': max_loss, 
                                      'pop': pop, 'be': l['strike'] + cost, 'exp': target_exp, 'dte': dte}

        else: # BEAR CALL SPREAD
            shorts = df[(df['delta'] >= 0.30) & (df['delta'] <= 0.45)]
            longs = df[(df['delta'] >= 0.10) & (df['delta'] <= 0.25)]
            
            for _, s in shorts.iterrows():
                for _, l in longs.iterrows():
                    if l['strike'] <= s['strike']: continue
                    credit = s['mid'] - l['mid']
                    width = l['strike'] - s['strike']
                    if credit <= 0 or credit >= width: continue
                    
                    max_profit = credit * 100
                    max_loss = (width - credit) * 100
                    rr = max_profit / max_loss
                    pop = 1 - s['delta']
                    
                    score = (rr * 0.5) + (pop * 0.5)
                    if score > best_score:
                        best_score = score
                        best_trade = {'type': 'BEAR CALL', 'l_s': l['strike'], 's_s': s['strike'], 
                                      'credit': credit, 'max_p': max_profit, 'max_l': max_loss, 
                                      'pop': pop, 'be': s['strike'] + credit, 'exp': target_exp, 'dte': dte}

        self._print_report(data, best_trade)

    def _print_report(self, data, trade):
        print(f"\n{'='*50}")
        print(f" 🔍 ANALYSIS: {self.ticker_name} | Price: ${data['S']:.2f}")
        print(f"{'='*50}")
        print(f" RSI: {data['rsi']:.1f} | HV: {data['hv']:.1%}")
        print(f" Yield (Risk-Free): {self.r:.2%}")
        
        if not trade:
            print("\n ⚠️ ไม่พบ Spread ที่คุ้มค่าความเสี่ยงในขณะนี้")
            return

        print(f"\n 🎯 STRATEGY: {trade['type']} SPREAD ({trade['exp']})")
        if 'credit' in trade:
            print(f" [SELL] ${trade['s_s']} Call | [BUY] ${trade['l_s']} Call")
            print(f" Net Credit: ${trade['credit']:.2f} | Max Loss: ${trade['max_l']:.0f}")
        else:
            print(f" [BUY] ${trade['l_s']} Call | [SELL] ${trade['s_s']} Call")
            print(f" Net Debit: ${trade['cost']:.2f} | Max Loss: ${trade['max_l']:.0f}")
            
        print(f" Max Profit: ${trade['max_p']:.0f} | Breakeven: ${trade['be']:.2f}")
        print(f" Prob. of Profit: {trade['pop']:.1%} | R/R Ratio: {trade['max_p']/trade['max_l']:.2f}x")
        print(f"{'='*50}\n")

if __name__ == "__main__":
    ticker = input("ใส่ชื่อหุ้น (เช่น AAPL, TSLA): ").strip()
    if ticker:
        analyzer = OptionsPro(ticker)
        analyzer.find_best_spread()