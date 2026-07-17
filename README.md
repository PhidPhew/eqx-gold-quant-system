# EQX–Gold Quant System

A multi-signal trading system for Equinox Gold (EQX) that treats **gold as a leading indicator**, plus a suite of options-pricing scanners built on Black-Scholes. It generates a daily composite signal, backtests it, and separately analyzes options strategies (straddles and vertical spreads) for any ticker.

The core idea: EQX is a gold miner, so its price is tied to gold. The system tracks the rolling EQX–gold relationship and uses gold's move as a signal for EQX — this "gold lead" signal is the single most heavily weighted input.

## Composite signal (`main.py`)

EQX is scored daily from four signal families, combined into one weighted composite:

| Family | Signals | Weight |
|---|---|---|
| Cross-asset | EQX–gold rolling correlation (30d) + **gold-lead signal** | ×2.0 |
| Technical | RSI(14), MACD (12-26-9), MA 20/50 crossover | ×1.0–1.5 |
| Mean reversion | 60-day Z-score + Bollinger Bands | ×1.5 |
| Momentum | 20-day ROC + MA slope | ×1.0 |

The composite maps to STRONG BUY / BUY / HOLD / SELL / STRONG SELL. Gold data comes from GLD (with GC=F futures as fallback); the system also pulls Yahoo RSS headlines for a lightweight sentiment overlay.

It then **backtests** the signal ($100k, 95% deployed per trade, entering/exiting on signal changes), reporting annualized return, Sharpe, max drawdown, and win rate, and renders a 9-panel dashboard (`quant_output/eqx_dashboard.png`).

## Options analytics (4 standalone scanners)

Each takes any ticker and analyzes an options strategy at current prices, all built on Black-Scholes (d1/d2, delta), with implied volatility solved via Brent's method (`scipy.optimize.brentq`):

- **`straddle.py`** — scans ATM long straddles; computes breakevens, risk-neutral probability of profit (POP), volatility edge (realized vs. implied), and Kelly-sized position
- **`vertical_spread.py`** — scores bull/bear from RSI + MA + return, picks the best call spread (bull = debit, bear = credit), POP from delta
- **`new_better_vs.py`** — MA-crossover strategy selection, risk-neutral POP via N(d₂), with Kelly sizing
- **`better_vp.py`** — trend + RSI to pick a spread, scored on risk:reward (50%) and delta-POP (50%)

## Quant methods

Sharpe (annualized), CAGR, max drawdown, win rate · Z-score mean reversion · rolling cross-asset correlation · Black-Scholes (d1/d2, delta) · risk-neutral POP via N(d₂) · delta-approximation POP · Kelly criterion (`p − q/b`) · implied-volatility solving (Brent's method) · realized/historical volatility.

Note: POP is computed two ways on purpose — risk-neutral N(d₂) in `straddle.py`/`new_better_vs.py`, delta-approximation in the others. They're two legitimate estimators and won't match exactly on the same input.

## Usage

```bash
pip install -r requirements.txt

python main.py            # EQX composite signal + backtest + dashboard

python straddle.py        # then enter a ticker when prompted
python vertical_spread.py
python new_better_vs.py
python better_vp.py
```

## Testing

`tests/test_straddle_pop.py` pins the straddle POP calculation against a known case (S=100, breakevens 90/110, IV=30% → ≈29%) so the formula can't silently regress.

## Known limitations

Stated plainly — this is a research/learning system:

- **Same-bar execution in the backtest.** `main.py` decides and executes at the same day's close, without the next-open shift a stricter backtest would use. This is slightly optimistic — in practice you can't act on a close until it exists. (A stricter treatment is implemented in my `backtest-web` project.)
- **No commissions or slippage** in the backtest — real returns would be lower.
- **Single-ticker, not a portfolio backtest.** Only EQX's signal is backtested; the options scanners are point-in-time only and aren't backtested at all.
- **Sentiment is keyword counting, not NLP** — scored from ≤10 headlines, easily fooled by negation/sarcasm, and sometimes too sparse to be meaningful.
- **Static risk-free fallback** (~0.04) if `^TNX` can't be fetched, not the live rate.
- **Free-tier options data** (bid/ask) from Yahoo is sometimes 0/stale outside market hours, so the scanners may find no trade even in liquid names.
- **Only one automated test** — the rest of the logic isn't yet test-covered.

## Tech stack

Python · pandas · numpy · scipy · yfinance · feedparser · matplotlib
