# Market Risk & Instrument Valuation Toolkit

A Python-based financial risk and valuation project implementing Value at Risk (VaR), Expected Shortfall, VaR backtesting, option pricing and bond valuation.

## What it does
1. **VaR (1-day, 95% and 99%)** using three methods: Historical, Parametric (variance-covariance), Monte Carlo (Cholesky).
2. **Expected Shortfall** (average loss beyond VaR) and 10-day scaling (square-root-of-time).
3. **Backtesting**: rolling 250-day VaR, exception count, Kupiec POF test.
4. **Black-Scholes** call/put pricing, Greeks (delta, gamma, vega, theta), put-call parity check.
5. **Bond valuation**: price, Macaulay/modified duration, convexity, +100bp shock comparison.

## Run
```
pip install numpy pandas scipy matplotlib
python market_risk_toolkit.py
```
Uses simulated data by default. To use real data, add `data/prices.csv` (Date + one price column per asset).

## Limitations

- Simulated data is used by default.
- Portfolio weights are assumed to be equal.
- VaR calculations use a linear portfolio approximation.
- Square-root-of-time scaling assumes independent and identically distributed returns.
- Black-Scholes assumes constant volatility and interest rates.
