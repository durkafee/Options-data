#!/usr/bin/env python3
"""
ETF Option Premiums Lookup

Fetches call option premiums for a list of ETFs based on criteria:
- Next closest expiration date
- Strike just above current price
- Delta < 0.40

Usage:
    python etf_option_premiums.py                    # defaults: KRE,XRT,XHB,XLU,XLI
    python etf_option_premiums.py KRE,XRT,XHB       # custom list
    python etf_option_premiums.py --csv              # output to CSV
    python etf_option_premiums.py --delta 0.30       # custom delta threshold
"""

import sys
import math
import argparse
import yfinance as yf
import pandas as pd
from datetime import datetime, date
from scipy.stats import norm


def black_scholes_delta(S, K, T, r, sigma):
    """Calculate Black-Scholes delta for a call option."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    return norm.cdf(d1)


def get_option_premium(ticker_symbol, max_delta=0.40):
    """
    Look up call option data for a given ETF ticker.

    Returns a dict with:
      - ticker, current_price, expiration, strike, bid, ask, mid_price,
        delta, implied_volatility, open_interest, volume
    """
    ticker = yf.Ticker(ticker_symbol)

    # Get current price
    info = ticker.fast_info
    current_price = info.last_price

    # Get the next closest expiration date
    expirations = ticker.options
    if not expirations:
        return {"ticker": ticker_symbol, "error": "No options data available"}

    next_expiration = expirations[0]

    # Get the options chain for that expiration
    chain = ticker.option_chain(next_expiration)
    calls = chain.calls

    # Filter: strike just above current price
    otm_calls = calls[calls["strike"] > current_price].copy()
    if otm_calls.empty:
        return {"ticker": ticker_symbol, "error": "No OTM calls found"}

    # Sort by strike ascending
    otm_calls = otm_calls.sort_values("strike").reset_index(drop=True)

    # Calculate days to expiration
    exp_date = datetime.strptime(next_expiration, "%Y-%m-%d").date()
    days_to_exp = (exp_date - date.today()).days
    T = max(days_to_exp / 365.0, 1 / 365.0)
    r = 0.045  # approximate risk-free rate

    best = None
    for _, row in otm_calls.iterrows():
        strike = row["strike"]
        bid = row.get("bid", 0)
        ask = row.get("ask", 0)
        mid = (bid + ask) / 2
        iv = row.get("impliedVolatility", None)
        oi = row.get("openInterest", 0)
        vol = row.get("volume", 0)

        # Calculate delta using Black-Scholes if IV is available
        if iv and iv > 0:
            delta = black_scholes_delta(current_price, strike, T, r, iv)
        else:
            # Fallback: estimate from moneyness
            moneyness = strike / current_price
            if moneyness <= 1.005:
                delta = 0.50
            elif moneyness <= 1.01:
                delta = 0.45
            elif moneyness <= 1.02:
                delta = 0.40
            elif moneyness <= 1.03:
                delta = 0.35
            elif moneyness <= 1.05:
                delta = 0.25
            elif moneyness <= 1.08:
                delta = 0.15
            else:
                delta = 0.10

        if delta < max_delta:
            best = {
                "ticker": ticker_symbol.upper(),
                "current_price": round(current_price, 2),
                "expiration": next_expiration,
                "days_to_exp": days_to_exp,
                "strike": strike,
                "bid": bid,
                "ask": ask,
                "mid_price": round(mid, 2),
                "delta": round(delta, 4),
                "implied_volatility": round(iv * 100, 2) if iv else None,
                "open_interest": int(oi) if pd.notna(oi) else 0,
                "volume": int(vol) if pd.notna(vol) else 0,
            }
            break

    if best is None:
        # Fallback: pick the second OTM strike (likely delta ~0.35-0.40)
        idx = min(1, len(otm_calls) - 1)
        row = otm_calls.iloc[idx]
        bid = row.get("bid", 0)
        ask = row.get("ask", 0)
        mid = (bid + ask) / 2
        iv = row.get("impliedVolatility", None)
        if iv and iv > 0:
            delta = black_scholes_delta(current_price, row["strike"], T, r, iv)
        else:
            delta = 0.40
        best = {
            "ticker": ticker_symbol.upper(),
            "current_price": round(current_price, 2),
            "expiration": next_expiration,
            "days_to_exp": days_to_exp,
            "strike": row["strike"],
            "bid": bid,
            "ask": ask,
            "mid_price": round(mid, 2),
            "delta": round(delta, 4),
            "implied_volatility": round(iv * 100, 2) if iv else None,
            "open_interest": int(row.get("openInterest", 0)) if pd.notna(row.get("openInterest", 0)) else 0,
            "volume": int(row.get("volume", 0)) if pd.notna(row.get("volume", 0)) else 0,
        }

    return best


def main():
    parser = argparse.ArgumentParser(description="ETF Option Premiums Lookup")
    parser.add_argument("tickers", nargs="?", default="KRE,XRT,XHB,XLU,XLI",
                        help="Comma-separated list of ETF tickers (default: KRE,XRT,XHB,XLU,XLI)")
    parser.add_argument("--delta", type=float, default=0.40,
                        help="Maximum delta threshold (default: 0.40)")
    parser.add_argument("--csv", action="store_true",
                        help="Output results to CSV file")
    args = parser.parse_args()

    etfs = [t.strip().upper() for t in args.tickers.split(",")]

    print(f"Looking up option premiums for: {', '.join(etfs)}")
    print(f"Criteria: Next expiration, strike just above current price, delta < {args.delta}")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 95)

    results = []
    for etf in etfs:
        print(f"  Fetching {etf}...", end=" ", flush=True)
        try:
            result = get_option_premium(etf, max_delta=args.delta)
            results.append(result)
            if "error" in result:
                print(f"ERROR: {result['error']}")
            else:
                print(f"OK (${result['current_price']})")
        except Exception as e:
            results.append({"ticker": etf, "error": str(e)})
            print(f"ERROR: {e}")

    # Detailed results
    print()
    for r in results:
        if "error" in r:
            continue
        print(f"  {r['ticker']}")
        print(f"    Current Price:      ${r['current_price']}")
        print(f"    Expiration:         {r['expiration']} ({r['days_to_exp']}d)")
        print(f"    Strike:             ${r['strike']}")
        print(f"    Bid / Ask:          ${r['bid']} / ${r['ask']}")
        print(f"    Mid Price:          ${r['mid_price']}")
        print(f"    Delta:              {r['delta']}")
        print(f"    Implied Vol:        {r['implied_volatility']}%")
        print(f"    Open Interest:      {r['open_interest']}")
        print(f"    Volume:             {r['volume']}")
        print()

    # Summary table
    print("=" * 95)
    print(f"  {'Ticker':<7} {'Price':>8} {'Exp':>12} {'DTE':>4} {'Strike':>8} "
          f"{'Bid':>7} {'Ask':>7} {'Mid':>7} {'Delta':>7} {'IV%':>7}")
    print("-" * 95)
    for r in results:
        if "error" in r:
            print(f"  {r['ticker']:<7} {'ERROR - ' + r['error']}")
            continue
        iv_str = f"{r['implied_volatility']:>6.1f}%" if r['implied_volatility'] else "   N/A"
        print(
            f"  {r['ticker']:<7} "
            f"${r['current_price']:>7.2f} "
            f"{r['expiration']:>12} "
            f"{r['days_to_exp']:>4} "
            f"${r['strike']:>7.2f} "
            f"${r['bid']:>6.2f} "
            f"${r['ask']:>6.2f} "
            f"${r['mid_price']:>6.2f} "
            f"{r['delta']:>7.4f} "
            f"{iv_str}"
        )
    print()

    # CSV output
    if args.csv:
        valid = [r for r in results if "error" not in r]
        if valid:
            df = pd.DataFrame(valid)
            filename = f"option_premiums_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
            df.to_csv(filename, index=False)
            print(f"  Results saved to {filename}")


if __name__ == "__main__":
    main()
