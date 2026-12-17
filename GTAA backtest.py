"""
GTAA con momentum + overlay de volatility targeting
---------------------------------------------------
Estrategia sistematica de asignacion tactica global de activos sobre ETFs.
  1. Senal: momentum 12-1 meses (relativo: top N; absoluto: solo si > 0).
  2. Pesos: inverso de la volatilidad (risk parity simple) entre los activos elegidos.
  3. Overlay: reduce exposicion para apuntar a una volatilidad objetivo (resto en liquidez).
  4. Realismo: rebalanceo mensual, costes de transaccion, sin look-ahead (todo shift(1)).
  5. Rigor: benchmark 60/40, analisis de sensibilidad y block bootstrap del Sharpe.

Uso:  pip install yfinance pandas numpy matplotlib
      python gtaa_backtest.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TICKERS = {
    "SPY": "RV EEUU", "EFA": "RV desarrollados ex-EEUU", "EEM": "RV emergentes",
    "IEF": "Bonos Tesoro 7-10a", "TLT": "Bonos Tesoro 20a+", "LQD": "Credito IG",
    "GLD": "Oro", "DBC": "Materias primas", "VNQ": "Inmobiliario",
}
START, COST_BPS, VOL_TARGET = "2007-01-01", 10, 0.10
SKIP, VOL_WIN, TOP_N, LOOKBACK = 21, 63, 4, 252


"Load prices from Yahoo Finance"

def load_prices():
    import yfinance as yf
    px = yf.download(list(TICKERS), start=START, auto_adjust=True, progress=False)["Close"]
    return px.dropna()


"Backtesting strategy function"

def backtest(px, top_n=TOP_N, lookback=LOOKBACK, vol_target=VOL_TARGET, cost_bps=COST_BPS):

    "Day Returns"
    rets = px.pct_change().fillna(0)
    "Compute the 12-1 months Momentum"
    mom = px.shift(SKIP) / px.shift(lookback) - 1  
    "Annualized volatility"
    vol = rets.rolling(VOL_WIN).std() * np.sqrt(252)
    "Dates of the last trading day of each month (to rebalance the portfolio)"
    month_ends = px.groupby([px.index.year, px.index.month]).tail(1).index

    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    "for each last day of the month"
    for d in month_ends:
        "Select the momentum of each ETF"
        m = mom.loc[d].dropna()
        if m.empty:
            continue
        "Sort the ETFs by momentum and pick the top n"
        sel = m.nlargest(top_n)
        "Filter those that have positive momentum"
        sel = sel[sel > 0]                                        
        if sel.empty:
            continue                                              # all to liquidity

        "Compute the inverse of the volatility "
        iv = 1 / vol.loc[d, sel.index]
        "Give more weight to assets depending on how less volatile they are"
        w.loc[d, sel.index] = iv / iv.sum()
    
    "Keeps the end-of-month weights fixed throughout the month (fills in intermediate days forward)"
    w = w.where(pd.Series(w.index.isin(month_ends), index=w.index), axis=0).ffill().fillna(0)

    "Calculate how the portfolio would have moved each day before applying volatility control"
    raw = (w.shift(1) * rets).sum(axis=1)
    "Annualized volatility of the unfiltered portfolio over a rolling window (VOL_WIN days)"                        
    est_vol = raw.rolling(VOL_WIN).std() * np.sqrt(252)
    "Scaling factor to cap risk at vol_target (clip at 1.0 = never uses leverage, only reduces exposure)"
    lever = (vol_target / est_vol).clip(upper=1.0)  
    "Update exposure only at month-end, keep it constant during the month, and start at 100% (1.0)"              
    lever = lever.where(lever.index.isin(month_ends)).ffill().fillna(1.0)

    "Final effective weights, shifted by 1 day to avoid look-ahead bias (uses yesterday's decisions)"
    wt = (w.shift(1).mul(lever.shift(1), axis=0)).fillna(0) 
    "Daily portfolio turnover (total sum of absolute weight changes)"
    turnover = wt.diff().abs().sum(axis=1).fillna(0)
    "Net daily return after subtracting transaction costs (cost_bps / 10000 converts bps to decimal)"
    net = (wt * rets).sum(axis=1) - turnover * cost_bps / 1e4
    "Find the first day the strategy actually holds any position (drops initial zeros)"
    start = (wt.sum(axis=1) > 0).values.argmax()
    "Return the net returns and effective weights starting from the first active day"
    return net.iloc[start:], wt.iloc[start:]


def stats(r):
    eq = (1 + r).cumprod()
    ann, vol = r.mean() * 252, r.std() * np.sqrt(252)
    down = r[r < 0].std() * np.sqrt(252)
    mdd = (eq / eq.cummax() - 1).min()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1
    return {"CAGR": cagr, "Vol": vol, "Sharpe": ann / vol, "Sortino": ann / down,
            "MaxDD": mdd, "Calmar": cagr / abs(mdd)}


def bootstrap_sharpe_diff(a, b, block=21, n=2000, seed=0):
    """Circular block bootstrap of Sharpe(a) - Sharpe(b). Returns 95% CI and one-sided p-value."""

    "Initialize random generator (for reproducibility) and stack both return series side-by-side"
    rng, d = np.random.default_rng(seed), np.column_stack([a, b])
    "T = total trading days; k = number of blocks of size 'block' (21 days ≈ 1 month) needed to cover T"
    T, k = len(d), int(np.ceil(len(d) / block))
    "Pre-allocate an empty array to store the Sharpe difference of each simulation"
    out = np.empty(n)
    
    for i in range(n):

        "Pick k random start indices, build blocks wrapping around the end (% T), flatten and trim to length T"
        idx = ((rng.integers(0, T, k)[:, None] + np.arange(block)) % T).ravel()[:T]
        "Build the resampled return series preserving autocorrelation within each block"
        s = d[idx]
        "Compute annualized Sharpe ratio for both series in this simulated sample"
        sh = s.mean(0) / s.std(0) * np.sqrt(252)
        "Store the difference: Sharpe(a) - Sharpe(b)"
        out[i] = sh[0] - sh[1]

    "Return the 95% confidence interval [2.5%, 97.5%] and the one-sided p-value (share of runs where a <= b)"
    return np.percentile(out, [2.5, 97.5]), (out <= 0).mean()


def run(px):

    "Run backtest and align asset returns to build benchmarks (60/40 and Buy&Hold SPY)"

    strat, wt = backtest(px)
    r = px.pct_change().fillna(0).loc[strat.index]
    bench = {"Estrategia": strat,
             "60/40 (SPY/IEF)": 0.6 * r["SPY"] + 0.4 * r["IEF"],
             "Buy&Hold SPY": r["SPY"]}
    table = pd.DataFrame({k: stats(v) for k, v in bench.items()}).T
    print("\n=== Resultados (netos de costes) ===\n", table.round(3).to_string())


    "Statistical test (bootstrap) to check if outperforming 60/40 is consistent or luck"
    
    ci, p = bootstrap_sharpe_diff(strat.values, bench["60/40 (SPY/IEF)"].values)
    print(f"\nSharpe(estrategia) - Sharpe(60/40): IC95% bootstrap = [{ci[0]:.2f}, {ci[1]:.2f}], p = {p:.3f}")

    
    "Sensitivity matrix testing different top_n and lookback parameter combinations"
    
    grid = pd.DataFrame({f"lookback={lb}": {f"top_n={n}": stats(backtest(px, n, lb)[0])["Sharpe"]
                                           for n in (2, 3, 4, 5)} for lb in (126, 189, 252)})
    print("\n=== Sensibilidad del Sharpe a los parametros ===\n", grid.round(2).to_string())

    "Print average annualized portfolio turnover"
    print(f"\nRotacion media anual: {wt.diff().abs().sum(axis=1).sum() / (len(wt) / 252):.2f}x")

    
    "2-panel figure (equity curve & drawdown)"
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    for k, v in bench.items():
        eq = (1 + v).cumprod()
        ax[0].plot(eq, label=k)
        ax[1].plot(eq / eq.cummax() - 1, label=k)

    ax[0].set_yscale("log"); ax[0].set_title("Crecimiento de 1 EUR (escala log, neto de costes)")
    ax[1].set_title("Drawdown"); ax[0].legend(); plt.tight_layout()

    "Save chart and metrics table"
    plt.savefig("resultados.png", dpi=150)
    table.round(4).to_csv("resultados.csv")


if __name__ == "__main__":
    run(load_prices())