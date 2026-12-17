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


def load_prices():
    import yfinance as yf
    px = yf.download(list(TICKERS), start=START, auto_adjust=True, progress=False)["Close"]
    return px.dropna()


def backtest(px, top_n=TOP_N, lookback=LOOKBACK, vol_target=VOL_TARGET, cost_bps=COST_BPS):
    rets = px.pct_change().fillna(0)
    mom = px.shift(SKIP) / px.shift(lookback) - 1                # momentum 12-1
    vol = rets.rolling(VOL_WIN).std() * np.sqrt(252)
    month_ends = px.groupby([px.index.year, px.index.month]).tail(1).index

    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    for d in month_ends:
        m = mom.loc[d].dropna()
        if m.empty:
            continue
        sel = m.nlargest(top_n)
        sel = sel[sel > 0]                                        # momentum absoluto
        if sel.empty:
            continue                                              # todo a liquidez
        iv = 1 / vol.loc[d, sel.index]
        w.loc[d, sel.index] = iv / iv.sum()
    w = w.where(pd.Series(w.index.isin(month_ends), index=w.index), axis=0).ffill().fillna(0)

    raw = (w.shift(1) * rets).sum(axis=1)                         # cartera sin overlay
    est_vol = raw.rolling(VOL_WIN).std() * np.sqrt(252)
    lever = (vol_target / est_vol).clip(upper=1.0)                # solo reduce, sin apalancar
    lever = lever.where(lever.index.isin(month_ends)).ffill().fillna(1.0)

    wt = (w.shift(1).mul(lever.shift(1), axis=0)).fillna(0)       # pesos efectivos, sin look-ahead
    turnover = wt.diff().abs().sum(axis=1).fillna(0)
    net = (wt * rets).sum(axis=1) - turnover * cost_bps / 1e4
    start = (wt.sum(axis=1) > 0).values.argmax()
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
    """Circular block bootstrap de Sharpe(a) - Sharpe(b). Devuelve IC 95% y p-valor unilateral."""
    rng, d = np.random.default_rng(seed), np.column_stack([a, b])
    T, k = len(d), int(np.ceil(len(d) / block))
    out = np.empty(n)
    for i in range(n):
        idx = ((rng.integers(0, T, k)[:, None] + np.arange(block)) % T).ravel()[:T]
        s = d[idx]
        sh = s.mean(0) / s.std(0) * np.sqrt(252)
        out[i] = sh[0] - sh[1]
    return np.percentile(out, [2.5, 97.5]), (out <= 0).mean()


def run(px):
    strat, wt = backtest(px)
    r = px.pct_change().fillna(0).loc[strat.index]
    bench = {"Estrategia": strat,
             "60/40 (SPY/IEF)": 0.6 * r["SPY"] + 0.4 * r["IEF"],
             "Buy&Hold SPY": r["SPY"]}
    table = pd.DataFrame({k: stats(v) for k, v in bench.items()}).T
    print("\n=== Resultados (netos de costes) ===\n", table.round(3).to_string())

    ci, p = bootstrap_sharpe_diff(strat.values, bench["60/40 (SPY/IEF)"].values)
    print(f"\nSharpe(estrategia) - Sharpe(60/40): IC95% bootstrap = [{ci[0]:.2f}, {ci[1]:.2f}], p = {p:.3f}")

    grid = pd.DataFrame({f"lookback={lb}": {f"top_n={n}": stats(backtest(px, n, lb)[0])["Sharpe"]
                                           for n in (2, 3, 4, 5)} for lb in (126, 189, 252)})
    print("\n=== Sensibilidad del Sharpe a los parametros ===\n", grid.round(2).to_string())
    print(f"\nRotacion media anual: {wt.diff().abs().sum(axis=1).sum() / (len(wt) / 252):.2f}x")

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for k, v in bench.items():
        eq = (1 + v).cumprod()
        ax[0].plot(eq, label=k)
        ax[1].plot(eq / eq.cummax() - 1, label=k)
    ax[0].set_yscale("log"); ax[0].set_title("Crecimiento de 1 EUR (escala log, neto de costes)")
    ax[1].set_title("Drawdown"); ax[0].legend(); plt.tight_layout()
    plt.savefig("resultados.png", dpi=150)
    table.round(4).to_csv("resultados.csv")


if __name__ == "__main__":
    run(load_prices())