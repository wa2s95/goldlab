"""Backtest en risque fixe + metriques + tests de robustesse."""
from __future__ import annotations

import numpy as np
import pandas as pd


def equity_curve(events: pd.DataFrame, risk_per_trade: float = 0.005,
                 capital: float = 10_000.0, daily_stop_R: float = -3.0,
                 max_dd_stop: float = 0.25) -> pd.DataFrame:
    """Composition du capital avec risque fixe en % et coupe-circuits."""
    ev = events.sort_index().copy()
    eq, peak, halted = capital, capital, False
    day, day_R = None, 0.0
    rows = []

    for t, e in ev.iterrows():
        d = t.date()
        if d != day:
            day, day_R = d, 0.0
        take = not halted and day_R > daily_stop_R
        r = float(e["R"]) if take else 0.0
        if take:
            eq *= (1 + risk_per_trade * r)
            day_R += r
        peak = max(peak, eq)
        if eq / peak - 1 <= -max_dd_stop:
            halted = True
        rows.append({"t": t, "R": r, "taken": take, "equity": eq, "dd": eq / peak - 1})

    return pd.DataFrame(rows).set_index("t")


def metrics(curve: pd.DataFrame, capital: float = 10_000.0) -> dict:
    taken = curve[curve["taken"] & (curve["R"] != 0)]
    if len(taken) < 2:
        return {"n_trades": len(taken)}

    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 1e-9)
    eq = curve["equity"]
    ret = eq.pct_change().dropna()
    R = taken["R"]
    wins, losses = R[R > 0], R[R <= 0]

    ann = np.sqrt(len(R) / years)
    sharpe = R.mean() / R.std() * ann if R.std() > 0 else np.nan
    downside = R[R < 0].std()
    sortino = R.mean() / downside * ann if downside and downside > 0 else np.nan

    return {
        "n_trades": int(len(R)),
        "trades_per_year": round(len(R) / years, 1),
        "CAGR_%": round(((eq.iloc[-1] / capital) ** (1 / years) - 1) * 100, 2),
        "total_return_%": round((eq.iloc[-1] / capital - 1) * 100, 2),
        "max_dd_%": round(curve["dd"].min() * 100, 2),
        "sharpe": round(float(sharpe), 2),
        "sortino": round(float(sortino), 2),
        "win_rate_%": round(100 * (R > 0).mean(), 1),
        "expectancy_R": round(float(R.mean()), 4),
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 2) if len(losses) and losses.sum() != 0 else np.inf,
        "avg_win_R": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss_R": round(float(losses.mean()), 2) if len(losses) else 0.0,
    }


def deflated_pvalue(R: pd.Series, n_trials: int = 1) -> dict:
    """Test de l'esperance > 0, corrige du nombre de configurations testees.

    Si tu as essaye 200 jeux de parametres, le meilleur a mecaniquement l'air
    bon. Cette correction (Sidak) est le minimum vital contre le data snooping.
    """
    from scipy import stats
    if len(R) < 10:
        return {"p_value": np.nan}
    t_stat, p = stats.ttest_1samp(R, 0.0)
    p_one = p / 2 if t_stat > 0 else 1 - p / 2
    return {
        "t_stat": round(float(t_stat), 2),
        "p_value": round(float(p_one), 5),
        "p_value_deflated": round(float(1 - (1 - p_one) ** n_trials), 5),
        "significatif_5pct": bool(1 - (1 - p_one) ** n_trials < 0.05),
    }


def monte_carlo(R: pd.Series, n_sims: int = 3000, risk: float = 0.005,
                seed: int = 0) -> dict:
    """Reechantillonnage des trades : a quoi ressemble le pire cas ?

    NB : une simple permutation laisse le capital final inchange (le produit
    est commutatif) — elle ne renseigne que sur le drawdown. On tire donc AVEC
    remise pour obtenir une vraie distribution du resultat final.
    """
    rng = np.random.default_rng(seed)
    r = R.to_numpy()
    dds, finals = np.empty(n_sims), np.empty(n_sims)
    for s in range(n_sims):
        path = np.cumprod(1 + risk * rng.choice(r, size=len(r), replace=True))
        dds[s] = (path / np.maximum.accumulate(path) - 1).min()
        finals[s] = path[-1] - 1
    return {
        "dd_median_%": round(float(np.median(dds)) * 100, 2),
        "dd_p95_%": round(float(np.percentile(dds, 5)) * 100, 2),
        "final_p05_%": round(float(np.percentile(finals, 5)) * 100, 2),
        "final_median_%": round(float(np.median(finals)) * 100, 2),
        "prob_perte": round(float((finals < 0).mean()), 3),
    }
