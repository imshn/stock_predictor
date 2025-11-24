# quant_grade.py
"""
Quant grading script for BLS dashboard models.
Usage:
    source ~/rl_env/bin/activate
    python quant_grade.py --rl models/rl_eval_equity.csv --trades models/rl_eval_trades.csv --xgb models/xgb_eval_equity.csv --ensemble models/ensemble_equity.csv
If equity CSVs are missing, supply --df path and --signal_col to recompute equity.
"""

import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
plt.rcParams["figure.figsize"] = (10,5)

# -------------------------
# Metrics helpers
# -------------------------
def cagr_from_equity(equity_series):
    if len(equity_series) < 2:
        return 0.0
    days = (equity_series.index[-1] - equity_series.index[0]).days
    years = max(days / 365.25, 1/252)
    start, end = equity_series.iloc[0], equity_series.iloc[-1]
    return (end / start) ** (1/years) - 1

def annualized_vol(returns_series):
    return returns_series.std() * np.sqrt(252)

def sharpe(returns_series, rf=0.0):
    ann_ret = returns_series.mean() * 252
    ann_vol = annualized_vol(returns_series)
    if ann_vol == 0:
        return 0.0
    return (ann_ret - rf) / ann_vol

def sortino(returns_series, rf=0.0):
    downside = returns_series[returns_series < 0]
    if len(downside) == 0:
        return np.inf
    downside_vol = downside.std() * np.sqrt(252)
    ann_ret = returns_series.mean() * 252
    return (ann_ret - rf) / downside_vol if downside_vol>0 else np.inf

def max_drawdown(equity_series):
    roll_max = equity_series.cummax()
    dd = equity_series / roll_max - 1.0
    return float(dd.min())

def calmar(equity_series):
    mdd = abs(max_drawdown(equity_series))
    c = cagr_from_equity(equity_series)
    return c / mdd if mdd > 0 else np.nan

def winrate_and_expectancy_from_trades(trades_df):
    # trades_df must contain columns: price, action, position, step (in chronological order)
    # We'll compute P&L per round-trip (simple approach: assume position toggles between -1/0/1)
    if trades_df is None or trades_df.empty:
        return 0.0, 0.0
    trades = trades_df.copy().reset_index(drop=True)
    # collapse consecutive same-side trades; compute PnL for each trade opening->closing on sign change
    rounds = []
    open_trade = None
    for _, r in trades.iterrows():
        if open_trade is None and r['position'] != 0:
            open_trade = r
        elif open_trade is not None and r['position'] == 0:
            pnl = (r['price'] - open_trade['price']) * open_trade['position']  # sign accounted
            rounds.append(pnl)
            open_trade = None
    if not rounds:
        # fallback: pair sequential buy->sell
        for i in range(0, len(trades)-1, 2):
            p0 = trades.loc[i,'price']
            p1 = trades.loc[i+1,'price']
            pos = trades.loc[i,'position'] if 'position' in trades.columns else 1
            rounds.append((p1 - p0) * pos)
    rounds = np.array(rounds)
    wins = rounds[rounds > 0]
    winrate = len(wins) / len(rounds) if len(rounds)>0 else 0.0
    expectancy = rounds.mean() if len(rounds)>0 else 0.0
    return float(winrate), float(expectancy)

def turnover_from_trades(trades_df, equity_start):
    if trades_df is None or trades_df.empty:
        return 0.0
    notional = (trades_df['price'] * np.abs(trades_df.get('position',1))).sum()
    return float(notional / equity_start)

# composite scoring function
def composite_score(metrics, weights=None):
    # metrics: dict with numeric metrics
    # normalize each metric to a 0-100 scale using realistic targets
    # We'll map Sharpe(>2 excellent), CAGR(>0.3), MDD(<0.2), Sortino(>2), winrate(>0.55), expectancy scale
    s = 0.0
    w = weights or {
        'sharpe': 0.30,
        'cagr': 0.20,
        'mdd': 0.15,
        'sortino': 0.10,
        'winrate': 0.10,
        'turnover': 0.05,
        'expectancy': 0.10
    }
    # helper normalizers
    def norm_sharpe(x): return min(max((x/2.0)*100, 0), 100)  # 2 => 100
    def norm_cagr(x): return min(max((x/0.3)*100, 0), 100)    # 30% => 100
    def norm_mdd(x): return min(max((1 - (x/0.4))*100, 0), 100)  # smaller mdd better, 40% worst =>0
    def norm_sortino(x): return min(max((x/2.0)*100,0),100)
    def norm_win(x): return min(max(((x-0.3)/0.4)*100,0),100)  # 30%->0,70%->100
    def norm_turn(x): return min(max((1 - min(x/5.0,1))*100,0),100) # turnover low better
    def norm_expect(x): return min(max((x/50.0)*100,0),100) # scale depends on price units; user can adjust

    s += w['sharpe'] * norm_sharpe(metrics.get('sharpe',0))
    s += w['cagr'] * norm_cagr(metrics.get('cagr',0))
    s += w['mdd'] * norm_mdd(abs(metrics.get('max_drawdown',0)))
    s += w['sortino'] * norm_sortino(metrics.get('sortino',0))
    s += w['winrate'] * norm_win(metrics.get('win_rate',0))
    s += w['turnover'] * norm_turn(metrics.get('turnover',0))
    s += w['expectancy'] * norm_expect(metrics.get('expectancy',0))
    return s

# -------------------------
# IO & plotting
# -------------------------
def load_equity_csv(path):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    # try to detect 'portfolio' column or 'equity'
    if 'portfolio' in df.columns:
        s = df['portfolio']
    elif 'equity' in df.columns:
        s = df['equity']
    else:
        # use first numeric column
        num_cols = df.select_dtypes(float).columns.tolist()
        if num_cols:
            s = df[num_cols[0]]
        else:
            raise ValueError("Couldn't find equity column in " + path)
    s.index = pd.to_datetime(s.index)
    return s

def plot_equities(equities: dict, out_png=None):
    plt.clf()
    for name, ser in equities.items():
        plt.plot(ser.index, ser / ser.iloc[0], label=name)
    plt.legend()
    plt.title("Normalized Equity Curves")
    if out_png:
        plt.savefig(out_png, bbox_inches='tight', dpi=150)
    else:
        plt.show()


# -------------------------
# Main CLI
# -------------------------
def main(args):
    # load RL equity
    results = {}
    if args.rl:
        rl_eq = load_equity_csv(args.rl)
        rl_returns = rl_eq.pct_change().fillna(0)
        results['rl'] = {'equity': rl_eq, 'returns': rl_returns}
    else:
        rl_eq = None

    # load xgb
    if args.xgb and os.path.exists(args.xgb):
        xgb_eq = load_equity_csv(args.xgb)
        xgb_returns = xgb_eq.pct_change().fillna(0)
        results['xgb'] = {'equity': xgb_eq, 'returns': xgb_returns}
    else:
        xgb_eq = None

    # load ensemble
    if args.ensemble and os.path.exists(args.ensemble):
        ens_eq = load_equity_csv(args.ensemble)
        ens_returns = ens_eq.pct_change().fillna(0)
        results['ensemble'] = {'equity': ens_eq, 'returns': ens_returns}
    else:
        ens_eq = None

    # compute metrics per model
    report = {}
    for key, d in results.items():
        eq = d['equity']
        rets = d['returns']
        m = {}
        m['cagr'] = cagr_from_equity(eq)
        m['annual_vol'] = annualized_vol(rets)
        m['sharpe'] = sharpe(rets)
        m['sortino'] = sortino(rets)
        m['max_drawdown'] = max_drawdown(eq)
        m['calmar'] = calmar(eq)
        # trades file optional
        tradesfile = args.trades if args.trades and os.path.exists(args.trades) else None
        if tradesfile and key == 'rl':  # only eval trades for RL if provided
            trades_df = pd.read_csv(tradesfile)
            winr, expct = winrate_and_expectancy_from_trades(trades_df)
            m['win_rate'] = winr
            m['expectancy'] = expct
            m['turnover'] = turnover_from_trades(trades_df, eq.iloc[0])
        else:
            m['win_rate'] = np.nan
            m['expectancy'] = np.nan
            m['turnover'] = 0.0
        report[key] = m

    # compute composite scores
    scores = {}
    for key, m in report.items():
        s = composite_score(m)
        scores[key] = s
        m['composite_score'] = s

    # Rank and grade
    grade_map = lambda s: ("A" if s>=85 else "B" if s>=70 else "C" if s>=55 else "D" if s>=40 else "F")
    final = []
    for k,m in report.items():
        final.append({
            'model': k,
            'cagr': m['cagr'],
            'sharpe': m['sharpe'],
            'sortino': m['sortino'],
            'max_dd': m['max_drawdown'],
            'win_rate': m.get('win_rate', np.nan),
            'expectancy': m.get('expectancy', np.nan),
            'turnover': m.get('turnover', 0.0),
            'score': m['composite_score'],
            'grade': grade_map(m['composite_score'])
        })

    df_report = pd.DataFrame(final).sort_values('score', ascending=False)
    print(df_report.to_string(index=False))

    # Save report CSV
    out = Path(args.out or "quant_report.csv")
    df_report.to_csv(out, index=False)
    print("Saved report to", out)

    # Plot curves
    equities = {k: v['equity'] for k,v in results.items()}
    plot_png = args.plot or "equity_compare.png"
    plot_equities(equities, out_png=plot_png)
    print("Saved plot to", plot_png)

    # Save detailed metrics JSON
    with open(args.json_out or "quant_metrics.json", "w") as f:
        json.dump(report, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.float64, np.float32)) else x)
    print("Saved detailed metrics to quant_metrics.json")

    return df_report

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rl", help="RL equity CSV path (index must be date-like)", default="models/rl_eval_equity.csv")
    p.add_argument("--trades", help="RL trades CSV (optional)", default="models/rl_eval_trades.csv")
    p.add_argument("--xgb", help="XGB equity CSV", default="models/xgb_eval_equity.csv")
    p.add_argument("--ensemble", help="Ensemble equity CSV", default="models/ensemble_equity.csv")
    p.add_argument("--out", help="Report CSV output", default="quant_report.csv")
    p.add_argument("--plot", help="Equity compare PNG", default="equity_compare.png")
    p.add_argument("--json_out", help="Detailed metrics JSON", default="quant_metrics.json")
    args = p.parse_args()
    main(args)
