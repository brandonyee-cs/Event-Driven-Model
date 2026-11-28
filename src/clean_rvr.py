"""
Clean re-test of the post-event risk-adjusted return hypothesis.

The original pipeline (EventAnalysis.analyze_rvr_with_optimistic_bias) builds
the RVR numerator as a per-event constant plus an `optimistic_bias` of 1% per
day that is switched on only around days 0..5 (smooth_bias_transition), and it
adds random noise to both the bias and the volatility path. The reported
pre/rising/decay gap is therefore set by that bias term, not by the data. This
module measures the same quantities from realized returns only:

  * no injected bias and no random noise
  * trading-day event time, not calendar days
  * ex-ante variance estimated strictly before the event window (no look-ahead)
  * market-adjusted returns when a market return column is supplied
  * one observation per event per phase, with inference clustered by
    announcement date (events on the same day are not independent)
  * a calendar-time portfolio test (CAPM alpha, Newey-West t-stat), which is
    the test a referee will ask for before believing any "risk-adjusted" claim

Input: a long panel with one row per (event, trading date) and columns
    event_id, date, event_date, ret, [mkt_ret]
Returns are decimals. The window must reach far enough back to cover the
estimation window (default trading days -250..-30), so load the data with
WINDOW_DAYS of roughly 400 calendar days before the event.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class Config:
    est_window: Tuple[int, int] = (-250, -30)
    min_est_obs: int = 60
    phases: Dict[str, Tuple[int, int]] = field(default_factory=lambda: {
        "pre_event": (-15, -1),
        "post_rising": (0, 5),
        "post_decay": (6, 15),
    })
    min_phase_obs: int = 3
    winsor: Optional[Tuple[float, float]] = (0.005, 0.995)
    cluster_col: str = "event_date"
    nw_lags: int = 5


def add_trading_day_index(df: pd.DataFrame) -> pd.DataFrame:
    """Event time in trading days. Day 0 is the first trading date on or after
    the announcement date (announcements on weekends/holidays roll forward)."""
    df = df.sort_values(["event_id", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["event_date"] = pd.to_datetime(df["event_date"])
    pos = df.groupby("event_id").cumcount()
    on_or_after = df["date"] >= df["event_date"]
    first_pos = (
        pos.where(on_or_after).groupby(df["event_id"]).transform("min")
    )
    df["tday"] = pos - first_pos
    return df.dropna(subset=["tday"]).astype({"tday": int})


def event_phase_table(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per event: ex-ante variance and per-phase mean / variance of
    (abnormal) returns."""
    has_mkt = "mkt_ret" in df.columns
    df = df.copy()
    df["ar"] = df["ret"] - df["mkt_ret"] if has_mkt else df["ret"]
    if cfg.winsor is not None:
        lo, hi = df["ar"].quantile(list(cfg.winsor))
        df["ar"] = df["ar"].clip(lo, hi)

    lo, hi = cfg.est_window
    est = df[(df.tday >= lo) & (df.tday <= hi)].groupby("event_id")["ar"]
    out = pd.DataFrame({"est_var": est.var(), "est_n": est.count()})
    out = out[out.est_n >= cfg.min_est_obs]

    for name, (a, b) in cfg.phases.items():
        g = df[(df.tday >= a) & (df.tday <= b)].groupby("event_id")["ar"]
        out[f"{name}_mean"] = g.mean()
        out[f"{name}_var"] = g.var()
        out[f"{name}_n"] = g.count()
        ok = out[f"{name}_n"] >= cfg.min_phase_obs
        out.loc[~ok, [f"{name}_mean", f"{name}_var"]] = np.nan
        # RVR with ex-ante (pre-window) variance: the paper's definition
        # without the injected bias term.
        out[f"{name}_rvr_exante"] = out[f"{name}_mean"] / out["est_var"]
        # RVR with variance realized in the same phase.
        out[f"{name}_rvr_realized"] = out[f"{name}_mean"] / out[f"{name}_var"]

    meta = df.groupby("event_id")[["event_date"]].first()
    return out.join(meta, how="left")


def clustered_mean(x: pd.Series, groups: pd.Series) -> Dict[str, float]:
    m = x.notna() & groups.notna()
    x, groups = x[m], groups[m]
    if len(x) < 10:
        return {"mean": np.nan, "se": np.nan, "t": np.nan, "n": len(x)}
    res = sm.OLS(x.values, np.ones(len(x))).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]}
    )
    return {"mean": res.params[0], "se": res.bse[0], "t": res.tvalues[0],
            "n": int(len(x)), "n_clusters": int(groups.nunique())}


def phase_summary(ev: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    groups = ev[cfg.cluster_col]
    for name in cfg.phases:
        mean_ar = ev[f"{name}_mean"]
        rows.append({
            "phase": name,
            "mean_ar_bp": 1e4 * mean_ar.mean(),
            "mean_ar_t_clustered": clustered_mean(mean_ar, groups)["t"],
            "mean_var_x1e4": 1e4 * ev[f"{name}_var"].mean(),
            # Ratio of means: robust to near-zero denominators that dominate
            # a mean of ratios.
            "rvr_ratio_of_means_exante": mean_ar.mean() / ev["est_var"].mean(),
            "rvr_ratio_of_means_realized": mean_ar.mean() / ev[f"{name}_var"].mean(),
            "rvr_exante_mean": ev[f"{name}_rvr_exante"].mean(),
            "rvr_exante_median": ev[f"{name}_rvr_exante"].median(),
            "rvr_realized_median": ev[f"{name}_rvr_realized"].median(),
            "n_events": int(mean_ar.notna().sum()),
        })
    return pd.DataFrame(rows)


def phase_differences(ev: pd.DataFrame, cfg: Config,
                      base: str = "pre_event") -> pd.DataFrame:
    rows = []
    groups = ev[cfg.cluster_col]
    for name in cfg.phases:
        if name == base:
            continue
        for metric in ["mean", "rvr_exante", "rvr_realized"]:
            d = ev[f"{name}_{metric}"] - ev[f"{base}_{metric}"]
            # Trim the per-event difference for ratio metrics: a handful of
            # near-zero variances otherwise decide the result.
            if metric == "mean":
                d, label = 1e4 * d, "mean_ar_bp"
            else:
                q1, q99 = d.quantile([0.01, 0.99])
                d, label = d.clip(q1, q99), metric
            r = clustered_mean(d, groups)
            rows.append({"contrast": f"{name} - {base}", "metric": label, **r})
    return pd.DataFrame(rows)


def calendar_time_portfolio(df: pd.DataFrame, cfg: Config,
                            phase: str = "post_rising") -> Optional[pd.DataFrame]:
    """Equal-weighted portfolio of all stocks currently in `phase`, rebalanced
    daily. Regress the excess-of-market return on the market (CAPM) with
    Newey-West standard errors. Needs mkt_ret."""
    if "mkt_ret" not in df.columns:
        return None
    a, b = cfg.phases[phase]
    held = df[(df.tday >= a) & (df.tday <= b)]
    port = held.groupby("date").agg(port_ret=("ret", "mean"),
                                    n_stocks=("ret", "size"),
                                    mkt_ret=("mkt_ret", "first"))
    port = port[port.n_stocks >= 5]
    if len(port) < 60:
        return None
    X = sm.add_constant(port["mkt_ret"])
    res = sm.OLS(port["port_ret"], X).fit(cov_type="HAC",
                                          cov_kwds={"maxlags": cfg.nw_lags})
    ann_sharpe = np.sqrt(252) * port["port_ret"].mean() / port["port_ret"].std()
    mkt_sharpe = np.sqrt(252) * port["mkt_ret"].mean() / port["mkt_ret"].std()
    return pd.DataFrame([{
        "phase": phase,
        "alpha_daily_bp": 1e4 * res.params["const"],
        "alpha_t_nw": res.tvalues["const"],
        "beta": res.params["mkt_ret"],
        "ann_sharpe_portfolio": ann_sharpe,
        "ann_sharpe_market_same_days": mkt_sharpe,
        "n_days": len(port),
        "avg_stocks_held": port["n_stocks"].mean(),
    }])


def run(df: pd.DataFrame, results_dir: str, prefix: str,
        cfg: Optional[Config] = None) -> Dict[str, pd.DataFrame]:
    cfg = cfg or Config()
    os.makedirs(results_dir, exist_ok=True)
    df = add_trading_day_index(df)
    ev = event_phase_table(df, cfg)
    out = {
        "phase_summary": phase_summary(ev, cfg),
        "phase_differences": phase_differences(ev, cfg),
    }
    ct = [calendar_time_portfolio(df, cfg, p) for p in cfg.phases]
    ct = [c for c in ct if c is not None]
    if ct:
        out["calendar_time"] = pd.concat(ct, ignore_index=True)
    for k, v in out.items():
        v.to_csv(os.path.join(results_dir, f"{prefix}_clean_{k}.csv"), index=False)
    ev.to_csv(os.path.join(results_dir, f"{prefix}_clean_event_level.csv"))
    return out


def from_event_analysis(polars_df, mkt_ret: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Adapt EventAnalysis.data (polars) to this module's input format.
    `mkt_ret`: optional DataFrame with columns date, mkt_ret (e.g. CRSP DSI
    vwretd)."""
    pdf = polars_df.select(["event_id", "date", "Event Date", "ret"]).to_pandas()
    pdf = pdf.rename(columns={"Event Date": "event_date"})
    pdf["ret"] = pd.to_numeric(pdf["ret"], errors="coerce")
    pdf = pdf.dropna(subset=["ret"])
    if mkt_ret is not None:
        m = mkt_ret.copy()
        m["date"] = pd.to_datetime(m["date"])
        pdf["date"] = pd.to_datetime(pdf["date"])
        pdf = pdf.merge(m[["date", "mkt_ret"]], on="date", how="left")
    return pdf


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("panel", help="parquet/csv with event_id,date,event_date,ret[,mkt_ret]")
    p.add_argument("--out", default="results/clean")
    p.add_argument("--prefix", default="event")
    a = p.parse_args()
    df = pd.read_parquet(a.panel) if a.panel.endswith(".parquet") else pd.read_csv(a.panel)
    res = run(df, a.out, a.prefix)
    for k, v in res.items():
        print(f"\n== {k} ==\n{v.to_string(index=False)}")


if __name__ == "__main__":
    main()
