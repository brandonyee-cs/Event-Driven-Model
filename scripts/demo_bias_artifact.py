"""Run the original RVR pipeline on i.i.d. noise (no event effect).
With optimistic_bias=0.01 it reports large post-event "amplification";
with optimistic_bias=0 it reports none. Usage: python scripts/demo_bias_artifact.py"""
import sys, os, numpy as np, polars as pl
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_c = pl.count
pl.count = lambda *a, **k: pl.len() if not a else _c(*a, **k)
from src.event_processor import EventAnalysis, EventFeatureEngineer
rng = np.random.default_rng(1)
n, days = 300, np.arange(-60, 61)
# Pure i.i.d. noise: zero mean, constant volatility, no event effect at all.
df = pl.DataFrame({"event_id": np.repeat([f"E{i}" for i in range(n)], len(days)),
                   "days_to_event": np.tile(days, n).astype(np.int32),
                   "ret": rng.normal(0.0, 0.02, n*len(days))})
a = EventAnalysis(None, EventFeatureEngineer()); a.data = df
out = "results/demo_bias_artifact"
os.makedirs(out, exist_ok=True)
for bias in [0.01, 0.0]:
    a.analyze_rvr_with_optimistic_bias(results_dir=out, file_prefix=f"b{bias}", return_col="ret",
        analysis_window=(-15,15), garch_type="gjr", k1=1.5, k2=2.0, delta_t1=5., delta_t2=3., delta_t3=10., delta=5,
        optimistic_bias=bias, risk_free_rate=0.0)
    print(f"\n### original pipeline on PURE NOISE, optimistic_bias={bias}")
    print(pl.read_csv(f"{out}/b{bias}_rvr_bias_phase_stats.csv").select(["phase","avg_rvr","median_rvr","avg_expected_return"]))
