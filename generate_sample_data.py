from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring.metrics import AccuracyMetric, F1Metric, PrecisionMetric, RecallMetric
from src.monitoring.monitor import ModelMonitor

rng = np.random.default_rng(42)
output_path = Path("data/monitoring_runs.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
if output_path.exists():
    output_path.unlink()

metrics = [AccuracyMetric(), PrecisionMetric(), RecallMetric(), F1Metric()]
monitor = ModelMonitor(metrics)

reference_df = pd.DataFrame(
    {
        "feature_a": rng.normal(50, 10, 500),
        "feature_b": rng.normal(100, 20, 500),
    }
)

for day_offset in range(1, 11):
    run_date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=day_offset * 7)
    y_true = rng.integers(0, 2, 500)

    error_rate = min(0.08 + day_offset * 0.01, 0.20)
    flip_mask = rng.random(500) < error_rate
    y_pred = y_true.copy()
    y_pred[flip_mask] = 1 - y_pred[flip_mask]

    current_df = pd.DataFrame(
        {
            "feature_a": rng.normal(50 + day_offset * 1.2, 10, 500),
            "feature_b": rng.normal(100 + day_offset * 2.5, 20, 500),
        }
    )

    run = monitor.evaluate_run(
        run_date=str(run_date.date()),
        y_true=y_true,
        y_pred=y_pred,
        reference_df=reference_df,
        current_df=current_df,
        numeric_features=["feature_a", "feature_b"],
    )
    monitor.append_run_to_csv(run, output_path)

print(f"Sample monitoring data written to {output_path}")
