from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .drift import MeanShiftDriftDetector
from .metrics import Metric


@dataclass
class MonitoringRun:
    run_date: str
    metrics: dict
    drift_results: list


class ModelMonitor:
    def __init__(self, metrics: Iterable[Metric], drift_detector: MeanShiftDriftDetector | None = None) -> None:
        self.metrics = list(metrics)
        self.drift_detector = drift_detector or MeanShiftDriftDetector()

    def evaluate_run(
        self,
        run_date: str,
        y_true,
        y_pred,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        numeric_features: list[str],
    ) -> MonitoringRun:
        metric_values = {metric.name: metric.compute(y_true, y_pred) for metric in self.metrics}
        drift_results = self.drift_detector.detect(reference_df, current_df, numeric_features)
        return MonitoringRun(run_date=run_date, metrics=metric_values, drift_results=drift_results)

    @staticmethod
    def append_run_to_csv(run: MonitoringRun, csv_path: str | Path) -> None:
        path = Path(csv_path)
        drifted_feature_count = sum(1 for item in run.drift_results if item.is_drifted)
        row = {"run_date": run.run_date, **run.metrics, "drifted_feature_count": drifted_feature_count}
        df = pd.DataFrame([row])
        if path.exists():
            df.to_csv(path, mode="a", header=False, index=False)
        else:
            df.to_csv(path, index=False)

    @staticmethod
    def load_runs(csv_path: str | Path) -> pd.DataFrame:
        return pd.read_csv(csv_path, parse_dates=["run_date"])

    @staticmethod
    def add_rolling_metrics(df: pd.DataFrame, metric_columns: list[str], window: int = 3) -> pd.DataFrame:
        enriched = df.sort_values("run_date").copy()
        for column in metric_columns:
            enriched[f"{column}_rolling_{window}"] = enriched[column].rolling(window=window, min_periods=1).mean()
        return enriched
