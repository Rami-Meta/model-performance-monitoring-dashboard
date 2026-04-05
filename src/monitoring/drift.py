from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class DriftResult:
    feature: str
    reference_mean: float
    current_mean: float
    relative_shift: float
    is_drifted: bool


class MeanShiftDriftDetector:
    def __init__(self, threshold: float = 0.10) -> None:
        self.threshold = threshold

    def detect(self, reference_df: pd.DataFrame, current_df: pd.DataFrame, numeric_features: list[str]) -> list[DriftResult]:
        results: list[DriftResult] = []
        for feature in numeric_features:
            ref_mean = float(reference_df[feature].mean())
            cur_mean = float(current_df[feature].mean())
            denominator = abs(ref_mean) if ref_mean != 0 else 1.0
            relative_shift = abs(cur_mean - ref_mean) / denominator
            results.append(
                DriftResult(
                    feature=feature,
                    reference_mean=ref_mean,
                    current_mean=cur_mean,
                    relative_shift=relative_shift,
                    is_drifted=relative_shift >= self.threshold,
                )
            )
        return results
