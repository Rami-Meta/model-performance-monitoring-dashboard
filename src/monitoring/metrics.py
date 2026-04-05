from __future__ import annotations

from abc import ABC, abstractmethod

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


class Metric(ABC):
    name = "metric"

    @abstractmethod
    def compute(self, y_true, y_pred) -> float:
        raise NotImplementedError


class AccuracyMetric(Metric):
    name = "accuracy"

    def compute(self, y_true, y_pred) -> float:
        return float(accuracy_score(y_true, y_pred))


class PrecisionMetric(Metric):
    name = "precision"

    def compute(self, y_true, y_pred) -> float:
        return float(precision_score(y_true, y_pred, zero_division=0))


class RecallMetric(Metric):
    name = "recall"

    def compute(self, y_true, y_pred) -> float:
        return float(recall_score(y_true, y_pred, zero_division=0))


class F1Metric(Metric):
    name = "f1"

    def compute(self, y_true, y_pred) -> float:
        return float(f1_score(y_true, y_pred, zero_division=0))
