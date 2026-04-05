from src.monitoring.metrics import AccuracyMetric


def test_accuracy_metric():
    metric = AccuracyMetric()
    score = metric.compute([1, 0, 1, 1], [1, 0, 0, 1])
    assert score == 0.75
