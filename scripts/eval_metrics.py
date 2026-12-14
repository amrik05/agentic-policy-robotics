"""Latency summaries for synchronized policy calls."""

from math import ceil
from statistics import median


def prediction_metrics(durations_ms):
    steady = sorted(durations_ms[1:])
    return {
        "prediction_count": len(durations_ms),
        "first_prediction_ms": durations_ms[0] if durations_ms else None,
        "median_prediction_ms_after_first": median(steady) if steady else None,
        "p95_prediction_ms_after_first": steady[ceil(0.95 * len(steady)) - 1] if steady else None,
    }
