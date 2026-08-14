from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant.features import (
    HORIZON_DAYS,
    LOOKBACK_DAYS,
    build_prediction_features,
    build_prediction_sequence,
    build_sample,
    sequence_feature_names,
)


def _bars(days: int, start: float, drift: float) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=days)
    close = start * np.cumprod(np.full(days, 1.0 + drift))
    return pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": np.linspace(1_000_000, 1_500_000, days),
        },
        index=index,
    )


class FeatureTests(unittest.TestCase):
    def test_prediction_feature_length_matches_sample_feature_length(self):
        days = LOOKBACK_DAYS + HORIZON_DAYS + 10
        stock = _bars(days, 100.0, 0.001)
        qqq = _bars(days, 300.0, 0.0005)

        sample = build_sample("TEST", stock, qqq, end_position=LOOKBACK_DAYS)
        prediction = build_prediction_features(stock.tail(LOOKBACK_DAYS), qqq.tail(LOOKBACK_DAYS))

        self.assertEqual(sample.x.shape, prediction.shape)
        self.assertTrue(np.isfinite(sample.x).all())
        self.assertTrue(np.isfinite(sample.y))

    def test_prediction_sequence_shape_matches_sample_sequence_shape(self):
        days = LOOKBACK_DAYS + HORIZON_DAYS + 10
        stock = _bars(days, 100.0, 0.001)
        qqq = _bars(days, 300.0, 0.0005)

        sample = build_sample("TEST", stock, qqq, end_position=LOOKBACK_DAYS)
        prediction = build_prediction_sequence(stock.tail(LOOKBACK_DAYS), qqq.tail(LOOKBACK_DAYS))

        self.assertEqual(sample.sequence.shape, prediction.shape)
        self.assertEqual(sample.sequence.shape, (LOOKBACK_DAYS, len(sequence_feature_names())))
        self.assertTrue(np.isfinite(sample.sequence).all())


if __name__ == "__main__":
    unittest.main()
