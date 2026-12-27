import unittest

import numpy as np

from app import _fit_temperature_scale


class TemperatureCalibrationTests(unittest.TestCase):
    def test_temperature_reduces_nll_for_overconfident_predictions(self):
        logits = np.array([4.0] * 10 + [-4.0] * 10)
        labels = np.array([1.0] * 8 + [0.0] * 2 + [0.0] * 8 + [1.0] * 2)

        temperature = _fit_temperature_scale(logits, labels)
        scaled = logits / temperature
        nll = np.mean(np.logaddexp(0.0, scaled) - labels * scaled)
        raw_nll = np.mean(np.logaddexp(0.0, logits) - labels * logits)

        self.assertGreater(temperature, 1.0)
        self.assertLess(nll, raw_nll)

    def test_temperature_requires_ten_aligned_binary_samples(self):
        with self.assertRaises(ValueError):
            _fit_temperature_scale(np.array([0.0] * 9), np.array([0.0] * 9))
        with self.assertRaises(ValueError):
            _fit_temperature_scale(np.array([0.0] * 10), np.array([0.5] * 10))
        with self.assertRaises(ValueError):
            _fit_temperature_scale(np.array([0.0] * 10), np.array([1.0] * 10))


if __name__ == "__main__":
    unittest.main()
