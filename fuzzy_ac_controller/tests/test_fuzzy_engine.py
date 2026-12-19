import unittest

import numpy as np

from fuzzy_engine import FuzzyACController, MembershipFunction, run_experiments


class MembershipFunctionTests(unittest.TestCase):
    def test_triangle_peak_and_edges(self):
        mf = MembershipFunction("test", "triangle", (0, 5, 10))
        self.assertEqual(mf.evaluate(5), 1.0)
        self.assertEqual(mf.evaluate(0), 0.0)
        self.assertEqual(mf.evaluate(10), 0.0)
        self.assertAlmostEqual(mf.evaluate(2.5), 0.5)

    def test_trapezoid_core_and_slopes(self):
        mf = MembershipFunction("test", "trapezoid", (0, 2, 4, 6))
        self.assertEqual(mf.evaluate(3), 1.0)
        self.assertAlmostEqual(mf.evaluate(1), 0.5)
        self.assertAlmostEqual(mf.evaluate(5), 0.5)

    def test_degenerate_trapezoid_covers_boundary(self):
        mf = MembershipFunction("test", "trapezoid", (0, 0, 2, 4))
        self.assertEqual(mf.evaluate(0), 1.0)


class FuzzyControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = FuzzyACController()

    def test_rule_count_is_25(self):
        self.assertEqual(len(self.controller.rules), 25)

    def test_output_is_bounded_for_experiment_set(self):
        for row in run_experiments(self.controller):
            self.assertGreaterEqual(row["power"], 0.0)
            self.assertLessEqual(row["power"], 100.0)

    def test_hot_and_humid_requires_strong_cooling(self):
        result = self.controller.evaluate(35, 90)
        self.assertGreater(result.cooling_power, 80.0)

    def test_cold_room_does_not_request_cooling(self):
        result = self.controller.evaluate(16, 20)
        self.assertLess(result.cooling_power, 20.0)

    def test_temperature_trend_is_monotonic_for_fixed_humidity(self):
        values = [self.controller.evaluate(t, 60).cooling_power for t in np.linspace(16, 35, 30)]
        self.assertTrue(all(a <= b + 0.05 for a, b in zip(values, values[1:])))

    def test_humidity_does_not_reduce_cooling_at_warm_temperature(self):
        values = [self.controller.evaluate(30, h).cooling_power for h in np.linspace(20, 90, 30)]
        self.assertTrue(all(a <= b + 0.05 for a, b in zip(values, values[1:])))

    def test_invalid_values_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.controller.evaluate(15, 50)
        with self.assertRaises(ValueError):
            self.controller.evaluate(25, 91)

    def test_memberships_are_in_unit_interval(self):
        result = self.controller.evaluate(27.5, 73)
        all_values = list(result.temperature_memberships.values()) + list(result.humidity_memberships.values())
        self.assertTrue(all(0.0 <= value <= 1.0 for value in all_values))

    def test_firing_and_aggregated_output_exist(self):
        result = self.controller.evaluate(31, 78)
        self.assertGreater(len(result.fired_rules), 0)
        self.assertTrue(np.any(result.aggregated_output > 0))
        self.assertGreater(result.cooling_power, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
