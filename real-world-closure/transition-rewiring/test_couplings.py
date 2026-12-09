import unittest

import numpy as np

from audit_couplings import competitor, couple, marginal, metrics


class CouplingTests(unittest.TestCase):
    def test_frozen_margins_and_monotone_joint_information(self):
        rng = np.random.default_rng(812)
        table = rng.uniform(.01, 1, size=(4, 4, 4, 4))
        table /= table.sum()
        for reverse in [False, True]:
            neutral, linked = couple(table, reverse)
            previous = -1
            for q in np.linspace(0, 1, 11):
                t = (1-q)*neutral + q*linked
                self.assertGreaterEqual(t.min(), 0)
                self.assertAlmostEqual(t.sum(), 1)
                for axes in [(0,1,3), (0,2,3), (0,1), (2,3), (0,2), (1,3), (0,3)]:
                    np.testing.assert_allclose(marginal(t, axes), marginal(table, axes), atol=1e-14)
                m = metrics(t)
                self.assertGreaterEqual(m['joint_predictive_mi'] + 1e-12, previous)
                previous = m['joint_predictive_mi']
                self.assertAlmostEqual(m['joint_predictive_mi'] - metrics(neutral)['joint_predictive_mi'],
                    m['weather_to_pollution_given_current_pollution_and_future_weather'])
                self.assertAlmostEqual(m['pollution_to_weather_given_current_weather'],
                    metrics(table)['pollution_to_weather_given_current_weather'])

    def test_zero_strata_and_exact_one_bit_cross_feature_link(self):
        table = np.zeros((2,2,2,2))
        table[0,:,:,0] = .25
        neutral, linked = couple(table)
        self.assertAlmostEqual(metrics(neutral)['joint_predictive_mi'], 0)
        self.assertAlmostEqual(metrics(linked)['joint_predictive_mi'], 1)
        self.assertAlmostEqual(metrics(neutral)['weather_self_mi'], 0)
        self.assertAlmostEqual(metrics(linked)['weather_self_mi'], 0)

    def test_degenerate_no_room_has_no_manipulation(self):
        table = np.zeros((4,4,4,4))
        table[0,0,1,0] = 1
        neutral, linked = couple(table)
        np.testing.assert_array_equal(neutral, linked)
        self.assertAlmostEqual(metrics(neutral)['joint_predictive_mi'], 0)


if __name__ == '__main__':
    unittest.main()
