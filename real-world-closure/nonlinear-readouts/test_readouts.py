"""Checks for nonlinear decoding, selection isolation and supervised gradients."""
import unittest

import numpy as np
import torch

from run_readouts import Forecaster, block_interval, predict, select_model


class ReaderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_nonlinear_decoder_recovers_information_missed_by_linear_reader(self):
        rng = np.random.default_rng(601)
        x = {k: rng.uniform(-2, 2, size=(n, 1)).astype('float32')
             for k, n in [('train', 2000), ('val', 500), ('test', 500)]}
        y = {k: 30 + 20 * a[:, 0]**2 for k, a in x.items()}
        model, _, _ = select_model(x, y, 0, steps=500, interval=100, rates=(.001,), decays=(0.,))
        error = np.mean((predict(model, x['test']) - y['test'])**2)
        linear = np.linalg.lstsq(np.c_[x['train'], np.ones(len(x['train']))], y['train'], rcond=None)[0]
        linear_error = np.mean((np.c_[x['test'], np.ones(len(x['test']))] @ linear - y['test'])**2)
        self.assertLess(error, .05 * linear_error)

    def test_selection_and_weights_ignore_test_inputs_and_labels(self):
        rng = np.random.default_rng(10)
        x = {k: rng.normal(size=(100, 2)) for k in ['train', 'val', 'test']}
        y = {k: a[:, 0]**2 for k, a in x.items()}
        a, selected_a, _ = select_model(x, y, 1, steps=4, interval=2)
        x['test'] *= 1000
        y['test'][:] = -9999
        b, selected_b, _ = select_model(x, y, 1, steps=4, interval=2)
        self.assertEqual(selected_a, selected_b)
        for key in a.state_dict():
            torch.testing.assert_close(a.state_dict()[key], b.state_dict()[key], rtol=0, atol=0)

    def test_train_only_affines_and_supervised_encoder_gradient(self):
        encoder = torch.nn.Linear(3, 2)
        model = Forecaster(2, np.zeros(2), np.ones(2), 100, 20, 0, encoder)
        x = torch.randn(20, 3)
        model.physical(x).square().mean().backward()
        self.assertGreater(float(encoder.weight.grad.abs().sum()), 0)
        self.assertIsNone(model.mean.grad)
        self.assertIsNone(model.target_scale.grad)

    def test_paired_bootstrap_keeps_identical_predictions_equal(self):
        times = np.arange('2014-01-01', '2014-03-01', dtype='datetime64[D]').astype(str)
        squared = np.arange(len(times), dtype=float)
        for days in [1, 7, 28]:
            result = block_interval(times, squared, squared, days=days)
            self.assertEqual(result['rmse_gain'], 0)
            self.assertEqual(result['interval95'], [0, 0])


if __name__ == '__main__':
    unittest.main()
