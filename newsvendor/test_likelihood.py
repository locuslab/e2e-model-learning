"""Run from newsvendor with python -m unittest test_likelihood."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import mle_net
from constants import DEVICE


class TestLikelihood(unittest.TestCase):
    def test_class_likelihood_and_solver_inputs(self):
        x = torch.tensor([[1., 0.], [0., 1.]], device=DEVICE)
        for nonlinear in (False, True):
            model = mle_net.get_model(x, x, x, x, {}, nonlinear).eval()
            # A rare target should still have a finite, nonzero gradient.
            with torch.no_grad():
                model[-2].weight.zero_()
                model[-2].bias.copy_(x.new_tensor([100., -100.]))
            scores = model(x)
            loss = nn.NLLLoss()(scores, x.new_tensor([1, 1], dtype=torch.long))
            self.assertAlmostEqual(loss.item(), 200.)
            loss.backward()
            self.assertTrue(torch.allclose(model[-2].bias.grad, x.new_tensor([1., -1.])))
            self.assertTrue(torch.allclose(scores.exp().sum(1), x.new_ones(2)))

    def test_selected_state_is_the_one_used_for_validation(self):
        x = np.ones((10, 2))
        y = np.eye(2)[np.arange(10) % 2]
        params = dict(d=np.array([1., 2.]), c_lin=10., c_quad=2.,
                      b_lin=30., b_quad=14., h_lin=10., h_quad=2.)
        selected = {}

        def validation(size, epoch, model, *args):
            if epoch == 2:
                selected['bias'] = model[-2].bias.detach().clone()
            return torch.tensor(float((epoch - 2) ** 2))

        def train(size, epoch, data, targets, labels, model, *args):
            with torch.no_grad():
                model[-2].bias.add_(1.)
            return torch.tensor(0.)

        def evaluate(size, epoch, model, *args):
            self.assertFalse(model.training)
            self.assertTrue(torch.equal(model[-2].bias, selected['bias']))
            return torch.tensor(1.)

        with patch.object(mle_net.batch, 'get_cost_nll', validation), \
                patch.object(mle_net, 'batch_train', train), \
                patch.object(mle_net.batch, 'get_cost', evaluate):
            mle_net.run_mle_net(x, y, x, y, params, is_nonlinear=True)
