"""MPC experiment. State is [current physical state, previous physical state]."""
import torch
from drive.system import MetaDriveDynamic, MetaDriveCost, MetaDriveBarrier
from residual import bicycle


class HistoryDynamics(MetaDriveDynamic):

    def _get_hidden(self, x, params):
        return torch.zeros_like(x)

    def _define_dynamic_equation(self, tau, params):
        x, prev, u = tau[:, :4], tau[:, 4:8], tau[:, 8:]
        return torch.cat(
            (bicycle(x, u) + getattr(self, 'factor', 1.) * self.correction(x, u, prev), x), -1)

    def heading_curv(self, tau, dveq):
        # Keep the original positive-semidefinite heading approximation.
        jac = super().heading_curv(torch.cat([tau[:, :, :4], tau[:, :, 8:]], -1), dveq)
        out = tau.new_zeros(*jac.shape[:2], 10, 10)
        out[:, :, :6, :6] = jac
        out = out[:, :, [0, 1, 2, 3, 6, 7, 8, 9, 4, 5], :][:, :, :, [0, 1, 2, 3, 6, 7, 8, 9, 4, 5]]
        return out


class HistoryCost(MetaDriveCost):

    def _get_hidden(self, x, params):
        return super()._get_hidden(x[..., :4], params)

    def _define_cost_function(self, tau, params):
        return super()._define_cost_function(torch.cat((tau[:, :4], tau[:, 8:]), -1), params)


class HistoryBarrier(MetaDriveBarrier):

    def _get_gamma(self, x, params):
        return super()._get_gamma(x[..., :4], params)

    def _define_barrier_function(self, x, params):
        return super()._define_barrier_function(x[:, :4], params)
