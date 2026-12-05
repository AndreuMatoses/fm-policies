"""Checks of the samplers against a case with a known answer.

For 1D Gaussian data x1 ~ N(mu, s^2) and noise x0 ~ N(0, 1), the state xt = alpha x1 + beta x0 is
Gaussian, and the marginal vector field has a closed form:
    u_t(x) = d_alpha E[x1 | xt = x] + d_beta E[x0 | xt = x]
With this exact field in place of a network, each sampler must give N(mu, s^2) at t = 1.
"""

import pytest
import torch

from fm_policies.paths import CosineSchedule, GaussianPath, LinearSchedule, expand_t
from fm_policies.simulators import (
    EulerMaruyamaSimulator,
    EulerSimulator,
    HeunSimulator,
    LangevinFlowSDE,
    VectorFieldODE,
)

MU, S = 3.0, 0.5


def exact_field(schedule):
    def field(xt, t):
        alpha, beta, d_alpha, d_beta = (expand_t(c, xt) for c in
                                        (schedule.alpha(t), schedule.beta(t), schedule.d_alpha(t), schedule.d_beta(t)))  # fmt: skip
        variance = alpha**2 * S**2 + beta**2  # of xt
        x1_mean = MU + alpha * S**2 / variance * (xt - alpha * MU)  # E[x1 | xt]
        x0_mean = beta / variance * (xt - alpha * MU)  # E[x0 | xt]
        return d_alpha * x1_mean + d_beta * x0_mean

    return field


@pytest.mark.parametrize("schedule", [LinearSchedule(), CosineSchedule()])
@pytest.mark.parametrize("sampler", ["euler", "heun", "sde 0.5", "sde 2"])
def test_samplers_reach_the_data_distribution(schedule, sampler):
    torch.manual_seed(0)
    path, ode = GaussianPath(schedule), VectorFieldODE(exact_field(schedule))
    if sampler == "euler":
        simulator = EulerSimulator(ode)
    elif sampler == "heun":
        simulator = HeunSimulator(ode)
    else:
        simulator = EulerMaruyamaSimulator(LangevinFlowSDE(ode, path, sigma=float(sampler.split()[1])))
    x1 = simulator.simulate(torch.randn(20000, 1), torch.linspace(0, 1, 501))
    assert x1.isfinite().all()
    assert abs(x1.mean() - MU) < 0.02 and abs(x1.std() - S) < 0.02


@pytest.mark.parametrize("schedule", [LinearSchedule(), CosineSchedule()])
def test_score_from_exact_field(schedule):
    """The score from the exact field is the score of N(alpha mu, alpha^2 s^2 + beta^2)."""
    path = GaussianPath(schedule)
    xt, t = torch.randn(64, 1) * 2, torch.rand(64) * 0.98 + 0.01
    alpha, beta = expand_t(schedule.alpha(t), xt), expand_t(schedule.beta(t), xt)
    exact_score = -(xt - alpha * MU) / (alpha**2 * S**2 + beta**2)
    score = path.score_from_vector_field(exact_field(schedule)(xt, t), xt, t)
    assert torch.allclose(score, exact_score, atol=1e-3, rtol=1e-3)
