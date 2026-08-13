from types import SimpleNamespace

import torch
import torch.nn as nn

from losses import FlowLoss
from model import SimpleMLPAdaLN
from tools.iatcfm.rollout import (
    choose_rollout_steps,
    euler_rollout,
    parse_step_choices,
    rollout_temporal_losses,
)
from tools.iatcfm.module_gradient_audit import gradient_statistics


def test_flowhead_checkpointing_supports_autograd_grad():
    net = SimpleMLPAdaLN(
        in_channels=4,
        model_channels=8,
        out_channels=4,
        z_channels=6,
        num_res_blocks=2,
        grad_checkpointing=True,
    )
    x = torch.randn(2, 3, 4, requires_grad=True)
    timestep = torch.rand(2, 3)
    condition = torch.randn(2, 3, 6)
    loss = net(x, timestep, condition).square().mean()
    parameters = [parameter for parameter in net.parameters() if parameter.requires_grad]
    gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
    assert any(gradient is not None for gradient in gradients)


class ConstantVelocity(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.bias = nn.Parameter(torch.arange(width).float().view(1, 1, -1) / width)

    def forward(self, x, tau, condition):
        return self.bias.expand_as(x) + 0.0 * condition[..., : x.shape[-1]]


class ConditionalVelocity(nn.Module):
    def forward(self, x, tau, condition):
        return condition[..., : x.shape[-1]]


def make_flow(net, target_dim=4, z_dim=4):
    return SimpleNamespace(
        net=net,
        target_dim=target_dim,
        null_emb=nn.Embedding.from_pretrained(torch.zeros(1, z_dim), freeze=False),
    )


def test_fixed_euler_matches_constant_velocity_for_every_k():
    flow = make_flow(ConstantVelocity(4))
    condition = torch.randn(2, 3, 4)
    initial = torch.randn(2, 3, 4)
    expected = initial + flow.net.bias
    for steps in (2, 4, 8, 32):
        generated, returned = euler_rollout(
            flow, condition, steps=steps, initial_noise=initial,
            temperature=0.8, cfg_scale=0.0,
        )
        assert torch.equal(returned, initial)
        assert torch.allclose(generated, expected, atol=1e-6)


def test_cfg_equation_and_gradients_are_exact():
    flow = make_flow(ConditionalVelocity())
    condition = torch.ones(1, 2, 4, requires_grad=True)
    initial = torch.zeros(1, 2, 4)
    generated, _ = euler_rollout(
        flow, condition, steps=4, initial_noise=initial, cfg_scale=0.3
    )
    assert torch.allclose(generated, torch.full_like(generated, 1.3))
    generated.sum().backward()
    assert torch.allclose(condition.grad, torch.full_like(condition, 1.3))


def test_rollout_matches_repository_inference_euler():
    net = ConditionalVelocity()
    flow = FlowLoss(4, 4, net, sigma_min=1e-5)
    with torch.no_grad():
        flow.null_emb.weight.zero_()
    condition = torch.randn(2, 3, 4)
    initial = torch.randn(2, 3, 4)
    expected = flow.sample(
        condition, x=initial.clone(), steps=8, solver="euler", cfg_scale=0.3
    )
    actual, _ = euler_rollout(
        flow, condition, steps=8, initial_noise=initial, cfg_scale=0.3
    )
    assert torch.allclose(actual, expected, atol=1e-6)


def test_random_k_is_deterministic_and_validated():
    choices = parse_step_choices("2,4,8")
    left = torch.Generator().manual_seed(91)
    right = torch.Generator().manual_seed(91)
    sequence_left = [choose_rollout_steps(0, choices, left, torch.device("cpu")) for _ in range(20)]
    sequence_right = [choose_rollout_steps(0, choices, right, torch.device("cpu")) for _ in range(20)]
    assert sequence_left == sequence_right
    assert set(sequence_left) <= set(choices)


def test_temporal_losses_are_finite_and_zero_on_exact_target():
    target = torch.randn(2, 7, 4)
    mask = torch.ones(2, 7, dtype=torch.bool)
    prefix = torch.randn(2, 2, 4)
    losses = rollout_temporal_losses(target, target, mask, prefix)
    assert all(torch.isfinite(value) for value in losses.values())
    assert all(abs(float(value)) <= 1e-6 for value in losses.values())


def test_module_gradient_statistics_reports_raw_weighted_ratio_and_cosine():
    cfm = (torch.tensor([3.0, 4.0]), None)
    rollout = (torch.tensor([0.0, 5.0]), None)
    result = gradient_statistics(cfm, rollout, rollout_weight=0.1)
    assert result["cfm_gradient_norm"] == 5.0
    assert result["rollout_gradient_norm_unweighted"] == 5.0
    assert result["raw_rollout_to_cfm_ratio"] == 1.0
    assert result["weighted_rollout_to_cfm_ratio"] == 0.1
    assert abs(result["gradient_cosine"] - 0.8) < 1e-7
    assert result["cfm_gradient_tensors"] == 1
    assert result["rollout_gradient_tensors"] == 1


def test_module_gradient_statistics_marks_zero_denominator_undefined():
    result = gradient_statistics((None,), (torch.ones(2),), rollout_weight=0.2)
    assert result["raw_rollout_to_cfm_ratio"] is None
    assert result["weighted_rollout_to_cfm_ratio"] is None
    assert result["gradient_cosine"] is None
