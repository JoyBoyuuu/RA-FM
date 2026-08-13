import torch

from endpoint_losses import prefix_anchored_trajectory_loss


def test_prefix_anchored_loss_is_zero_for_matching_trajectory():
    reference = torch.randn(2, 5, 4)
    prefix = torch.randn(2, 2, 4)
    mask = torch.ones(2, 5, dtype=torch.bool)
    losses = prefix_anchored_trajectory_loss(reference, reference, mask, prefix, boundary_frames=3)
    for value in losses.values():
        assert torch.allclose(value, torch.zeros_like(value), atol=1e-7)


def test_first_future_endpoint_receives_prefix_boundary_gradient():
    reference = torch.zeros(1, 4, 2)
    estimate = reference.clone().requires_grad_(True)
    prefix = torch.tensor([[[0.0, 0.0], [1.0, 0.0]]])
    mask = torch.ones(1, 4, dtype=torch.bool)
    estimate.data[:, 0, 1] = 0.5
    losses = prefix_anchored_trajectory_loss(estimate, reference, mask, prefix, boundary_frames=2)
    losses["boundary"].backward()
    assert losses["boundary"].item() > 0
    assert estimate.grad[:, 0].abs().sum().item() > 0


def test_padding_does_not_change_prefix_boundary_loss():
    prefix = torch.randn(1, 2, 3)
    reference = torch.randn(1, 3, 3)
    estimate = reference.clone()
    estimate[:, 0] += 0.25
    mask = torch.ones(1, 3, dtype=torch.bool)
    base = prefix_anchored_trajectory_loss(estimate, reference, mask, prefix, boundary_frames=3)

    padded_reference = torch.cat([reference, torch.randn(1, 2, 3)], dim=1)
    padded_estimate = torch.cat([estimate, torch.randn(1, 2, 3)], dim=1)
    padded_mask = torch.tensor([[True, True, True, False, False]])
    padded = prefix_anchored_trajectory_loss(
        padded_estimate, padded_reference, padded_mask, prefix, boundary_frames=3
    )
    assert torch.allclose(base["boundary"], padded["boundary"], atol=1e-7)
