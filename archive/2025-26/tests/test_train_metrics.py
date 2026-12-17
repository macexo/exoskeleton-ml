"""Tests that validation metrics are reported in Nm/kg, not normalized units."""

import pytest
import torch
from torch import nn

from scripts import train_tcn

STATS = {"mean": [1.0, 2.0, 3.0, 4.0], "std": [0.2, 0.4, 0.6, 0.8]}


class EchoModel(nn.Module):
    """Fake model that returns the first 4 input channels as its predictions."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs[..., :4]


def make_batch() -> dict[str, torch.Tensor]:
    """One trial, 3 timesteps: normalized prediction 1, target 0. Step 3 is padding."""
    inputs = torch.ones(1, 3, 4)
    inputs[0, 2] = 100.0  # junk value on the padded step; must be ignored
    targets = torch.zeros(1, 3, 4)
    mask = torch.tensor([[True, True, False]])
    return {"inputs": inputs, "targets": targets, "mask": mask}


def test_validate_reports_metrics_in_nm_per_kg() -> None:
    # Arrange: every normalized error is exactly 1
    loader = [make_batch()]

    # Act
    loss, metrics = train_tcn.validate(
        EchoModel(), loader, nn.MSELoss(), torch.device("cpu"), 1, STATS
    )

    # Assert: in Nm/kg, each joint's error equals that joint's std
    assert loss == pytest.approx(1.0)  # loss stays in normalized units
    assert metrics["rmse_hip_l"] == pytest.approx(0.2)
    assert metrics["rmse_hip_r"] == pytest.approx(0.4)
    assert metrics["rmse_knee_l"] == pytest.approx(0.6)
    assert metrics["rmse_knee_r"] == pytest.approx(0.8)
    # By hand: sqrt((0.2² + 0.4² + 0.6² + 0.8²) / 4) = sqrt(0.3)
    assert metrics["rmse_overall"] == pytest.approx(0.3**0.5)
    # By hand: (0.2 + 0.4 + 0.6 + 0.8) / 4 = 0.5
    assert metrics["mae_overall"] == pytest.approx(0.5)


def test_validate_without_stats_keeps_normalized_metrics() -> None:
    # Arrange
    loader = [make_batch()]

    # Act
    _, metrics = train_tcn.validate(EchoModel(), loader, nn.MSELoss(), torch.device("cpu"), 1)

    # Assert: no stats means no conversion, so the error stays 1
    assert metrics["rmse_overall"] == pytest.approx(1.0)
    assert metrics["mae_overall"] == pytest.approx(1.0)


def test_validate_excludes_missing_joint_labels() -> None:
    batch = make_batch()
    batch["target_valid"] = torch.tensor(
        [[[True, False, True, False], [True, True, True, True], [False, False, False, False]]]
    )
    batch["inputs"][0, 0, 1::2] = 100.0

    loss, metrics = train_tcn.validate(
        EchoModel(), [batch], nn.MSELoss(), torch.device("cpu"), 1
    )

    assert loss == pytest.approx(1.0)
    assert metrics["rmse_overall"] == pytest.approx(1.0)
    assert metrics["rmse_hip_r"] == pytest.approx(1.0)
    assert metrics["rmse_knee_r"] == pytest.approx(1.0)
