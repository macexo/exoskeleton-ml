"""Tests that the TCN receptive field reported by the model factory is the real one (#31)."""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from exoskeleton_ml.models import create_model

MODEL_CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "model"
PI_WINDOW = 187
pytestmark = pytest.mark.filterwarnings("ignore:.*weight_norm.*:FutureWarning")


def _build(name: str) -> torch.nn.Module:
    torch.manual_seed(0)
    model = create_model(OmegaConf.load(MODEL_CONFIGS / f"{name}.yaml"))
    return model.double().eval()  # eval disables dropout; float64 avoids rounding noise


def test_tcn_pi_reports_pi_window():
    model = _build("tcn_pi")
    assert model.get_effective_history() == PI_WINDOW


def test_tcn_pi_perturbation():
    """Last output sees timestep 400-187 but not timestep 400-188."""
    model = _build("tcn_pi")
    seq_len = 400
    x = torch.randn(1, seq_len, 28, dtype=torch.float64)

    def last_output(t: int) -> torch.Tensor:
        x_changed = x.clone()
        x_changed[0, t] += 10.0
        with torch.no_grad():
            return model(x_changed)[0, -1]

    with torch.no_grad():
        baseline = model(x)[0, -1]

    assert not torch.equal(last_output(seq_len - PI_WINDOW), baseline)
    assert torch.equal(last_output(seq_len - PI_WINDOW - 1), baseline)


@pytest.mark.parametrize(
    ("name", "receptive_field"),
    [("tcn_small", 121), ("tcn", 373), ("tcn_large", 1009), ("tcn_pi", 187)],
)
def test_factory_matches_measured_receptive_field(name, receptive_field):
    """The factory's number equals how far back gradients actually reach."""
    model = _build(name)
    seq_len = receptive_field + 50
    x = torch.randn(1, seq_len, 28, dtype=torch.float64, requires_grad=True)
    model(x)[0, -1].sum().backward()

    reaches = x.grad[0].abs().sum(dim=-1) != 0  # (seq_len,): does timestep t affect the last output
    measured = seq_len - int(reaches.nonzero()[0])

    assert measured == receptive_field
    assert model.get_effective_history() == receptive_field
