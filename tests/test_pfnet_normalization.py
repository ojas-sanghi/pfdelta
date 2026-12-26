"""
PFNet test sets must be normalized with the stats of the grid the model was trained on
(normalized_case_name), for every task. Zero-shot test sets are loaded with task 1.3.
"""

import pytest

from core.datasets import pfdelta_variants
from core.datasets.data_stats import pfnet_pfdata_stats
from core.datasets.pfdelta_variants import PFDeltaPFNet


@pytest.fixture
def stats_used(monkeypatch):
    """Build a PFDeltaPFNet without touching data on disk; return the stats it applies."""

    def fake_init(self, *args, transform=None, **kwargs):
        self.transform = transform

    monkeypatch.setattr(pfdelta_variants.PFDeltaDataset, "__init__", fake_init)

    def build(**kwargs):
        dataset = PFDeltaPFNet(transform="pfnet_data_mean0_var1", **kwargs)
        return dataset.transform.args[0]

    return build


@pytest.mark.parametrize("task", [1.3, 3.1, 3.2, 3.3, 3.4])
@pytest.mark.parametrize("train_case", ["case118", "case30_57_118"])
def test_uses_training_grid_stats(stats_used, task, train_case):
    stats = stats_used(case_name="case500", normalized_case_name=train_case, task=task)
    assert stats is pfnet_pfdata_stats[train_case]


def test_defaults_to_own_stats(stats_used):
    assert stats_used(case_name="case118", task=1.3) is pfnet_pfdata_stats["case118"]
