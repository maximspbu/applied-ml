import pandas as pd
import pytest

from crowd.simulation import CrowdDataset, SimulationConfig, simulate


def make_labels(rows: list[tuple[str, str, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["task", "worker", "label"])


@pytest.fixture(scope="session")
def small_dataset() -> CrowdDataset:
    return simulate(SimulationConfig(n_tasks=600, n_workers=60, seed=3))


@pytest.fixture(scope="session")
def dense_dataset() -> CrowdDataset:
    """Many labels per worker: the regime where Dawid-Skene should shine."""
    return simulate(SimulationConfig(n_tasks=1500, n_workers=40, seed=0))
