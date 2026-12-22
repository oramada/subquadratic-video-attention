import pytest
import torch


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(138)


def pytest_sessionstart(session):
    torch.set_num_threads(2)
