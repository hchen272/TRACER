"""Small CPU tensor tests do not benefit from large workstation thread pools."""
import importlib.util


def pytest_sessionstart(session):
    if importlib.util.find_spec('torch') is not None:
        import torch
        torch.set_num_threads(2)
