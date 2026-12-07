"""Shared test helpers: the test circuit (tests/data/circuit_gpt2) and run folders that start from it."""
import os

import pytest
import yaml

from acc_interp import config

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CIRCUIT = os.path.join(DATA, "circuit_gpt2")


def make_run(folder, **settings):
    """A run folder whose config starts from the GPT-2 test circuit, on the CPU; `settings` override it."""
    cfg = {"model": {"name": "gpt2-small", "device": "cpu"},
           "circuits": {"graphs": CIRCUIT, "prompts": os.path.join(CIRCUIT, "prompts.jsonl")}}
    for section, values in settings.items():
        cfg.setdefault(section, {}).update(values) if isinstance(values, dict) else cfg.update({section: values})
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "config.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    return config.Run(path)


@pytest.fixture(scope="session")
def signals_run(tmp_path_factory):
    """The signals stage, run once on the test circuit and shared by every test that reads its output."""
    pytest.importorskip("accpp_tracer")
    from acc_interp import circuits
    run = make_run(tmp_path_factory.mktemp("run"))
    circuits.run(run)
    return run
