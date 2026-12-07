"""First checks: the tool installs, its command runs, and a new run folder's config loads."""
import subprocess
import sys

import pytest

from acc_interp import config


def acc(*args, cwd=None):
    """Run the acc-interp command (as `python -m acc_interp`) and return what it printed."""
    out = subprocess.run([sys.executable, "-m", "acc_interp", *args], cwd=cwd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_command_runs():
    assert "acc-interp" in acc("--help")


def test_init_writes_a_config_that_loads(tmp_path):
    signals = tmp_path / "signals.h5"
    signals.touch()
    acc("init", str(tmp_path / "run"), "--signals", str(signals))
    run = config.Run(tmp_path / "run" / "config.yaml")
    assert run.cfg["signals"] == str(signals)
    assert run.cfg["model"] == config.defaults()["model"]     # untouched settings keep their defaults


def test_unknown_setting_is_rejected(tmp_path):
    (tmp_path / "config.yaml").write_text("signals: s.h5\nmodel:\n  nmae: gpt2-small\n")
    with pytest.raises(SystemExit, match="unknown setting 'model.nmae'"):
        config.Run(tmp_path / "config.yaml")
