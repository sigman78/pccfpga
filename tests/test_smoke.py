"""Toolchain check: modules import and the spec file parses."""

import importlib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
MODULES = sorted(p.stem for p in (ROOT / "sim").glob("*.py") if p.stem != "__init__")


@pytest.mark.parametrize("name", MODULES)
def test_sim_module_imports(name):
    importlib.import_module(f"sim.{name}")


def test_isa_spec_is_valid_yaml():
    yaml.safe_load((ROOT / "spec" / "isa.yaml").read_text(encoding="utf-8"))
