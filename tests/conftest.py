"""Session helpers shared by every test directory."""

import importlib.util
import sys
from pathlib import Path

import pytest

ORACLES = Path(__file__).resolve().parent / "oracles"
DRIVER_PARTS = ("occupation", "images")  # the modules the driver imports by their staged names


def load_oracle(name):
    """Import ``tests/oracles/<name>.py`` by path once per session, without PythTB.

    The module is registered under a private name and never added to a package,
    so it cannot shadow or be shadowed by an installed module.
    """
    module_name = f"_queer_oracle_{name}"
    module = sys.modules.get(module_name)
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location(module_name, ORACLES / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the oracle {name!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # The driver imports its occupation and image rules by their staged names; those
    # names stand for the vendored copies only while the driver loads.
    siblings = {}
    if name == "generator_pythtb_core":
        siblings = {f"_pythtb_{part}": load_oracle(f"generator_pythtb_{part}") for part in DRIVER_PARTS}
    previous = {staged: sys.modules.get(staged) for staged in siblings}
    sys.modules.update(siblings)
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[module_name]
        raise
    finally:
        for staged, earlier in previous.items():
            if earlier is None:
                sys.modules.pop(staged, None)
            else:
                sys.modules[staged] = earlier
    return module


@pytest.fixture(scope="session")
def generator_occupation():
    """The Generator driver's occupation rules, as copied into ``tests/oracles``."""
    return load_oracle("generator_pythtb_occupation")


@pytest.fixture(scope="session")
def generator_images():
    """The Generator driver's hop-image rules, as copied into ``tests/oracles``."""
    return load_oracle("generator_pythtb_images")


@pytest.fixture(scope="session")
def generator_core():
    """The Generator's ``pythtb_core`` driver, as copied into ``tests/oracles``."""
    return load_oracle("generator_pythtb_core")


@pytest.fixture(scope="session")
def generator_qgeom():
    """The Generator's ``pythtb_qgeom`` kernel, as copied into ``tests/oracles``."""
    return load_oracle("generator_pythtb_qgeom")


@pytest.fixture
def coarse_berry_map(monkeypatch):
    """A quick curvature map of a layer, for tests that look at something else."""
    from queer.compat.generator import wannier_film

    monkeypatch.setattr(wannier_film, "BERRY_SPACING_INVA", 0.5)
    monkeypatch.setattr(wannier_film, "BERRY_HALVINGS", 0)
