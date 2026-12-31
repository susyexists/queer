"""The native thread limit sets what ``threadpool_limits`` sets, without a library search per call."""

import sys
from types import ModuleType

import numpy as np
import pytest
import threadpoolctl
from tight_binding_models import moved, qwz

from queer import execution
from queer.execution import native_thread_limit
from queer.models import wannier
from queer.observables import _sampling
from queer.observables.topology import chern_cells


def native_threads():
    return {library["filepath"]: library["num_threads"] for library in threadpoolctl.threadpool_info()}


def beside_a_closing():
    return chern_cells(moved(qwz(-1.999), (0.21, 0.5, 0.0)), 2, occupied_bands=1, cells=12)


@pytest.fixture
def searches(monkeypatch):
    """One entry per search of the mapped libraries, from an empty cache."""
    found = []

    class Counted(threadpoolctl.ThreadpoolController):
        def __init__(self):
            found.append(True)
            super().__init__()

    monkeypatch.setattr(threadpoolctl, "ThreadpoolController", Counted)
    monkeypatch.setattr(execution, "_native_libraries", None)
    return found


def test_the_limit_holds_inside_and_is_lifted_after():
    before = native_threads()
    assert before
    with threadpoolctl.threadpool_limits(limits=2):
        outer = native_threads()
        for _ in range(2):  # the second time from the kept search
            with native_thread_limit(1):
                assert set(native_threads().values()) == {1}
            assert native_threads() == outer
        with pytest.raises(RuntimeError, match="stops"), native_thread_limit(1):
            raise RuntimeError("the calculation stops")
        assert native_threads() == outer
    assert native_threads() == before


def test_a_calculation_of_many_small_solves_does_not_search_for_each(searches):
    beside_a_closing()
    assert searches
    searches.clear()  # what the first one imported is known now
    beside_a_closing()
    assert not searches


def test_a_module_imported_since_brings_a_new_search(searches, monkeypatch):
    for _ in range(3):
        with native_thread_limit(1):
            pass
    assert len(searches) == 1
    monkeypatch.setitem(sys.modules, "a_module_with_its_own_library", ModuleType("library"))
    for _ in range(3):
        with native_thread_limit(1):
            pass
    assert len(searches) == 2


def test_the_results_are_those_of_a_search_per_call(searches, monkeypatch):
    kept = beside_a_closing()
    calls = len(searches)
    for module in (wannier, _sampling):
        monkeypatch.setattr(
            module, "native_thread_limit", lambda threads: threadpoolctl.threadpool_limits(limits=threads)
        )
    searched = beside_a_closing()
    assert len(searches) > calls + 100
    assert set(kept.arrays) == set(searched.arrays)
    for name, values in kept.arrays.items():
        np.testing.assert_array_equal(values, searched[name], err_msg=name)
