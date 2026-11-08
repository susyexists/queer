"""A model's k-path drawn with its reference band run's own labels, and a path the
user chose drawn instead of the model's own.

wannier90 keeps only alphanumeric k-point labels, so a model's ``labelinfo.dat``
reads ``K2`` where the DFT path says ``K'/2``. The Generator sends the reference
run's labels as the ``display_labels`` parameter; the plots draw them when they
line up with the path, and the results (which parity compares) keep the filtered
ones.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from queer.compat.generator.parity import EXECUTION_PARAMS
from queer.compat.generator.plots import display_labels_for, tick_marks
from queer.compat.generator.pythtb_params import translate_pythtb
from queer.compat.generator.wannier_steps import WannierStepContext

CASES = [
    (["K2", "G", "K2"], ["K'/2", "G", "K/2"], ["K'/2", "G", "K/2"]),
    (["Gamma", "M"], ["GAMMA", "M"], ["GAMMA", "M"]),
    (["K1", "M"], ["Γ", "M"], ["Γ", "M"]),
    (["X", "M|K", "G"], ["X", "M|K", "G"], ["X", "M|K", "G"]),
    (["X", "M", "K", "G"], ["X", "M|K", "G"], ["X", "M", "K", "G"]),
    (["K2", "G"], ["K'/2", "G", "K/2"], None),
    (["K2", "M"], ["K'/2", "G"], None),
    ([], ["G"], None),
    (["G"], None, None),
]


@pytest.mark.parametrize(("shown", "raw", "expected"), CASES)
def test_queer_and_the_generator_driver_recover_the_same_labels(generator_core, shown, raw, expected):
    assert display_labels_for(shown, raw) == expected
    assert generator_core._display_labels_for(shown, raw) == expected


def test_the_plots_draw_the_display_labels_and_the_results_keep_the_filtered_ones():
    path = {
        "tick_indices": [0, 1, 2],
        "tick_labels": ["K2", "G", "K2"],
        "display_labels": ["K'/2", "G", "K/2"],
    }
    assert tick_marks(path, [0.0, 0.5, 1.0]) == ([0.0, 0.5, 1.0], ["K'/2", "Γ", "K/2"])
    del path["display_labels"]
    assert tick_marks(path, [0.0, 0.5, 1.0])[1] == ["K2", "Γ", "K2"]


class _Params:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def driver_value(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


def _context(params: dict[str, Any], reference: dict[str, Any] | None) -> Any:
    context = SimpleNamespace(
        params=_Params(params),
        reference=reference,
        win=SimpleNamespace(kpoint_path=None),
        periodic=[0, 1, 2],
        lattice=np.eye(3) * 4.0,
    )
    context._band_path = lambda: WannierStepContext._band_path(context)
    return context


REFERENCE = {
    "kpoints": np.array([[-1 / 6, -1 / 6, 0], [0, 0, 0], [1 / 6, 1 / 6, 0]]),
    "tick_indices": [0, 1, 2],
    "tick_labels": ["K2", "G", "K2"],
}


def test_the_models_own_path_carries_the_reference_runs_labels():
    path = WannierStepContext.band_path(_context({"display_labels": ["K'/2", "G", "K/2"]}, REFERENCE))
    assert path["source"] == "wannier90_band_kpt"
    assert path["tick_labels"] == ["K2", "G", "K2"]
    assert path["display_labels"] == ["K'/2", "G", "K/2"]


def test_a_path_the_user_chose_is_drawn_instead_of_the_models_own():
    user = {"segments": [["G", [0, 0, 0], "M", [0.5, 0.5, 0]]], "source": "user"}
    path = WannierStepContext.band_path(_context({"kpath": user, "kpath_points": 20}, REFERENCE))
    assert path["source"] == "user"
    assert (path["tick_labels"][0], path["tick_labels"][-1]) == ("G", "M")
    assert "display_labels" not in path


def test_display_labels_are_a_context_parameter_and_never_a_parity_difference():
    assert "display_labels" in EXECUTION_PARAMS
    resolved = translate_pythtb({"step_type": "PYTHTB_BANDS", "display_labels": ["K'/2", "G", "K/2"]})
    assert resolved.values["display_labels"] == ["K'/2", "G", "K/2"]
