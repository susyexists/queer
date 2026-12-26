"""QUEER_WEYL's Fermi-arc map: asked for by a plane's Miller indices, written beside the nodes."""

import importlib.util
import json

import numpy as np
import pytest
from wannier90_files import Wannier90Job
from weyl_models import two_node

from queer.compat.generator import weyl_arcs
from queer.compat.generator.results import EXIT_FAILED, EXIT_OK, RESULTS_FILENAME
from queer.compat.generator.runner import run

FAST = {
    "step_type": "QUEER_WEYL",
    "fermi_energy": 0.0,
    "workers": 1,
    "ws_correction": "off",
    "weyl_mesh_spacing_invA": 0.6,
    "occupied_bands": 1,
    "weyl_arc_mesh": 31,
    "weyl_arc_eta_meV": 5.0,
}


def run_step(directory, **settings):
    model = two_node()
    centres = np.zeros((model.hopping_matrices.shape[1], 3))
    Wannier90Job(
        model.translations,
        model.hopping_matrices,
        model.lattice,
        centres,
        mp_grid=(4, 4, 4),
        win={"spinors": ".true."},
    ).write(directory)
    path = directory / "pythtb_params.json"
    path.write_text(json.dumps({**FAST, **settings}))
    code = run(None, path, directory, log=lambda line: None)
    return code, json.loads((directory / RESULTS_FILENAME).read_text())


def test_a_side_surface_shows_the_arc_between_the_projected_nodes(tmp_path):
    code, document = run_step(tmp_path, weyl_arc_surface=[1, 0, 0])
    assert code == EXIT_OK, document.get("error")
    arcs = document["weyl"]["arcs"]
    assert arcs["miller"] == [1, 0, 0] and arcs["projected_nodes"] == 2 and arcs["arc_ends"] == 2
    data = json.loads((tmp_path / "Out" / "weyl_arcs.json").read_text())
    ends = sorted((round(n["k_plane"][1], 6), n["net_chirality"]) for n in data["nodes"])
    assert ends == [(-0.25, 1), (0.25, -1)]
    axis = np.asarray(data["k_axis"])
    middle, edge = int(np.argmin(np.abs(axis))), len(axis) - 1
    for face in ("surface", "opposite"):
        weight = np.asarray(data[face])
        # [k2][k1]: the arc runs through k_z = 1/2 between the nodes, none crosses k_z = 0.
        assert weight[edge, middle] > 10 * max(np.asarray(data["bulk"])[edge, middle], 1e-3)
        assert weight[middle, middle] < 0.1 * weight[edge, middle]
    outputs = [item["path"] for item in document["outputs"]]
    assert "Out/weyl_arcs.json" in outputs
    if importlib.util.find_spec("matplotlib"):
        assert "Out/weyl_arcs.png" in outputs


def test_nodes_that_project_together_end_no_arc(tmp_path):
    code, document = run_step(tmp_path, weyl_arc_surface=[0, 0, 1])
    assert code == EXIT_OK, document.get("error")
    arcs = document["weyl"]["arcs"]
    assert arcs["projected_nodes"] == 1 and arcs["arc_ends"] == 0


def test_a_surface_that_is_no_plane_fails_before_the_search(tmp_path):
    code, document = run_step(tmp_path, weyl_arc_surface=[0, 0, 0])
    assert code == EXIT_FAILED
    assert "weyl_arc_surface" in document["error"]["message"]
    assert not (tmp_path / "Out" / "weyl_nodes.json").exists()


def test_no_surface_no_map(tmp_path):
    code, document = run_step(tmp_path)
    assert code == EXIT_OK, document.get("error")
    assert "arcs" not in document["weyl"]
    assert not (tmp_path / "Out" / "weyl_arcs.json").exists()


def test_a_map_that_would_overrun_the_time_budget_is_skipped_and_the_nodes_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(weyl_arcs, "_seconds_per_point", lambda cell, points, options: 1e6)
    code, document = run_step(tmp_path, weyl_arc_surface=[1, 0, 0], time_budget_s=3600)
    assert code == EXIT_OK, document.get("error")
    assert weyl_arcs.WARN_ARCS_SKIPPED in document["warning_codes"]
    assert "arcs" not in document["weyl"]
    assert len(json.loads((tmp_path / "Out" / "weyl_nodes.json").read_text())["nodes"]) == 2
    assert not (tmp_path / "Out" / "weyl_arcs.json").exists()


def test_the_cost_estimate_is_the_cost_of_a_point_not_of_the_set_up(monkeypatch):
    calls = []

    def spectra(cell, points, energies, eta):
        calls.append(len(points))
        clock[0] += 0.05 * (len(calls) == 1) + 0.01 * len(points)

    clock = [0.0]
    monkeypatch.setattr(weyl_arcs, "surface_spectra", spectra)
    monkeypatch.setattr(weyl_arcs.time, "perf_counter", lambda: clock[0])
    points = np.zeros((1000, 2))
    assert np.isclose(weyl_arcs._seconds_per_point(None, points, {"energy": 0.0, "eta": 1e-3}), 0.01)
    assert calls == [1, 4, 16, 64]


def test_arc_ends_are_counted_in_the_band_pair_nearest_the_map():
    nodes = [
        {"band_pair": [1, 2], "energy_eV": 0.30},
        {"band_pair": [1, 2], "energy_eV": -0.02},
        {"band_pair": [2, 3], "energy_eV": 0.25},
    ]
    groups = [
        {"band_pair": [1, 2], "net_chirality": -2},
        {"band_pair": [1, 2], "net_chirality": 1},
        {"band_pair": [2, 3], "net_chirality": 1},
    ]
    near_zero = weyl_arcs.pair_counts(nodes, groups, 0.0)
    assert [c["band_pair"] for c in near_zero] == [[1, 2], [2, 3]]
    assert near_zero[0]["projected_nodes"] == 2 and near_zero[0]["arc_ends"] == 3
    assert near_zero[0]["nearest_node_eV"] == -0.02
    assert weyl_arcs.pair_counts(nodes, groups, 0.26)[0]["band_pair"] == [2, 3]
    assert weyl_arcs.pair_counts([], [], 0.0) == []


@pytest.mark.parametrize(
    ("reciprocal", "corners", "edge", "images"),
    [
        (np.diag([1.0, 1.4]), 4, (0.5, 0.0), 2),
        (np.diag([1.0, 1.4]), 4, (0.5, 0.5), 4),
        (np.array([[np.sqrt(3) / 2, 0.5], [0.0, 1.0]]), 6, (0.5, 0.0), 2),
        (np.array([[np.sqrt(3) / 2, 0.5], [0.0, 1.0]]), 6, (1 / 3, 1 / 3), 3),
    ],
)
def test_the_map_is_drawn_in_the_plane_s_own_zone(reciprocal, corners, edge, images):
    outline = weyl_arcs.zone_outline(reciprocal)
    assert len(outline) == corners
    x, y = outline.T
    area = 0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))
    assert area == pytest.approx(abs(np.linalg.det(reciprocal)))
    assert len(weyl_arcs.zone_images(edge, reciprocal)) == images
    assert len(weyl_arcs.zone_images((0.1, 0.05), reciprocal)) == 1
