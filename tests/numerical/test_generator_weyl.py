"""QUEER_WEYL: the Weyl points of a Generator Wannier model.

The step fills the pair (N, N+1) from ``occupied_bands`` or the DFT run's
electron count, runs the node search on the step's worker plan and writes the
``weyl`` block, ``Out/weyl_nodes.json`` and the figure; a layer, a missing count
or a spent time budget are reported, never guessed around.
"""

import json

import numpy as np
import pytest
from tight_binding_models import qwz
from wannier90_files import Wannier90Job
from weyl_models import stacked, two_node

from queer.compat.generator.pythtb_params import translate_pythtb
from queer.compat.generator.results import EXIT_FAILED, EXIT_OK, RESULTS_FILENAME
from queer.compat.generator.runner import capabilities, run
from queer.compat.generator.weyl import CUT_POINTS, budget_share, cut_half_width, settings, shared_projection

FAST = {
    "step_type": "QUEER_WEYL",
    "fermi_energy": 0.0,
    "workers": 1,
    "ws_correction": "off",
    "weyl_mesh_spacing_invA": 0.6,
}
MESH = 4


def stage(directory, model, *, eig=False, spinors=True):
    centres = np.zeros((model.hopping_matrices.shape[1], 3)) if model.centres is None else model.centres
    win = {"spinors": ".true."} if spinors else {}
    Wannier90Job(
        model.translations, model.hopping_matrices, model.lattice, centres, mp_grid=(MESH,) * 3, win=win
    ).write(directory)
    if not eig:
        return
    g = np.arange(MESH) / MESH
    kpoints = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    path = directory / "wannier90.win"
    block = "".join(f"{a:.10f} {b:.10f} {c:.10f}\n" for a, b, c in kpoints)
    path.write_text(path.read_text() + "begin kpoints\n" + block + "end kpoints\n")
    rows = []
    for k, point in enumerate(kpoints):
        phases = np.exp(2j * np.pi * (np.asarray(model.translations) @ point))
        energies = np.linalg.eigvalsh(np.tensordot(phases, model.hopping_matrices, axes=1))
        rows += [f"{b + 1:12d}{k + 1:12d}{e:22.12f}\n" for b, e in enumerate(energies)]
    (directory / "wannier90.eig").write_text("".join(rows))


def run_step(directory, **settings):
    path = directory / "pythtb_params.json"
    path.write_text(json.dumps({**FAST, **settings}))
    code = run(None, path, directory, log=lambda line: None)
    return code, json.loads((directory / RESULTS_FILENAME).read_text())


def test_the_step_is_offered():
    assert "QUEER_WEYL" in capabilities()["steps"]


def test_two_nodes_of_opposite_chirality_are_found_and_written(tmp_path):
    stage(tmp_path, two_node())
    code, document = run_step(tmp_path, occupied_bands=1)
    assert code == EXIT_OK, document.get("error")
    assert document["counterpart_step_type"] is None
    block = document["weyl"]
    assert block["applicable"] is True and block["status"] == "complete" and block["exhaustive"] is False
    assert block["band_pair"] == [1, 2] and block["n_nodes"] == 2 and block["net_chirality"] == 0
    assert block["occupation"] == {"n_occ": 1, "source": "occupied_bands"}
    assert block["counts"]["weyl"] == 2 and block["n_type_ii"] == 0
    data = json.loads((tmp_path / "Out" / "weyl_nodes.json").read_text())
    nodes = sorted(data["nodes"], key=lambda node: node["k_frac"][2])
    np.testing.assert_allclose([n["k_frac"] for n in nodes], [[0, 0, -0.25], [0, 0, 0.25]], atol=1e-8)
    np.testing.assert_allclose([n["k_cart_invA"][2] for n in nodes], [-np.pi / 2, np.pi / 2], atol=1e-7)
    assert [n["chirality"] for n in nodes] == [1, -1]
    assert [n["chirality_det_J"] for n in nodes] == [1, -1]
    assert {n["class"] for n in nodes} == {"weyl"} and {n["type"] for n in nodes} == {"I"}
    np.testing.assert_allclose(data["reciprocal_vectors_invA"], 2 * np.pi * np.eye(3), atol=1e-12)
    assert [n["chirality_source"] for n in nodes] == ["flux", "flux"]
    assert block["net_chirality_scope"] == "zone" and block["chirality_from_local_model"] == 0
    assert block["skipped_stages"] == [] and block["sym_tol_used_eV"] == pytest.approx(0.01)
    # The checkpoint of the touching points gives way to the finished list.
    assert not (tmp_path / "Out" / "weyl_nodes_checkpoint.json").exists()
    paths = {entry["path"] for entry in document["outputs"]}
    assert "Out/weyl_nodes.json" in paths


def test_a_tipped_cone_is_type_ii(tmp_path):
    stage(tmp_path, two_node(tilt=2.5))
    code, document = run_step(tmp_path, occupied_bands=1)
    assert code == EXIT_OK, document.get("error")
    assert document["weyl"]["n_type_ii"] == 2
    data = json.loads((tmp_path / "Out" / "weyl_nodes.json").read_text())
    assert {n["type"] for n in data["nodes"]} == {"II"}


def test_the_pair_comes_from_the_electron_count(tmp_path):
    stage(tmp_path, two_node(), eig=True)
    code, document = run_step(tmp_path, nelect=1, weyl_fermi_range_eV=0)
    assert code == EXIT_OK, document.get("error")
    occupation = document["weyl"]["occupation"]
    assert occupation["source"] == "electron_count" and occupation["n_occ"] == 1
    assert occupation["electron_count"]["verified"] is True
    assert document["weyl"]["n_nodes"] == 2


def test_a_fermi_range_searches_every_pair_inside_it(tmp_path):
    stage(tmp_path, stacked(two_node(scale=0.03), (-0.3, 0.3)))
    code, document = run_step(tmp_path, weyl_fermi_range_eV=0.35)
    assert code == EXIT_OK, document.get("error")
    block = document["weyl"]
    occupation = block["occupation"]
    assert occupation["source"] == "fermi_range" and occupation["searched"] == [2, 1, 3]
    assert occupation["not_searched"] == []
    assert [pair["band_pair"] for pair in block["pairs"]] == [[2, 3], [1, 2], [3, 4]]
    assert [pair["n_nodes"] for pair in block["pairs"]] == [0, 2, 2]
    assert block["pairs"][0]["smallest_avoided_gap_eV"] > 0.25
    assert block["n_nodes"] == 4 and block["net_chirality_scope"] == "pairs"
    assert block["settings"]["energy_window"] == [-0.35, 0.35]
    assert block["status"] == "complete", block["reasons"]
    data = json.loads((tmp_path / "Out" / "weyl_nodes.json").read_text())
    assert data["pairs"] == [[2, 3], [1, 2], [3, 4]]
    assert sorted(node["band_pair"][0] for node in data["nodes"]) == [1, 1, 3, 3]
    assert [node["index"] for node in data["nodes"]] == [0, 1, 2, 3]
    assert len({node["orbit"] for node in data["nodes"]}) == len(block["orbits"])
    np.testing.assert_allclose(
        sorted(node["energy_eV"] for node in data["nodes"]), [-0.3, -0.3, 0.3, 0.3], atol=1e-8
    )
    # Each pair's lines carry its own bands and one on each side, as far as the model has them.
    by_index = {node["index"]: node for node in data["nodes"]}
    assert {tuple(c["bands"]) for c in data["cuts"]} == {(1, 2, 3), (2, 3, 4)}
    for cut in data["cuts"]:
        assert cut["band_pair"] == by_index[cut["node"]]["band_pair"]
        assert cut["bands"] == ([1, 2, 3] if cut["band_pair"] == [1, 2] else [2, 3, 4])


def test_a_fermi_range_is_capped_and_says_what_it_left_out(tmp_path):
    stage(tmp_path, stacked(two_node(scale=0.03), (-0.3, 0.3)))
    code, document = run_step(tmp_path, weyl_fermi_range_eV=0.35, weyl_max_pairs=2)
    assert code == EXIT_OK, document.get("error")
    block = document["weyl"]
    assert block["occupation"]["searched"] == [2, 1] and block["occupation"]["not_searched"] == [3]
    assert block["status"] == "incomplete" and any("weyl_max_pairs" in r for r in block["reasons"])


def test_a_fermi_range_without_bands_does_not_apply(tmp_path):
    stage(tmp_path, stacked(two_node(scale=0.03), (-0.3, 0.3)))
    code, document = run_step(tmp_path, weyl_fermi_range_eV=0.1)
    assert code == EXIT_OK
    assert document["weyl"]["applicable"] is False and "weyl_fermi_range_eV" in document["weyl"]["reason"]


def test_the_default_range_finds_the_pairs_with_nothing_named(tmp_path):
    stage(tmp_path, stacked(two_node(scale=0.03), (-0.15, 0.15)))
    code, document = run_step(tmp_path)
    assert code == EXIT_OK, document.get("error")
    block = document["weyl"]
    assert block["occupation"]["source"] == "fermi_range" and block["occupation"]["fermi_range_eV"] == 0.5
    assert sorted(pair["band_pair"][0] for pair in block["pairs"] if pair["n_nodes"]) == [1, 3]
    assert block["n_nodes"] == 4


def test_a_metal_with_no_pair_in_the_range_falls_back_to_the_electron_count(tmp_path):
    # Tipped cones overlap the two bands everywhere, so the model is no insulator at its count.
    stage(tmp_path, two_node(tilt=2.5), eig=True)
    code, document = run_step(tmp_path, nelect=1, fermi_energy=20.0, weyl_fermi_range_eV=0.1)
    assert code == EXIT_OK, document.get("error")
    block = document["weyl"]
    occupation = block["occupation"]
    assert occupation["source"] == "electron_count" and occupation["n_occ"] == 1
    assert occupation["pairs_in_fermi_range"] == 0 and occupation["fermi_range_eV"] == 0.1
    assert [pair["band_pair"] for pair in block["pairs"]] == [[1, 2]] and block["n_nodes"] == 2


def test_a_gapped_model_takes_the_range_from_its_band_edges(tmp_path):
    stage(tmp_path, stacked(two_node(scale=0.03), (-0.3, 0.3)), eig=True)
    code, document = run_step(tmp_path, nelect=2, weyl_fermi_range_eV=0.2)
    assert code == EXIT_OK, document.get("error")
    block = document["weyl"]
    occupation = block["occupation"]
    assert occupation["anchor"] == "band_edges" and occupation["n_occ"] == 2 and occupation["fermi_in_gap"]
    edges = occupation["band_edges"]
    assert -0.16 < edges["vbm_eV"] < -0.14 and 0.14 < edges["cbm_eV"] < 0.16
    np.testing.assert_allclose(occupation["window_eV"], [edges["vbm_eV"] - 0.2, edges["cbm_eV"] + 0.2])
    # About E_F alone the range reaches neither copy's nodes at -+0.3 eV.
    assert occupation["searched"] == [2, 1, 3] and block["n_nodes"] == 4
    assert block["charge_neutral"]["source"] == "electron_count"
    assert block["charge_neutral"]["energy_eV"] == pytest.approx(0.0, abs=1e-9)
    assert "fermi_outside_model_gap" not in document["warning_codes"]


def test_a_fermi_energy_inside_a_band_is_reported_and_the_edges_still_anchor(tmp_path):
    # The DFT E_F 0.05 eV below the model's valence top, as a coarse SCF mesh leaves it.
    stage(tmp_path, stacked(two_node(scale=0.03), (-0.3, 0.3)), eig=True)
    code, document = run_step(tmp_path, nelect=2, fermi_energy=-0.2)
    assert code == EXIT_OK, document.get("error")
    block = document["weyl"]
    occupation = block["occupation"]
    assert occupation["anchor"] == "band_edges" and occupation["fermi_in_gap"] is False
    assert "fermi_outside_model_gap" in document["warning_codes"]
    assert sorted(occupation["searched"]) == [1, 2, 3] and block["n_nodes"] == 4
    assert block["charge_neutral"]["energy_eV"] == pytest.approx(0.2, abs=1e-9)
    data = json.loads((tmp_path / "Out" / "weyl_nodes.json").read_text())
    np.testing.assert_allclose(
        sorted(n["energy_eV"] for n in data["nodes"]), [-0.1, -0.1, 0.5, 0.5], atol=1e-8
    )
    np.testing.assert_allclose(
        sorted(n["energy_cnp_eV"] for n in data["nodes"]), [-0.3, -0.3, 0.3, 0.3], atol=1e-8
    )


def test_a_weyl_semimetal_with_a_wrong_fermi_energy_is_searched_at_its_nodes(tmp_path):
    # Off the mesh the nodes leave a small gap between the pair, which then anchors the range.
    stage(tmp_path, two_node(), eig=True)
    code, document = run_step(tmp_path, nelect=1, fermi_energy=1.0, weyl_fermi_range_eV=0.2)
    assert code == EXIT_OK, document.get("error")
    block = document["weyl"]
    assert block["occupation"]["anchor"] == "band_edges" and block["n_nodes"] == 2
    data = json.loads((tmp_path / "Out" / "weyl_nodes.json").read_text())
    np.testing.assert_allclose([n["energy_eV"] for n in data["nodes"]], [-1.0, -1.0], atol=1e-8)


def test_nodes_a_small_symmetry_breaking_can_move_past_each_other_are_reported(tmp_path):
    # Close nodes with a soft cone along z: 0.2 eV of broken mirror moves them past each other.
    stage(tmp_path, two_node(k0=0.3, broken=0.1))
    code, document = run_step(tmp_path, occupied_bands=1, weyl_mesh_spacing_invA=0.3)
    assert code == EXIT_OK, document.get("error")
    pair = document["weyl"]["pairs"][0]
    assert pair["n_nodes"] == 2 and pair["near_operations"]
    assert 0.1 < pair["symmetry_breaking_eV"] <= 0.2
    assert "weyl_near_symmetry" in document["warning_codes"]
    data = json.loads((tmp_path / "Out" / "weyl_nodes.json").read_text())
    for node in data["nodes"]:
        assert node["position_sensitivity_invA"] == pytest.approx(
            pair["symmetry_breaking_eV"] / min(node["velocity_eV_A"])
        )
        assert node["nearest_node_invA"] == pytest.approx(0.6, abs=1e-6)
        assert node["position_unsettled"] is True


def test_distant_nodes_are_settled_under_a_small_breaking(tmp_path):
    stage(tmp_path, two_node(broken=0.05))
    code, document = run_step(tmp_path, occupied_bands=1)
    assert code == EXIT_OK, document.get("error")
    assert document["weyl"]["pairs"][0]["near_operations"]
    assert "weyl_near_symmetry" not in document["warning_codes"]
    data = json.loads((tmp_path / "Out" / "weyl_nodes.json").read_text())
    assert {node["position_unsettled"] for node in data["nodes"]} == {False}
    assert all(node["position_sensitivity_invA"] < node["nearest_node_invA"] for node in data["nodes"])


def test_a_named_pair_wins_over_the_fermi_range(tmp_path):
    stage(tmp_path, stacked(two_node(scale=0.03), (-0.3, 0.3)))
    code, document = run_step(tmp_path, occupied_bands=3, weyl_fermi_range_eV=0.35)
    assert code == EXIT_OK, document.get("error")
    block = document["weyl"]
    assert block["occupation"] == {"n_occ": 3, "source": "occupied_bands"}
    assert [pair["band_pair"] for pair in block["pairs"]] == [[3, 4]] and block["n_nodes"] == 2


def test_without_a_count_the_step_does_not_apply(tmp_path):
    stage(tmp_path, two_node())
    code, document = run_step(tmp_path, weyl_fermi_range_eV=0)
    assert code == EXIT_OK
    block = document["weyl"]
    assert block["applicable"] is False and "set occupied_bands" in block["reason"]
    assert not (tmp_path / "Out" / "weyl_nodes.json").exists()


def test_a_layer_does_not_apply(tmp_path):
    stage(tmp_path, qwz(-1.0, centres=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]])))
    code, document = run_step(tmp_path, occupied_bands=1)
    assert code == EXIT_OK
    assert document["weyl"]["applicable"] is False and "3D band structure" in document["weyl"]["reason"]


def test_the_time_budget_favours_the_pairs_nearest_the_fermi_level():
    # Eight pairs on a full budget: the first three may use 1/2, 1/4 and 1/8 of it, far above 1/8 each.
    left, used = 1.0, []
    for pairs_left in range(8, 0, -1):
        used.append(left * budget_share(pairs_left))
        left -= used[-1]
    assert used[:3] == [0.5, 0.25, 0.125] and used[0] > 3 * (1 / 8)
    assert left == pytest.approx(0.0) and min(budget_share(n) for n in range(1, 65)) == 0.5
    assert budget_share(1) == 1.0 and budget_share(2) == 0.5


def test_a_spent_time_budget_stops_the_step(tmp_path):
    stage(tmp_path, two_node())
    code, document = run_step(tmp_path, occupied_bands=1, time_budget_s=1e-9)
    assert code == EXIT_FAILED
    assert document["error"]["code"] == "queer_time_budget"
    assert "time budget" in document["error"]["message"]


@pytest.mark.parametrize(
    "key, value", [("weyl_refine_factor", 1), ("weyl_mesh_spacing_invA", 0.0), ("weyl_max_seeds", 0)]
)
def test_settings_outside_the_catalog_are_refused(tmp_path, key, value):
    stage(tmp_path, two_node())
    code, document = run_step(tmp_path, occupied_bands=1, **{key: value})
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params"
    assert key in document["error"]["message"]


def test_false_switches_stay_false():
    params = translate_pythtb(
        {"step_type": "QUEER_WEYL", "weyl_symmetry": False, "weyl_offset_pass": "false"}
    )
    options = settings(params)
    assert options["symmetry"] is False and options["offset_pass"] is False
    assert options["gap_tol"] == pytest.approx(1e-6) and options["energy_window"] is None


def test_the_figure_marks_opposite_charges_that_share_a_projection():
    # Mirror partners project onto one point in two of the three panels.
    points = np.array([[0.1, 0.5], [0.1, 0.5], [0.3, 0.2], [0.3, 0.2], [0.0, 0.0], [0.0, 0.0]])
    sign = np.array([1, -1, 1, 1, 1, 0])
    assert shared_projection(points, sign, 1e-6).tolist() == [True, True, False, False, False, False]


def test_band_lines_cross_each_family_at_its_node(tmp_path):
    # d = (sin kx, sin ky, cos kz + 2 - cos kx - cos ky) about the node at kz = +-pi/2: along z
    # |E| = |sin s|, along x or y |E| = 2 |sin(s/2)|, at distance s from the node.
    stage(tmp_path, two_node())
    code, document = run_step(tmp_path, occupied_bands=1)
    assert code == EXIT_OK, document.get("error")
    data = json.loads((tmp_path / "Out" / "weyl_nodes.json").read_text())
    nodes = {node["index"]: node for node in data["nodes"]}
    cuts = data["cuts"]
    assert {cut["orbit"] for cut in cuts} == {node["orbit"] for node in data["nodes"]}
    assert len(cuts) == 3 * len({cut["node"] for cut in cuts})
    for cut in cuts:
        node = nodes[cut["node"]]
        assert cut["band_pair"] == [1, 2] and cut["bands"] == [1, 2]
        offsets = np.asarray(cut["offsets_invA"])
        assert len(offsets) == CUT_POINTS and offsets[CUT_POINTS // 2] == 0
        # The nodes lie pi apart, so the line spans the widest window.
        np.testing.assert_allclose(offsets, -offsets[::-1], atol=1e-12)
        assert offsets[-1] == pytest.approx(0.1)
        lower, upper = np.asarray(cut["energies_eV"])
        assert lower[CUT_POINTS // 2] == pytest.approx(node["energy_eV"], abs=1e-7)
        assert upper[CUT_POINTS // 2] - lower[CUT_POINTS // 2] < 1e-7
        exact = np.abs(np.sin(offsets)) if cut["label"] == "kz" else 2 * np.abs(np.sin(offsets / 2))
        np.testing.assert_allclose(upper, exact, atol=1e-6)
        np.testing.assert_allclose(lower, -exact, atol=1e-6)
    assert sorted({cut["label"] for cut in cuts}) == ["kx", "ky", "kz"]


@pytest.mark.parametrize(
    ("nearest", "width"), [(None, 0.1), (float("nan"), 0.1), (0.03, 0.06), (0.001, 0.01), (2.0, 0.1)]
)
def test_a_band_line_spans_twice_the_distance_to_the_nearest_node(nearest, width):
    assert cut_half_width(nearest) == pytest.approx(width)
