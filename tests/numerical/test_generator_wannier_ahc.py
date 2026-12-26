"""QUEER_WANNIER_AHC: the anomalous Hall conductivity of a Generator Wannier model.

The values are held to exact ones: a Weyl pair's conductivity is the length between its
nodes, a gapped layer's conductance its Chern number, and the numbers with position
matrices the library's on the same mesh. A mesh that has not settled says so.
"""

import json
import re

import numpy as np
import pytest
from numpy.testing import assert_allclose
from qgeom_models import position_table
from test_generator_wannier_steps import write_wsvec
from tight_binding_models import haldane, qwz
from wannier90_files import Wannier90Job
from wannier90_tb import write_tb
from weyl_models import two_node

from queer.compat.generator import wannier_hall
from queer.compat.generator.results import EXIT_FAILED, EXIT_OK, RESULTS_FILENAME
from queer.compat.generator.runner import run
from queer.io.wannier import WannierData, normalized_hopping, recompute_wsvec
from queer.models.wannier import WannierModel
from queer.observables.geometry import chern_number
from queer.observables.integrated import ahc
from queer.physics.constants import E2_H
from queer.physics.operators import hermitian_part

LAYER = haldane(staggered=0.3)
BASE = {"step_type": "QUEER_WANNIER_AHC", "fermi_energy": 0.0, "workers": 1, "ws_correction": "off"}


def stage(directory, model, *, spinors=True, positions=None):
    centres = np.zeros((model.nbnd, 3)) if model.centres is None else model.centres
    win = {"spinors": ".true."} if spinors else {}
    job = Wannier90Job(model.translations, model.hopping_matrices, model.lattice, centres, win=win)
    job.write(directory)
    if positions is not None:
        write_tb(
            directory / "wannier90_tb.dat",
            job.lattice,
            job.translations,
            job.degeneracies,
            job.raw,
            positions,
        )
    return job


def run_step(directory, **settings):
    path = directory / "queer_params.json"
    path.write_text(json.dumps({**BASE, **settings}))
    code = run(None, path, directory, log=lambda line: None)
    return code, json.loads((directory / RESULTS_FILENAME).read_text())


def test_a_weyl_pair_carries_the_length_between_its_nodes(tmp_path):
    model = two_node()
    stage(tmp_path, model)
    code, document = run_step(
        tmp_path, ahc_mesh_spacing_invA=0.4, ahc_tolerance_rel=0.03, ahc_energy_range_eV=[-0.1, 0.1]
    )
    assert code == EXIT_OK, document.get("error")
    block = document["ahc"]
    assert block["status"] == "converged" and block["reason"] is None and block["units"] == "S/cm"
    # The slices between the nodes through the zone boundary, half of the 1 A^-1 zone, carry C.
    plane = chern_number(model, grid=(24, 24, 1), k_start=[0, 0, 0.5], occupied_bands=1)["chern_number"]
    assert round(abs(float(plane))) == 1
    assert block["at_fermi"]["xy"] == pytest.approx(-float(plane) * 0.5 * E2_H * 1e8, rel=0.03)
    assert_allclose([block["at_fermi"]["yz"], block["at_fermi"]["zx"]], 0, atol=1e-6)
    offsets = block["energy_offsets_eV"]
    assert (
        len(offsets) == 21 and offsets[10] == 0.0 and block["sigma_S_cm"]["xy"][10] == block["at_fermi"]["xy"]
    )
    rows = np.loadtxt(tmp_path / "Out" / "ahc.dat")
    assert_allclose(rows[:, 0], offsets, atol=1e-6)
    assert_allclose(rows[:, 3], block["sigma_S_cm"]["xy"], atol=1e-7)
    levels = document["integration"]["levels"]
    assert levels[1]["mesh"] == [2 * n for n in levels[0]["mesh"]] == [32, 32, 32]
    assert {"Out/ahc.dat"} <= {entry["path"] for entry in document["outputs"]}


def test_a_gapped_layer_conducts_its_chern_number(tmp_path):
    model = haldane(staggered=0.2)
    stage(tmp_path, model)
    code, document = run_step(tmp_path, ahc_energy_range_eV=[-0.1, 0.1], ahc_energy_step_meV=50)
    assert code == EXIT_OK, document.get("error")
    block = document["ahc"]
    assert block["status"] == "converged" and block["dimension"] == 2 and block["units"] == "e^2/h"
    plane = chern_number(model, grid=(24, 24, 1), occupied_bands=1)["chern_number"]
    assert block["at_fermi_e2_h"] == pytest.approx(-float(plane), abs=0.01)
    assert block["at_fermi"] is None and "sigma_S_cm" not in block
    assert_allclose(block["layer_normal"], [0, 0, 1], atol=1e-12)
    assert document["integration"]["mesh"][2] == 1


def test_the_position_matrices_of_the_run_enter_the_curvature(tmp_path):
    model = two_node(k0=1.0)
    centres = np.zeros((2, 3))
    raw = position_table(
        np.random.default_rng(5), model.translations, centres, scale=0.05, antihermitian=0.002
    )
    job = stage(tmp_path, model, positions=raw)
    # Wannier90 writes _hr.dat with six decimals: H must come from the file that keeps its digits.
    rounded = re.sub(r"-?\d+\.\d{10}", lambda x: f"{float(x[0]):.6f}", job.hr_text())
    (tmp_path / "wannier90_hr.dat").write_text(rounded)
    settings = {
        "ahc_mesh_spacing_invA": 0.8,
        "ahc_max_refinements": 1,
        "ahc_energy_range_eV": [0, 0.1],
        "ahc_local_refinement": False,
    }
    code, document = run_step(tmp_path, position_operator="full", **settings)
    assert code == EXIT_OK, document.get("error")
    block = document["ahc"]
    assert block["position"]["mode"] == "full" and document["integration"]["mesh"] == [16, 16, 16]
    assert document["approximation"] == document["model"]["approximation"]
    assert document["approximation"].startswith("Full position matrices")
    assert 0 < block["position"]["checks"]["antihermitian_max_A"] < 0.01
    symmetric, _ = hermitian_part(job.translations, raw)
    exact = WannierModel(job.translations, job.raw, lattice=job.lattice, centres=centres, position=symmetric)
    mus = np.asarray(block["energy_offsets_eV"])
    expected = np.asarray(ahc(exact, grid=(16, 16, 16), chemical_potentials=mus)["ahc"])
    got = np.stack([block["sigma_S_cm"][name] for name in ("yz", "zx", "xy")], axis=1)
    reference = np.stack([expected[:, 1, 2], expected[:, 2, 0], expected[:, 0, 1]], axis=1)
    assert_allclose(got, reference, rtol=1e-7, atol=1e-9 * np.abs(reference).max())
    _, centred = run_step(tmp_path, position_operator="diagonal", **settings)
    assert centred["ahc"]["position"]["mode"] == "diagonal"
    assert "diagonal position" in centred["approximation"]
    assert np.abs(np.asarray(centred["ahc"]["sigma_S_cm"]["xy"]) - got[:, 2]).max() > 1e-3 * np.abs(got).max()


def test_the_position_across_a_layer_is_not_held_to_the_centres(tmp_path):
    # The z phase of an orbital half a cell up is undefined: Wannier90 averages +c/2 and -c/2 over k.
    centres = np.array([[0.0, 0.0, 0.5], [1 / 3, 1 / 3, 0.5]]) @ LAYER.lattice
    layer = WannierModel(
        LAYER.translations, LAYER.hopping_matrices, lattice=LAYER.lattice, centres=centres, fermi_energy=0.0
    )
    raw = position_table(np.random.default_rng(7), layer.translations, centres, scale=0.05)
    home = int(np.flatnonzero(~layer.translations.any(axis=1))[0])
    settings = {"position_operator": "full", "ahc_energy_range_eV": [-1, 1], "ahc_energy_step_meV": 100}
    values = []
    for across, along in ((0.0, 0.0), (0.37, 0.0), (0.0, 0.01)):
        written = raw.copy()
        written[home, 0, 0] += np.array([along, 0, across]) @ LAYER.lattice
        stage(tmp_path, layer, positions=written)
        code, document = run_step(tmp_path, **settings)
        if along:
            assert code == EXIT_FAILED and document["error"]["code"] == "queer_position_mismatch"
        else:
            assert code == EXIT_OK, document.get("error")
            assert document["ahc"]["position"]["checks"]["centres_max_A"] < 1e-6
            values.append(document["ahc"]["sigma_e2_h"]["sheet"])
    assert values[0] == values[1]


@pytest.mark.parametrize("wsvec", [True, False])
def test_the_hops_are_placed_by_the_rule_of_wannier90(tmp_path, wsvec):
    # The functions sit off the atoms: another rule than wannier90's would move the hops.
    atoms = tuple(("C", site) for site in np.array([[1 / 3, 1 / 3, 0], [2 / 3, 2 / 3, 0]]) @ LAYER.lattice)
    centres = np.array([[0.05, 0.1, 0], [0.9, 0.7, 0]]) @ LAYER.lattice
    job = Wannier90Job(LAYER.translations, LAYER.hopping_matrices, LAYER.lattice, centres, atoms=atoms)
    job.write(tmp_path)
    data = WannierData(job.translations, job.raw, job.degeneracies)
    images = recompute_wsvec(data, job.centres, job.lattice, job.mp_grid)
    if wsvec:
        write_wsvec(tmp_path, job, job.lattice)
    settings = {
        "ahc_mesh_spacing_invA": 0.5,
        "ahc_max_refinements": 1,
        "ahc_energy_range_eV": [-1, 1],
        "ahc_local_refinement": False,
    }
    values = {}
    for rule in ("auto", "off"):
        code, document = run_step(tmp_path, ws_correction=rule, ahc_energy_step_meV=100, **settings)
        assert code == EXIT_OK, document.get("error")
        values[rule] = np.array(document["ahc"]["sigma_e2_h"]["sheet"])
        if rule == "auto":
            report = document["model"]["ws_correction"]
            assert (report["requested"], report["mode"]) == ("auto", "wsvec_file" if wsvec else "recompute")
            mesh = document["integration"]["mesh"]
    table = normalized_hopping(data, "ws_distance", images)
    model = WannierModel.from_table(*table, lattice=job.lattice, centres=job.centres, hermitize="average")
    expected = ahc(model, grid=mesh, chemical_potentials=document["ahc"]["mu_eV"], dimension=2, plane=(0, 1))
    assert_allclose(values["auto"], np.asarray(expected["ahc"])[:, 0, 1] / E2_H, atol=1e-9)
    assert np.abs(values["auto"] - values["off"]).max() > 1e-3


def test_a_mesh_that_has_not_settled_says_so(tmp_path):
    stage(tmp_path, two_node())
    tight = {"ahc_mesh_spacing_invA": 1.0, "ahc_tolerance_S_cm": 1e-9, "ahc_tolerance_rel": 0}
    code, document = run_step(tmp_path, ahc_max_refinements=1, **tight)
    assert code == EXIT_OK, document.get("error")
    assert document["ahc"]["status"] == "not_converged" and "ahc_max_refinements" in document["ahc"]["reason"]
    assert "ahc_unconverged" in document["warning_codes"]
    assert len(document["integration"]["levels"]) == 2
    code, document = run_step(tmp_path, time_budget_s=1e-6, **tight)
    assert code == EXIT_OK, document.get("error")
    assert "time budget" in document["ahc"]["reason"] and len(document["integration"]["levels"]) == 1
    assert document["ahc"]["change_last_halving"] is None


def test_missing_and_foreign_position_files_are_refused_or_reported(tmp_path):
    model = two_node()
    quick = {"ahc_mesh_spacing_invA": 1.0, "ahc_max_refinements": 1}
    job = stage(tmp_path, model)
    code, document = run_step(tmp_path, position_operator="full", **quick)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_position_unavailable"
    code, document = run_step(tmp_path, **quick)
    assert code == EXIT_OK and document["ahc"]["position"]["mode"] == "diagonal"
    assert "position_diagonal_only" in document["warning_codes"]
    other = job.raw * 1.001
    zeros = np.zeros((*job.raw.shape, 3), complex)
    write_tb(tmp_path / "wannier90_tb.dat", job.lattice, job.translations, job.degeneracies, other, zeros)
    code, document = run_step(tmp_path, **quick)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_position_mismatch"
    assert "differs from wannier90_hr.dat" in document["error"]["message"]


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"ahc_energy_range_eV": [0.1, 0.5]}, "must contain 0"),
        ({"ahc_energy_step_meV": 0.1}, "at most 2001"),
        ({"position_operator": "full", "max_distance": 3.0}, "position_operator = diagonal only"),
        ({"ahc_mesh_spacing_invA": 0.01}, "ahc_mesh_spacing_invA"),
        ({"weyl_max_pairs": 3}, "unknown parameters"),
    ],
)
def test_settings_that_cannot_be_met_are_refused(tmp_path, settings, message):
    stage(tmp_path, two_node())
    code, document = run_step(tmp_path, **settings)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params"
    assert message in document["error"]["message"]


def test_a_model_without_spin_orbit_coupling_is_flagged(tmp_path):
    stage(tmp_path, two_node(), spinors=False)
    code, document = run_step(tmp_path, ahc_mesh_spacing_invA=1.0, ahc_max_refinements=1)
    assert code == EXIT_OK and "ahc_without_spin_orbit" in document["warning_codes"]


def test_a_narrow_peak_is_found_and_the_uniform_mesh_does_not_pretend(tmp_path):
    # A 4 meV gap at a point no mesh holds: conductance 1, a peak 2e-3 of the zone wide.
    model = qwz(2.0 - 2e-3, lattice=np.diag([4.0, 4.0, 20.0]), centres=np.zeros((2, 3)))
    phase = np.exp(-2j * np.pi * (model.translations @ np.array([0.123, 0.377, 0.0])))
    hidden = WannierModel(
        model.translations,
        model.hopping_matrices * phase[:, None, None],
        lattice=model.lattice,
        centres=model.centres,
    )
    stage(tmp_path, hidden)
    # E_F alone decides: with 10 meV steps every other energy lies outside the gap.
    code, document = run_step(tmp_path, ahc_energy_range_eV=[-0.1, 0.1])
    assert code == EXIT_OK, document.get("error")
    block, integration = document["ahc"], document["integration"]
    assert block["status"] == "converged" and abs(block["at_fermi_e2_h"]) == pytest.approx(1.0, abs=0.01)
    assert integration["local_refinement"] is True and block["error_estimate"] <= 0.01
    last = integration["levels"][-1]
    assert last["refinement_depth"] >= 3 and last["points"] > np.prod(last["mesh"])
    code, document = run_step(tmp_path, ahc_energy_range_eV=[-0.1, 0.1], ahc_local_refinement=False)
    assert code == EXIT_OK
    assert document["ahc"]["status"] == "not_converged"
    assert abs(abs(document["ahc"]["at_fermi_e2_h"]) - 1.0) > 0.1


def test_the_splits_of_a_mesh_are_bounded_like_the_mesh(tmp_path, monkeypatch):
    # A tolerance no mesh reaches: only the bound stops the splits.
    monkeypatch.setattr(wannier_hall, "MAX_MESH_POINTS", 400)
    stage(tmp_path, LAYER)
    code, document = run_step(
        tmp_path, ahc_mesh_spacing_invA=0.4, ahc_tolerance_e2_h=1e-9, ahc_tolerance_rel=0
    )
    assert code == EXIT_OK, document.get("error")
    (level,) = document["integration"]["levels"]
    mesh = int(np.prod(level["mesh"]))
    assert mesh <= 400 < 3 * mesh and mesh < level["points"] <= mesh + 400
    assert document["ahc"]["status"] == "not_converged"
