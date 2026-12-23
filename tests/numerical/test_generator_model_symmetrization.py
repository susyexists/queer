"""``symmetrize_model`` on QUEER_WEYL: the staged model keeps its run's symmetries exactly, or says why not."""

import json

import numpy as np
from symmetric_models import ATOMS, LATTICE, SCREW, SPECIES, find_operation, hermitian_noise, symmetric
from wannier90_files import Wannier90Job

from queer.compat.generator.results import EXIT_OK, RESULTS_FILENAME
from queer.compat.generator.runner import run

SETTINGS = {
    "step_type": "QUEER_WEYL",
    "fermi_energy": 0.0,
    "workers": 1,
    "ws_correction": "off",
    "weyl_mesh_spacing_invA": 0.6,
    "occupied_bands": 16,
    # The search itself is not under test: one seed, no second mesh.
    "weyl_max_seeds": 1,
    "weyl_offset_pass": False,
    "weyl_mesh_refinements": 0,
}


def stage(directory, centres=None, seed=7):
    rng = np.random.default_rng(seed)
    vectors, matrices = symmetric(rng, find_operation(*SCREW))
    noisy = matrices + 2e-5 * hermitian_noise(rng, vectors, matrices.shape[1])
    # Off by as much as a .win's seven decimals leave the atoms of a real structure.
    atoms = ATOMS @ LATTICE + np.random.default_rng(seed + 1).uniform(-5e-8, 5e-8, size=ATOMS.shape)
    if centres is None:  # functions near their atoms, as maximal localisation leaves them
        centres = np.repeat(atoms, 8, axis=0) + rng.normal(scale=0.05, size=(32, 3))
    Wannier90Job(
        vectors,
        noisy,
        LATTICE,
        centres,
        mp_grid=(4, 4, 4),
        win={"spinors": ".true."},
        atoms=tuple(zip(SPECIES, atoms, strict=True)),
    ).write(directory)


def run_step(directory, **settings):
    path = directory / "pythtb_params.json"
    path.write_text(json.dumps({**SETTINGS, **settings}))
    code = run(None, path, directory, log=lambda line: None)
    return code, json.loads((directory / RESULTS_FILENAME).read_text())


def test_the_model_keeps_the_screw_of_its_levels_exactly(tmp_path):
    stage(tmp_path)
    code, document = run_step(tmp_path, symmetrize_model=True)
    assert code == EXIT_OK, document.get("error")
    block = document["model_symmetrization"]
    assert block["applied"] is True, block.get("reason")
    kept = [(op["rotation"], op["antiunitary"]) for op in block["operations"]]
    assert kept == [(np.eye(3, dtype=int).tolist(), False), ([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], False)]
    assert block["residual"] < 1e-12 and block["mesh_shift_meV"] < 0.5
    assert block["rounds"] == 1 and block["uncorrected_rounds"] == 0
    assert 1e-9 < block["atom_shift_A"] < 1e-7
    before = document["validation"]["symmetry"]
    after = block["symmetry_after"]
    assert before["operations"] == after["operations"] == 2
    assert before["max_meV"] > 1e-2 and after["max_meV"] < 1e-6
    assert "model_not_symmetrized" not in document["warning_codes"]
    assert document["weyl"]["applicable"] is True


def test_functions_between_the_atoms_are_left_as_they_are(tmp_path):
    middle = 0.5 * (ATOMS[0] + ATOMS[2]) @ LATTICE
    stage(tmp_path, centres=np.repeat(middle[None, :], 32, axis=0))
    code, document = run_step(tmp_path, symmetrize_model=True)
    assert code == EXIT_OK, document.get("error")
    block = document["model_symmetrization"]
    assert block["applied"] is False and "between atoms" in block["reason"]
    assert "model_not_symmetrized" in document["warning_codes"]
    assert document["weyl"]["applicable"] is True


def test_without_the_setting_the_model_is_not_touched(tmp_path):
    stage(tmp_path)
    code, document = run_step(tmp_path)
    assert code == EXIT_OK, document.get("error")
    assert "model_symmetrization" not in document
