"""Every Wannier step fills the model from the DFT run's electron count, through one classifier.

A QWZ layer whose E_F sits in the conduction band, as on a smeared or doped SCF,
with the WANNIER run's ``.eig`` and NELECT staged: BANDS, TOPOLOGY and BERRY must
all fill one band from the count and report the same refined gap.
"""

import json

import numpy as np
import pytest
from tight_binding_models import qwz
from wannier90_files import Wannier90Job

from queer.compat.generator.results import EXIT_OK, RESULTS_FILENAME
from queer.compat.generator.runner import run

FERMI = 0.3  # inside the conduction band (its minimum is +0.2 eV at Gamma)
MESH = 6


def stage(directory, mass=-1.8):
    model = qwz(mass, centres=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]]))
    Wannier90Job(
        model.translations,
        model.hopping_matrices,
        model.lattice,
        model.centres,
        win={"spinors": ".true."},
        kpoint_path=(
            ("G", (0, 0, 0), "X", (0.5, 0, 0)),
            ("X", (0.5, 0, 0), "M", (0.5, 0.5, 0)),
            ("M", (0.5, 0.5, 0), "G", (0, 0, 0)),
        ),
    ).write(directory)
    g = np.arange(MESH) / MESH
    kpoints = np.stack(np.meshgrid(g, g, [0.0], indexing="ij"), -1).reshape(-1, 3)
    win = directory / "wannier90.win"
    block = "".join(f"{a:.10f} {b:.10f} {c:.10f}\n" for a, b, c in kpoints)
    win.write_text(win.read_text() + "begin kpoints\n" + block + "end kpoints\n")
    rows = []
    for k, point in enumerate(kpoints):
        phases = np.exp(2j * np.pi * (np.asarray(model.translations) @ point))
        energies = np.linalg.eigvalsh(np.tensordot(phases, model.hopping_matrices, axes=1))
        rows += [f"{b + 1:12d}{k + 1:12d}{e:22.12f}\n" for b, e in enumerate(energies)]
    (directory / "wannier90.eig").write_text("".join(rows))


def run_step(directory, step, **settings):
    params = {
        "step_type": step,
        "fermi_energy": FERMI,
        "nelect": 1,
        "workers": 1,
        "ws_correction": "off",
        **settings,
    }
    path = directory / "pythtb_params.json"
    path.write_text(json.dumps(params))
    code = run(None, path, directory, log=lambda line: None)
    return code, json.loads((directory / RESULTS_FILENAME).read_text())


def filling(document, step):
    if step == "QUEER_BANDS":
        return document["electronic"]
    if step == "QUEER_TOPOLOGY":
        return document["topology"]["occupation"]
    return document["berry"]["occupation_info"]


@pytest.mark.parametrize("step", ["QUEER_BANDS", "QUEER_TOPOLOGY", "QUEER_BERRY"])
def test_every_step_fills_from_the_electron_count(tmp_path, step):
    stage(tmp_path)
    code, document = run_step(tmp_path, step)
    assert code == EXIT_OK, document.get("error")
    info = filling(document, step)
    assert info["n_occ"] == 1 and info["n_occ_source"] == "electron_count"
    assert info["electron_count"]["verified"] is True and info["metal"] is False
    # The refined gap: 2|m + 2| at Gamma, which the 6x6 mesh samples exactly.
    assert info["gap_refined"] is True and info["gap_eV"] == pytest.approx(0.4, abs=1e-9)
    assert "fermi_level_in_band" in document["warning_codes"]


def test_bands_and_topology_report_the_same_filling(tmp_path):
    (tmp_path / "bands").mkdir()
    (tmp_path / "topology").mkdir()
    stage(tmp_path / "bands")
    stage(tmp_path / "topology")
    bands = filling(run_step(tmp_path / "bands", "QUEER_BANDS")[1], "QUEER_BANDS")
    topology = filling(run_step(tmp_path / "topology", "QUEER_TOPOLOGY")[1], "QUEER_TOPOLOGY")
    for key in ("n_occ", "n_occ_source", "metal", "electron_count"):
        assert bands[key] == topology[key], key
    assert bands["gap_eV"] == pytest.approx(topology["gap_eV"], abs=1e-9)


# Coarse settings: the note is decided by the filling, before any integration.
QUICK = {
    "QUEER_BERRY": {"berry_mesh": 16, "quantum_metric": False, "path_curvature": False},
    "QUEER_TOPOLOGY": {},
    "QUEER_LZ_HALL": {"lz_scan_mesh": 32, "hall_field_points": 5, "hall_harmonics_max": 5},
}


@pytest.mark.parametrize(
    "step, tail",
    [
        ("QUEER_BERRY", ", but its invariants rest on the Wilson loop's convergence and a Kubo integral"),
        ("QUEER_TOPOLOGY", ", but its invariants rest on the Wilson loop's convergence"),
        ("QUEER_LZ_HALL", ""),
    ],
)
def test_a_four_meV_gap_names_only_what_the_step_computes(tmp_path, step, tail):
    stage(tmp_path, mass=-1.998)
    code, document = run_step(tmp_path, step, **QUICK[step])
    assert code == EXIT_OK, document.get("error")
    pairs = zip(document["warning_codes"], document["warnings"], strict=True)
    (note,) = [message for code, message in pairs if code == "small_gap"]
    head = "bands 1 and 2 come within 4.000 meV: the band set is isolated"
    assert note.startswith(head + tail) and (tail or note == head)
