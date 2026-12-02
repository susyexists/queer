"""QUEER's occupation rules equal the Generator driver's (``tests/oracles``), call for call.

The driver's ``pythtb_occupation`` decides the filling and the gaps of every
PythTB step; :mod:`queer.compat.generator.occupation` is its port. Both run here
on the same synthetic spectra: massive Dirac pairs off any mesh, a touching, a
model whose DFT side carries bands below it, and curvature maps.
"""

import math

import numpy as np
import pytest

from queer.compat.generator import occupation
from queer.physics import topology


def dirac(mass, centre=(0.31, 0.17), velocity=2.0, shift=0.0):
    centre = np.asarray((*centre, 0.0), float)

    def energies(kpoints):
        d = np.asarray(kpoints, float).reshape(-1, 3) - centre
        d -= np.round(d)
        e = np.sqrt(mass**2 + velocity**2 * np.sum(d[:, :2] ** 2, axis=1))
        return np.stack([-e - 1.0, -e, e, e + 1.0], axis=1) - shift

    return energies


def edges_of(module, energies, n=12):
    g = np.arange(n) / n
    mesh = np.stack(np.meshgrid(g, g, [0.0], indexing="ij"), -1).reshape(-1, 3)
    edges = module.BandEdges(4)
    for start in range(0, len(mesh), 29):
        edges.add(mesh[start : start + 29], energies(mesh[start : start + 29]))
    return edges


@pytest.mark.parametrize("mass,shift", [(0.003, 0.0), (0.0, 0.0), (0.0004, 0.0), (0.01, 0.3)])
def test_refined_classification_equals_the_drivers(generator_occupation, mass, shift):
    energies = dirac(mass, shift=shift)
    port, original = edges_of(occupation, energies), edges_of(generator_occupation, energies)
    for kind, column in (("vbm", 1), ("cbm", 2), ("direct", 1)):
        ours = port.starts(kind, column, 1.5 / 12)
        theirs = original.starts(kind, column, 1.5 / 12)
        assert len(ours) == len(theirs) and all(np.array_equal(a, b) for a, b in zip(ours, theirs))
    count = {"n_occ": 2, "verified": True, "nelect": 7.0}
    for occupied in (None, 1, 2):
        ours = occupation.classify_gap(
            port,
            0.02,
            occupied,
            neutral=count,
            refine=lambda n: occupation.refine_edges(energies, port, n, (0, 1), 1 / 12),
        )
        theirs = generator_occupation.classify_gap(
            original,
            0.02,
            occupied,
            neutral=count,
            refine=lambda n: generator_occupation.refine_edges(energies, original, n, (0, 1), 1 / 12),
        )
        assert ours == theirs
        assert occupation.filling_warnings(ours, 0.02) == generator_occupation.filling_warnings(theirs, 0.02)


def _dft(energies, kpoints, below, fermi):
    deep = np.full((len(kpoints), below), -40.0) + 0.1 * np.arange(below)
    return np.concatenate([deep, energies(kpoints) + fermi], axis=1)


@pytest.mark.parametrize("nelect,spinors", [(7, True), (14, False), (7.5, True), (13, False)])
def test_the_electron_count_equals_the_drivers(generator_occupation, nelect, spinors):
    energies = dirac(0.05)
    g = np.arange(6) / 6
    kpoints = np.stack(np.meshgrid(g, g, [0.0], indexing="ij"), -1).reshape(-1, 3)
    dft = _dft(energies, kpoints, 5, 3.0)
    eig = "".join(
        f"{b + 1:12d}{k + 1:12d}{e:22.12f}\n" for k, row in enumerate(dft) for b, e in enumerate(row)
    )
    win_text = "begin kpoints\n" + "".join(f"{a} {b} {c}\n" for a, b, c in kpoints) + "end kpoints\n"
    win = {"keywords": {"exclude_bands": ""}, "dis_win_min": -30.0, "num_wann": 4, "num_bands": 9}
    args = (nelect, spinors, eig, win, win_text, energies, 3.0, 5e-3)
    assert occupation.neutral_filling(*args) == generator_occupation.neutral_filling(*args)


def test_parsing_and_the_bands_below_equal_the_drivers(generator_occupation):
    text = "".join(f"{b:12d}{k:12d}{0.5 * b - k:22.12f}\n" for k in (1, 2, 3) for b in (1, 2, 3, 4))
    np.testing.assert_array_equal(occupation.parse_eig(text), generator_occupation.parse_eig(text))
    for spec in ("1-3, 7 9-10", "", None, "4"):
        assert occupation.parse_index_list(spec) == generator_occupation.parse_index_list(spec)
    e = occupation.parse_eig(text)
    for args in ((None, -1.0, None), ("1-2", -2.5, 4), ("1-2, 4", None, 4), ("1-4, 9-12", -10.0, 2)):
        assert occupation.bands_below_model(e, *args) == generator_occupation.bands_below_model(e, *args)


@pytest.mark.parametrize("mode", ["bands", "fermi"])
def test_curvature_checks_equal_the_drivers(generator_occupation, mode):
    rng = np.random.default_rng(11)
    omega = rng.normal(size=(30, 30))
    omega[4, 7] = 900.0
    integral = float(omega.sum() / (30 * 30 * 2 * math.pi))
    for wilson in (None, {"chern": -1.0002, "converged": True}, {"chern": -0.4, "converged": False}):
        for gapped in (False, True):
            args = (mode, integral, omega, 6.6e4, [1.73, 1.6], wilson, gapped)
            assert occupation.curvature_checks(*args) == generator_occupation.curvature_checks(*args)


def test_steep_midpoints_equal_the_drivers(generator_occupation):
    rng = np.random.default_rng(5)
    t = np.sort(np.concatenate([[0.0], rng.uniform(0, 1, 30)]))
    phases = np.cumsum(rng.normal(scale=0.6, size=len(t)))
    for everywhere in (False, True):
        np.testing.assert_array_equal(
            topology.steep_midpoints(t, phases, everywhere),
            generator_occupation.steep_midpoints(t, phases, everywhere),
        )


STEPS = ("PYTHTB_BERRY", "QUEER_BERRY", "QUEER_TOPOLOGY", "QUEER_LZ_HALL", "QUEER_QGEOM")


@pytest.mark.parametrize("step", STEPS)
def test_the_small_gap_note_equals_the_drivers(generator_occupation, step):
    for isolated, gap in ((True, 0.861), (True, 4.999), (True, 5.0), (False, 0.2)):
        info = {"isolated": isolated, "isolation_meV": gap}
        ours = occupation.small_gap_warnings(145, info, step)
        assert ours == generator_occupation.small_gap_warnings(145, info, step)
        assert len(ours) == int(isolated and gap < 5.0)
    (note,) = occupation.small_gap_warnings(145, {"isolated": True, "isolation_meV": 0.861}, step)
    # Only BERRY integrates over a mesh, and LZ_HALL has no invariant.
    assert ("Kubo" in note) == step.endswith("BERRY")
    assert ("Wilson" in note) == step.endswith(("BERRY", "TOPOLOGY"))


def test_every_driver_message_has_a_stable_code(generator_occupation):
    gapped = {"isolated": True, "isolation_meV": 0.861}
    messages = [note for step in STEPS for note in generator_occupation.small_gap_warnings(145, gapped, step)]
    info = {"electron_count": {"nelect": 345.0, "n_occ": 145, "verified": True}, "n_occ": 145}
    messages += generator_occupation.filling_warnings(
        {**info, "n_occ_source": "electron_count", "vbm_eV": -0.0371, "cbm_eV": -0.0348}, 0.02
    )
    messages += generator_occupation.filling_warnings(
        {"electron_count": {"n_occ": None, "reason": "no .eig"}, "n_occ": 145}, 0.02
    )
    messages += generator_occupation.filling_warnings(
        {"electron_count": {"n_occ": 145, "verified": True, "metallic": True}, "n_occ": None}, 0.02
    )
    messages += generator_occupation.filling_warnings(
        {**info, "n_occ": 144, "n_occ_source": "user", "electron_count_disagrees": True}, 0.02
    )
    omega = np.zeros((10, 10))
    omega[0, 0] = 400.0
    for wilson, mode, gapped in (
        ({"chern": -1.0, "converged": True}, "bands", False),
        ({"chern": -0.3, "converged": False}, "bands", False),
        (None, "fermi", True),
    ):
        messages += generator_occupation.curvature_checks(
            mode, 2.07, omega, 6.6e4, [1.7, 1.7], wilson, gapped
        )[1]
    codes = [occupation.warning_code(message) for message in messages]
    assert sorted(set(codes)) == sorted(code for code, _ in occupation.WARNING_CODES)
