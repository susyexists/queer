"""The layer figures of QUEER_WANNIER_PHOTOCURRENT: symmetry-reduced meshes, gap, bands, topology, spin.

A reduced mesh must give the spectra and maps of the full one, and the Chern number and the spin are
held to models where both are known. A layer in a field is a model with the field in it, as a DFT run
in that field leaves it: the step is only told the field, which must change no number.
"""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from test_generator_wannier_photocurrent import BASE, PARTS, film, grid, run_step, spectra, stage

from queer.compat.generator import wannier_film
from queer.compat.generator.results import EXIT_FAILED, EXIT_OK
from queer.compat.generator.wannier_film import spin_window, zone_outline
from queer.models.wannier import WannierModel
from queer.observables.topology import wilson_plane

TRIANGULAR = np.array([[3.0, 0, 0], [-1.5, 1.5 * np.sqrt(3), 0], [0, 0, 20.0]])
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def turn(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def magnetic_layer(order="interleaved", exchange=0.1):
    """Two s-like spinor layers of a triangular lattice, 5 A apart, with opposite moments along z.

    With h(k) one layer's Rashba, exchange and warping terms and V half the potential step of a field,
    H = e(k) + tz (h + V) + D(k) tx + f(k) ty, whose levels are e +- sqrt(D^2 + f^2 + (|h| +- V)^2).
    The gap therefore closes only where D = f = 0 and |h| = V: on three points related by threefold
    rotation, then on their opposites, where the warping makes |h| larger. Between the two fields the
    Chern number is 3 in size, and 0 outside.
    """
    first = [(1, 0, 0), (0, 1, 0), (-1, -1, 0)]
    second = [(1, 2, 0), (-2, -1, 0), (1, -1, 0)]
    steps = [(0, 0, 0)]
    steps += [tuple(sign * n for n in step) for sign in (1, -1) for step in (*first, *second)]
    hopping = np.zeros((13, 2, 2, 2, 2), complex)  # R, layer, layer, spin, spin
    hopping[0, 0, 0], hopping[0, 1, 1] = exchange * SIGMA[2].real, -exchange * SIGMA[2].real
    hopping[0, 0, 1] = hopping[0, 1, 0] = 0.1 * np.eye(2)
    for number, step in enumerate(steps[1:], 1):
        warp = 1 if number <= 6 else -1
        if (number - 1) % 6 >= 3:
            hopping[number, 0, 1], hopping[number, 1, 0] = 0.03 * warp * np.eye(2), -0.03 * warp * np.eye(2)
            continue
        d = np.array(step) @ TRIANGULAR
        d = d / np.linalg.norm(d)
        within = 0.05j * (SIGMA[0] * d[1] - SIGMA[1] * d[0]) + 0.06j * warp * SIGMA[2]
        for layer, sign in enumerate((1, -1)):
            hopping[number, layer, layer] = -0.09 * np.eye(2) + sign * within
        hopping[number, 0, 1] = hopping[number, 1, 0] = -0.05 * np.eye(2)
    table = hopping.transpose(0, 1, 3, 2, 4).reshape(13, 4, 4)
    reverse = [0, *range(7, 13), *range(1, 7)]
    assert_allclose(table, table[reverse].conj().swapaxes(1, 2), atol=1e-15)
    # Inversion times time reversal joins (layer, spin) to (other layer, other spin) at the opposite step.
    flip = np.kron([[0, 1], [1, 0]], [[0, 1], [-1, 0]])
    assert_allclose(table, flip @ table[reverse].conj() @ flip.T, atol=1e-15)
    centres = np.repeat([[0.0, 0, 7.5], [0.0, 0, 12.5]], 2, axis=0)
    if order == "blocked":
        place = [0, 2, 1, 3]
        table, centres = table[:, place][:, :, place], centres[place]
    return steps, table, centres


def stage_layer(directory, order="interleaved", field=0.0, **kwargs):
    """Stage :func:`magnetic_layer` with the potential step of ``field`` (mV/A) between its two layers."""
    steps, table, centres = magnetic_layer(order, **kwargs)
    table[0] += np.diag(1e-3 * field * (centres[:, 2] - 10.0))
    atoms = (("Mn", (0.0, 0.0, 7.5)), ("Mn", (0.0, 0.0, 12.5)))
    stage(directory, steps, table, TRIANGULAR, centres, atoms=atoms, mp_grid=(6, 6, 1))
    return WannierModel(steps, table, lattice=TRIANGULAR, centres=centres)


LAYER = {
    "occupied_bands": 2,
    "photocurrent_energy_range_eV": [0.0, 2.0],
    "photocurrent_broadening_meV": 100.0,
    "photocurrent_mesh_spacing_invA": 0.4,
}


@pytest.mark.parametrize("field, order", [(0.0, 12), (20.0, 6)])
def test_one_point_per_orbit_gives_the_spectra_and_maps_of_the_full_mesh(tmp_path, field, order):
    settings = {**LAYER, "dft_field_eV_A": 1e-3 * field, "photocurrent_map_energies_eV": [0.7, 1.1]}
    found = {}
    for name, reduced in (("full", False), ("reduced", True)):
        stage_layer(tmp_path / name, field=field)
        code, document = run_step(tmp_path / name, photocurrent_use_symmetry=reduced, **settings)
        assert code == EXIT_OK, document.get("error")
        found[name] = document
    full, reduced = found["full"], found["reduced"]
    symmetry = reduced["photocurrent"]["symmetry"]
    assert symmetry["reduced"] and not full["photocurrent"]["symmetry"]["reduced"]
    assert symmetry["operations"] == order, symmetry
    levels = reduced["integration"]["levels"]
    assert levels[0]["computed_points"] == levels[0]["points"]
    assert levels[1]["computed_points"] < 0.45 * levels[1]["new_points"]
    assert levels[1]["new_points"] == full["integration"]["levels"][1]["computed_points"]
    expected, values = spectra(tmp_path / "full")[1], spectra(tmp_path / "reduced")[1]
    maps = [np.load(tmp_path / name / "Out" / "photocurrent_maps.npz") for name in ("full", "reduced")]
    for tensor in PARTS:
        scale = scale_of(expected, tensor)
        for component, line in expected[tensor].items():
            assert_allclose(values[tensor][component], line, atol=2e-5 * scale)
        first, second = maps[0][tensor], maps[1][tensor]
        largest = max(np.abs(first).max(), np.abs(maps[0][PARTNER[tensor]]).max())
        assert_allclose(second, first, atol=2e-5 * largest)


PARTNER = {
    "shift": "magnetic_shift",
    "magnetic_shift": "shift",
    "injection": "magnetic_injection",
    "magnetic_injection": "injection",
}


def scale_of(values, tensor):
    """The larger of a tensor and its partner in the same unit, and 1e-3 where symmetry forbids both."""
    lines = [line for name in (tensor, PARTNER[tensor]) for line in values[name].values()]
    return max(1e-3, *(np.abs(line).max() for line in lines))


def test_the_field_of_the_dft_run_rules_out_turning_the_layer_over_and_changes_no_number(tmp_path):
    # So weak a field moves the levels by less than the symmetry's tolerance.
    settings = {**LAYER, "photocurrent_use_symmetry": True}
    found = {}
    for name, told in (
        ("untold", {}),
        ("told", {"dft_field_eV_A": 5e-5}),
        ("reversed", {"dft_field_eV_A": -5e-5}),
    ):
        stage_layer(tmp_path / name, field=0.05)
        code, document = run_step(tmp_path / name, **settings, **told)
        assert code == EXIT_OK, document.get("error")
        assert document["photocurrent"]["dft_field_eV_A"] == told.get("dft_field_eV_A")
        found[name] = document["photocurrent"]
    assert found["untold"]["symmetry"]["operations"] == 12
    assert found["untold"]["tensors"]["shift"]["zero_by_symmetry"]
    for name in ("told", "reversed"):
        assert found[name]["symmetry"]["operations"] == 6
        assert not found[name]["tensors"]["shift"]["zero_by_symmetry"]
    # Without the averaging nothing but the report knows the field.
    values = []
    for told in ({}, {"dft_field_eV_A": 5e-5}):
        code, document = run_step(tmp_path / "told", **LAYER, **told)
        assert code == EXIT_OK, document.get("error")
        values.append(spectra(tmp_path / "told")[1])
    for tensor in PARTS:
        for component, line in values[0][tensor].items():
            assert_allclose(values[1][tensor][component], line, rtol=0, atol=0)


@pytest.mark.parametrize("field, chern", [(0.0, 0), (60.0, 0), (90.0, 3), (120.0, 0)])
def test_the_gap_and_the_chern_number_are_the_models_own(tmp_path, monkeypatch, field, chern):
    # The refinement, not the first cells, must find the spots of curvature.
    monkeypatch.setattr(wannier_film, "BERRY_SPACING_INVA", 0.05)
    model = stage_layer(tmp_path, field=field)
    code, document = run_step(tmp_path, dft_field_eV_A=1e-3 * field, **LAYER)
    assert code == EXIT_OK, document.get("error")
    found = document["photocurrent"]["topology"]
    levels = model.energies(grid((60, 60, 1)))
    assert 0 < found["direct_gap_meV"] <= 1e3 * np.min(levels[2] - levels[1]) + 1e-6
    assert found["occupied_bands"] == 2 and found["chern_converged"] and abs(found["chern"]) == chern
    expected = wilson_plane(model, 2, 0.0, occupied_bands=2, loop_points=41, transverse_points=60)
    if bool(expected["converged"]):
        assert found["chern"] == int(expected["chern"])
    cells = tmp_path / "Out" / "photocurrent_berry.npz"
    assert cells.exists() == bool(chern) == ("berry" in found)
    if not chern:
        return
    assert found["berry"]["integral_over_2pi"] == pytest.approx(found["chern"], abs=0.02)
    cells = np.load(cells)
    assert cells["cell_sides"].prod(axis=1).sum() == pytest.approx(1.0, abs=1e-12)
    outline = np.linalg.norm(zone_outline(cells["reciprocal"]), axis=1).max()
    assert np.linalg.norm(cells["k_cartesian"], axis=1).max() < outline * (1 + 1e-9)


def test_the_bands_along_the_path_are_the_models(tmp_path):
    model = stage_layer(tmp_path, field=60.0)
    path = {"segments": [["G", [0, 0, 0], "M", [0.5, 0, 0]], ["M", [0.5, 0, 0], "K", [1 / 3, 1 / 3, 0]]]}
    code, document = run_step(tmp_path, kpath=path, **LAYER)
    assert code == EXIT_OK, document.get("error")
    assert "plot_skipped" not in document["warning_codes"]
    assert (tmp_path / "Out" / "photocurrent_bands.png").stat().st_size > 0
    bands = json.loads((tmp_path / "Out" / "photocurrent_bands.json").read_text())
    assert bands["first_band"] == 1 and bands["filled_shown"] == 2
    energies = np.array(bands["energies_eV"])
    assert energies.shape == (4, len(bands["k_distance"]))
    ends = model.energies(np.array([[0.0, 0, 0], [1 / 3, 1 / 3, 0]]))
    assert_allclose(energies[:, [0, -1]], ends, atol=1e-5)


def test_the_gap_map_and_edge_maps_come_from_the_edge_bands(tmp_path):
    model = stage_layer(tmp_path)
    code, document = run_step(
        tmp_path, photocurrent_map_energies_eV=[0.7, 1.1], photocurrent_map_transitions="edges", **LAYER
    )
    assert code == EXIT_OK, document.get("error")
    gap = np.load(tmp_path / "Out" / "photocurrent_gap.npz")
    levels = model.energies(grid((*gap["mesh"].tolist(), 1)))
    assert_allclose(gap["gap_eV"].ravel(), levels[2] - levels[1], atol=1e-8)
    # Two filled and two empty bands in pairs: the edges are every transition.
    assert (tmp_path / "Out" / "photocurrent_maps.png").stat().st_size > 0
    assert "plot_skipped" not in document["warning_codes"]
    edges = np.load(tmp_path / "Out" / "photocurrent_maps.npz")["magnetic_injection"]
    stage_layer(tmp_path / "all")
    run_step(tmp_path / "all", photocurrent_map_energies_eV=[0.7, 1.1], **LAYER)
    every = np.load(tmp_path / "all" / "Out" / "photocurrent_maps.npz")["magnetic_injection"]
    assert_allclose(edges, every, rtol=1e-6, atol=1e-9 * np.abs(every).max())
    # A field splits the pairs: one band on each side is then less than all.
    stage_layer(tmp_path / "field", field=40.0)
    maps = {"photocurrent_map_energies_eV": [0.7, 1.1]}
    run_step(tmp_path / "field", photocurrent_map_transitions="edges", **maps, **LAYER)
    part = np.load(tmp_path / "field" / "Out" / "photocurrent_maps.npz")["magnetic_injection"]
    run_step(tmp_path / "field", **maps, **LAYER)
    whole = np.load(tmp_path / "field" / "Out" / "photocurrent_maps.npz")["magnetic_injection"]
    assert np.abs(whole - part).max() > 0.05 * np.abs(whole).max()


@pytest.mark.parametrize("order", ["interleaved", "blocked"])
def test_the_spin_on_a_contour_is_the_states_spin_in_either_order(tmp_path, order):
    stage_layer(tmp_path, order, field=40.0)
    code, document = run_step(tmp_path, photocurrent_spin_energy_eV=0.45, **LAYER)
    assert code == EXIT_OK, document.get("error")
    report = document["photocurrent"]["spin"]
    assert report["function_order"] == order and report["approximate"] is True
    assert (tmp_path / "Out" / "photocurrent_spin.png").stat().st_size > 0
    assert "plot_skipped" not in document["warning_codes"]
    data = np.load(tmp_path / "Out" / "photocurrent_spin.npz")
    steps, table, centres = magnetic_layer("interleaved")
    table = np.array(table)
    table[0] += np.diag(0.04 * (centres[:, 2] - 10.0))
    operators = 0.5 * np.array([np.kron(np.eye(2), s) for s in SIGMA])
    checked = 0
    for k, band, spin in list(zip(data["k_cartesian"], data["band"], data["spin_hbar"]))[::15]:
        phase = np.exp(1j * (np.array(steps) @ TRIANGULAR)[:, :2] @ k)
        levels, states = np.linalg.eigh(np.einsum("r,rij->ij", phase, table))
        assert levels[band - 1] == pytest.approx(0.45, abs=5e-3)
        if np.sort(np.abs(levels - levels[band - 1]))[1] > 0.06:
            state = states[:, band - 1]
            assert_allclose(spin, np.einsum("i,aij,j->a", state.conj(), operators, state).real, atol=1e-6)
            checked += 1
    assert checked > 3


def test_the_spin_figure_looks_at_the_contours_closed_around_gamma():
    angle = np.linspace(0.0, 2.0 * np.pi, 41)
    ring = np.column_stack((np.cos(angle), np.sin(angle)))
    pocket = np.array([3.0, 0.0]) + 0.2 * ring
    assert spin_window([0.3 * ring, 0.1 * ring, pocket]) == pytest.approx(0.39)
    assert spin_window([0.3 * ring[:30], pocket]) is None


@pytest.mark.usefixtures("coarse_berry_map")
def test_a_model_without_spinors_says_why_it_has_no_spin(tmp_path):
    model, centres, raw = film()
    stage(tmp_path, model.translations, model.hopping_matrices, model.lattice, centres, raw, win={})
    code, document = run_step(tmp_path, photocurrent_spin_energy_eV=1.0)
    assert code == EXIT_OK, document.get("error")
    assert "not spinors" in document["photocurrent"]["spin"]["skipped"]
    assert "photocurrent_spin_skipped" in document["warning_codes"]


@pytest.mark.parametrize(
    "settings, message",
    [
        # A field comes with the model: the step adds none.
        ({"photocurrent_film_field_mV_A": 10.0}, "unknown parameters"),
        ({"photocurrent_field_range_mV_A": [0.0, 10.0]}, "unknown parameters"),
        ({"dft_field_eV_A": "strong"}, "dft_field_eV_A"),
        ({"photocurrent_map_transitions": "some"}, "all, edges"),
    ],
)
def test_layer_settings_that_cannot_be_met_are_refused(tmp_path, settings, message):
    stage_layer(tmp_path)
    code, document = run_step(tmp_path, **{**LAYER, **settings})
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params", document.get("error")
    assert message in document["error"]["message"]


@pytest.mark.usefixtures("coarse_berry_map")
def test_a_symmetry_that_cannot_be_used_only_warns(tmp_path):
    model, centres, raw = film()
    stage(tmp_path, model.translations, model.hopping_matrices, model.lattice, centres, raw)
    code, document = run_step(tmp_path, photocurrent_use_symmetry=True)
    assert code == EXIT_OK, document.get("error")
    assert "photocurrent_symmetry_unused" in document["warning_codes"]
    levels = document["integration"]["levels"]
    assert all(level["computed_points"] == level["new_points"] for level in levels)
    assert BASE["photocurrent_max_refinements"] == len(levels) - 1


def test_the_zone_of_a_triangular_lattice_is_a_hexagon():
    basis = (2 * np.pi * np.linalg.inv(TRIANGULAR).T)[:2, :2]
    ring = zone_outline(basis)
    assert len(ring) == 7
    assert_allclose(np.linalg.norm(ring, axis=1), np.linalg.norm(basis[0]) / np.sqrt(3), rtol=1e-9)
