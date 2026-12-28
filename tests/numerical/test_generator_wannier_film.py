"""The layer figures of QUEER_WANNIER_PHOTOCURRENT: symmetry-reduced meshes, field sweep, gap, bands, spin.

A reduced mesh must give the spectra and maps of the full one, a sweep must repeat at each field
what the step computes at that field alone, and the Chern number and the spin are held to models
where both are known.
"""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from test_generator_wannier_photocurrent import BASE, PARTS, film, grid, run_step, spectra, stage

from queer.compat.generator import wannier_film
from queer.compat.generator.results import EXIT_FAILED, EXIT_OK
from queer.compat.generator.wannier_film import from_the_ends, spin_window, zone_outline
from queer.models.wannier import WannierModel
from queer.observables.nonlinear import photocurrent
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


def stage_layer(directory, order="interleaved", **kwargs):
    steps, table, centres = magnetic_layer(order, **kwargs)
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
    settings = {**LAYER, "photocurrent_film_field_mV_A": field, "photocurrent_map_energies_eV": [0.7, 1.1]}
    found = {}
    for name, reduced in (("full", False), ("reduced", True)):
        stage_layer(tmp_path / name)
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


def test_a_sweep_repeats_the_step_at_each_field_and_finds_the_transition(tmp_path, monkeypatch):
    # The refinement, not the first cells, must find the spots of curvature.
    monkeypatch.setattr(wannier_film, "BERRY_SPACING_INVA", 0.05)
    settings = {**LAYER, "photocurrent_use_symmetry": True}
    model = stage_layer(tmp_path / "sweep")
    code, document = run_step(
        tmp_path / "sweep",
        photocurrent_field_range_mV_A=[0.0, 120.0],
        photocurrent_field_step_mV_A=30.0,
        **settings,
    )
    assert code == EXIT_OK, document.get("error")
    sweep = document["photocurrent"]["field_sweep"]
    assert sweep["complete"] and [row["field_mV_A"] for row in sweep["fields"]] == [0, 30, 60, 90, 120]
    assert sweep["mesh"] == document["integration"]["levels"][0]["mesh"]
    data = np.load(tmp_path / "sweep" / "Out" / "photocurrent_field.npz")
    height = np.array([7.5, 7.5, 12.5, 12.5]) - 10.0
    for row in sweep["fields"]:
        table = np.array(model.hopping_matrices)
        home = int(np.flatnonzero(~model.translations.any(axis=1))[0])
        table[home] += np.diag(1e-3 * row["field_mV_A"] * height)
        moved = WannierModel(model.translations, table, lattice=TRIANGULAR, centres=model.centres)
        levels = moved.energies(grid((60, 60, 1)))
        assert row["direct_gap_meV"] <= 1e3 * np.min(levels[2] - levels[1]) + 1e-6
        expected = wilson_plane(moved, 2, 0.0, occupied_bands=2, loop_points=41, transverse_points=60)
        if row["chern_converged"] and bool(expected["converged"]):
            assert row["chern"] == int(expected["chern"])
    # The same field on its own, on the sweep's mesh in full.
    stage_layer(tmp_path / "alone")
    alone = {**LAYER, "photocurrent_film_field_mV_A": 60.0, "photocurrent_mesh_spacing_invA": 0.4}
    code, document = run_step(tmp_path / "alone", time_budget_s=1e-6, **alone)
    assert code == EXIT_OK and document["integration"]["mesh"] == sweep["mesh"]
    values = spectra(tmp_path / "alone")[1]
    for tensor in PARTS:
        size = scale_of(values, tensor)
        for position, component in enumerate(data[f"{tensor}_components"].tolist()):
            assert_allclose(data[tensor][2, :, position], values[tensor][component], atol=2e-5 * size)
    written = json.loads((tmp_path / "sweep" / "Out" / "photocurrent_field.json").read_text())
    assert set(written["tensors"]) == set(sweep["components"]) and len(written["fields"]) == 5
    found = [(row["field_mV_A"], row["direct_gap_meV"], row["chern"]) for row in sweep["fields"]]
    assert [abs(chern) for *_, chern in found] == [0, 0, 0, 3, 0], found
    assert len(sweep["transitions"]) == 2, sweep["transitions"]
    berry = sweep["berry"]
    assert berry["field_mV_A"] == 90
    assert berry["integral_over_2pi"] == pytest.approx(sweep["transitions"][0]["to_chern"], abs=0.02)
    cells = np.load(tmp_path / "sweep" / "Out" / "photocurrent_berry.npz")
    assert cells["cell_sides"].prod(axis=1).sum() == pytest.approx(1.0, abs=1e-12)
    outline = np.linalg.norm(zone_outline(cells["reciprocal"]), axis=1).max()
    assert np.linalg.norm(cells["k_cartesian"], axis=1).max() < outline * (1 + 1e-9)


def in_field(model, field):
    """``model`` of :func:`magnetic_layer` with ``field`` (mV/A) across its two layers."""
    table = np.array(model.hopping_matrices)
    home = int(np.flatnonzero(~model.translations.any(axis=1))[0])
    table[home] += np.diag(1e-3 * field * (np.array([7.5, 7.5, 12.5, 12.5]) - 10.0))
    return WannierModel(model.translations, table, lattice=TRIANGULAR, centres=model.centres)


def test_a_sweep_at_a_held_level_dopes_the_layer_and_keeps_its_own_gaps(tmp_path):
    settings = {
        **LAYER,
        "photocurrent_film_field_mV_A": 30.0,
        "photocurrent_field_range_mV_A": [30.0, 60.0],
        "photocurrent_field_step_mV_A": 30.0,
    }
    found = {}
    for name, height in (("own", None), ("held", 200.0)):
        model = stage_layer(tmp_path / name)
        code, document = run_step(tmp_path / name, **settings, photocurrent_field_level_meV=height)
        assert code == EXIT_OK, document.get("error")
        arrays = np.load(tmp_path / name / "Out" / "photocurrent_field.npz")
        found[name] = document["photocurrent"]["field_sweep"], arrays
    (own, neutral), (held, arrays) = found["own"], found["held"]
    # The level counts from the valence top of the step's own field, also at the other field.
    top = float(in_field(model, 30.0).energies(grid((90, 90, 1)))[1].max())
    assert "level_eV" not in own and held["level_eV"] == pytest.approx(top + 0.2, abs=2e-3)
    for row, before in zip(held["fields"], own["fields"], strict=True):
        assert (row["filling"], before["filling"]) == ("fermi", "bands")
        assert row["chern"] == before["chern"]
        assert row["direct_gap_meV"] == pytest.approx(before["direct_gap_meV"], abs=1e-9)
    names = arrays["shift_components"].tolist()
    for number, field in enumerate((30.0, 60.0)):
        expected = photocurrent(
            in_field(model, field),
            arrays["omega_eV"],
            eta=0.1,
            kpoints=grid(held["mesh"]),
            chemical_potential=held["level_eV"],
            degeneracy_tol=1e-6,
            sheet_axis=2,
        )["sheet_shift_current"]
        wanted = np.stack(
            [expected[(slice(None), *("xyz".index(x) for x in text))] for text in names], axis=1
        )
        size = np.abs(wanted).max()
        assert_allclose(arrays["shift"][number], wanted, atol=5e-3 * size)
        assert np.abs(arrays["shift"][number] - neutral["shift"][number]).max() > 0.05 * size


def test_a_held_level_needs_to_know_the_filled_bands(tmp_path):
    # A strong exchange leaves this layer no gap at its Fermi level.
    settings = {**LAYER, "photocurrent_field_range_mV_A": [0.0, 30.0], "photocurrent_field_step_mV_A": 30.0}
    settings["occupied_bands"] = None
    stage_layer(tmp_path)
    code, document = run_step(tmp_path, **settings, photocurrent_field_level_meV=10.0, fermi_energy=0.3)
    assert code == EXIT_OK, document.get("error")
    sweep = document["photocurrent"]["field_sweep"]
    assert ("level_eV" in sweep) != ("photocurrent_level_unused" in document["warning_codes"])
    assert "level_eV" not in sweep


def test_a_sweep_says_what_the_last_halving_did_at_each_field(tmp_path):
    settings = {
        **LAYER,
        "photocurrent_use_symmetry": True,
        "photocurrent_tolerance_rel": 1e-9,
        "photocurrent_field_range_mV_A": [30.0, 60.0],
        "photocurrent_field_step_mV_A": 30.0,
    }
    found = {}
    for name, refinements, broadening in (("half", 1, 100.0), ("fine", 2, 100.0), ("sharp", 2, 5.0)):
        stage_layer(tmp_path / name)
        limits = {"photocurrent_max_refinements": refinements, "photocurrent_broadening_meV": broadening}
        code, document = run_step(tmp_path / name, **{**settings, **limits})
        assert code == EXIT_OK, document.get("error")
        arrays = np.load(tmp_path / name / "Out" / "photocurrent_field.npz")
        found[name] = document, document["photocurrent"]["field_sweep"], arrays
    (document, sweep, arrays), half = found["fine"], found["half"]
    first = half[1]["mesh"]
    assert sweep["mesh"] == [2 * n if n > 1 else 1 for n in first]
    assert half[1]["error_per_change"] == pytest.approx(1 / 3, abs=1e-4)
    before, last = (level["change"] for level in document["integration"]["levels"][1:])
    assert min(abs(sweep["error_per_change"] - last[name] / before[name]) for name in PARTS) < 1e-4
    resolved = arrays["omega_eV"] >= 0.1 - 1e-12
    for number, row in enumerate(sweep["fields"]):
        for tensor in PARTS:
            moved = np.abs(arrays[tensor][number] - half[2][tensor][number])[resolved].max()
            size = scale_of({name: {"": arrays[name][number]} for name in PARTS}, tensor)
            assert row["change_last_halving"][tensor] == pytest.approx(float(moved), abs=float(1e-3 * size))
    # Nothing halves an odd mesh, and one of 14 points a side cannot carry lines 5 meV wide.
    if first[0] % 2:
        assert all(row["change_last_halving"] is None and row["settled"] is None for row in half[1]["fields"])
    assert "photocurrent_sweep_unconverged" in found["sharp"][0]["warning_codes"]
    assert not all(row["settled"] for row in found["sharp"][1]["fields"])


def test_a_sweep_that_meets_the_time_budget_keeps_what_it_has(tmp_path):
    stage_layer(tmp_path)
    code, document = run_step(
        tmp_path,
        photocurrent_field_range_mV_A=[0.0, 100.0],
        photocurrent_field_step_mV_A=10.0,
        time_budget_s=1e-6,
        **LAYER,
    )
    assert code == EXIT_OK, document.get("error")
    sweep = document["photocurrent"]["field_sweep"]
    assert not sweep["complete"] and sweep["requested"] == 11 and len(sweep["fields"]) < 11
    assert "photocurrent_sweep_incomplete" in document["warning_codes"]


def test_fields_run_from_the_ends_inwards():
    for count in (1, 2, 3, 8, 29):
        order = from_the_ends(count)
        assert sorted(order) == list(range(count)) and set(order[:2]) == {0, count - 1}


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
    stage_layer(tmp_path / "field")
    field = {"photocurrent_film_field_mV_A": 40.0, "photocurrent_map_energies_eV": [0.7, 1.1]}
    run_step(tmp_path / "field", photocurrent_map_transitions="edges", **field, **LAYER)
    part = np.load(tmp_path / "field" / "Out" / "photocurrent_maps.npz")["magnetic_injection"]
    run_step(tmp_path / "field", **field, **LAYER)
    whole = np.load(tmp_path / "field" / "Out" / "photocurrent_maps.npz")["magnetic_injection"]
    assert np.abs(whole - part).max() > 0.05 * np.abs(whole).max()


@pytest.mark.parametrize("order", ["interleaved", "blocked"])
def test_the_spin_on_a_contour_is_the_states_spin_in_either_order(tmp_path, order):
    stage_layer(tmp_path, order)
    code, document = run_step(
        tmp_path, photocurrent_spin_energy_eV=0.45, photocurrent_film_field_mV_A=40.0, **LAYER
    )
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
        ({"photocurrent_field_range_mV_A": [0.0, 200.0], "photocurrent_field_step_mV_A": 0.5}, "at most 101"),
        ({"photocurrent_field_range_mV_A": [10.0, 5.0]}, "increasing"),
        ({"photocurrent_map_transitions": "some"}, "all, edges"),
    ],
)
def test_layer_settings_that_cannot_be_met_are_refused(tmp_path, settings, message):
    stage_layer(tmp_path)
    code, document = run_step(tmp_path, **{**LAYER, **settings})
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params", document.get("error")
    assert message in document["error"]["message"]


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
