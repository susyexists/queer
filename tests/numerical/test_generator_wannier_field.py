"""The alternative of QUEER_WANNIER_PHOTOCURRENT: a field added to a layer's finished model, and its sweep.

The default is a model whose own DFT run had the field. An added one must give what the default gives
for a model with the same potential in it, a sweep must repeat at each field what the step computes at
that field alone, and the Chern number is held to a model where it is known.
"""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from test_generator_wannier_film import LAYER, TRIANGULAR, magnetic_layer, scale_of, stage_layer
from test_generator_wannier_photocurrent import OMEGA, PARTS, film, grid, index, run_step, spectra, stage

from queer.compat.generator import wannier_film
from queer.compat.generator.results import EXIT_FAILED, EXIT_OK
from queer.compat.generator.wannier_field import from_the_ends, transitions
from queer.models.wannier import WannierModel
from queer.observables.nonlinear import photocurrent

# The magnetic layer closes its gap at about 80 and 110 mV/A, with Chern number 3 in size between them.
SWEEP = {
    **LAYER,
    "photocurrent_use_symmetry": True,
    "photocurrent_field_range_mV_A": [0.0, 120.0],
    "photocurrent_field_step_mV_A": 30.0,
}
PATH = {"segments": [["G", [0, 0, 0], "M", [0.5, 0, 0]], ["M", [0.5, 0, 0], "K", [1 / 3, 1 / 3, 0]]]}


def in_field(field):
    """:func:`magnetic_layer` with ``field`` (mV/A) across its two layers."""
    steps, table, centres = magnetic_layer()
    table[0] += np.diag(1e-3 * field * (centres[:, 2] - 10.0))
    return WannierModel(steps, table, lattice=TRIANGULAR, centres=centres)


@pytest.mark.parametrize("field, chern", [(60.0, 0), (90.0, 3)])
def test_an_added_field_gives_the_results_of_a_model_that_has_it(tmp_path, monkeypatch, field, chern):
    monkeypatch.setattr(wannier_film, "BERRY_SPACING_INVA", 0.05)
    settings = {**LAYER, "photocurrent_map_energies_eV": [0.7, 1.1], "photocurrent_spin_energy_eV": 0.45}
    stage_layer(tmp_path / "own", field=field)
    code, own = run_step(tmp_path / "own", dft_field_eV_A=1e-3 * field, kpath=PATH, **settings)
    assert code == EXIT_OK, own.get("error")
    stage_layer(tmp_path / "added")
    code, added = run_step(tmp_path / "added", photocurrent_film_field_mV_A=field, kpath=PATH, **settings)
    assert code == EXIT_OK, added.get("error")
    first, second = own["photocurrent"], added["photocurrent"]
    assert (first["field_source"], second["field_source"]) == ("dft_run", "added")
    assert (first["film_field_mV_A"], second["film_field_mV_A"]) == (0.0, field)
    assert "added to the model" in added["approximation"] and "added" not in own["approximation"]
    assert second["symmetry"]["operations"] == first["symmetry"]["operations"] == 6
    assert abs(second["topology"]["chern"]) == chern
    for key, value in first["topology"].items():
        if key != "berry":
            assert second["topology"][key] == pytest.approx(value, abs=1e-6), key
    values, expected = spectra(tmp_path / "added")[1], spectra(tmp_path / "own")[1]
    for tensor in PARTS:
        size = scale_of(expected, tensor)
        for component, line in expected[tensor].items():
            assert_allclose(values[tensor][component], line, atol=1e-5 * size)
    for name in ("photocurrent_maps", "photocurrent_gap", "photocurrent_spin"):
        one, other = (np.load(tmp_path / side / "Out" / f"{name}.npz") for side in ("own", "added"))
        for key in one.files:
            if one[key].dtype.kind == "f":
                assert_allclose(other[key], one[key], atol=1e-5 * max(np.abs(one[key]).max(), 1e-3))
    assert "field_sweep" not in second
    lines = json.loads((tmp_path / "added" / "Out" / "photocurrent_field_bands.json").read_text())
    assert lines["fields_mV_A"] == [0.0, field] and lines["tick_labels"] == ["K", "Γ", "−K"]
    levels = np.array(lines["energies_eV"])
    ends = np.array([[1 / 3, 1 / 3, 0], [0, 0, 0], [-1 / 3, -1 / 3, 0]])
    for value, drawn in zip((0.0, field), levels, strict=True):
        assert_allclose(drawn[:, [0, drawn.shape[-1] // 2, -1]], in_field(value).energies(ends), atol=1e-5)
    assert not (tmp_path / "own" / "Out" / "photocurrent_field_bands.json").exists()


def test_a_sweep_repeats_the_step_at_each_field_and_finds_the_transitions(tmp_path, monkeypatch):
    # The refinement, not the first cells, must find the spots of curvature.
    monkeypatch.setattr(wannier_film, "BERRY_SPACING_INVA", 0.05)
    stage_layer(tmp_path / "sweep")
    code, document = run_step(tmp_path / "sweep", **SWEEP)
    assert code == EXIT_OK, document.get("error")
    assert document["photocurrent"]["field_source"] is None
    assert "added to the model" in document["approximation"]
    sweep = document["photocurrent"]["field_sweep"]
    assert sweep["complete"] and [row["field_mV_A"] for row in sweep["fields"]] == [0, 30, 60, 90, 120]
    levels = [level["mesh"] for level in document["integration"]["levels"]]
    assert sweep["mesh"] == levels[-2]
    data = np.load(tmp_path / "sweep" / "Out" / "photocurrent_field.npz")
    for number, row in enumerate(sweep["fields"]):
        model = in_field(row["field_mV_A"])
        energies = model.energies(grid((60, 60, 1)))
        assert 0 < row["direct_gap_meV"] <= 1e3 * np.min(energies[2] - energies[1]) + 1e-6
        assert row["mesh"] in levels[-2:]
        expected = photocurrent(
            model,
            data["omega_eV"],
            eta=0.1,
            kpoints=grid(row["mesh"]),
            occupied_bands=2,
            degeneracy_tol=min(0.05, 5e-4 * row["direct_gap_meV"]),
            accumulation="binned",
            sheet_axis=2,
        )
        parts = {tensor: PARTS[tensor](expected, "sheet_") for tensor in PARTS}
        columns = {
            tensor: {
                name: np.asarray(parts[tensor])[(slice(None), *index(name))]
                for name in data[f"{tensor}_components"].tolist()
            }
            for tensor in PARTS
        }
        for tensor in PARTS:
            size = scale_of(columns, tensor)
            for position, line in enumerate(columns[tensor].values()):
                assert_allclose(data[tensor][number, :, position], line, atol=2e-5 * size)
    written = json.loads((tmp_path / "sweep" / "Out" / "photocurrent_field.json").read_text())
    assert set(written["tensors"]) == set(sweep["components"]) and len(written["fields"]) == 5
    assert [abs(row["chern"]) for row in sweep["fields"]] == [0, 0, 0, 3, 0]
    assert [(t["from_field_mV_A"], t["to_field_mV_A"]) for t in sweep["transitions"]] == [(60, 90), (90, 120)]
    assert all(t["from_field_mV_A"] < t["closing_mV_A"] < t["to_field_mV_A"] for t in sweep["transitions"])
    berry = sweep["berry"]
    assert berry["field_mV_A"] == 90 and berry["data_file"] == "Out/photocurrent_field_berry.npz"
    assert berry["integral_over_2pi"] == pytest.approx(sweep["transitions"][0]["to_chern"], abs=0.02)
    # The step's own field is zero: its own figures are those of the model as it came.
    assert document["photocurrent"]["topology"]["chern"] == 0
    assert not (tmp_path / "sweep" / "Out" / "photocurrent_berry.npz").exists()
    for name in ("photocurrent_field", "photocurrent_field_gap", "photocurrent_field_berry"):
        assert (tmp_path / "sweep" / "Out" / f"{name}.png").stat().st_size > 0
    assert "plot_skipped" not in document["warning_codes"]


def test_fields_that_have_not_settled_run_on_the_finer_mesh(tmp_path, coarse_berry_map):
    found = {}
    for name, broadening in (("wide", 400.0), ("narrow", 20.0)):
        stage_layer(tmp_path / name)
        limits = {"photocurrent_tolerance_rel": 1e-9, "photocurrent_max_refinements": 2}
        settings = {**SWEEP, **limits, "photocurrent_broadening_meV": broadening}
        code, document = run_step(tmp_path / name, **settings)
        assert code == EXIT_OK, document.get("error")
        found[name] = document, document["photocurrent"]["field_sweep"]
    for document, sweep in found.values():
        levels = document["integration"]["levels"]
        before, last = (level["change"] for level in levels[1:])
        assert min(abs(sweep["error_per_change"] - last[name] / before[name]) for name in PARTS) < 1e-4
        assert sweep["mesh"] == levels[-2]["mesh"]
        for row in sweep["fields"]:
            assert row["mesh"] in (levels[-2]["mesh"], levels[-1]["mesh"])
            assert row["settled"] is not None and set(row["change_last_halving"]) == set(PARTS)
    settled, rough = found["wide"][1]["fields"], found["narrow"][1]["fields"]
    assert all(row["settled"] and row["mesh"] == found["wide"][1]["mesh"] for row in settled)
    assert any(row["mesh"] != found["narrow"][1]["mesh"] for row in rough)
    coarse = [row for row in rough if not row["settled"]]
    assert bool(coarse) == ("photocurrent_sweep_unconverged" in found["narrow"][0]["warning_codes"])


def test_a_sweep_at_a_held_level_dopes_the_layer_and_keeps_its_own_gaps(tmp_path):
    settings = {
        **LAYER,
        "photocurrent_film_field_mV_A": 30.0,
        "photocurrent_field_range_mV_A": [30.0, 60.0],
        "photocurrent_field_step_mV_A": 30.0,
    }
    found = {}
    for name, height in (("own", None), ("held", 200.0)):
        stage_layer(tmp_path / name)
        code, document = run_step(tmp_path / name, **settings, photocurrent_field_level_meV=height)
        assert code == EXIT_OK, document.get("error")
        arrays = np.load(tmp_path / name / "Out" / "photocurrent_field.npz")
        found[name] = document["photocurrent"]["field_sweep"], arrays
    (own, neutral), (held, arrays) = found["own"], found["held"]
    # The level counts from the valence top of the step's own field, also at the other field.
    top = float(in_field(30.0).energies(grid((90, 90, 1)))[1].max())
    assert "level_eV" not in own and held["level_eV"] == pytest.approx(top + 0.2, abs=2e-3)
    for row, before in zip(held["fields"], own["fields"], strict=True):
        assert (row["filling"], before["filling"]) == ("fermi", "bands")
        assert row["chern"] == before["chern"]
        assert row["direct_gap_meV"] == pytest.approx(before["direct_gap_meV"], abs=1e-9)
    names = arrays["shift_components"].tolist()
    for number, row in enumerate(held["fields"]):
        expected = photocurrent(
            in_field(row["field_mV_A"]),
            arrays["omega_eV"],
            eta=0.1,
            kpoints=grid(row["mesh"]),
            chemical_potential=held["level_eV"],
            degeneracy_tol=0.05,
            accumulation="binned",
            sheet_axis=2,
        )["sheet_shift_current"]
        wanted = np.stack([expected[(slice(None), *index(text))] for text in names], axis=1)
        size = np.abs(wanted).max()
        assert_allclose(arrays["shift"][number], wanted, atol=2e-5 * size)
        assert np.abs(arrays["shift"][number] - neutral["shift"][number]).max() > 0.05 * size


def test_a_held_level_needs_to_know_the_filled_bands(tmp_path):
    # A strong exchange leaves this layer no gap at its Fermi level.
    settings = {**LAYER, "photocurrent_field_range_mV_A": [0.0, 30.0], "photocurrent_field_step_mV_A": 30.0}
    settings["occupied_bands"] = None
    stage_layer(tmp_path)
    code, document = run_step(tmp_path, **settings, photocurrent_field_level_meV=10.0, fermi_energy=0.3)
    assert code == EXIT_OK, document.get("error")
    assert "photocurrent_level_unused" in document["warning_codes"]
    assert "level_eV" not in document["photocurrent"]["field_sweep"]


def test_a_level_fixed_by_the_settings_reports_the_gaps_in_the_field(tmp_path, coarse_berry_map):
    found = {}
    for name, own, added in (("own", 60.0, 0.0), ("added", 0.0, 60.0), ("none", 0.0, 0.0)):
        stage_layer(tmp_path / name, field=own)
        settings = {**LAYER, "photocurrent_film_field_mV_A": added, "occupation": "fermi"}
        code, document = run_step(tmp_path / name, **settings)
        assert code == EXIT_OK, document.get("error")
        filling = document["photocurrent"]["filling"]
        assert filling["mode"] == "fermi" and filling["level_eV"] == 0.0
        found[name] = document["photocurrent"]["topology"]["direct_gap_meV"]
    assert found["added"] == pytest.approx(found["own"], abs=1e-6) and found["none"] > found["own"] + 1.0


def test_a_sweep_that_meets_the_time_budget_keeps_what_it_has(tmp_path):
    stage_layer(tmp_path)
    settings = {**SWEEP, "photocurrent_field_step_mV_A": 10.0}
    code, document = run_step(tmp_path, time_budget_s=1e-6, **settings)
    assert code == EXIT_OK, document.get("error")
    sweep = document["photocurrent"]["field_sweep"]
    assert not sweep["complete"] and sweep["requested"] == 13 and len(sweep["fields"]) < 13
    assert "photocurrent_sweep_incomplete" in document["warning_codes"]


def test_a_field_that_closes_the_gap_keeps_the_electrons(tmp_path):
    # Two layers of one dispersion 1.2 eV wide, 1.4 eV apart in energy and 5 A in height.
    steps = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, 1, 0), (-1, -1, 0)]
    hopping = np.array([t * np.eye(2, dtype=complex) for t in (0, 0.15, 0.15, 0.15, 0.15, 0.03, 0.03)])
    hopping[0] = [[-0.7, 0.05], [0.05, 0.7]]
    hopping[1] += np.array([[0, 0.03j], [0.01, 0]])
    hopping[2] += np.array([[0, 0.01], [-0.03j, 0]])
    lattice, centres = np.diag([3.0, 3.0, 20.0]), np.array([[0.4, 0.2, 7.0], [1.3, 0.9, 2.0]])
    stage(tmp_path, steps, hopping, lattice, centres)
    code, document = run_step(tmp_path)
    assert code == EXIT_OK and document["photocurrent"]["filling"]["mode"] == "bands"
    code, document = run_step(tmp_path, photocurrent_film_field_mV_A=100.0)
    assert code == EXIT_OK, document.get("error")
    filling = document["photocurrent"]["filling"]
    assert filling["mode"] == "fermi" and filling["electrons"] == 1.0 and filling["info"]["metal"] is True
    # The upper layer, lower in energy, rises by 0.25 eV and the other falls: the bands overlap.
    table = np.array(hopping)
    table[0] += np.diag([0.25, -0.25])
    model = WannierModel(steps, table, lattice=lattice, centres=centres)
    levels = np.sort(np.ravel(model.energies(grid((400, 400, 1)))))
    assert filling["level_eV"] == pytest.approx(levels[400 * 400], abs=2e-3) and filling["level_eV"] != 0
    expected = photocurrent(
        model,
        OMEGA,
        kpoints=grid(document["integration"]["mesh"]),
        eta=0.2,
        chemical_potential=filling["level_eV"],
        degeneracy_tol=0.1,
        accumulation="binned",
        sheet_axis=2,
    )
    reference = expected["sheet_shift_current"]
    for component, spectrum in spectra(tmp_path)[1]["shift"].items():
        assert_allclose(
            spectrum, reference[(slice(None), *index(component))], atol=1e-5 * abs(reference).max()
        )


ASKED = [
    {"photocurrent_film_field_mV_A": 10.0},
    {"photocurrent_field_range_mV_A": [0.0, 10.0]},
]


@pytest.mark.parametrize("asked", ASKED)
def test_a_model_that_has_a_field_takes_no_second_one(tmp_path, asked):
    stage_layer(tmp_path, field=20.0)
    code, document = run_step(tmp_path, dft_field_eV_A=-0.27, **LAYER, **asked)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params"
    assert "EFIELD -0.27" in document["error"]["message"]


@pytest.mark.parametrize("asked", ASKED)
def test_a_field_is_added_to_layers_only(tmp_path, asked):
    generator = np.random.default_rng(3)
    steps = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
    hopping = np.zeros((5, 2, 2), complex)
    hopping[0] = np.diag([-1.0, 1.0])
    for number in (1, 3):
        hopping[number] = 0.1 * generator.normal(size=(2, 2))
        hopping[number + 1] = hopping[number].conj().T
    stage(tmp_path, steps, hopping, 3.0 * np.eye(3), np.zeros((2, 3)))
    code, document = run_step(tmp_path, periodic_dirs=[0, 1, 2], **asked)
    assert code == EXIT_FAILED and "periodic in two directions" in document["error"]["message"]


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"photocurrent_field_range_mV_A": [0.0, 200.0], "photocurrent_field_step_mV_A": 0.5}, "at most 101"),
        ({"photocurrent_field_range_mV_A": [10.0, 5.0]}, "increasing"),
    ],
)
def test_a_sweep_that_cannot_be_run_is_refused(tmp_path, settings, message):
    stage_layer(tmp_path)
    code, document = run_step(tmp_path, **{**LAYER, **settings})
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params", document.get("error")
    assert message in document["error"]["message"]


@pytest.mark.usefixtures("coarse_berry_map")
def test_a_layer_without_a_field_writes_none_of_the_added_fields_files(tmp_path):
    model, centres, raw = film()
    stage(tmp_path, model.translations, model.hopping_matrices, model.lattice, centres, raw)
    code, document = run_step(tmp_path)
    assert code == EXIT_OK, document.get("error")
    block = document["photocurrent"]
    assert block["film_field_mV_A"] == 0.0 and block["field_source"] is None and "field_sweep" not in block
    assert "added to the model" not in document["approximation"]
    assert not list((tmp_path / "Out").glob("photocurrent_field*"))


def test_the_line_of_the_bands_keeps_the_names_a_path_has_for_both_sides(tmp_path):
    corner = [1 / 6, 1 / 6, 0]
    path = {"segments": [["K'/2", [-x for x in corner], "G", [0, 0, 0]], ["G", [0, 0, 0], "K/2", corner]]}
    stage_layer(tmp_path)
    code, document = run_step(tmp_path, photocurrent_film_field_mV_A=30.0, kpath=path, **LAYER)
    assert code == EXIT_OK, document.get("error")
    lines = json.loads((tmp_path / "Out" / "photocurrent_field_bands.json").read_text())
    assert lines["tick_labels"] == ["K'/2", "Γ", "K/2"]


def test_fields_run_from_the_ends_inwards():
    for count in (1, 2, 3, 8, 29):
        order = from_the_ends(count)
        assert sorted(order) == list(range(count)) and set(order[:2]) == {0, count - 1}


def test_a_closing_lies_where_the_gaps_on_both_sides_reach_zero():
    def row(field, gap, chern, converged=True):
        return {
            "field_mV_A": field,
            "direct_gap_meV": gap,
            "chern": chern,
            "chern_converged": converged,
        }

    rows = [row(-24, 9.0, -3), row(-20, 3.0, 0), row(20, 3.0, 0), row(22, 1.0, 1, False), row(24, 9.0, 3)]
    assert transitions(rows) == [
        {
            "from_field_mV_A": -20,
            "to_field_mV_A": -24,
            "closing_mV_A": -21.0,
            "from_chern": 0,
            "to_chern": -3,
        },
        {"from_field_mV_A": 20, "to_field_mV_A": 24, "closing_mV_A": 21.0, "from_chern": 0, "to_chern": 3},
    ]
