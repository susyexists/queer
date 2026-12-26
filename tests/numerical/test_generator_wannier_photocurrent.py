"""QUEER_WANNIER_PHOTOCURRENT: shift and injection currents of a Generator Wannier model.

The numbers are the library's, in the step's one convention, summed over nested meshes that
must add up to the last one. A field inside a film is the same model with |e| E z in it, the
symmetry block is held to models that keep PT or time reversal exactly, and a mesh that has
not settled says so.
"""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from qgeom_models import position_table
from test_photocurrents import CUBE, LATTICE, SITE, spinor_tables, symmetric
from tight_binding_models import haldane
from wannier90_files import Wannier90Job
from wannier90_tb import write_tb

from queer.compat.generator.results import EXIT_FAILED, EXIT_OK, RESULTS_FILENAME
from queer.compat.generator.runner import run
from queer.compat.generator.wannier_photocurrent import map_components
from queer.models.wannier import WannierModel
from queer.observables.nonlinear import photocurrent
from queer.physics.operators import hermitian_part

BASE = {
    "step_type": "QUEER_WANNIER_PHOTOCURRENT",
    "fermi_energy": 0.0,
    "workers": 1,
    "ws_correction": "off",
    "photocurrent_energy_range_eV": [0.0, 4.0],
    "photocurrent_energy_step_meV": 100.0,
    "photocurrent_broadening_meV": 200.0,
    "photocurrent_mesh_spacing_invA": 1.0,
    "photocurrent_max_refinements": 1,
}
OMEGA = 0.1 * np.arange(41)
# The spectra are written with six significant digits.
ROUNDING = 6e-6
# Each tensor of the step: its library tensor and the factor to the step's convention.
PARTS = {
    "shift": lambda result, prefix="": result[prefix + "shift_current"],
    "magnetic_shift": lambda result, prefix="": result[prefix + "magnetic_shift_current"],
    "injection": lambda result, prefix="": -0.5 * result[prefix + "cpge"].imag,
    "magnetic_injection": lambda result, prefix="": 0.5 * result[prefix + "magnetic_injection_current"],
}


def stage(directory, translations, hopping, lattice, centres, positions=None, **job_settings):
    job_settings.setdefault("win", {"spinors": ".true."})
    job = Wannier90Job(translations, hopping, lattice, centres, **job_settings)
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


def spectra(directory):
    """Every spectrum of ``Out/photocurrent.json`` as {tensor: {component: values}}."""
    data = json.loads((directory / "Out" / "photocurrent.json").read_text())
    return data, {
        name: {text: np.array(values) for text, values in entry["components"].items()}
        for name, entry in data["tensors"].items()
    }


def index(component):
    return tuple("xyz".index(letter) for letter in component)


def grid(mesh):
    axes = np.meshgrid(*[np.arange(n) / n for n in mesh], indexing="ij")
    return np.stack(axes, axis=-1).reshape(-1, 3)


def random_crystal(seed=4, kind=None, shift=0.0):
    """Tables of two atoms at +-SITE with four spinor functions each; ``shift`` moves every level."""
    tables = spinor_tables(seed)
    hopping, positions = tables if kind is None else symmetric(kind, CUBE, *tables)
    home = int(np.flatnonzero(~CUBE.any(axis=1))[0])
    hopping[home] += shift * np.eye(hopping.shape[1])
    centres = np.einsum("iic->ic", positions[home]).real
    return hopping, positions, centres


def film(seed=11):
    """A gapped magnetic layer whose functions sit at different heights, with its position table."""
    model = haldane(staggered=0.3)
    centres = np.array(model.centres)
    centres[:, 2] = [0.8, 2.1]
    raw = position_table(
        np.random.default_rng(seed), model.translations, centres, scale=0.05, antihermitian=0.0
    )
    return model, centres, raw


def film_model(job, raw, centres, field=0.0, fermi=0.0):
    """The film as the step builds it: the centre alone along the normal, |e| E z with z from its middle."""
    order = np.lexsort(job.translations.T[::-1])
    translations, hopping = job.driver_table()
    positions = np.array(hermitian_part(translations, np.asarray(raw)[order])[0])
    home = int(np.flatnonzero(~translations.any(axis=1))[0])
    n = np.arange(len(centres))
    positions[..., 2] = 0
    positions[home, n, n, 2] = centres[:, 2]
    hopping = np.array(hopping)
    hopping[home, n, n] += field * (centres[:, 2] - centres[:, 2].mean())
    return WannierModel(
        translations, hopping, lattice=job.lattice, centres=centres, position=positions, fermi_energy=fermi
    )


def test_nested_meshes_add_up_to_the_librarys_tensors_in_one_convention(tmp_path):
    hopping, positions, centres = random_crystal()
    job = stage(tmp_path, CUBE, hopping, LATTICE, centres, positions)
    code, document = run_step(tmp_path, occupied_bands=4, photocurrent_tolerance_rel=0)
    assert code == EXIT_OK, document.get("error")
    levels = document["integration"]["levels"]
    first, last = levels[0]["mesh"], levels[1]["mesh"]
    assert last == [2 * n for n in first] == document["integration"]["mesh"]
    assert levels[1]["new_points"] == np.prod(last) - np.prod(first)

    order = np.lexsort(job.translations.T[::-1])
    translations, table = job.driver_table()
    full, _ = hermitian_part(translations, positions[order])
    model = WannierModel(translations, table, lattice=job.lattice, centres=job.centres, position=full)
    block = document["photocurrent"]
    tolerance = 1e-3 * block["degeneracy_tol_meV"]
    settings = {"eta": 0.2, "occupied_bands": 4, "degeneracy_tol": tolerance, "accumulation": "binned"}
    expected = photocurrent(model, OMEGA, kpoints=grid(last), **settings)
    coarse = photocurrent(model, OMEGA, kpoints=grid(first), **settings)
    data, values = spectra(tmp_path)
    assert_allclose(data["omega_eV"], OMEGA, atol=1e-12)
    resolved = OMEGA >= 0.2 - 1e-12
    for name, part in PARTS.items():
        reference = part(expected)
        size = np.abs(reference).max()
        assert size > 0
        for component, spectrum in values[name].items():
            assert_allclose(spectrum, reference[(slice(None), *index(component))], atol=ROUNDING * size)
        report = block["tensors"][name]
        change = np.abs(reference - part(coarse))[resolved].max()
        assert report["change_last_halving"] == pytest.approx(change, rel=1e-6)
        assert report["largest"] == pytest.approx(np.abs(reference)[resolved].max(), rel=1e-6)
        peak = report["peaks"][0]
        at = int(np.argmin(np.abs(OMEGA - peak["energy_eV"])))
        assert peak["value"] == pytest.approx(reference[(at, *index(peak["component"]))], rel=1e-6)
        assert abs(peak["value"]) == pytest.approx(report["largest"], rel=1e-9)
        rows = np.loadtxt(tmp_path / "Out" / f"photocurrent_{name}.dat")
        assert_allclose(rows[:, 1:].T, list(values[name].values()), atol=ROUNDING * size)
    # Linear light: b <= c. Circular light: b < c.
    assert set(values["magnetic_injection"]) == {
        a + pair for a in "xyz" for pair in ("xx", "xy", "xz", "yy", "yz", "zz")
    }
    assert set(values["magnetic_shift"]) == {a + pair for a in "xyz" for pair in ("xy", "xz", "yz")}
    assert block["tensors"]["shift"]["unit"] == "microA/V^2"
    assert block["tensors"]["injection"]["unit"] == "A/(V^2 s)"
    paths = {entry["path"] for entry in document["outputs"]}
    assert {"Out/photocurrent.json", *(f"Out/photocurrent_{name}.dat" for name in PARTS)} <= paths
    assert "position matrices of the WANNIER run" in document["approximation"]
    assert "across the layer" not in document["approximation"]


def test_the_level_of_a_metal_is_the_absolute_fermi_energy(tmp_path):
    # The same crystal with every level 1.3 eV higher, and E_F with it.
    hopping, positions, centres = random_crystal()
    lifted, _, _ = random_crystal(shift=1.3)
    found = []
    for name, table, fermi in (("low", hopping, 0.4), ("high", lifted, 1.7)):
        stage(tmp_path / name, CUBE, table, LATTICE, centres, positions)
        code, document = run_step(tmp_path / name, occupation="fermi", fermi_energy=fermi)
        assert code == EXIT_OK, document.get("error")
        filling = document["photocurrent"]["filling"]
        assert filling["mode"] == "fermi" and filling["level_eV"] == 0.0
        found.append(spectra(tmp_path / name)[1])
    for name in PARTS:
        size = max(np.abs(values).max() for values in found[0][name].values())
        for component, values in found[0][name].items():
            assert_allclose(found[1][name][component], values, atol=1e-5 * size)
    # A level inside the gap of a film fills the same bands as their number.
    model, centres, raw = film()
    stage(tmp_path / "film", model.translations, model.hopping_matrices, model.lattice, centres, raw)
    code, document = run_step(tmp_path / "film")
    assert code == EXIT_OK and document["photocurrent"]["filling"]["mode"] == "bands"
    neutral = spectra(tmp_path / "film")[1]
    code, document = run_step(tmp_path / "film", occupation="fermi", fermi_energy=0.05)
    assert code == EXIT_OK and document["photocurrent"]["filling"]["mode"] == "fermi"
    for name, components in spectra(tmp_path / "film")[1].items():
        for component, values in components.items():
            assert_allclose(values, neutral[name][component], rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize("field", [0.0, 60.0])
def test_a_film_carries_sheet_currents_in_its_plane_and_a_field_across_it(tmp_path, field):
    model, centres, raw = film()
    # Wannier90 wraps the centres: the lower function is written on the far side of the vacuum.
    written = centres + np.array([[0, 0, model.lattice[2, 2]], [0, 0, 0]])
    wrapped = np.array(raw)
    home = int(np.flatnonzero(~model.translations.any(axis=1))[0])
    wrapped[home, 0, 0, 2] = written[0, 2]
    job = stage(tmp_path, model.translations, model.hopping_matrices, model.lattice, written, wrapped)
    code, document = run_step(
        tmp_path, photocurrent_film_field_mV_A=field, photocurrent_map_energies_eV=[1.0, 2.0]
    )
    assert code == EXIT_OK, document.get("error")
    block = document["photocurrent"]
    assert block["dimension"] == 2 and block["film_normal"] == "z" and block["film_field_mV_A"] == field
    assert (
        block["filling"]["occupied_bands"] == 1 and block["position"]["along_normal"] == "wannier90_centres"
    )
    assert "across the layer the Wannier centres alone" in document["approximation"]
    mesh = document["integration"]["mesh"]
    assert mesh[2] == 1
    expected = photocurrent(
        film_model(job, wrapped, centres, 1e-3 * field),
        OMEGA,
        kpoints=grid(mesh),
        eta=0.2,
        occupied_bands=1,
        degeneracy_tol=0.1,
        accumulation="binned",
        sheet_axis=2,
    )
    data, values = spectra(tmp_path)
    maps = np.load(tmp_path / "Out" / "photocurrent_maps.npz")
    assert maps["mesh"].tolist() == mesh[:2]
    for name, part in PARTS.items():
        reference = part(expected, "sheet_")
        size = np.abs(reference[:, :2]).max()
        assert size > 0 and data["tensors"][name]["unit"].startswith("nm ")
        assert not any(component.startswith("z") for component in values[name])
        for component, spectrum in values[name].items():
            assert_allclose(spectrum, reference[(slice(None), *index(component))], atol=ROUNDING * size)
        assert set(data["tensors"][name]["approximate"]) == {c for c in values[name] if "z" in c}
        # A map's mean over the zone is the spectrum, to the binning the spectrum has and it has not.
        mean = maps[name].mean(axis=(0, 1))
        for position, component in enumerate(maps[f"{name}_components"].tolist()):
            assert "z" not in component
            assert_allclose(mean[:, position], values[name][component][[10, 20]], atol=0.01 * size)
    assert "Out/photocurrent_maps.npz" in {entry["path"] for entry in document["outputs"]}


def test_the_map_figure_draws_the_component_that_carries_the_current():
    # The first component is large in k and cancels over the zone; the second carries the current.
    sign = np.where(np.arange(16).reshape(4, 4) % 2, 1.0, -1.0)[..., None]
    data = {name: np.stack([9 * sign, 0.5 + 0 * sign], axis=-1) for name in ("shift", "injection")}
    data["injection"] = data["injection"] * [1, 0]
    components = {"shift": ["xxx", "yyy"], "injection": ["xxy", "yxy"]}
    assert map_components(data, components, None) == {"shift": 1}
    assert map_components(data, components, {"shift": ["xxx"], "injection": []}) == {}
    assert map_components(data, components, {"shift": ["xxz", "yyy"], "injection": []}) == {"shift": 1}
    # Equal by symmetry up to rounding: the component along one axis, whichever is larger.
    equal = {"shift": np.ones((4, 4, 1, 3)) * [1, -1.001, 0.999]}
    assert map_components(equal, {"shift": ["xxy", "yxx", "yyy"]}, None) == {"shift": 2}
    assert map_components(equal, {"shift": ["xxy", "yxx", "xyx"]}, None) == {"shift": 0}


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
    values = spectra(tmp_path)[1]["shift"]
    reference = expected["sheet_shift_current"]
    for component, spectrum in values.items():
        assert_allclose(
            spectrum, reference[(slice(None), *index(component))], atol=1e-5 * abs(reference).max()
        )


@pytest.mark.parametrize(
    "kind, forbidden",
    [("PT", ("shift", "injection")), ("T", ("magnetic_shift", "magnetic_injection")), (None, ())],
)
def test_the_symmetry_of_the_levels_says_which_tensors_vanish(tmp_path, kind, forbidden):
    hopping, positions, centres = random_crystal(kind=kind)
    atoms = tuple(("Fe", tuple(place)) for place in np.array([SITE, -SITE]) @ LATTICE)
    stage(tmp_path, CUBE, hopping, LATTICE, centres, positions, atoms=atoms, mp_grid=(3, 3, 3))
    code, document = run_step(tmp_path, occupied_bands=4)
    assert code == EXIT_OK, document.get("error")
    symmetry, tensors = document["photocurrent"]["symmetry"], document["photocurrent"]["tensors"]
    assert symmetry["operations"] == (1 if kind is None else 2), symmetry
    assert symmetry["time_reversing"] == (0 if kind is None else 1)
    for name in PARTS:
        assert tensors[name]["zero_by_symmetry"] == (name in forbidden)
        partner = {"shift": "magnetic_shift", "injection": "magnetic_injection"}
        partner |= {value: key for key, value in partner.items()}
        scale = max(tensors[name]["largest"], tensors[partner[name]]["largest"])
        # Ten decimals in the files: the model keeps the symmetry to that.
        assert symmetry["forbidden"][name] <= 1e-6 * scale
        if name in forbidden:
            assert symmetry["allowed"][name] == [] and tensors[name]["settled"]
            assert tensors[name]["largest"] <= 1e-6 * scale
        else:
            assert tensors[name]["largest"] > 1e-3 * scale


def test_an_unknown_symmetry_says_why(tmp_path):
    hopping, positions, centres = random_crystal()
    stage(tmp_path, CUBE, hopping, LATTICE, centres, positions)
    code, document = run_step(tmp_path, occupied_bands=4)
    symmetry = document["photocurrent"]["symmetry"]
    assert code == EXIT_OK and symmetry["operations"] is None and "atoms" in symmetry["reason"]


def test_a_mesh_that_has_not_settled_says_so(tmp_path):
    model, centres, raw = film()
    stage(tmp_path, model.translations, model.hopping_matrices, model.lattice, centres, raw)
    wide = {"photocurrent_broadening_meV": 500.0, "photocurrent_tolerance_rel": 0.05}
    code, document = run_step(tmp_path, photocurrent_max_refinements=4, **wide)
    assert code == EXIT_OK, document.get("error")
    block = document["photocurrent"]
    assert block["status"] == "converged" and block["reason"] is None
    assert "photocurrent_unconverged" not in document["warning_codes"]
    assert all(entry["settled"] for entry in block["tensors"].values())
    assert len(document["integration"]["levels"]) > 1
    tight = {"photocurrent_tolerance_rel": 1e-6, "photocurrent_broadening_meV": 20.0}
    code, document = run_step(tmp_path, **tight)
    assert code == EXIT_OK and document["photocurrent"]["status"] == "not_converged"
    assert "photocurrent_max_refinements" in document["photocurrent"]["reason"]
    assert "photocurrent_unconverged" in document["warning_codes"]
    code, document = run_step(tmp_path, time_budget_s=1e-6, **tight)
    assert code == EXIT_OK and "time budget" in document["photocurrent"]["reason"]
    assert len(document["integration"]["levels"]) == 1
    assert document["photocurrent"]["tensors"]["shift"]["change_last_halving"] is None


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"photocurrent_energy_step_meV": 0.5}, "at most 4001"),
        ({"photocurrent_energy_range_eV": [0.0, 0.1]}, "photocurrent_broadening_meV"),
        ({"photocurrent_film_field_mV_A": 5.0}, "periodic in two directions"),
        ({"photocurrent_map_energies_eV": [0.5, 1.0]}, "periodic in two directions"),
        ({"photocurrent_mesh_spacing_invA": 0.005}, "photocurrent_mesh_spacing_invA"),
        ({"occupation": "bands", "fermi_energy": 0.4}, "occupied_bands"),
        ({"ahc_max_refinements": 3}, "unknown parameters"),
    ],
)
def test_settings_that_cannot_be_met_are_refused(tmp_path, settings, message):
    hopping, positions, centres = random_crystal()
    stage(tmp_path, CUBE, hopping, LATTICE, centres, positions)
    code, document = run_step(tmp_path, **settings)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params", document.get("error")
    assert message in document["error"]["message"]


def test_what_the_model_cannot_show_is_flagged(tmp_path):
    model, centres, raw = film()
    win = {"dis_win_min": -10.0, "dis_froz_min": -10.0, "dis_froz_max": 0.5, "dis_win_max": 20.0}
    stage(tmp_path, model.translations, model.hopping_matrices, model.lattice, centres, raw, win=win)
    code, document = run_step(tmp_path)
    assert code == EXIT_OK, document.get("error")
    assert "photocurrent_without_spin_orbit" in document["warning_codes"]
    assert "photocurrent_beyond_frozen_window" in document["warning_codes"]
    block = document["photocurrent"]
    # The gap surrounds E_F = 0: from the valence top to 0.5 eV.
    assert block["frozen_window_limit_eV"] == pytest.approx(0.5 - block["filling"]["info"]["vbm_eV"])
