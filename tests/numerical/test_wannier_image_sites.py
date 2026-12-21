"""Images of the long hops placed by the atoms: a crystal symmetry survives between the k-points of a Wannier run.

The reference is a planar model with one p_x, p_y atom and one s atom per hexagonal cell
and Slater-Koster hops of any range, exactly threefold symmetric and mirror symmetric.
It is sampled on the 6 x 6 mesh of a Wannier run and interpolated back. The two p functions
carry the displaced centres their site symmetry allows: one up, one down the mirror line.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from wannier90_files import Wannier90Job, line_path, write_band_files
from wannier90_tb import write_tb

from queer.compat.generator.mesh_symmetry import crystal_operations, symmetry_report
from queer.compat.generator.pythtb_params import translate_pythtb
from queer.compat.generator.results import ERR_VALIDATION, RunnerError
from queer.compat.generator.wannier_steps import WannierStepContext, table_band_energies
from queer.config import config_from_mapping
from queer.finite_field.family import ModelFamily
from queer.io.wannier import (
    WannierData,
    normalized_hopping,
    recompute_wsvec,
    resolve_wannier_files,
    site_positions,
)
from queer.models.wannier import WannierModel

A = 4.0
LATTICE = np.array([[A, 0.0, 0.0], [-A / 2, A * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 20.0]])
RECIPROCAL = 2 * np.pi * np.linalg.inv(LATTICE).T
ATOMS = np.array([[0.0, 0.0, 10.0], [0.0, A / np.sqrt(3), 10.0]])
SITE = np.array([0, 0, 1])  # p_x, p_y, s
OFFSET = 0.25
CENTRES = ATOMS[SITE] + OFFSET * np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
MESH = (6, 6, 1)
FERMI = 0.0


def hop(vector):
    """The 3 x 3 Slater-Koster block for one displacement between a p and an s site, as (pp, ps)."""
    distance = np.linalg.norm(vector)
    if distance < 1e-9:
        return np.zeros((2, 2)), np.zeros(2)
    along = vector[:2] / distance
    decay = np.exp(-distance / 3.0)
    projector = np.outer(along, along)
    return decay * (1.0 * projector - 0.4 * (np.eye(2) - projector)), 0.7 * decay * along


def exact_hamiltonian(point, reach=9, cutoff=30.0):
    """H(k) of the untruncated model: every hop within ``cutoff`` (Å), a range the rotation leaves alone."""
    out = np.diag([-0.6, -0.6, 1.5]).astype(complex)
    for a, b in product(range(-reach, reach + 1), repeat=2):
        translation = a * LATTICE[0] + b * LATTICE[1]
        phase = np.exp(2j * np.pi * np.dot([a, b], point[:2]))
        if 0 < np.linalg.norm(translation) <= cutoff:
            out[:2, :2] += phase * hop(translation)[0]
            out[2, 2] += phase * 0.3 * np.exp(-np.linalg.norm(translation) / 3.0)
        vector = translation + ATOMS[1] - ATOMS[0]
        if np.linalg.norm(vector) <= cutoff:
            block = phase * hop(vector)[1]
            out[:2, 2] += block
            out[2, :2] += block.conj()
    return out


def wannier_table():
    """H(R) of the Wannier run: the mesh's Hamiltonians transformed back, one R per class of the supercell."""
    translations = np.array([(a, b, 0) for a in range(MESH[0]) for b in range(MESH[1])])
    points = translations / np.array(MESH)
    blocks = np.array([exact_hamiltonian(point) for point in points])
    phases = np.exp(-2j * np.pi * (translations @ points.T)) / len(points)
    return translations, np.tensordot(phases, blocks, axes=(1, 0)), points, blocks


@pytest.fixture(scope="module")
def run():
    return wannier_table()


def rotated(points):
    """Fractional k-points turned by 120 degrees about the axis normal to the layer."""
    turn = np.array([[-0.5, -np.sqrt(3) / 2, 0.0], [np.sqrt(3) / 2, -0.5, 0.0], [0.0, 0.0, 1.0]])
    return points @ RECIPROCAL @ turn.T @ LATTICE.T / (2 * np.pi)


def mirrored(points):
    return points @ RECIPROCAL @ np.diag([-1.0, 1.0, 1.0]) @ LATTICE.T / (2 * np.pi)


def generic_points(count=20):
    points = np.random.default_rng(3).uniform(-0.5, 0.5, size=(count, 3))
    points[:, 2] = 0.0
    return points


def placed(run, positions, tolerance=1e-5):
    translations, hopping = run[:2]
    data = WannierData(translations, hopping, np.ones(len(translations), dtype=int))
    images = recompute_wsvec(data, positions, LATTICE, MESH, distance_tolerance=tolerance)
    return data, images, normalized_hopping(data, "ws_distance", images)


def test_the_reference_model_is_threefold_and_mirror_symmetric():
    points = generic_points(4)
    for point, turned, reflected in zip(points, rotated(points), mirrored(points)):
        energies = np.linalg.eigvalsh(exact_hamiltonian(point))
        assert_allclose(np.linalg.eigvalsh(exact_hamiltonian(turned)), energies, atol=1e-12)
        assert_allclose(np.linalg.eigvalsh(exact_hamiltonian(reflected)), energies, atol=1e-12)


def test_functions_take_the_image_of_their_atom_in_their_own_cell():
    shift = np.array([[2, -1, 0], [0, 0, 0], [-3, 1, 1]]) @ LATTICE
    positions, index = site_positions(CENTRES + shift, ATOMS, LATTICE)
    assert_array_equal(index, SITE)
    assert_allclose(positions, ATOMS[SITE] + shift, atol=1e-12)


def test_a_function_between_atoms_keeps_its_own_centre():
    bond = 0.5 * (ATOMS[0] + ATOMS[1])
    polar = ATOMS[0] + 0.4 * (ATOMS[1] - ATOMS[0])
    near = ATOMS[0] + 0.3 * (ATOMS[1] - ATOMS[0])
    positions, index = site_positions([bond, polar, near], ATOMS, LATTICE)
    assert_array_equal(index, [-1, -1, 0])
    assert_allclose(positions, [bond, polar, ATOMS[0]], atol=1e-12)
    # Halfway between an atom and its own periodic image.
    own = site_positions([0.5 * LATTICE[0]], ATOMS[:1], LATTICE)
    assert own[1][0] == -1 and np.array_equal(own[0][0], 0.5 * LATTICE[0])
    nothing = site_positions(CENTRES, np.zeros((0, 3)), LATTICE)
    assert_array_equal(nothing[0], CENTRES)
    assert_array_equal(nothing[1], [-1, -1, -1])
    with pytest.raises(ValueError, match="sites must be"):
        site_positions(CENTRES, [0.0, 0.0, 0.0], LATTICE)


def test_a_boundary_hop_is_shared_alike_in_three_equivalent_directions(run):
    # Half the supercell along a1, a2 and a1 + a2, which the axis turns into one another.
    boundary = [(3, 0, 0), (0, 3, 0), (3, 3, 0)]
    _, own, _ = placed(run, CENTRES)
    _, atoms, _ = placed(run, site_positions(CENTRES, ATOMS, LATTICE)[0])
    assert [len(own.shifts[(*hop, 1, 2)]) for hop in boundary] == [2, 1, 1]
    assert [len(atoms.shifts[(*hop, 1, 2)]) for hop in boundary] == [2, 2, 2]


def test_the_threefold_axis_survives_the_interpolation_only_with_images_placed_by_the_atoms(run):
    *_, mesh, blocks = run
    points = generic_points()
    _, _, own = placed(run, CENTRES)
    _, _, atoms = placed(run, site_positions(CENTRES, ATOMS, LATTICE)[0])
    for table in (own, atoms):
        # Either placement returns the Wannier run's own Hamiltonian on its mesh and keeps the mirror.
        assert_allclose(
            table_band_energies(*table, mesh), np.linalg.eigvalsh(blocks), atol=1e-12, err_msg="mesh"
        )
        energies = table_band_energies(*table, points)
        assert_allclose(table_band_energies(*table, mirrored(points)), energies, atol=1e-12)
    broken = table_band_energies(*own, rotated(points)) - table_band_energies(*own, points)
    kept = table_band_energies(*atoms, rotated(points)) - table_band_energies(*atoms, points)
    print(
        f"C3 defect between mesh points: {np.abs(broken).max():.2e} by centres, {np.abs(kept).max():.2e} eV by atoms"
    )
    assert np.abs(broken).max() > 1e-3
    assert np.abs(kept).max() < 1e-12


def staged(directory, run, *, atoms=True, reference=None):
    """The run as the files a WANNIER job stages; ``reference`` is the table behind its ``_band.dat``."""
    translations, hopping = run[:2]
    listed = tuple(zip(("Te", "Mn"), ATOMS)) if atoms else ()
    Wannier90Job(translations, hopping, LATTICE, CENTRES, mp_grid=MESH, atoms=listed).write(directory)
    if reference is not None:
        points = line_path([[0, 0, 0], [0.5, 0, 0], [1 / 3, 1 / 3, 0], [0, 0, 0]], 7)
        write_band_files(directory, points, table_band_energies(*reference, points))


def build(directory, step="QUEER_LZ_HALL", **settings):
    params = {"step_type": step, "fermi_energy": FERMI, "workers": 1, **settings}
    context = WannierStepContext(translate_pythtb(params), directory, log=lambda line: None)
    context.build_model()
    return context


WANNIER_STEPS = ["QUEER_BANDS", "QUEER_TOPOLOGY", "QUEER_BERRY", "QUEER_SLAB", "QUEER_LZ_HALL"]


@pytest.mark.parametrize("step", WANNIER_STEPS)
def test_every_step_places_the_images_by_the_atoms(run, tmp_path, step):
    staged(tmp_path, run)
    context = build(tmp_path, step)
    report = context.results["model"]["ws_correction"]
    assert report["requested"] == "auto" and report["mode"] == "atoms"
    assert (report["functions_on_atoms"], report["functions_on_own_centres"]) == (3, 0)
    assert report["largest_centre_offset_A"] == pytest.approx(OFFSET)
    assert report["hermiticity_error"] < 1e-9 and context.record.warning_codes() == []
    # The model has its orbitals at the atoms; the centres stay as wannier90 wrote them.
    assert_allclose(context.model.centres, ATOMS[SITE], atol=1e-9)
    assert_allclose(context.centres, CENTRES, atol=1e-9)
    points = generic_points()
    energies = context.model.energies(points)
    assert_allclose(context.model.energies(rotated(points)), energies, atol=1e-8)
    # Another table of the run unfolds as the Hamiltonian did.
    translations, hopping, *_ = run
    again = context.ws_apply(translations, hopping)
    assert_array_equal(again[0], context.table_R)
    assert_allclose(again[1], context.table_H, atol=1e-9)


def test_wannier90s_own_images_stay_available(run, tmp_path):
    staged(tmp_path, run)
    own = build(tmp_path, "QUEER_BANDS", ws_correction="recompute")
    assert own.results["model"]["ws_correction"]["mode"] == "recompute"
    assert_allclose(own.model.centres, CENTRES, atol=1e-9)
    atoms = build(tmp_path, "QUEER_BANDS", ws_correction="atoms")
    assert_array_equal(atoms.table_H, build(tmp_path, "QUEER_BANDS").table_H)
    assert not np.array_equal(own.table_R, atoms.table_R) or not np.allclose(own.table_H, atoms.table_H)


def test_the_placement_does_not_depend_on_how_the_orbital_axes_are_drawn(run):
    """Turning p_x and p_y of the atom by 30 degrees is the same physics; only the atoms' rule agrees."""
    translations, hopping, *_ = run
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    # The position matrix of the p shell: traceless, p_x up and p_y down the mirror line.
    y = np.diag([OFFSET, -OFFSET, 0.0])
    x = np.array([[0.0, OFFSET, 0.0], [OFFSET, 0.0, 0.0], [0.0, 0.0, 0.0]])
    moved = ATOMS[SITE] + np.stack(
        [np.diag(turn @ x @ turn.T), np.diag(turn @ y @ turn.T), np.zeros(3)], axis=1
    )
    again = (translations, turn @ hopping @ turn.T)
    points = generic_points()

    def change(first, second):
        tables = [placed(table, positions)[2] for table, positions in ((run, first), (again, second))]
        return np.abs(np.subtract(*[table_band_energies(*table, points) for table in tables])).max()

    assert change(CENTRES, moved) > 1e-3
    sites = [site_positions(centres, ATOMS, LATTICE)[0] for centres in (CENTRES, moved)]
    assert_allclose(sites[0], sites[1], atol=1e-12)
    assert change(*sites) < 1e-12


def test_the_step_reports_the_symmetry_its_model_breaks(run, tmp_path):
    staged(tmp_path, run)
    context = build(tmp_path, validation_warn_meV=0.5)
    context.validate()
    report = context.results["validation"]["symmetry"]
    # The layer has C3v, and its real hops time reversal: 12 operations on k.
    assert report["crystal_operations"] == 12 and report["operations"] == 12
    assert report["mesh_rms_meV"] < 1e-4 and report["max_meV"] < 1e-4
    assert "model_breaks_symmetry" not in context.record.warning_codes()
    own = build(tmp_path, ws_correction="recompute", validation_warn_meV=0.5)
    own.validate()
    broken = own.results["validation"]["symmetry"]
    assert broken["operations"] == 12 and broken["mesh_rms_meV"] < 1e-4
    assert broken["max_meV"] > 1.0 and broken["rms_meV"] <= broken["max_meV"]
    assert "model_breaks_symmetry" in own.record.warning_codes()


def test_a_run_without_the_symmetry_is_not_judged_by_it(run, tmp_path):
    translations, hopping, *_ = run
    strained = hopping.copy()
    strained[np.flatnonzero(~translations.any(axis=1))[0]] += np.diag(
        [0.05, -0.05, 0.0]
    )  # p_x apart from p_y
    staged(tmp_path, (translations, strained))
    context = build(tmp_path)
    context.validate()
    report = context.results["validation"]["symmetry"]
    assert report["crystal_operations"] == 12 and report["operations"] == 4  # one mirror, time reversal
    assert report["max_meV"] < 1e-4


@pytest.mark.parametrize("mesh, judged, undecided", [(1, 1, 11), (2, 3, 9), (3, 6, 0), (6, 6, 0)])
def test_an_operation_the_mesh_cannot_tell_from_the_rest_is_not_judged(mesh, judged, undecided):
    """Γ and the M points alone look alike with and without time reversal, which this band breaks."""
    star = np.array([[1, 0, 0], [0, 1, 0], [-1, -1, 0]])

    def energies(points):
        return np.cos(2 * np.pi * points @ star.T + 0.5).sum(axis=1)[:, None]

    candidates = crystal_operations(LATTICE, ATOMS, ["Te", "Mn"], (0, 1))
    report = symmetry_report(energies, candidates, (mesh, mesh, 1), (0, 1), (-9.0, 9.0))
    assert (report["operations"], report["undecided"]) == (judged, undecided)
    assert (report["max_meV"] or 0.0) < 1e-9  # time reversal alone moves the band by up to 2.5 eV


def test_the_candidate_operations_are_the_crystals():
    def count(atoms, species, periodic=(0, 1)):
        return len(crystal_operations(LATTICE, atoms, species, periodic))

    above = ATOMS + [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]]
    assert count(ATOMS, ["Te", "Mn"]) == count(above, ["Te", "Mn"]) == 12
    # One species on both honeycomb sites, or one atom alone: time reversal adds no operation to C6v.
    assert count(ATOMS, ["C", "C"]) == count(ATOMS[:1], ["C"]) == 12
    moved = ATOMS + [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]]  # off both its site and the mirror lines
    assert count(moved, ["Te", "Mn"]) == 2
    identity = crystal_operations(LATTICE, ATOMS, ["Te", "Mn"], (0, 1))[0]
    assert_array_equal(identity, np.eye(3))
    # The same atoms as a bulk crystal also have the mirror through their own plane.
    assert count(ATOMS, ["Te", "Mn"], (0, 1, 2)) == 24


def test_a_model_without_atoms_is_not_judged(run, tmp_path):
    staged(tmp_path, run, atoms=False)
    context = build(tmp_path)
    context.validate()
    assert context.results["validation"]["symmetry"] is None


@pytest.mark.parametrize("position", [False, True])
def test_the_library_loader_places_the_images_by_the_atoms(run, tmp_path, position):
    staged(tmp_path, run)
    if position:
        translations, hopping, *_ = run
        r = np.zeros((len(translations), 3, 3, 3), complex)
        r[np.flatnonzero(~translations.any(axis=1))[0]][np.arange(3), np.arange(3)] = CENTRES
        write_tb(tmp_path / "wannier90_tb.dat", LATTICE, translations, [1] * len(translations), hopping, r)
    model = WannierModel.from_directory(tmp_path, ef=FERMI, interpolation="sites")
    points = generic_points()
    energies = model.energies(points)
    assert_allclose(model.energies(rotated(points)), energies, atol=1e-7)
    assert_allclose(energies, build(tmp_path).model.energies(points), atol=1e-7)
    # One position per atom, unless the position matrices carry the centres themselves.
    assert_allclose(model.centres, CENTRES if position else ATOMS[SITE], atol=1e-9)
    files = resolve_wannier_files(tmp_path, interpolation="sites")
    assert files["win"].name == "wannier90.win" and "wsvec" not in files
    assert set(map(str, files.values())) == set(model.source_files.values())


def family(directory, member=None, **top):
    """The staged run as a one-member finite-field family."""
    files = {
        key: f"wannier90{end}"
        for key, end in (("hr", "_hr.dat"), ("centres", "_centres.xyz"), ("win", ".win"))
    }
    members = [{"label": "a", "D": 0.0, "files": files, **(member or {})}]
    path = directory / "family.json"
    path.write_text(json.dumps({"n_occ": 1, "members": members, **top}))
    return path


def test_the_image_rule_of_a_family_manifest_reaches_its_members(run, tmp_path):
    staged(tmp_path, run)
    plain = ModelFamily.from_manifest(family(tmp_path)).members[0].loader
    sites = ModelFamily.from_manifest(family(tmp_path, interpolation="sites"))
    points = generic_points()
    model = sites.model(0).source_model
    energies = model.energies(points)
    assert_allclose(model.energies(rotated(points)), energies, atol=1e-8)
    assert_allclose(model.centres, ATOMS[SITE], atol=1e-9)
    assert plain.interpolation == "standard"
    assert sites.members[0].loader.fingerprint() != plain.fingerprint()
    assert tmp_path / "wannier90.win" in sites.input_files()
    # A member's own rule comes first; the one its files imply is not a new model.
    own = family(tmp_path, member={"interpolation": "standard"}, interpolation="sites")
    assert ModelFamily.from_manifest(own).members[0].loader.fingerprint() == plain.fingerprint()


def test_a_split_family_map_keeps_the_members_image_rule(run, tmp_path):
    from queer.workflows.finite_field import load_finite_field_source, split_harmonic_map
    from queer.workflows.runner import _input_files

    staged(tmp_path, run)
    manifest = family(tmp_path, interpolation="sites")
    config = config_from_mapping(
        {
            "workflow": "harmonic_map",
            "inputs": {"family_manifest": str(manifest)},
            "parameters": {"amplitudes": [1e4]},
        }
    )
    child = split_harmonic_map(config)[0][0]
    assert child.parameters["interpolation"] == "sites"
    assert Path(child.inputs["win"]) == tmp_path / "wannier90.win"
    assert tmp_path / "wannier90.win" in _input_files(config)
    points = generic_points()
    whole = load_finite_field_source(config).model(0).source_model
    assert_allclose(load_finite_field_source(child).energies(points), whole.energies(points), atol=1e-12)


def test_the_generators_driver_places_the_functions_alike(generator_images):
    """The two engines' assignments, on atoms, between atoms and on images of either."""
    rng = np.random.default_rng(20261220)
    for trial in range(40):
        lattice = np.diag([4.0, 5.0, 9.0]) + rng.uniform(-0.8, 0.8, (3, 3))
        atoms = rng.uniform(0, 1, (4, 3)) @ lattice
        near = atoms[rng.integers(0, 4, 6)] + rng.normal(0, 0.15, (6, 3))
        between = 0.5 * (atoms[:2] + atoms[2:])
        centres = np.vstack([near, between]) + rng.integers(-2, 3, (8, 3)) @ lattice
        mine, theirs = [
            rule(centres, atoms, lattice) for rule in (site_positions, generator_images.site_positions)
        ]
        assert_array_equal(mine[1], theirs[1])
        assert_array_equal(mine[0], theirs[0])
    assert_array_equal(generator_images.site_positions(CENTRES, np.zeros((0, 3)), LATTICE)[1], [-1, -1, -1])


def test_the_library_loader_names_what_the_sites_need(run, tmp_path):
    staged(tmp_path, run, atoms=False)
    with pytest.raises(ValueError, match="needs the atoms"):
        WannierModel.from_directory(tmp_path, interpolation="sites")


def test_the_band_files_still_check_that_the_files_belong_together(run, tmp_path):
    _, _, own = placed(run, CENTRES)
    staged(tmp_path, run, reference=own)
    context = build(tmp_path, validation_warn_meV=1.0, validation_fail_meV=2.0)
    context.validate()
    validation = context.results["validation"]
    # wannier90's own rule reproduces its bands; the atoms' placement moves them past both limits.
    assert validation["band_dat"]["rule"] == "recompute"
    assert validation["band_dat"]["in_window_max_meV"] < 1e-4
    moved = validation["image_placement"]["in_window_max_meV"]
    assert moved > 2.0 and context.record.warning_codes() == ["ws_image_placement_shift"]
    assert f"{moved:.1f} meV" in context.record.warning_messages()[0]
    scores = context.results["model"]["ws_correction"]["scores"]
    assert set(scores) == {"off", "recompute", "atoms"}
    assert scores["atoms"]["in_window_max_meV"] == pytest.approx(moved, rel=1e-6)
    # Band files of another run are refused as before.
    translations, hopping = own
    other = hopping.copy()
    other[np.flatnonzero(~translations.any(axis=1))[0]] += np.diag([0.01, -0.01, 0.0])
    staged(tmp_path, run, reference=(translations, other))
    with pytest.raises(RunnerError) as caught:
        build(tmp_path, validation_fail_meV=2.0).validate()
    assert caught.value.code == ERR_VALIDATION


def test_without_atoms_the_step_says_so_and_follows_wannier90(run, tmp_path):
    staged(tmp_path, run, atoms=False)
    context = build(tmp_path)
    assert context.results["model"]["ws_correction"]["mode"] == "recompute"
    assert context.record.warning_codes() == ["ws_no_atoms", "ws_assumed_wannier90_default"]
    structure = {"species": ["Te", "Mn"], "cart": ATOMS.tolist()}
    known = build(tmp_path, structure=structure)
    assert known.results["model"]["ws_correction"]["mode"] == "atoms"
    assert known.record.warning_codes() == []
