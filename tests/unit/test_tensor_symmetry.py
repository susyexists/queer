"""Neumann's rule with time reversal for the four photocurrent tensors, against tabulated forms.

Ordinary groups give the piezoelectric (symmetric) and gyrotropic (antisymmetric) counts. A
time-odd tensor under a magnetic group has the form of the time-even one under the group in
which each antiunitary gT acts as -R: so -3'm' and 3m' act on it as 32, and 2'/m as m.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from queer.physics.tensor_symmetry import (
    cartesian_operations,
    component_image,
    components,
    forbidden_residual,
    magnetic_group,
    magnetic_tensor_mask,
    mesh_images,
    mesh_orbits,
    rotation,
    tensor_projector,
)

C3 = rotation([0, 0, 1], 2 * np.pi / 3)
C2X = np.diag([1.0, -1.0, -1.0])
MX = np.diag([-1.0, 1.0, 1.0])
MY = np.diag([1.0, -1.0, 1.0])
INVERSION = -np.eye(3)
S4 = rotation([0, 0, 1], np.pi / 2) @ np.diag([1.0, 1.0, -1.0])
DIAGONAL_MIRROR = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
C3_111 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

# Generators (x along a twofold axis or mirror normal, z along the main axis), group order, and
# the independent components of shift_current, cpge, magnetic_shift_current, magnetic_injection_current.
GROUPS = {
    "32": ([(C3, False), (C2X, False)], 6, (2, 2, 2, 2)),
    "3m": ([(C3, False), (MX, False)], 6, (4, 1, 1, 4)),
    "-3m": ([(C3, False), (C2X, False), (INVERSION, False)], 12, (0, 0, 0, 0)),
    "mm2": ([(MX, False), (MY, False)], 4, (5, 2, 2, 5)),
    "-43m": ([(S4, False), (DIAGONAL_MIRROR, False), (C3_111, False)], 24, (1, 0, 0, 1)),
    "-3'm'": ([(C3, False), (C2X, False), (INVERSION, True)], 12, (0, 0, 2, 2)),
    "3m'": ([(C3, False), (MX, True)], 6, (4, 1, 2, 2)),
    "2'/m": ([(MX, False), (INVERSION, True)], 4, (0, 0, 4, 10)),
    "-3m'": ([(C3, False), (INVERSION, False), (C2X, True)], 12, (0, 0, 0, 0)),
}
KINDS = ("shift_current", "cpge", "magnetic_shift_current", "magnetic_injection_current")


@pytest.mark.parametrize("name", GROUPS)
def test_independent_components_match_the_tabulated_forms(name):
    generators, order, counts = GROUPS[name]
    assert len(magnetic_group(generators)) == order
    for kind, count in zip(KINDS, counts, strict=True):
        mask = magnetic_tensor_mask(generators, kind)
        assert mask["independent"] == count, (name, kind)
        assert mask["group_order"] == order
        projector = tensor_projector(generators, kind)
        np.testing.assert_allclose(projector @ projector, projector, atol=1e-12)


def project(generators, kind, seed=0):
    random = np.random.default_rng(seed).normal(size=27)
    return (tensor_projector(generators, kind) @ random).reshape(3, 3, 3)


def entry(tensor, label):
    return tensor[tuple("xyz".index(letter) for letter in label)]


def test_the_pt_symmetric_trigonal_group_allows_magnetic_injection_and_oblique_magnetic_shift():
    generators = GROUPS["-3'm'"][0]
    injection = project(generators, "magnetic_injection_current")
    for label in ("xyy", "yxy", "yyx"):
        assert entry(injection, label) == pytest.approx(-entry(injection, "xxx"), abs=1e-12)
    assert entry(injection, "yyy") == pytest.approx(0, abs=1e-12)
    shift = magnetic_tensor_mask(generators, "magnetic_shift_current")
    assert {"xyz", "zxy"} <= set(components(shift["allowed"]))
    assert not {"xxy", "yxy", "yyx", "xxx"} & set(components(shift["allowed"]))
    assert not magnetic_tensor_mask(generators, "shift_current")["allowed"].any()


def test_a_field_along_z_leaves_the_normal_shift_current_of_3m():
    shift = project(GROUPS["3m'"][0], "shift_current")
    for label in ("yxx", "xyx", "xxy"):
        assert entry(shift, label) == pytest.approx(-entry(shift, "yyy"), abs=1e-12)
    assert entry(shift, "xxx") == pytest.approx(0, abs=1e-12)


def test_in_plane_moments_allow_a_normal_incidence_magnetic_shift_current():
    generators = GROUPS["2'/m"][0]
    assert "xxy" in components(magnetic_tensor_mask(generators, "magnetic_shift_current")["allowed"])
    injection = set(components(magnetic_tensor_mask(generators, "magnetic_injection_current")["allowed"]))
    assert {"xxy", "yxx", "yyy"} <= injection
    assert "xxx" not in injection


def test_the_residual_measures_what_the_group_forbids():
    generators = GROUPS["-3'm'"][0]
    allowed = project(generators, "magnetic_injection_current", seed=3)
    assert forbidden_residual(allowed, generators, "magnetic_injection_current") <= 1e-12
    random = np.random.default_rng(4).normal(size=(5, 3, 3, 3))
    assert forbidden_residual(random, generators, "magnetic_injection_current") > 0.1
    assert forbidden_residual(np.zeros((3, 3, 3)), generators, "shift_current") is None
    whole = forbidden_residual(random, generators, "shift_current")
    assert whole == pytest.approx(1.0)
    assert forbidden_residual(1e-6 * random, generators, "shift_current", scale=1.0) <= 1e-5
    imaginary = 1j * project(GROUPS["32"][0], "cpge", seed=5)
    assert forbidden_residual(imaginary, GROUPS["32"][0], "cpge") <= 1e-12


def test_fractional_rotations_become_cartesian_ones():
    lattice = np.array([[3.0, 0.0, 0.0], [-1.5, 1.5 * np.sqrt(3), 0.0], [0.0, 0.0, 7.0]])
    turn = SimpleNamespace(rotation=np.array([[0, 1, 0], [-1, -1, 0], [0, 0, 1]]), antiunitary=True)
    ((matrix, antiunitary),) = cartesian_operations([turn], lattice)
    np.testing.assert_allclose(matrix, C3, atol=1e-12)
    assert antiunitary
    fractional = np.array([0.2, 0.7, 0.4])
    cartesian, image = fractional @ lattice, (fractional @ turn.rotation) @ lattice
    np.testing.assert_allclose(matrix @ cartesian, image, atol=1e-12)


def test_operations_that_are_not_a_finite_orthogonal_group_are_refused():
    with pytest.raises(ValueError, match="orthogonal"):
        magnetic_tensor_mask([(2 * np.eye(3), False)], "shift_current")
    with pytest.raises(ValueError, match="finite"):
        magnetic_group([(rotation([0, 0, 1], 1.0), False)])
    with pytest.raises(ValueError, match="kind"):
        tensor_projector([(np.eye(3), False)], "hall")


HEXAGONAL = np.array([[3.0, 0, 0], [-1.5, 1.5 * np.sqrt(3), 0], [0, 0, 20.0]])
MESH = (12, 12, 1)
POINTS = np.stack(np.meshgrid(*(np.arange(n) for n in MESH), indexing="ij"), axis=-1).reshape(-1, 3)


@pytest.mark.parametrize("name", ["32", "3m", "-3m", "-3'm'", "3m'"])
def test_mesh_orbits_hold_every_point_once_and_lead_to_their_representative(name):
    group = magnetic_group(GROUPS[name][0])
    images = mesh_images(group, HEXAGONAL, MESH)
    kept, size, orbit, through = mesh_orbits(POINTS, MESH, images)
    assert size.sum() == len(POINTS) and len(kept) < len(POINTS) / 4
    reached = np.einsum("ni,nij->nj", POINTS, images[through]) % MESH
    np.testing.assert_array_equal(reached, POINTS[kept][orbit])
    # The image in Cartesian k: R k, or -R k for an operation with time reversal, up to a reciprocal vector.
    reciprocal = 2 * np.pi * np.linalg.inv(HEXAGONAL).T
    for (matrix, antiunitary), image in zip(group, images, strict=True):
        turned = (-1 if antiunitary else 1) * (POINTS / MESH @ reciprocal) @ np.asarray(matrix).T
        shift = (POINTS @ image / MESH - turned @ np.linalg.inv(reciprocal))[:, :2]
        np.testing.assert_allclose(shift, np.round(shift), atol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_one_point_per_orbit_sums_a_covariant_tensor_field(kind):
    names = ["xxx", "xyy", "yxx", "yyy", "xxy", "yxy"]
    if kind in ("cpge", "magnetic_shift_current"):
        names = ["xxy", "yxy", "xyz", "yyz", "xxz", "yxz"]
    group = magnetic_group(GROUPS["3m'"][0])
    images = mesh_images(group, HEXAGONAL, MESH)
    matrices = [component_image(operation, kind, names) for operation in group]
    # A field T(g k) = g T(k): the group average of random values moved along each orbit.
    raw = np.random.default_rng(3).normal(size=(len(POINTS), len(names)))
    place = {tuple(point): row for row, point in enumerate(POINTS)}
    field = np.zeros_like(raw)
    for image, matrix in zip(images, matrices, strict=True):
        rows = [place[tuple(point)] for point in POINTS @ image % MESH]
        field[rows] += raw @ matrix.T / len(group)
    kept, size, orbit, through = mesh_orbits(POINTS, MESH, images)
    total = np.mean([matrix @ (size @ field[kept]) for matrix in matrices], axis=0)
    np.testing.assert_allclose(total, field.sum(axis=0), atol=1e-12)
    # Each operation is orthogonal on the tensor: the inverse takes the representative's value back.
    back = np.array(
        [np.linalg.solve(matrices[g], field[kept[o]]) for g, o in zip(through, orbit, strict=True)]
    )
    np.testing.assert_allclose(back, field, atol=1e-12)


def test_component_images_are_the_tensor_rule_written_out():
    operation = (rotation([0, 0, 1], 0.7) @ MX, True)
    names = [f"{a}{pair}" for a in "xyz" for pair in ("xy", "xz", "yz", "xx", "yy", "zz")]
    for kind, sign, symmetric in (("magnetic_injection_current", -1, True), ("shift_current", 1, True)):
        tensor = np.random.default_rng(5).normal(size=(3, 3, 3))
        tensor = tensor + tensor.swapaxes(1, 2)
        matrix = operation[0]
        moved = sign * np.einsum("ad,be,cf,def->abc", matrix, matrix, matrix, tensor)
        places = [tuple("xyz".index(letter) for letter in name) for name in names]
        values = np.array([tensor[place] for place in places])
        expected = [moved[place] for place in places]
        np.testing.assert_allclose(component_image(operation, kind, names) @ values, expected, atol=1e-12)


def test_a_mesh_the_group_does_not_keep_has_no_images():
    group = magnetic_group(GROUPS["32"][0])
    assert mesh_images(group, HEXAGONAL, (12, 10, 1)) is None
    assert mesh_images(group, HEXAGONAL, (12, 12, 5)) is not None
    with pytest.raises(ValueError, match="not closed"):
        mesh_orbits(POINTS[1:20], MESH, mesh_images(group, HEXAGONAL, MESH))
