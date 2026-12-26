"""Surfaces along any lattice plane, their spectra by decimation, and Fermi arcs between projected nodes."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from weyl_models import two_node

from queer.models.wannier import WannierModel
from queer.observables.arcs import principal_blocks, project_nodes, surface_cell, surface_spectra
from queer.observables.surface import surface_state
from queer.physics.surface_cell import (
    cleave_fraction,
    rehome,
    surface_basis,
    surface_kpoints,
    surface_translations,
)

ORIGIN = np.zeros((2, 3))


def bloch(translations, hopping, k):
    phases = np.exp(2j * np.pi * (np.asarray(translations) @ np.asarray(k, float)))
    return np.tensordot(phases, hopping, axes=(0, 0))


def random_model(seed, n=4):
    """A Hermitian table with hops out to two cells along every axis and orbitals spread in the cell."""
    rng = np.random.default_rng(seed)
    lattice = np.array([[3.0, 0.2, 0.1], [0.4, 3.5, -0.3], [0.2, 0.5, 5.0]])
    keys = {(0, 0, 0)}
    while len(keys) < 15:
        keys.add(tuple(int(x) for x in rng.integers(-2, 3, size=3)))
    table = {}
    for key in keys:
        block = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        minus = tuple(-x for x in key)
        table[key] = table.get(key, 0) + 0.1 * block
        table[minus] = table.get(minus, 0) + 0.1 * block.conj().T
    translations = np.array(sorted(table))
    hopping = np.array([table[key] for key in sorted(table)])
    positions = rng.uniform(0, 1, size=(n, 3)) @ lattice
    return WannierModel(translations, hopping, lattice=lattice, centres=positions)


@pytest.mark.parametrize(
    "miller", [(0, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1), (2, -1, 3), (0, 2, 4), (-3, 5, 7)]
)
def test_the_surface_basis_spans_the_plane_and_steps_one_plane_at_a_time(miller):
    m = np.array(miller) // np.gcd.reduce(np.array(miller))
    lattice = random_model(0).lattice
    for basis in (surface_basis(miller), surface_basis(miller, lattice)):
        assert basis.dtype.kind == "i" and round(np.linalg.det(basis)) == 1
        assert basis[0] @ m == 0 and basis[1] @ m == 0 and basis[2] @ m == 1


def test_the_reduced_basis_is_no_longer_than_the_plain_one():
    lattice = random_model(0).lattice
    plain, reduced = surface_basis((-3, 5, 7)), surface_basis((-3, 5, 7), lattice)
    assert (
        np.linalg.norm(reduced[:2] @ lattice, axis=1).sum()
        <= np.linalg.norm(plain[:2] @ lattice, axis=1).sum()
    )


def test_the_widest_gap_between_planes_is_where_the_crystal_cleaves():
    assert cleave_fraction([0.1, 0.2, 0.25, 0.7]) == pytest.approx(0.475)
    assert cleave_fraction([0.1, 0.2, 0.3, 0.55]) == pytest.approx(0.825)
    assert cleave_fraction([0.95, 0.05, 0.5]) == pytest.approx(0.275)


@pytest.mark.parametrize("miller", [(0, 0, 1), (1, 1, 0), (2, -1, 3)])
def test_the_surface_cell_keeps_every_level_and_moves_k_with_it(miller):
    model = random_model(1)
    basis = surface_basis(miller, model.lattice)
    translations = surface_translations(model.translations, basis)
    assert_array_equal(translations @ basis, model.translations)
    rng = np.random.default_rng(2)
    for k in rng.uniform(-0.5, 0.5, size=(5, 3)):
        old = np.linalg.eigvalsh(bloch(model.translations, model.hopping_matrices, k))
        new = np.linalg.eigvalsh(bloch(translations, model.hopping_matrices, surface_kpoints(k, basis)))
        assert_allclose(new, old, atol=1e-12)


def test_rehoming_keeps_the_levels_and_every_hop_s_length():
    model = random_model(3)
    heights = (model.centres @ np.linalg.inv(model.lattice))[:, 2] + np.array([0.0, 1.3, -0.6, 2.1])
    translations, hopping, shift = rehome(model.translations, model.hopping_matrices, heights, 0.4)
    moved = heights - shift
    assert np.all((moved >= 0.4) & (moved < 1.4))
    for k in np.random.default_rng(4).uniform(-0.5, 0.5, size=(5, 3)):
        assert_allclose(
            np.linalg.eigvalsh(bloch(translations, hopping, k)),
            np.linalg.eigvalsh(bloch(model.translations, model.hopping_matrices, k)),
            atol=1e-12,
        )
    # A hop joins the same two places as before: R3 + h_j - h_i is unchanged.
    old = {
        (i, j, round(float(r[2] + heights[j] - heights[i]), 9), int(r[0]), int(r[1])): h[i, j]
        for r, h in zip(model.translations, model.hopping_matrices)
        for i in range(4)
        for j in range(4)
    }
    new = {
        (i, j, round(float(r[2] + moved[j] - moved[i]), 9), int(r[0]), int(r[1])): h[i, j]
        for r, h in zip(translations, hopping)
        for i in range(4)
        for j in range(4)
        if h[i, j] != 0
    }
    assert set(new) <= set(old) and all(new[key] == old[key] for key in new)


def test_decimation_agrees_with_the_existing_surface_green_function_and_a_thick_slab():
    model = two_node()
    cell = surface_cell(model, (0, 0, 1), positions=ORIGIN)
    assert_array_equal(cell.basis, np.eye(3, dtype=int))
    points = np.array([[0.1, 0.05, 0.0], [0.3, -0.2, 0.0], [0.0, 0.0, 0.0]])
    energies = np.array([-0.3, 0.0, 0.4])
    mine = surface_spectra(cell, points, energies, eta=0.02)
    green = surface_state(model, points, omega=energies, surface_direction="c", eta=0.02)
    # The existing routine's first face is cell 0's, whose outward normal is -c: the opposite face.
    assert_allclose(mine["opposite"], green["spectrum"], rtol=1e-9, atol=1e-10)
    assert_allclose(mine["surface"], green["bottom_spectrum"], rtol=1e-9, atol=1e-10)
    assert_allclose(mine["bulk"], green["bulk_spectrum"], rtol=1e-9, atol=1e-10)
    slab = surface_state(
        model, points, omega=energies, surface_direction="c", eta=0.02, method="slab", slab_layers=80
    )
    assert_allclose(mine["surface"], slab["bottom_spectrum"], rtol=0.05, atol=0.05)
    assert_allclose(mine["opposite"], slab["spectrum"], rtol=0.05, atol=0.05)


def test_the_principal_layer_holds_the_longest_hop_along_t():
    model = random_model(5)
    cell = surface_cell(model, (1, 1, 0))
    assert cell.layers == np.max(np.abs(cell.translations[:, 2]))
    onsite, forward = principal_blocks(cell, [0.13, -0.27])
    assert_allclose(onsite, onsite.conj().T, atol=1e-12)
    assert onsite.shape == forward.shape == (cell.nbnd, cell.nbnd)


@pytest.mark.parametrize("miller", [(1, 0, 0), (1, 1, 0)])
def test_a_fermi_arc_joins_the_projections_of_two_opposite_nodes(miller):
    """two_node's nodes sit at k_z = +-1/4; each k_z slice beyond them is a Chern insulator.

    The edge of a slice with |k_z| > 1/4 carries one chiral mode through E = 0, so at E = 0 a
    side surface shows one arc from one projected node to the other through k_z = 1/2, and no
    surface weight between the nodes through k_z = 0.
    """
    model = two_node()
    cell = surface_cell(model, miller, positions=ORIGIN)
    nodes = project_nodes(cell, [[0, 0, 0.25], [0, 0, -0.25]], [-1, +1])
    assert len(nodes) == 2 and sorted(n["net_chirality"] for n in nodes) == [-1, 1]
    # The plane's coordinate along the nodes' line: k_z in the new cell is k . (third column of M^T).
    along = surface_kpoints([[0, 0, 1]], cell.basis)[0, :2]
    for face in ("surface", "opposite"):
        between = surface_spectra(cell, [0.5 * along, 0.0 * along + 1e-3], [0.0], eta=0.002)
        arc, gap = between[face][0]
        bulk = between["bulk"][0]
        assert arc > 20 * max(bulk[0], 1e-3), (face, arc, bulk)
        assert gap < 0.1 * arc, (face, gap, arc)


def test_nodes_that_project_together_leave_only_their_net_charge():
    cell = surface_cell(two_node(), (0, 0, 1), positions=ORIGIN)
    nodes = project_nodes(cell, [[0, 0, 0.25], [0, 0, -0.25]], [-1, +1])
    assert len(nodes) == 1 and nodes[0]["net_chirality"] == 0 and nodes[0]["members"] == [0, 1]
