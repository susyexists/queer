"""weyl_points on analytic lattice models with known nodes, chiralities and classes."""

import time

import numpy as np
import pytest
from weyl_models import PAULI, double_weyl, embedded, four_node, gapped, nodal_ring, two_node

from queer.observables.geometry import chirality as quadrature_chirality
from queer.observables.nodes import CLASSES, weyl_points
from queer.physics import nodes as kernels

SPACING = 0.6  # Angstrom^-1 on the unit cubic lattice: an 11^3 mesh


def search(model, n_occ=1, **options):
    options.setdefault("mesh_spacing", SPACING)
    return weyl_points(model, occupied_bands=n_occ, **options)


def by_position(result):
    order = np.lexsort(np.round(result["kpoints"], 6).T[::-1])
    return {name: np.asarray(result[name])[order] for name in result.arrays}


def classes(result):
    return [CLASSES[i] for i in result["node_class"]]


def test_two_nodes_at_their_analytic_positions_with_opposite_chirality():
    result = search(two_node())
    nodes = by_position(result)
    np.testing.assert_allclose(nodes["kpoints"], [[0, 0, -0.25], [0, 0, 0.25]], atol=1e-8)
    assert nodes["chirality"].tolist() == [1, -1]
    assert nodes["chirality_det"].tolist() == [1, -1]
    assert classes(result) == ["weyl", "weyl"]
    np.testing.assert_allclose(nodes["gap"], 0, atol=1e-8)
    np.testing.assert_allclose(nodes["type_ii_ratio"], 0, atol=1e-12)
    assert result.metadata["status"] == "complete"
    assert result.metadata["net_chirality"] == 0
    assert result.metadata["band_pair"] == [1, 2]


@pytest.mark.parametrize("tilt,type_ii", [(0.5, False), (2.5, True)])
def test_tilt_ratio_classifies_type_ii(tilt, type_ii):
    result = search(two_node(tilt=tilt))
    np.testing.assert_allclose(result["type_ii_ratio"], abs(tilt), rtol=1e-6)
    assert all((ratio > 1) == type_ii for ratio in result["type_ii_ratio"])
    assert sorted(result["chirality"].tolist()) == [-1, 1]


def test_time_reversal_pairs_share_chirality_and_close_their_orbits():
    result = search(four_node())
    nodes = by_position(result)
    np.testing.assert_allclose(
        nodes["kpoints"], [[-0.25, 0, 0], [0.25, 0, 0], [0.5, 0, -0.25], [0.5, 0, 0.25]], atol=1e-8
    )
    assert nodes["chirality"].tolist() == [-1, -1, 1, 1]
    assert len({int(o) for o in nodes["orbit"][:2]}) == 1 and nodes["orbit"][0] != nodes["orbit"][2]
    assert result.metadata["missing_images"] == 0
    assert result.metadata["status"] == "complete"


def test_double_weyl_nodes_carry_charge_two():
    result = search(double_weyl())
    nodes = by_position(result)
    np.testing.assert_allclose(nodes["kpoints"], [[0, 0, -0.25], [0, 0, 0.25]], atol=1e-6)
    assert nodes["chirality"].tolist() == [-2, 2]
    assert classes(result) == ["higher_order", "higher_order"]
    assert nodes["chirality_det"].tolist() == [0, 0]
    assert result.metadata["status"] == "complete"


def test_nodal_ring_points_are_one_line_and_never_weyl_points():
    result = search(nodal_ring())
    assert set(classes(result)) == {"nodal_line"}
    assert np.all(result["chirality"] == 0)
    assert len(result.metadata["nodal_lines"]) == 1
    k = 2 * np.pi * result["kpoints"]
    np.testing.assert_allclose(np.cos(k[:, 0]) + np.cos(k[:, 1]), 0.5, atol=1e-6)
    np.testing.assert_allclose(k[:, 2], 0, atol=1e-6)
    assert result.metadata["status"] == "complete"


def test_gapped_model_has_no_nodes():
    result = search(gapped())
    assert len(result["kpoints"]) == 0
    assert result.metadata["status"] == "complete"
    assert result.metadata["exhaustive"] is False
    assert result.metadata["avoided"][0]["gap_eV"] == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("factory", [two_node, four_node])
def test_spectator_bands_and_a_random_basis_keep_the_charges(factory):
    plain = search(factory())
    mixed = search(embedded(factory()), n_occ=3)
    assert len(mixed["kpoints"]) == len(plain["kpoints"])
    distance = kernels.periodic_distance(plain["kpoints"], mixed["kpoints"], 2 * np.pi * np.eye(3))
    nearest = distance.argmin(axis=1)
    assert sorted(nearest.tolist()) == list(range(len(nearest)))
    # The spectator coupling moves the nodes only slightly and keeps every charge.
    assert distance.min(axis=1).max() < 2e-2
    assert mixed["chirality"][nearest].tolist() == plain["chirality"].tolist()


def test_two_nodes_inside_one_coarse_cell_are_both_found():
    k0 = 0.2  # nodes 0.4 Angstrom^-1 apart on a 0.57 Angstrom^-1 mesh
    result = search(two_node(k0=k0))
    nodes = by_position(result)
    np.testing.assert_allclose(nodes["kpoints"][:, 2], [-k0 / (2 * np.pi), k0 / (2 * np.pi)], atol=1e-8)
    assert nodes["chirality"].tolist() == [1, -1]


def test_a_dropped_seed_reports_an_incomplete_search():
    result = search(four_node(), max_seeds=1, offset_pass=False)
    assert result.metadata["status"] == "incomplete"
    assert any("max_seeds" in reason for reason in result.metadata["reasons"])


def test_energy_window_keeps_the_nodes_inside_it():
    result = search(four_node(energy_shift=0.5), energy_window=(-0.4, 0.4))
    np.testing.assert_allclose(result["energy"], -0.25, atol=1e-8)
    assert len(result["energy"]) == 2
    assert result.metadata["net_chirality"] == -2
    assert result.metadata["status"] == "incomplete"


def test_flux_chirality_matches_the_sphere_quadrature():
    model = two_node()
    result = search(model)
    for k, chi in zip(result["kpoints"], result["chirality"], strict=True):
        value = float(quadrature_chirality(model, k, radius=0.05, occupied_bands=1)["chirality"])
        assert value == pytest.approx(chi, abs=1e-3)


def test_deadline_in_the_past_stops_the_search():
    with pytest.raises(TimeoutError, match="time budget"):
        search(two_node(), deadline=time.time() - 1)


def test_invalid_band_count_is_refused():
    with pytest.raises(ValueError, match="occupied_bands"):
        search(two_node(), n_occ=2)


def test_cube_flux_of_k_dot_sigma_lower_band_is_plus_one():
    vertices, plaquettes = kernels.cube_surface(6)
    states = []
    for q in vertices:
        _, vectors = np.linalg.eigh(np.einsum("a,aij->ij", q, PAULI))
        states.append(vectors[:, :1])
    edges, sides, orientation = kernels.surface_edges(plaquettes)
    links, smallest = kernels.edge_links(np.array(states), edges)
    flux, largest = kernels.surface_flux(links, sides, orientation)
    assert flux == pytest.approx(1.0, abs=1e-12)
    assert largest < kernels.FLUX_RESOLVED and smallest > kernels.LINK_FLOOR


def test_cube_surface_traverses_every_edge_once_each_way():
    _, plaquettes = kernels.cube_surface(4)
    _, sides, orientation = kernels.surface_edges(plaquettes)
    totals = np.zeros(sides.max() + 1)
    np.add.at(totals, sides.ravel(), orientation.ravel())
    assert np.all(totals == 0) and len(plaquettes) == 6 * 16


@pytest.mark.parametrize(
    "lattice,count",
    [
        (np.eye(3), 48),
        (np.diag([3.4, 3.4, 11.7]), 16),
        (np.array([[-1.7, 1.7, 5.85], [1.7, -1.7, 5.85], [1.7, 1.7, -5.85]]), 16),
        (np.array([[1.0, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, 1.6]]), 24),
    ],
)
def test_lattice_point_groups(lattice, count):
    operations = kernels.lattice_point_group(lattice)
    assert len(operations) == count
    np.testing.assert_allclose(operations[0], np.eye(3), atol=1e-12)
    for rotation in operations:
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
