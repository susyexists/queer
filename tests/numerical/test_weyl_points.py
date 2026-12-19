"""weyl_points on analytic lattice models with known nodes, chiralities and classes."""

import time

import numpy as np
import pytest
from weyl_models import (
    PAULI,
    double_weyl,
    embedded,
    four_node,
    gapped,
    nodal_ring,
    roughened,
    stacked,
    two_node,
)

from queer.observables import nodes as nodes_module
from queer.observables.geometry import chirality as quadrature_chirality
from queer.observables.nodes import CLASSES, ORIGINS, SOURCES, pairs_near_fermi, weyl_points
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


def test_a_finer_mesh_settles_what_the_offset_pass_found():
    # On a 4^3 mesh the half-step pass finds nodes the primary one missed; the 8^3 mesh adds none.
    result = search(roughened(four_node()), mesh_spacing=1.6)
    meta = result.metadata
    assert meta["offset_new"] == 2 and len(result["energy"]) == 4
    assert [(level["mesh"], level["new"]) for level in meta["mesh_levels"]] == [([8, 8, 8], 0)]
    assert meta["mesh_converged"] is True and meta["status"] == "complete"
    assert {ORIGINS[i] for i in result["origin"]} == {"primary", "offset"}


def test_without_refinement_an_offset_find_leaves_the_search_incomplete():
    result = search(roughened(four_node()), mesh_spacing=1.6, mesh_refinements=0)
    assert result.metadata["mesh_levels"] == [] and result.metadata["mesh_converged"] is False
    assert any("offset mesh found 2" in reason for reason in result.metadata["reasons"])
    with pytest.raises(ValueError, match="mesh_refinements"):
        search(four_node(), mesh_refinements=-1)


def test_refinement_stops_when_a_finer_mesh_finds_no_fewer_new_points():
    # A line is sampled at more points by every finer mesh: one level shows it, the rest are not run.
    result = search(nodal_ring(), mesh_spacing=1.6, mesh_refinements=3)
    assert [level["mesh"] for level in result.metadata["mesh_levels"]] == [[8, 8, 8]]
    # Unsettled points are not completed by symmetry: their images would multiply them.
    assert ORIGINS.index("symmetry") not in set(result["origin"])
    assert set(classes(result)) == {"nodal_line"}


def test_pairs_near_the_fermi_energy_are_those_whose_bands_both_reach_the_range():
    # Two copies of a small two-node model at -0.3 and +0.3 eV: twin pairs 1/2 and 3/4, a gap between.
    model = stacked(two_node(scale=0.03), (-0.3, 0.3))
    assert pairs_near_fermi(model, fermi_range=0.1, mesh_spacing=SPACING)["pairs"] == []
    found = pairs_near_fermi(model, fermi_range=0.35, mesh_spacing=SPACING)
    # The pair the Fermi level cuts first, then its neighbours.
    assert found["filling_at_fermi"] == 2.0
    assert [pair["occupied_bands"] for pair in found["pairs"]] == [2, 1, 3]
    gaps = {pair["occupied_bands"]: pair["min_gap_eV"] for pair in found["pairs"]}
    assert gaps[2] > 0.25 and gaps[1] < 0.02 and gaps[3] < 0.02
    with pytest.raises(ValueError, match="fermi_range"):
        pairs_near_fermi(model, fermi_range=0.0)


def test_a_gapped_count_anchors_the_pairs_on_its_band_edges():
    model = stacked(two_node(scale=0.03), (-0.3, 0.3))
    found = pairs_near_fermi(model, fermi_range=0.2, mesh_spacing=SPACING, occupied_bands=2)
    edges = found["band_edges"]
    assert found["anchor"] == "band_edges" and found["fermi_in_gap"] is True
    assert edges["gap_eV"] == pytest.approx(edges["cbm_eV"] - edges["vbm_eV"]) and edges["gap_eV"] > 0.28
    np.testing.assert_allclose(found["window_eV"], [edges["vbm_eV"] - 0.2, edges["cbm_eV"] + 0.2])
    assert found["charge_neutral_eV"] == pytest.approx(0.0, abs=1e-12)
    assert [pair["occupied_bands"] for pair in found["pairs"]] == [2, 1, 3]
    # Without the count the same range about E_F reaches only the gapped pair.
    plain = pairs_near_fermi(model, fermi_range=0.2, mesh_spacing=SPACING)
    assert plain["anchor"] == "fermi_energy" and [p["occupied_bands"] for p in plain["pairs"]] == [2]
    with pytest.raises(ValueError, match="occupied_bands"):
        pairs_near_fermi(model, fermi_range=0.2, mesh_spacing=SPACING, occupied_bands=4)


def test_an_operation_broken_by_less_than_the_splitting_is_a_near_operation():
    exact = search(two_node()).metadata
    broken = search(two_node(broken=0.05)).metadata
    mirror = (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)

    def near(metadata):
        return {tuple(map(tuple, op["rotation"])): op["deviation_eV"] for op in metadata["near_operations"]}

    # The model keeps the mirror; operations that mix z with x or y it breaks by eV.
    assert mirror not in near(exact) and exact["symmetry_breaking_eV"] > 1.0
    assert 0.05 < near(broken)[mirror] <= 0.1
    assert (
        broken["symmetry_breaking_eV"] == min(near(broken).values())
        and 0.05 < broken["symmetry_breaking_eV"] <= 0.1
    )
    assert all(broken["sym_tol_used_eV"] < d < broken["pair_gap_median_eV"] for d in near(broken).values())


def test_energy_window_keeps_the_nodes_inside_it():
    result = search(four_node(energy_shift=0.5), energy_window=(-0.4, 0.4))
    np.testing.assert_allclose(result["energy"], -0.25, atol=1e-8)
    assert len(result["energy"]) == 2
    assert result.metadata["net_chirality"] == -2
    # The charges of a window need not cancel: only the whole zone owes a zero sum.
    assert result.metadata["net_chirality_scope"] == "energy_window"
    assert result.metadata["status"] == "complete"
    assert not any("Nielsen" in reason for reason in result.metadata["reasons"])


def test_flux_chirality_matches_the_sphere_quadrature():
    model = two_node()
    result = search(model)
    for k, chi in zip(result["kpoints"], result["chirality"], strict=True):
        value = float(quadrature_chirality(model, k, radius=0.05, occupied_bands=1)["chirality"])
        assert value == pytest.approx(chi, abs=1e-3)


def test_deadline_in_the_past_stops_the_search():
    with pytest.raises(TimeoutError, match="time budget"):
        search(two_node(), deadline=time.time() - 1)


def test_a_budget_spent_after_the_refinement_keeps_the_nodes(monkeypatch):
    saved = []

    def checkpoint(state):
        saved.append(state)
        # The budget ends once the touching points are known.
        monkeypatch.setattr(nodes_module, "_expired", lambda deadline: True)

    result = search(two_node(), deadline=time.time() + 3600, checkpoint=checkpoint)
    assert saved[0]["stage"] == "refinement" and len(saved[0]["kpoints"]) == 2
    np.testing.assert_allclose(np.sort(saved[0]["kpoints"][:, 2]), [-0.25, 0.25], atol=1e-8)
    nodes = by_position(result)
    np.testing.assert_allclose(nodes["kpoints"], [[0, 0, -0.25], [0, 0, 0.25]], atol=1e-8)
    # Without a flux the full-rank crossings take their charge from the local model.
    assert nodes["chirality"].tolist() == [1, -1]
    assert [SOURCES[i] for i in nodes["chirality_source"]] == ["local_model"] * 2
    assert not nodes["chirality_resolved"].any()
    assert result.metadata["status"] == "incomplete"
    assert result.metadata["skipped_stages"] == ["the offset pass", "the symmetry completion"]
    assert any("flux of 2 nodes" in reason for reason in result.metadata["reasons"])


def test_a_flat_cone_gets_its_flux_on_a_surface_in_its_own_metric():
    # In-plane velocity 2e-3 of the one along z: on a plain cube the cone's gap is under the old floor.
    result = search(two_node(in_plane=2e-3))
    nodes = by_position(result)
    np.testing.assert_allclose(nodes["kpoints"], [[0, 0, -0.25], [0, 0, 0.25]], atol=1e-7)
    assert nodes["chirality"].tolist() == [1, -1]
    assert [SOURCES[i] for i in nodes["chirality_source"]] == ["flux"] * 2
    assert nodes["chirality_det"].tolist() == [1, -1]


def test_surface_shape_equalises_the_cone_gap():
    rng = np.random.default_rng(5)
    jacobian = rng.normal(size=(3, 3)) @ np.diag([1.0, 0.05, 0.002])
    _, singular, right = np.linalg.svd(jacobian)
    shape = nodes_module._surface_shape(singular, right, True)
    np.testing.assert_allclose(shape, shape.T, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(shape) > 0)
    vertices, _ = kernels.cube_surface(6)
    size = np.linalg.norm(vertices @ shape.T @ jacobian.T, axis=1) / np.linalg.norm(vertices, axis=1)
    np.testing.assert_allclose(size, singular[-1], rtol=1e-10)
    np.testing.assert_array_equal(nodes_module._surface_shape(singular, right, False), np.eye(3))


def test_symmetry_is_judged_against_the_pair_splitting():
    # A meV-scale pair with a 2 meV term that reverses under x -> -x: inside the 10 meV
    # tolerance, far outside a tenth of the splitting.
    result = search(two_node(scale=2e-3, broken=0.5))
    meta = result.metadata
    assert meta["sym_tol_used_eV"] == pytest.approx(0.1 * meta["pair_gap_median_eV"])
    assert meta["sym_tol_used_eV"] < meta["sym_tol_eV"]
    kept = [op for op in meta["operations"] if op["deviation_eV"] <= meta["sym_tol_used_eV"]]
    passed_before = [op for op in meta["operations"] if op["deviation_eV"] <= meta["sym_tol_eV"]]
    assert meta["operations_kept"] == len(kept) < len(passed_before)
    # sin(kx) survives only the operations that leave x alone.
    assert all(np.allclose(np.asarray(op["rotation"])[0], [1, 0, 0]) for op in kept)
    assert meta["missing_images"] == 0
    assert sorted(result["chirality"].tolist()) == [-1, 1]


def test_an_eV_scale_pair_keeps_the_stated_tolerance():
    meta = search(two_node()).metadata
    assert meta["sym_tol_used_eV"] == meta["sym_tol_eV"]


def test_avoided_minima_are_reported_once_each():
    meta = search(gapped()).metadata
    points = np.asarray([item["kpoint"] for item in meta["avoided"]], float)
    assert len(points)
    distance = kernels.periodic_distance(points, points, 2 * np.pi * np.eye(3))
    np.fill_diagonal(distance, np.inf)
    assert distance.min(initial=np.inf) > 0.01


def test_compass_search_moves_every_start_to_its_own_minimum():
    table = nodes_module.NodeTable(gapped(), None)
    starts = np.array([[0.03, -0.02, 0.04], [0.47, 0.52, 0.46]])
    found = nodes_module._compass(table, starts, 0, 0.05)
    before = table.scan(starts, 0)[0]
    after = table.scan(found, 0)[0]
    assert np.all(after < before)
    np.testing.assert_allclose(found[0], 0, atol=1e-6)


def test_every_batch_through_the_pool_gives_the_same_nodes(monkeypatch):
    from queer.execution import ExecutionOptions
    from queer.observables import _node_table

    serial = by_position(search(embedded(two_node()), n_occ=3))
    # Every batch counts as heavy: the search runs through the pool it opens once.
    monkeypatch.setattr(_node_table, "INLINE_WORK", 0.0)
    monkeypatch.setattr(_node_table, "TASK_WORK", 1.0)
    result = search(embedded(two_node()), n_occ=3, execution=ExecutionOptions(workers=2))
    nodes = by_position(result)
    np.testing.assert_allclose(nodes["kpoints"], serial["kpoints"], atol=1e-8)
    np.testing.assert_allclose(nodes["energy"], serial["energy"], atol=1e-9)
    assert nodes["chirality"].tolist() == serial["chirality"].tolist()
    assert result.metadata["status"] == "complete"


@pytest.mark.parametrize("order", [(1, 5), (5, 1)])
def test_pairs_searched_on_one_table_match_their_own_searches(order):
    # Copies that differ: a pair given another pair's bands must show.
    model = stacked([roughened(four_node(), seed=s) for s in (102, 101, 108)], (0.0, 12.0, 24.0))
    options = {"mesh_spacing": 1.6}
    with nodes_module.node_table(model) as table:
        table.cover(0, 4)
        shared = {n: search(model, n_occ=n, table=table, **options) for n in order}
        # The primary, the half-step and the halved mesh, each scanned once for both pairs.
        assert len(table._meshes) == 3
    for n, mine in shared.items():
        alone = search(model, n_occ=n, **options)
        for key in ("offset_new", "mesh_levels", "seeds", "offset_seeds", "status"):
            assert mine.metadata[key] == alone.metadata[key]
        np.testing.assert_allclose(by_position(mine)["kpoints"], by_position(alone)["kpoints"], atol=1e-9)
        assert by_position(mine)["chirality"].tolist() == by_position(alone)["chirality"].tolist()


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


def test_a_direction_softer_than_the_rank_threshold_reads_as_a_line():
    # In-plane velocity 2e-4 of the one along z: the gap there is below what the rank test resolves.
    result = search(two_node(in_plane=2e-4))
    assert set(classes(result)) == {"nodal_line"}
    assert result.metadata["counts"]["weyl"] == 0 and result.metadata["net_chirality"] == 0


def test_the_line_test_follows_a_ring_and_stops_beside_a_cone():
    ring = search(nodal_ring())
    table = nodes_module.NodeTable(nodal_ring(), None)
    step = nodes_module.LINE_STEP_SHARE * 0.6
    for point in np.asarray(ring["kpoints"])[:4]:
        right = np.linalg.svd(table.linearize(point[None, :], 0).jacobian[0])[2]
        assert nodes_module._on_line(table, point, right, step, 0, 1e-6)
    cone = nodes_module.NodeTable(two_node(), None)
    node = np.array([0.0, 0.0, 0.25])
    right = np.linalg.svd(cone.linearize(node[None, :], 0).jacobian[0])[2]
    assert not nodes_module._on_line(cone, node, right, step, 0, 1e-6)
