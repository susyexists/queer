"""Analytic references for Wilson-loop Chern numbers, WCC flows and Z2 indices."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from tight_binding_models import (
    beside_each_other,
    inverted_bands,
    kane_mele,
    kane_mele_closing,
    moved,
    quadratic_touching,
    qwz,
    rice_mele,
    turned,
)

from queer.models.evaluation import states
from queer.observables import topology
from queer.observables.geometry import chern_number
from queer.observables.topology import (
    chern_cells,
    plane_kpoints,
    plane_loops,
    topology_planes,
    trim_points,
    wilson_plane,
)
from queer.physics.topology import (
    chern_from_phases,
    kramers_degenerate,
    kramers_phase_sum,
    plane_axes,
    wrap_phase,
    z2_from_wcc,
    z2_indices,
)


def cell_periodic_wcc(model, loop, axis):
    """Single-band WCC from PythTB's convention-I eigenvectors, closed with exp(-2 pi i tau_a)."""
    tau = model.centres @ np.linalg.inv(model.lattice)
    vectors = []
    for k in loop:
        phase = np.exp(2j * np.pi * (model.translations @ k))
        offsets = np.exp(2j * np.pi * (tau @ k))
        hamiltonian = np.einsum("r,rij->ij", phase, model.hopping_matrices) * offsets[None] / offsets[:, None]
        vectors.append(np.linalg.eigh(hamiltonian)[1][:, 0])
    vectors.append(vectors[0] * np.exp(-2j * np.pi * tau[:, axis]))
    product = np.prod([vectors[j].conj() @ vectors[j + 1] for j in range(len(loop))])
    return np.mod(-np.angle(product) / (2 * np.pi), 1.0)


def circular_distance(first, second):
    gap = np.abs(np.mod(np.asarray(first) - np.asarray(second), 1.0))
    return np.minimum(gap, 1.0 - gap)


@pytest.mark.parametrize("mass,expected", [(-3, 0), (-1, 1), (1, -1), (3, 0)])
def test_qwz_phase_diagram_from_wilson_loop_winding(mass, expected):
    model = qwz(mass)
    result = wilson_plane(model, 2, 0.0, occupied_bands=1, loop_points=31, transverse_points=24)
    assert int(result["chern"]) == expected and bool(result["converged"])
    assert abs(float(result["chern_raw"]) - expected) < 1e-10
    plaquette = chern_number(model, grid=(12, 12, 1))["chern_number"]
    assert_allclose(plaquette, expected, atol=1e-10)
    assert result.metadata["loop_axis"] == 0 and result.metadata["transverse_axis"] == 1
    assert result["wcc"].shape == (24, 1) and result["berry_phase"].shape == (24,)
    assert "z2" not in result.arrays and result.metadata["z2_computed"] is False


@pytest.mark.parametrize("mass,expected", [(-3, 0), (-1, 1), (1, -1), (3, 0)])
def test_the_cells_give_the_qwz_phase_diagram(mass, expected):
    result = chern_cells(qwz(mass), 2, occupied_bands=1, cells=24)
    assert int(result["chern"]) == expected and bool(result["converged"])
    assert abs(float(result["chern_raw"]) - expected) < 1e-9


@pytest.mark.parametrize("half_gap", [1e-2, 2e-4, 1e-6])
@pytest.mark.parametrize("side,expected", [(1, 1), (-1, 0)])
def test_the_cells_follow_a_closing_gap_between_the_points_of_a_loop(half_gap, side, expected):
    """At m = -2 + d the gap 2 d sits at Gamma, and the mass changes sign sqrt(2 d) away from it."""
    # The closing goes to the middle between two points and two loops.
    closing = np.array([0.5 / 81, 0.5 / 62, 0.0])
    model = moved(qwz(-2.0 + side * half_gap), closing)
    levels = model.energies(closing[None])[:, 0]
    assert_allclose(levels[1] - levels[0], 2 * half_gap, rtol=1e-6)
    result = chern_cells(model, 2, occupied_bands=1)
    assert int(result["chern"]) == expected and bool(result["converged"])
    assert abs(float(result["chern_raw"]) - expected) < 1e-9
    assert result.metadata["computed_cells"] < 6000
    if half_gap == 2e-4 and side == 1:
        loops = wilson_plane(model, 2, occupied_bands=1, max_refinements=12, refinement="adaptive")
        assert bool(loops["converged"]) and int(loops["chern"]) == 0  # what the cells are for


@pytest.mark.parametrize("half_gap", [1e-2, 1e-6])
@pytest.mark.parametrize("closing", [(0.5 / 24, 0.5 / 24), (0.5118, 0.9505), (0.5 / 24, 1e-4), (0.0, 0.0)])
def test_the_cells_see_a_whole_quantum_in_one_of_them(half_gap, closing):
    """A quadratic touching holds +-1 quantum, a phase of 2 pi that looks like none: its states turn."""
    for side, expected in ((1, 2), (-1, 0)):
        model = moved(quadratic_touching(side * half_gap), (*closing, 0.0))
        found = chern_cells(model, 2, occupied_bands=1, cells=24)
        assert abs(int(found["chern"])) == expected and bool(found["converged"])
        assert abs(float(found["chern_raw"]) - int(found["chern"])) < 1e-9
        assert float(found["smallest_link"]) >= topology.CELL_LINK


@pytest.mark.parametrize("half_gap", [1e-3, 1e-5])
@pytest.mark.parametrize("cells", [24, 60])
@pytest.mark.parametrize(
    "closing",
    [(0.21, 0.5), (0.4021, 1 / 3), (0.5, 0.21), (0.0, 0.3117), (0.3117, 0.0), (0.25, 0.0), (0.5, 0.5)],
)
def test_a_closing_on_the_edge_of_two_cells_counts_once(half_gap, cells, closing):
    """There the phase over the edge's midpoint is half a quantum, with a sign that rounding picks."""
    for side, expected in ((1, 1), (-1, 0)):
        model = moved(qwz(-2.0 + side * half_gap), (*closing, 0.0))
        found = chern_cells(model, 2, occupied_bands=1, cells=cells)
        assert int(found["chern"]) == expected and bool(found["converged"])
        assert abs(float(found["chern_raw"]) - expected) < 1e-9


def test_the_phase_alone_misses_a_whole_quantum(monkeypatch):
    monkeypatch.setattr(topology, "CELL_LINK", 0.0)
    model = moved(quadratic_touching(1e-6), (0.5 / 24, 0.5 / 24, 0.0))
    found = chern_cells(model, 2, occupied_bands=1, cells=24)
    assert bool(found["converged"]) and abs(int(found["chern"])) != 2


def test_cells_that_may_not_shrink_enough_are_not_called_converged():
    model = qwz(-2.0 + 1e-4)
    assert not bool(chern_cells(model, 2, occupied_bands=1, cells=12, max_halvings=1)["converged"])
    capped = chern_cells(model, 2, occupied_bands=1, cells=12, max_cells=200)
    assert not bool(capped["converged"]) and capped.metadata["computed_cells"] <= 200
    with pytest.raises(ValueError, match="cells"):
        chern_cells(model, 2, occupied_bands=1, cells=2)


# This bond closes the gap of the Kane-Mele layer midway between two of 81 points along either axis.
BETWEEN_THE_POINTS = -2 * np.cos(2 * np.pi * 27.5 / 81)


def cells_z2(model, value=0.0, *, fixed=2, occupied=2):
    found = chern_cells(model, fixed, value, occupied_bands=occupied, cells=24, z2=True)
    assert bool(found["z2_converged"]) and int(found["chern"]) == 0
    assert abs(float(found["z2_raw"]) - round(float(found["z2_raw"]))) < 1e-9
    assert float(found["kramers_split"]) < 1e-6
    return int(found["z2"])


@pytest.mark.parametrize("onsite,expected", [(1.0, 1), (2.5, 0)])
def test_the_cells_give_the_z2_of_the_kane_mele_layer(onsite, expected):
    assert cells_z2(kane_mele(onsite)) == expected
    # Both spins on their own, every level twice: the centres of the lines are pairs all the same.
    assert cells_z2(kane_mele(onsite, rashba=0.0)) == expected


@pytest.mark.parametrize("half_gap", [1e-2, 3e-4, 1e-5])
@pytest.mark.parametrize("on_a_line", [False, True])
def test_the_cells_tell_z2_beside_a_closing_gap_between_the_points_of_a_loop(half_gap, on_a_line):
    """The gap closes at k and -k, one in each half of the plane or both on the line k_b = 0."""
    onsite, closing = kane_mele_closing(BETWEEN_THE_POINTS)
    loops = []
    for side, expected in ((-1, 1), (1, 0)):
        model = kane_mele(onsite + side * half_gap, rashba=0.0, bond=BETWEEN_THE_POINTS)
        levels = model.energies(np.array([closing, -closing]))
        assert_allclose(levels[2] - levels[1], 2 * half_gap, rtol=1e-6)
        model = turned(model) if on_a_line else model
        assert cells_z2(model) == expected
        if half_gap == 3e-4:
            loops.append(
                wilson_plane(model, 2, occupied_bands=2, max_refinements=12, z2=True, refinement="adaptive")
            )
    if loops:  # what the cells are for: the loops see no difference, and nothing tells
        assert len({int(result["z2"]) for result in loops}) == 1
        assert all(bool(result["converged"]) and int(result["chern"]) == 0 for result in loops)
        assert not any(bool(result["z2_ambiguous"]) for result in loops)


@pytest.mark.parametrize("mass,expected", [(-2, (0, 1)), (0, (1, 1)), (2, (1, 0))])
@pytest.mark.parametrize("half_gap", [0.3, 1e-3, 1e-6])
def test_the_cells_tell_z2_beside_a_closing_at_a_time_reversal_invariant_momentum(mass, expected, half_gap):
    """At Gamma, at X and Y together (Z2 stays) and at M: neither half holds a flux, only the lines tell."""
    for side, index in zip((-1, 1), expected):
        assert cells_z2(inverted_bands(mass + side * half_gap)) == index


def test_the_cells_give_the_indices_of_a_strong_insulator_beside_its_transition():
    for mass, strong in ((3 - 1e-3, 1), (3 + 1e-3, 0)):
        model = inverted_bands(mass, dimensions=3)
        planes = topology_planes([0, 1, 2])
        found = {plane: cells_z2(model, plane[1], fixed=plane[0]) for plane in planes}
        expected = {"nu1": strong, "nu2": strong, "nu3": strong, "nu0": strong, "consistent": True}
        assert z2_indices(found) == expected


def test_the_z2_of_several_pairs_is_the_sum_of_theirs():
    onsite, _ = kane_mele_closing()
    below, above, wide = (kane_mele(value, rashba=0.0) for value in (onsite - 1e-3, onsite + 1e-3, 1.0))
    cases = (((below, above, wide), 0), ((below, above, above), 1), ((below, below, wide), 1))
    for layers, expected in cases:
        assert cells_z2(beside_each_other(layers), occupied=6) == expected


def test_the_cells_tell_no_z2_where_there_is_none():
    assert "z2" not in chern_cells(qwz(-1), 2, occupied_bands=1, cells=12, z2=True).arrays  # an odd set
    assert "z2" not in chern_cells(kane_mele(1.0), 2, 0.25, occupied_bands=2, cells=12, z2=True).arrays
    assert "z2" not in chern_cells(kane_mele(1.0), 2, occupied_bands=2, cells=12).arrays
    # A Chern number, no pairs, and cells or lines that may not shrink enough.
    both = beside_each_other([qwz(mass, centres=np.zeros((2, 3))) for mass in (-1, -1.2)])
    pair = chern_cells(both, 2, occupied_bands=2, cells=12, z2=True)
    assert int(pair["chern"]) == 2 and bool(pair["converged"]) and not bool(pair["z2_converged"])
    single = beside_each_other([rice_mele(0.4, 1.0, staggered=0.3), rice_mele(1.0, 0.4, staggered=0.3)])
    apart = chern_cells(single, 2, occupied_bands=2, cells=12, z2=True)
    assert bool(apart["converged"]) and float(apart["kramers_split"]) > topology.KRAMERS_SPLIT
    assert not bool(apart["z2_converged"])
    for options in ({"max_halvings": 1}, {"max_cells": 200}):
        capped = chern_cells(inverted_bands(2 - 1e-4), 2, occupied_bands=2, cells=12, z2=True, **options)
        assert not bool(capped["z2_converged"])
    odd = chern_cells(kane_mele(1.0), 2, occupied_bands=2, cells=13, z2=True)
    assert odd.metadata["cells"] == 14 and bool(odd["z2_converged"]) and int(odd["z2"]) == 1


def test_a_pair_of_equal_centres_has_a_sum_modulo_two():
    assert kramers_phase_sum([0.2, 0.2]) == pytest.approx((0.4, 0.0))
    assert kramers_phase_sum([0.7, 0.7]) == pytest.approx((1.4, 0.0))
    # Across the end of the circle: both ways of writing the pair at 0 agree.
    total, split = kramers_phase_sum([0.999, 0.001])
    assert min(total, 2.0 - total) < 1e-12 and split == pytest.approx(0.002)
    total, split = kramers_phase_sum([0.998, 0.4, 0.002, 0.4])
    assert (total, split) == pytest.approx((0.8, 0.004))
    assert kramers_phase_sum([0.1, 0.6])[1] == pytest.approx(0.5) and kramers_phase_sum([]) == (0.0, 0.0)
    with pytest.raises(ValueError, match="even"):
        kramers_phase_sum([0.1, 0.2, 0.3])


def test_refinement_doubles_until_resolved_and_reuses_the_coarser_loops():
    model = qwz(-1)
    refined = wilson_plane(
        model, 2, 0.0, occupied_bands=1, loop_points=21, transverse_points=2, max_refinements=4
    )
    final = refined.metadata["transverse_points"]
    assert refined.metadata["attempts"] > 1 and final == 2 ** refined.metadata["attempts"]
    assert bool(refined["converged"]) and int(refined["chern"]) == 1
    assert float(refined["max_phase_step"]) < np.pi / 2
    direct = wilson_plane(
        model, 2, 0.0, occupied_bands=1, loop_points=21, transverse_points=final, max_refinements=0
    )
    for name in ("transverse", "berry_phase", "wcc", "chern_raw"):
        assert_array_equal(refined[name], direct[name])
    capped = wilson_plane(
        model, 2, 0.0, occupied_bands=1, loop_points=21, transverse_points=2, max_refinements=0
    )
    assert not bool(capped["converged"]) and capped.metadata["transverse_points"] == 2
    odd = wilson_plane(
        model, 2, 0.0, occupied_bands=1, loop_points=21, transverse_points=9, max_refinements=0
    )
    assert odd.metadata["transverse_points"] == 10 and odd["transverse"][5] == 0.5


@pytest.mark.parametrize("v,w,centre", [(0.4, 1.0, 0.75), (1.0, 0.4, 0.25)])
def test_tau_half_chain_has_unitary_links_where_the_misapplied_closing_phase_is_singular(v, w, centre):
    model = rice_mele(v, w)
    loop_count = 81
    result = wilson_plane(model, 2, 0.0, occupied_bands=1, loop_points=loop_count, transverse_points=4)
    # Inversion about the bond centres pins the hybrid centre at 1/4 or 3/4 of a1.
    assert np.max(circular_distance(result["wcc"], centre)) < 1e-12
    assert_allclose(wrap_phase(result["berry_phase"] - 2 * np.pi * centre), 0, atol=1e-12)
    loop = plane_loops(2, 0.0, [0.0], loop_count)[0]
    solution = states(model, loop)
    first, last = solution.coefficients[0][:, :1], solution.coefficients[-1][:, :1]
    boundary = np.diag(np.exp(-2j * np.pi * np.array([0.0, 0.5])))
    # Periodic-gauge vectors have equal weights on A and B, so P exp(-2 pi i tau_a) P vanishes.
    assert abs((first.conj().T @ boundary @ first).item()) < 1e-15
    misapplied = abs((last.conj().T @ boundary @ first).item())
    lifted = loop[0] + np.array([1.0, 0.0, 0.0])
    closing = abs((last.conj().T @ model.basis_overlap(loop[-1], lifted) @ first).item())
    assert misapplied < 0.03 and closing > 0.99
    links = [
        abs(
            (
                solution.coefficients[j][:, :1].conj().T
                @ model.basis_overlap(loop[j], loop[j + 1])
                @ solution.coefficients[j + 1][:, :1]
            ).item()
        )
        for j in range(loop_count - 1)
    ]
    assert min(links) > 0.99


def test_rice_mele_wcc_equals_an_independent_cell_periodic_loop():
    model = rice_mele(0.4, 1.0, staggered=0.3)
    result = wilson_plane(model, 2, 0.0, occupied_bands=1, loop_points=81, transverse_points=2)
    loop = plane_loops(2, 0.0, [0.0], 81)[0]
    reference = cell_periodic_wcc(model, loop, 0)
    assert circular_distance(result["wcc"][0, 0], reference) < 1e-12
    # Misplacing the closing phase on periodic-gauge vectors shifts the centre far off.
    solution = states(model, loop)
    vectors = [solution.coefficients[j][:, 0] for j in range(len(loop))]
    vectors.append(vectors[0] * np.exp(-2j * np.pi * np.array([0.0, 0.5])))
    product = np.prod([vectors[j].conj() @ vectors[j + 1] for j in range(len(loop))])
    misplaced = np.mod(-np.angle(product) / (2 * np.pi), 1.0)
    assert circular_distance(misplaced, reference) > 0.1


@pytest.mark.parametrize("onsite,expected", [(1.0, 1), (2.5, 0)])
def test_kane_mele_z2_from_the_largest_gap_flow(onsite, expected):
    model = kane_mele(onsite)
    paired, split = kramers_degenerate(model.energies(trim_points([0, 1])).T, 1e-6)
    assert paired and split < 1e-12
    result = wilson_plane(model, 2, 0.0, occupied_bands=2, loop_points=31, transverse_points=12, z2=True)
    assert int(result["z2"]) == expected and not bool(result["z2_ambiguous"])
    assert int(result["z2_crossings"]) % 2 == expected
    assert int(result["chern"]) == 0 and bool(result["converged"])
    assert result["gap_midpoints"].shape == (7,) and result.metadata["z2_computed"] is True
    off_trim = wilson_plane(model, 2, 0.25, occupied_bands=2, loop_points=21, transverse_points=4, z2=True)
    assert "z2" not in off_trim.arrays and off_trim.metadata["z2_computed"] is False


def test_stacked_kane_mele_is_a_weak_topological_insulator():
    model = kane_mele(1.0, interlayer=0.1, height=3.0)
    assert kramers_degenerate(model.energies(trim_points([0, 1, 2])).T, 1e-6)[0]
    planes = topology_planes([0, 1, 2])
    assert planes == [(2, 0.0), (2, 0.5), (0, 0.0), (0, 0.5), (1, 0.0), (1, 0.5)]
    flows = {
        plane: wilson_plane(model, *plane, occupied_bands=2, loop_points=21, transverse_points=10, z2=True)
        for plane in planes
    }
    assert not any(bool(result["z2_ambiguous"]) for result in flows.values())
    indices = z2_indices({plane: int(result["z2"]) for plane, result in flows.items()})
    assert indices == {"nu1": 0, "nu2": 0, "nu3": 1, "nu0": 0, "consistent": True}


def test_z2_indices_report_unknown_and_inconsistent_planes():
    strong = {(axis, value): 1 if value == 0.0 else 0 for axis in range(3) for value in (0.0, 0.5)}
    assert z2_indices(strong) == {"nu1": 0, "nu2": 0, "nu3": 0, "nu0": 1, "consistent": True}
    clash = {**strong, (1, 0.0): 0}
    assert z2_indices(clash)["nu0"] is None and z2_indices(clash)["consistent"] is False
    partial = z2_indices({(2, 0.0): 1, (2, 0.5): None})
    assert partial == {"nu1": None, "nu2": None, "nu3": None, "nu0": None, "consistent": True}


def test_largest_gap_rule_counts_jumps_and_flags_centres_at_a_midpoint():
    # One Kramers pair separates and re-pairs across the cell boundary: a single jump.
    switching = [[0.5, 0.5], [0.35, 0.65], [0.2, 0.8], [0.05, 0.95]]
    flow = z2_from_wcc(switching, pos_tol=0.01)
    assert (flow.z2, flow.ambiguous) == (1, False)
    trivial = z2_from_wcc([[0.375, 0.625], [0.3125, 0.6875], [0.375, 0.625]])
    assert (trivial.z2, trivial.crossings, trivial.ambiguous) == (0, 0, False)
    assert_array_equal(trivial.gap_midpoints, [0.0, 0.0, 0.0])
    # The next point's 0.81 sits 0.0025 from the previous largest-gap midpoint 0.8125.
    assert z2_from_wcc([[0.25, 0.375], [0.25, 0.81]], pos_tol=0.01).ambiguous
    assert not z2_from_wcc([[0.25, 0.375], [0.25, 0.81]], pos_tol=0.002).ambiguous
    assert z2_from_wcc([[]]).min_largest_gap == 1.0 and z2_from_wcc([]).min_largest_gap is None


def test_phase_winding_counts_wrapped_steps():
    phases = -2 * np.pi * np.arange(8) / 8
    assert chern_from_phases(phases) == pytest.approx((1.0, np.pi / 4))
    assert_allclose(wrap_phase([np.pi, -np.pi, 3 * np.pi / 2]), [-np.pi, -np.pi, -np.pi / 2])
    with pytest.raises(ValueError, match="nonempty"):
        chern_from_phases([])
    assert kramers_degenerate([[0.0, 1e-9, 2.0, 2.0]], 1e-6) == (True, 1e-9)
    assert kramers_degenerate([0.0, 1.0, 2.0], 1e-6) == (False, float("inf"))


def test_plane_helpers_follow_the_cyclic_frame():
    assert [plane_axes(c) for c in range(3)] == [(1, 2), (2, 0), (0, 1)]
    with pytest.raises(ValueError, match="fixed_axis"):
        plane_axes(3)
    assert topology_planes([1, 0]) == [(2, 0.0)] and topology_planes([0, 2]) == [(1, 0.0)]
    with pytest.raises(ValueError, match="two or three"):
        topology_planes([0])
    assert_array_equal(trim_points([0, 1]), [[0, 0, 0], [0, 0.5, 0], [0.5, 0, 0], [0.5, 0.5, 0]])
    points = plane_kpoints(0, 0.5, 3)
    assert_array_equal(points[:4], [[0.5, 0, 0], [0.5, 0, 1 / 3], [0.5, 0, 2 / 3], [0.5, 1 / 3, 0]])
    assert_allclose(
        plane_kpoints(2, 0.0, 2, centred=True)[:, :2], [[-0.5, -0.5], [-0.5, 0], [0, -0.5], [0, 0]]
    )
    loops = plane_loops(1, 0.5, [0.0, 0.25], 4)
    assert loops.shape == (2, 4, 3)
    assert_array_equal(loops[1, :, 2], [0, 0.25, 0.5, 0.75])
    assert_array_equal(loops[1, :, 0], 0.25)
    assert_array_equal(loops[1, :, 1], 0.5)
