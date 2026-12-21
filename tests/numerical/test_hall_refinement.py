"""The refined Hall integral, held to exact values on models that share no scale.

Nothing in the rule may be fitted to a material: the same defaults must find a peak whatever
its gap and wherever it sits, a change of units may not change one decision, and random
crystals must agree with a mesh far finer than any the rule was given.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from qgeom_models import position_table
from tight_binding_models import haldane, qwz
from weyl_models import four_node, roughened, two_node

from queer.execution import ExecutionOptions
from queer.models.wannier import WannierModel
from queer.observables.hall_refinement import refined_hall
from queer.observables.integrated import ahc
from queer.physics.operators import hermitian_part

SERIAL = ExecutionOptions(workers=1)
PLACES = {"between the points": (0.123, 0.377, 0.0), "beside a point": (0.2501, 0.4998, 0.0)}


def vectors(result):
    tensor = np.asarray(result["ahc"])
    return np.stack([tensor[:, 1, 2], tensor[:, 2, 0], tensor[:, 0, 1]], axis=1)


def moved(model, shift):
    """``model`` with every feature of its bands moved by ``shift`` (fractional)."""
    phase = np.exp(-2j * np.pi * (model.translations @ np.asarray(shift, dtype=float)))
    return WannierModel(
        model.translations,
        model.hopping_matrices * phase[:, None, None],
        lattice=model.lattice,
        centres=model.centres,
    )


def rescaled(model, length, energy):
    return WannierModel(
        model.translations,
        model.hopping_matrices * energy,
        lattice=np.asarray(model.lattice) * length,
        centres=None if model.centres is None else np.asarray(model.centres) * length,
    )


def settled(model, mus, mesh, tolerance, levels=5, **settings):
    """The Generator step's rule: halve the mesh until two refined ones agree."""
    previous, points = None, 0
    for _ in range(levels):
        result = refined_hall(model, mesh, mus, target=lambda _: tolerance / 3, execution=SERIAL, **settings)
        points += result.points
        if (
            previous is not None
            and max(np.abs(result.values - previous).max(), result.error.max()) <= tolerance
        ):
            return result.values, points
        previous = result.values
        mesh = tuple(2 * n if n > 1 else n for n in mesh)
    raise AssertionError(f"not settled: error {result.error}, {points} points")


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("gap", [0.4, 0.04, 4e-3, 4e-4, 4e-5])
def test_a_gapped_layer_conducts_its_chern_number_whatever_its_gap(place, gap):
    # A Dirac point of half-gap m has a curvature peak m / v wide: from the zone's size to 1e-5 of it.
    model = moved(qwz(2.0 - gap / 2), PLACES[place])
    values, points = settled(model, [0.0], (12, 12, 1), 0.01, dimension=2)
    assert abs(abs(values[0, 0]) - 1.0) < 0.01
    assert points < 40_000


def test_the_uniform_mesh_admits_a_crossing_it_cannot_see():
    model = moved(qwz(2.0 - 2e-3), PLACES["between the points"])
    settings = {"target": lambda _: 1e-3, "dimension": 2, "execution": SERIAL}
    coarse, fine = (
        refined_hall(model, (n, n, 1), [0.0], max_refined_points=0, **settings) for n in (128, 256)
    )
    assert np.abs(coarse.values - fine.values).max() < 0.02  # they agree, on the wrong number
    assert abs(abs(fine.values[0, 0]) - 1.0) > 0.2
    assert fine.error.max() > 0.4


@pytest.mark.parametrize("length, energy", [(0.4, 1.0), (3.0, 1.0), (1.0, 0.02), (2.0, 25.0)])
@pytest.mark.parametrize("dimension", [2, 3])
def test_a_change_of_units_changes_no_decision(dimension, length, energy):
    if dimension == 2:
        model, mesh, mus = (
            moved(qwz(1.97), PLACES["between the points"]),
            (12, 12, 1),
            np.array([-0.05, 0.0, 0.3]),
        )
    else:
        model, mesh, mus = roughened(two_node(k0=1.0)), (6, 6, 6), np.array([-0.05, 0.0, 0.1])
    first = refined_hall(
        model, mesh, mus, target=lambda v: 0.02 * np.abs(v).max(), dimension=dimension, execution=SERIAL
    )
    # sigma is a conductance per length in three dimensions, a conductance in two.
    second = refined_hall(
        rescaled(model, length, energy),
        mesh,
        mus * energy,
        target=lambda v: 0.02 * np.abs(v).max(),
        dimension=dimension,
        execution=SERIAL,
    )
    assert first.refined_cells > 0
    assert (second.points, second.refined_cells, second.depth) == (
        first.points,
        first.refined_cells,
        first.depth,
    )
    assert_allclose(second.values, first.values / (length if dimension == 3 else 1.0), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("temperature", [0.0, 300.0])
def test_without_splits_it_is_the_mesh_and_with_one_split_each_a_mesh_three_times_finer(temperature):
    base = roughened(two_node(k0=1.0))
    raw = position_table(
        np.random.default_rng(5), base.translations, np.zeros((2, 3)), scale=0.05, antihermitian=0
    )
    position, _ = hermitian_part(base.translations, raw)
    model = WannierModel(
        base.translations,
        base.hopping_matrices,
        lattice=base.lattice,
        centres=np.zeros((2, 3)),
        position=position,
    )
    mus, mesh = np.linspace(-0.3, 0.3, 5), (4, 5, 6)
    settings = {"chemical_potentials": mus, "temperature_kelvin": temperature, "execution": SERIAL}
    shared = {"temperature_kelvin": temperature, "execution": SERIAL, "target": lambda _: 1e-12}
    plain = refined_hall(model, mesh, mus, max_refined_points=0, **shared)
    assert_allclose(plain.values, vectors(ahc(model, grid=mesh, **settings)), rtol=0, atol=1e-8)
    split = refined_hall(model, mesh, mus, max_refined_points=27 * 120, **shared)
    assert (split.refined_cells, split.depth, split.stop) == (120, 1, "points")
    fine = vectors(ahc(model, grid=tuple(3 * n for n in mesh), **settings))
    assert_allclose(split.values, fine, rtol=0, atol=1e-8)
    assert_allclose(split.uniform, plain.values, rtol=0, atol=1e-12)


def test_a_layer_open_along_any_axis_gives_the_same_conductance():
    flat = haldane(staggered=0.3)
    turn = [1, 2, 0]  # the layer's axes become b and c
    lattice = np.asarray(flat.lattice)
    model = WannierModel(
        flat.translations[:, [2, 0, 1]],
        flat.hopping_matrices,
        lattice=lattice[[2, 0, 1]],
        centres=flat.centres,
    )
    mus = np.array([0.0, -1.5])
    values = refined_hall(flat, (20, 20, 1), mus, target=lambda _: 1e-3, dimension=2, execution=SERIAL)
    turned = refined_hall(
        model, (1, 20, 20), mus, target=lambda _: 1e-3, dimension=2, plane=turn[:2], execution=SERIAL
    )
    assert_allclose(turned.values, values.values, atol=1e-10)
    assert turned.points == values.points


def test_time_reversal_leaves_nothing():
    values, _ = settled(roughened_even(four_node()), [0.0, 0.05], (8, 8, 8), 1.0)
    assert np.abs(values).max() < 1.0


def roughened_even(model):
    """Time reversal here is complex conjugation: real random hopping keeps it."""
    generator = np.random.default_rng(4)
    noise = generator.normal(size=model.hopping_matrices.shape) * 0.03
    lookup = {tuple(r): i for i, r in enumerate(model.translations.tolist())}
    partner = [lookup[tuple(-x for x in r)] for r in model.translations.tolist()]
    noise = noise + noise[partner].swapaxes(1, 2)
    return WannierModel(
        model.translations, model.hopping_matrices + noise, lattice=model.lattice, centres=model.centres
    )


def test_no_round_starts_that_the_deadline_would_cut():
    model = moved(qwz(1.999), PLACES["between the points"])
    result = refined_hall(
        model, (12, 12, 1), [0.0], target=lambda _: 1e-4, dimension=2, execution=SERIAL, deadline=0.0
    )
    assert (result.stop, result.points, result.refined_cells) == ("time", 144, 0)
    assert result.error.max() > 0.4
