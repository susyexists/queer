"""Symmetrising a tight-binding table with representations fitted to the model itself."""

from __future__ import annotations

import numpy as np
import pytest
from symmetric_models import (
    ATOMS,
    LATTICE,
    MIRROR_Z,
    SCREW,
    SPECIES,
    blocks,
    find_operation,
    hermitian_noise,
    positions,
    random_table,
    sites,
    symmetric,
    symmetric_under,
    whole_group,
)

from queer.physics.model_symmetry import (
    SpaceOperation,
    average,
    bloch,
    exact_representation,
    fit_blocks,
    largest_group,
    shift_hops,
    space_operations,
    symmetric_positions,
    symmetrize,
)


def _levels(stack):
    return np.linalg.eigvalsh(stack)


def _judge(moved, own):
    return float(np.sqrt(np.mean((np.asarray(moved) - np.asarray(own)) ** 2)) * 1000.0)


def _gap_between_images(vectors, matrices, operation, rng):
    points = rng.uniform(-0.5, 0.5, size=(16, 3))
    images = points @ operation.k_action()
    own = _levels(bloch(vectors, matrices, positions(), points))
    moved = _levels(bloch(vectors, matrices, positions(), images))
    return float(np.abs(own - moved).max())


def test_the_screw_crystal_has_its_operations_identity_first():
    operations = space_operations(LATTICE, ATOMS, SPECIES)
    assert operations[0].is_identity
    keys = {op.key for op in operations}
    assert all(a.then(b).key in keys for a in operations for b in operations)
    for operation in operations:
        landed = ATOMS @ operation.rotation + operation.translation
        assert np.allclose(landed, ATOMS[operation.permutation] + operation.offsets, atol=1e-9)
    assert len(operations) == 4  # E, the screw, inversion and the mirror, each with its own translation


@pytest.mark.parametrize("antiunitary", [False, True])
def test_a_known_representation_averages_into_an_exact_symmetry(antiunitary):
    rng = np.random.default_rng(1)
    operation = find_operation(*(MIRROR_Z if antiunitary else SCREW), antiunitary=antiunitary)
    vectors, matrices = symmetric(rng, operation)
    assert _gap_between_images(vectors, matrices, operation, rng) < 1e-10
    noisy = random_table(rng, 32)
    assert _gap_between_images(*noisy, operation, rng) > 1e-2


def test_the_fit_recovers_a_representation_hidden_by_local_rotations():
    rng = np.random.default_rng(2)
    operation = find_operation(*SCREW)
    vectors, matrices = symmetric(rng, operation)
    turns = [np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))[0] for _ in range(4)]
    gauge = np.zeros((32, 32), dtype=complex)
    for rows, turn in zip(sites(), turns, strict=True):
        gauge[np.ix_(rows, rows)] = turn
    matrices = gauge @ matrices @ gauge.conj().T
    mesh = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), axis=-1).reshape(-1, 3) / 3
    source = bloch(vectors, matrices, positions(), mesh @ np.linalg.inv(operation.k_action()))
    fit = fit_blocks(source, bloch(vectors, matrices, positions(), mesh), sites(), operation.permutation)
    assert fit is not None
    assert fit.residual < 1e-10
    assert fit.uniqueness > 1e6
    for a, block in enumerate(fit.blocks):
        assert np.allclose(block @ block.conj().T, np.eye(8), atol=1e-10)
        expected = turns[operation.permutation[a]] @ blocks(operation)[a] @ turns[a].conj().T
        phase = np.vdot(expected, block) / abs(np.vdot(expected, block))
        assert np.allclose(block, phase * expected, atol=1e-8)


@pytest.mark.parametrize("magnetic", [False, True])
def test_symmetrizing_keeps_exactly_the_operations_the_noise_hid(magnetic):
    """The screw and {m_z}T map k alike: only the levels after averaging tell which one the model has."""
    rng = np.random.default_rng(3)
    true = find_operation(*(MIRROR_Z if magnetic else SCREW), antiunitary=magnetic)
    vectors, matrices = symmetric(rng, true)
    noisy = matrices + 2e-5 * hermitian_noise(rng, vectors, 32)
    assert _gap_between_images(vectors, noisy, true, rng) > 1e-6
    result = symmetrize(
        vectors,
        noisy,
        positions(),
        sites(),
        space_operations(LATTICE, ATOMS, SPECIES),
        (4, 4, 4),
        _levels,
        _judge,
        0.5,
    )
    kept = {(tuple(op.rotation.ravel()), op.antiunitary) for op in result.operations}
    assert kept == {(tuple(np.eye(3, dtype=int).ravel()), False), (tuple(true.rotation.ravel()), magnetic)}
    assert result.report["residual"] < 1e-10
    assert _gap_between_images(result.translations, result.hopping, true, rng) < 1e-9
    assert result.report["mesh_shift_meV"] < 0.5
    rejected = result.report["rejected"]
    assert rejected["levels"] > 0 and rejected["average"] > 0


def test_a_supercell_translation_counts_only_when_the_order_keeps_it():
    rng = np.random.default_rng(4)
    atoms = np.array([[0.1, 0.2, 0.0], [0.1, 0.2, 0.5]])
    candidates = space_operations(LATTICE, atoms, ["A", "A"])
    shift = next(op for op in candidates if np.array_equal(op.rotation, np.eye(3)) and not op.is_identity)
    vectors, matrices = random_table(rng, 4)
    sites = [np.arange(2), np.arange(2, 4)]
    positions = np.repeat(atoms, 2, axis=0)
    identity = [np.eye(2, dtype=complex)] * 2
    kept_vectors, kept = average(vectors, matrices, [candidates[0], shift], [identity, identity], sites)

    def translations(vectors, matrices):
        result = symmetrize(vectors, matrices, positions, sites, candidates, (4, 4, 4), _levels, _judge, 0.5)
        return [
            op
            for op in result.operations
            if op.rotation.tolist() == np.eye(3).tolist() and not op.is_identity
        ]

    assert len(translations(kept_vectors, kept)) == 1
    assert not translations(vectors, matrices)


def test_moving_functions_by_lattice_vectors_only_relabels_the_hops():
    rng = np.random.default_rng(5)
    vectors, matrices = random_table(rng, 32)
    cells = rng.integers(-1, 2, size=(32, 3))
    moved_vectors, moved = shift_hops(vectors, matrices, cells[None, :, :] - cells[:, None, :])
    points = rng.uniform(-0.5, 0.5, size=(5, 3))
    before = _levels(bloch(vectors, matrices, positions() + cells, points))
    after = _levels(bloch(moved_vectors, moved, positions(), points))
    assert np.allclose(before, after, atol=1e-10)
    back_vectors, back = shift_hops(moved_vectors, moved, cells[:, None, :] - cells[None, :, :])
    order = np.lexsort(back_vectors.T[::-1])
    assert np.allclose(back[order], matrices[np.lexsort(vectors.T[::-1])])


def test_the_largest_group_drops_an_operation_whose_products_are_missing():
    operations = space_operations(LATTICE, ATOMS, SPECIES)
    assert largest_group(operations) == list(range(len(operations)))
    partial = [operations[0], operations[1], operations[2]]
    assert len(largest_group(partial)) == 2
    assert largest_group([operations[0]]) == [0]
    assert all(isinstance(op, SpaceOperation) for op in operations)


def _nearly(rng, mapping, size):
    """The blocks turned by a small random unitary each, with a random overall phase."""
    phase = np.exp(2j * np.pi * rng.uniform())
    turned = []
    for block in mapping:
        noise = rng.normal(size=block.shape) + 1j * rng.normal(size=block.shape)
        q, r = np.linalg.qr(np.eye(len(block)) + size * noise)
        turned.append(phase * (q * (np.diag(r) / np.abs(np.diag(r)))) @ block)
    return turned


def test_blocks_that_nearly_compose_become_a_representation():
    rng = np.random.default_rng(7)
    group = whole_group()
    exact = [blocks(g) for g in group]
    given = [exact[0]] + [_nearly(rng, mapping, 1e-3) for mapping in exact[1:]]
    repaired, defect, composed = exact_representation(group, given, sites())
    assert composed and 1e-4 < defect < 1e-2
    assert exact_representation(group, repaired, sites())[1] < 1e-13
    for before, after in zip(given, repaired, strict=True):
        assert max(np.abs(a - b).max() for a, b in zip(before, after, strict=True)) < 1e-2
    vectors, matrices = random_table(rng, 32)
    once = average(vectors, matrices, group, repaired, sites())
    rough = average(vectors, matrices, group, given, sites())
    for operation in group:
        assert _gap_between_images(*once, operation, rng) < 1e-10
    assert max(_gap_between_images(*rough, operation, rng) for operation in group) > 1e-6
    far = [exact[0]] + [_nearly(rng, mapping, 3.0) for mapping in exact[1:]]
    assert exact_representation(group, far, sites()) == (far, None, False)


def _symmetrize_whole_group(vectors, matrices):
    return symmetrize(
        vectors,
        matrices,
        positions(),
        sites(),
        space_operations(LATTICE, ATOMS, SPECIES),
        (4, 4, 4),
        _levels,
        _judge,
        50.0,
    )


def test_a_group_of_eight_averages_to_an_exact_symmetry_in_one_round():
    rng = np.random.default_rng(6)
    group = whole_group()
    vectors, matrices = symmetric_under(rng, group)
    result = _symmetrize_whole_group(vectors, matrices + 1e-3 * hermitian_noise(rng, vectors, 32))
    assert len(result.operations) == 8
    assert result.report["rounds"] == 1 and result.report["uncorrected_rounds"] == 0
    assert result.report["residual"] < 1e-12
    assert 0 < result.report["representation_defect"] < 1e-1
    for operation in group:
        assert _gap_between_images(result.translations, result.hopping, operation, rng) < 1e-10


def test_functions_that_leave_the_fit_free_are_averaged_until_their_blocks_compose():
    """Flat, degenerate functions on the B atoms: any rotation among them fits every operation."""
    rng = np.random.default_rng(6)
    group = whole_group()
    vectors, matrices = random_table(rng, 32)
    flat = np.arange(16, 32)
    matrices[:, flat[:, None], :] *= 1e-4
    matrices[:, :, flat[None, :]] *= 1e-4
    matrices[np.flatnonzero((vectors == 0).all(axis=1))[0], flat, flat] += 0.3
    vectors, matrices = average(vectors, matrices, group, [blocks(g) for g in group], sites())
    result = _symmetrize_whole_group(vectors, matrices + 2e-5 * hermitian_noise(rng, vectors, 32))
    assert result.report["representation_defect"] is None
    assert 0 < result.report["uncorrected_rounds"] < result.report["rounds"] <= 8
    assert result.report["residual"] < 1e-10
    for operation in result.operations:
        assert _gap_between_images(result.translations, result.hopping, operation, rng) < 1e-9


def test_rounded_positions_are_averaged_back_onto_the_group():
    rng = np.random.default_rng(8)
    group = whole_group()
    exact = positions()
    assert np.abs(symmetric_positions(exact, sites(), group) - exact).max() < 1e-15
    rounded = np.repeat(ATOMS + 1e-7 * rng.uniform(-1, 1, size=ATOMS.shape), 8, axis=0)
    fixed = symmetric_positions(rounded, sites(), group)
    assert np.abs(fixed - rounded).max() < 2e-7
    atoms = fixed[[rows[0] for rows in sites()]]
    for operation in group:
        landed = atoms @ operation.rotation + operation.translation - operation.offsets
        assert np.abs(landed - atoms[operation.permutation]).max() < 1e-15


def test_positions_rounded_by_a_file_leave_no_floor():
    """Rounding breaks the group the hops keep, by as much as it moves the atoms, in every fit."""
    rng = np.random.default_rng(6)
    vectors, matrices = symmetric_under(rng, whole_group())
    noisy = matrices + 1e-3 * hermitian_noise(rng, vectors, 32)
    rounded = np.repeat(ATOMS + 1e-8 * rng.uniform(-1, 1, size=ATOMS.shape), 8, axis=0)
    result = symmetrize(
        vectors,
        noisy,
        rounded,
        sites(),
        space_operations(LATTICE, ATOMS, SPECIES),
        (4, 4, 4),
        _levels,
        _judge,
        50.0,
    )
    assert len(result.operations) == 8
    assert result.report["rounds"] == 1 and result.report["residual"] < 1e-12
