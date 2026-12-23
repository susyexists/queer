"""A crystal whose model keeps one screw or one magnetic mirror, for the symmetrisation tests.

Two A atoms a screw {C2z|0,0,1/2} apart and two B atoms on the screw axis, each with spinor s
and p orbitals; a random table averaged over a group with a known representation keeps it exactly.
"""

from __future__ import annotations

import numpy as np

from queer.physics.model_symmetry import average, space_operations

LATTICE = np.diag([3.0, 3.2, 5.0])
# Two A atoms a screw {C2z|0,0,1/2} apart, and two B atoms on the screw axis.
ATOMS = np.array([[0.1, 0.2, 0.0], [-0.1, -0.2, 0.5], [0.5, 0.5, 0.25], [0.5, 0.5, 0.75]])
SPECIES = ["A", "A", "B", "B"]
SIGMA_Y = np.array([[0, -1j], [1j, 0]])
C2Z = np.diag([-1.0, -1.0, 1.0])


def orbitals(rotation):
    """s and p (x, y, z) of one atom under a Cartesian rotation, times the spinor of its proper part.

    The sign of the spin axis only sets an overall phase, which drops out of D H D+.
    """
    proper = rotation * np.linalg.det(rotation)
    angle = np.arccos(np.clip((np.trace(proper) - 1) / 2, -1, 1))
    spin = np.eye(2, dtype=complex)
    if angle > 1e-9:
        values, vectors = np.linalg.eig(proper)
        axis = np.real(vectors[:, np.argmin(np.abs(values - 1))])
        axis /= np.linalg.norm(axis)
        pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
        spin = np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * np.einsum("i,ijk->jk", axis, pauli)
    orbital = np.zeros((4, 4))
    orbital[0, 0] = 1.0
    orbital[1:, 1:] = rotation
    return np.kron(orbital, spin)


def cartesian(kept):
    return (np.linalg.inv(LATTICE) @ kept.rotation @ LATTICE).T


def blocks(kept, n_atoms=4):
    local = orbitals(cartesian(kept))
    if kept.antiunitary:
        local = local @ np.kron(np.eye(4), 1j * SIGMA_Y)
    return [local] * n_atoms


def sites(n_atoms=4, per_atom=8):
    return [np.arange(a * per_atom, (a + 1) * per_atom) for a in range(n_atoms)]


def random_table(rng, size, reach=1):
    vectors = np.array(
        [[x, y, z] for x in range(-reach, reach + 1) for y in range(-reach, reach + 1) for z in (-1, 0, 1)]
    )
    matrices = rng.normal(size=(len(vectors), size, size)) + 1j * rng.normal(size=(len(vectors), size, size))
    matrices *= np.exp(-np.linalg.norm(vectors, axis=1))[:, None, None]
    flipped = {tuple(v): n for n, v in enumerate(vectors.tolist())}
    partner = np.array([flipped[tuple((-v).tolist())] for v in vectors])
    return vectors, 0.5 * (matrices + matrices[partner].conj().transpose(0, 2, 1))


def hermitian_noise(rng, vectors, size):
    """Random hops on the table's own R vectors, H(-R) = H(R)^+."""
    noise = rng.normal(size=(len(vectors), size, size)) + 1j * rng.normal(size=(len(vectors), size, size))
    index = {tuple(v): n for n, v in enumerate(np.asarray(vectors).tolist())}
    partner = np.array([index[tuple((-np.asarray(v)).tolist())] for v in np.asarray(vectors).tolist()])
    return 0.5 * (noise + noise[partner].conj().transpose(0, 2, 1))


def find_operation(rotation_frac, translation, antiunitary=False):
    for found in space_operations(LATTICE, ATOMS, SPECIES):
        if np.array_equal(found.rotation, rotation_frac) and np.allclose(
            np.mod(found.translation - translation + 1e-9, 1), 0, atol=1e-6
        ):
            return found.with_time_reversal() if antiunitary else found
    raise AssertionError("operation not found")


SCREW = (np.diag([-1, -1, 1]), np.array([0, 0, 0.5]))
MIRROR_Z = (np.diag([1, 1, -1]), np.array([0, 0, 0.0]))


def symmetric(rng, kept):
    """A random table that keeps ``kept`` exactly."""
    identity = space_operations(LATTICE, ATOMS, SPECIES)[0]
    return symmetric_under(rng, [identity, kept])


def whole_group(time_reversal=True):
    """The crystal's four operations, each also with time reversal: a group of eight."""
    unitary = space_operations(LATTICE, ATOMS, SPECIES)
    return unitary + [op.with_time_reversal() for op in unitary] if time_reversal else unitary


def symmetric_under(rng, group):
    """A random table that keeps every operation of ``group`` exactly."""
    vectors, matrices = random_table(rng, 32)
    return average(vectors, matrices, group, [blocks(g) for g in group], sites())


def positions(n_atoms=4, per_atom=8):
    return np.repeat(ATOMS[:n_atoms], per_atom, axis=0)
