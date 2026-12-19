"""A Hermitian tight-binding table stored by its lower triangle, and its Fourier sums.

The node search evaluates H(k) at millions of points, and the sum over the table, not
the eigenproblem, is what it waits for: one pass over the table per k-point streams
hundreds of megabytes. Three things keep the passes few:

- :func:`pack` keeps the M = NB (NB + 1) / 2 elements of the lower triangle of the
  averaged table (H(R) + H(-R)^dagger) / 2, half of the numbers;
- :func:`assemble` sums a range of the M elements for a whole batch of points, so the
  processes of a pool share one pass over the table instead of making one each;
- :func:`tensor_bands` sums one axis after the other on a mesh that is a product of
  three axes, so a pass serves a plane of k-points (the phase of a block of k-points
  is applied once, as WannierBerri does before its FFT).

H(k) = sum_R exp(2 pi i k.R) H(R) with fractional k, as in :mod:`queer.physics.nodes`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

# Below this many bands a batched full solve beats one partial solve per point.
PARTIAL_SOLVE_BANDS = 64
LINES_BYTES = 32 * 1024**2
BATCH_BYTES = 64 * 1024**2
BATCH_LIMIT = 256


class PackedTable(NamedTuple):
    """The lower triangle of a Hermitian table, its translations ordered for mesh sums.

    ``rows`` (NR,M) holds the elements (i, j), i >= j, in ``np.tril_indices`` order;
    ``translations`` (NR,3) integers sorted by the components ``axes[0]``, ``axes[1]``,
    ``axes[2]``; ``vectors`` (NR,3) the same in Angstrom.
    """

    translations: np.ndarray
    vectors: np.ndarray
    rows: np.ndarray
    n_bands: int
    axes: tuple[int, int, int]


def pack(
    translations: np.ndarray, hopping: np.ndarray, lattice: np.ndarray, axes: Sequence[int] = (0, 1, 2)
) -> PackedTable:
    """The averaged table (H(R) + H(-R)^dagger) / 2 of ``hopping`` (NR,NB,NB).

    Its sum is the Hermitian part of the sum over ``hopping``. ``axes`` orders the
    reciprocal axes from the finest-sampled to the coarsest.
    """
    vectors = np.asarray(translations, dtype=np.int64).reshape(-1, 3)
    first, second, third = (int(a) for a in axes)
    if sorted((first, second, third)) != [0, 1, 2]:
        raise ValueError("axes must be a permutation of (0, 1, 2)")
    n_bands = int(hopping.shape[1])
    row, column = np.tril_indices(n_bands)
    keys = {tuple(v) for v in vectors.tolist()} | {tuple(v) for v in (-vectors).tolist()}
    ordered = sorted(keys, key=lambda v: (v[first], v[second], v[third]))
    position = {key: index for index, key in enumerate(ordered)}
    rows = np.zeros((len(ordered), len(row)), complex)
    for key, block in zip(vectors.tolist(), hopping, strict=True):
        rows[position[tuple(key)]] += 0.5 * block[row, column]
        rows[position[tuple(-x for x in key)]] += 0.5 * block[column, row].conj()
    kept = np.asarray(ordered, dtype=np.int64).reshape(-1, 3)
    return PackedTable(kept, kept @ np.asarray(lattice, float), rows, n_bands, (first, second, third))


def phases(translations: np.ndarray, points: np.ndarray) -> np.ndarray:
    """exp(2 pi i k.R) (Nk,NR) from one exponential per point and component value."""
    points = np.asarray(points, float).reshape(-1, 3)
    out = np.ones((len(points), len(translations)), complex)
    for axis in range(3):
        values, index = np.unique(translations[:, axis], return_inverse=True)
        out *= np.exp(2j * np.pi * np.multiply.outer(points[:, axis], values))[:, index]
    return out


def operator_weights(table: PackedTable, points: np.ndarray, derivatives: bool) -> np.ndarray:
    """The table's weights (Nk * orders, NR): H alone, or H followed by its three Cartesian derivatives."""
    phase = phases(table.translations, points)
    if not derivatives:
        return phase
    factors = np.concatenate([np.ones((1, len(table.vectors))), 1j * table.vectors.T])
    return (phase[:, None, :] * factors[None, :, :]).reshape(-1, len(table.vectors))


def assemble(table: PackedTable, weights: np.ndarray, start: int, stop: int, out: np.ndarray) -> None:
    """Elements ``start``..``stop`` of every weighted sum, written to those columns of ``out`` (.., M)."""
    np.matmul(weights, table.rows[:, start:stop], out=out[:, start:stop])


def unpack(packed: np.ndarray, n_bands: int) -> np.ndarray:
    """(B,NB,NB) matrices whose lower triangles are ``packed`` (B,M); the rest is zero."""
    row, column = np.tril_indices(n_bands)
    full = np.zeros((len(packed), n_bands * n_bands), complex)
    full[:, row * n_bands + column] = packed
    return full.reshape(-1, n_bands, n_bands)


def band_energies(packed: np.ndarray, n_bands: int) -> np.ndarray:
    """Every band energy (B,NB) of the packed Hamiltonians, ascending."""
    return np.linalg.eigvalsh(unpack(packed, n_bands), UPLO="L")


def pair_states(packed: np.ndarray, n_bands: int, lower: int) -> tuple[np.ndarray, np.ndarray]:
    """Energies (B,4) of bands lower-1..lower+2 and the states (B,NB,2) of the pair.

    An absent neighbour band counts as infinitely far. A large model is solved for
    these four bands alone.
    """
    matrices = unpack(packed, n_bands)
    energies = np.empty((len(matrices), 4))
    energies[:, 0], energies[:, 3] = -np.inf, np.inf
    states = np.empty((len(matrices), n_bands, 2), complex)
    first, last = max(lower - 1, 0), min(lower + 2, n_bands - 1)
    place = slice(first - lower + 1, last - lower + 2)
    if n_bands < PARTIAL_SOLVE_BANDS:
        values, vectors = np.linalg.eigh(matrices, UPLO="L")
        energies[:, place] = values[:, first : last + 1]
        states[:] = vectors[:, :, lower : lower + 2]
        return energies, states
    from scipy.linalg import eigh

    for index, matrix in enumerate(matrices):
        values, vectors = eigh(
            matrix, lower=True, subset_by_index=[first, last], driver="evr", check_finite=False
        )
        energies[index, place] = values
        states[index] = vectors[:, lower - first : lower - first + 2]
    return energies, states


def project_pair(derivatives: np.ndarray, states: np.ndarray) -> np.ndarray:
    """<u_i| dH/dk_a |u_j> (3,2,2) from the packed derivatives (3,M) and the pair's states (NB,2)."""
    row, column = np.tril_indices(len(states))
    weights = states[row].conj()[:, :, None] * states[column][:, None, :]
    weights[row == column] *= 0.5
    half = (derivatives @ weights.reshape(len(row), 4)).reshape(3, 2, 2)
    return np.asarray(half + half.conj().swapaxes(1, 2))


def tensor_bands(table: PackedTable, coordinates: Sequence[np.ndarray], low: int, high: int) -> np.ndarray:
    """Bands ``low``..``high`` - 1 on the product of three fractional axes, (N0,N1,N2,high - low).

    The translations are summed along ``table.axes[2]`` first, then ``axes[1]``, then
    ``axes[0]``: the table is read once per value on the first of these, the partial
    sums once per value on the second.
    """
    first, second, third = (np.asarray(coordinates[a], float).reshape(-1) for a in table.axes)
    order = table.translations[:, list(table.axes)]
    group_start = np.flatnonzero(np.r_[True, np.any(np.diff(order[:, :2], axis=0) != 0, axis=1)])
    groups = order[group_start]
    group_stop = np.r_[group_start[1:], len(order)]
    lead_start = np.flatnonzero(np.r_[True, np.diff(groups[:, 0]) != 0])
    leads = groups[lead_start, 0]
    lead_stop = np.r_[lead_start[1:], len(groups)]
    size = table.rows.shape[1]
    lines = max(1, LINES_BYTES // (16 * size * len(leads)))
    batch = int(min(BATCH_LIMIT, max(1, BATCH_BYTES // (32 * table.n_bands**2))))
    along_third = np.exp(2j * np.pi * np.multiply.outer(third, order[:, 2]))
    along_second = np.exp(2j * np.pi * np.multiply.outer(second, groups[:, 1]))
    along_first = np.exp(2j * np.pi * np.multiply.outer(first, leads))
    out = np.empty((len(third), len(second), len(first), high - low))
    plane = np.empty((len(groups), size), complex)
    for z, phase in enumerate(along_third):
        for g, (start, stop) in enumerate(zip(group_start, group_stop, strict=True)):
            plane[g] = phase[start:stop] @ table.rows[start:stop]
        for y in range(0, len(second), lines):
            block = along_second[y : y + lines]
            partial = np.empty((len(block), len(leads), size), complex)
            for index, (start, stop) in enumerate(zip(lead_start, lead_stop, strict=True)):
                partial[:, index] = block[:, start:stop] @ plane[start:stop]
            for line, sums in enumerate(partial):
                for x in range(0, len(first), batch):
                    packed = along_first[x : x + batch] @ sums
                    energies = band_energies(packed, table.n_bands)
                    out[z, y + line, x : x + batch] = energies[:, low:high]
    back = np.argsort(table.axes[::-1])
    return out.transpose(*(int(a) for a in back), 3)
