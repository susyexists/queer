"""A hopping table re-expressed in a cell whose first two vectors span a chosen lattice plane.

A surface with Miller indices (h, k, l) of the table's own reciprocal basis is the lattice plane
h n1 + k n2 + l n3 = 0. :func:`surface_basis` returns an integer matrix M of determinant +1 whose
rows u, v span that plane and whose third row t has h t1 + k t2 + l t3 = 1, so the cells M A stack
along t one plane at a time. No orbital is added or removed: a translation R becomes R M^-1 and
a fractional k becomes k M^T. :func:`rehome` then chooses the termination: it moves each orbital
into the cell whose third coordinate lies in [cut, cut + 1), which is a gauge change of the
table that keeps every level.
"""

from __future__ import annotations

from math import gcd

import numpy as np


def _miller(miller) -> np.ndarray:
    values = np.asarray(miller)
    if values.shape != (3,) or not np.all(np.mod(values, 1) == 0):
        raise ValueError("miller must be three integers")
    values = values.astype(np.int64)
    divisor = gcd(gcd(int(values[0]), int(values[1])), int(values[2]))
    if divisor == 0:
        raise ValueError("miller must not be (0, 0, 0)")
    return values // divisor


def surface_basis(miller, lattice=None) -> np.ndarray:
    """Integer M, det +1: rows u, v span the plane (h, k, l), m . t = 1 for the third row t.

    With ``lattice`` (rows a1..a3, Angstrom) u and v are Lagrange-reduced and t is moved by
    whole in-plane vectors to lean as little as possible: the same cells, shorter vectors.
    """
    m = _miller(miller)
    # Column operations that keep U unimodular reduce m U to (0, 0, 1).
    row = m.copy()
    unimodular = np.eye(3, dtype=np.int64)
    while np.count_nonzero(row) > 1:
        nonzero = np.flatnonzero(row)
        pivot = nonzero[np.argmin(np.abs(row[nonzero]))]
        for column in nonzero:
            if column != pivot:
                quotient = row[column] // row[pivot]
                row[column] -= quotient * row[pivot]
                unimodular[:, column] -= quotient * unimodular[:, pivot]
    last = int(np.flatnonzero(row)[0])
    order = [axis for axis in range(3) if axis != last] + [last]
    unimodular = unimodular[:, order]
    if row[last] < 0:
        unimodular[:, 2] *= -1
    basis = unimodular.T.copy()
    if lattice is not None:
        basis = _reduced(basis, np.asarray(lattice, float))
    if round(np.linalg.det(basis)) < 0:
        basis[[0, 1]] = basis[[1, 0]]
    return basis


def _reduced(basis: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Lagrange-reduce the in-plane pair; shorten t by in-plane vectors (m . t stays 1)."""
    u, v, t = (row.copy() for row in basis)

    def length(vector):
        return float(np.linalg.norm(vector @ lattice))

    while True:
        if length(v) < length(u):
            u, v = v, u
        uc, vc = u @ lattice, v @ lattice
        step = int(np.rint(np.dot(uc, vc) / np.dot(uc, uc)))
        if step == 0:
            break
        v = v - step * u
    plane = np.array([u @ lattice, v @ lattice])
    gram = plane @ plane.T
    coefficients = np.linalg.solve(gram, plane @ (t @ lattice))
    best = t
    base = np.floor(coefficients).astype(np.int64)
    for du in (0, 1):
        for dv in (0, 1):
            candidate = t - (base[0] + du) * u - (base[1] + dv) * v
            if length(candidate) < length(best) - 1e-12:
                best = candidate
    return np.array([u, v, best], dtype=np.int64)


def surface_translations(translations, basis) -> np.ndarray:
    """Each translation R (rows, in the old cell's units) in the cell ``basis`` A: R M^-1."""
    basis = np.asarray(basis, np.int64)
    if round(abs(np.linalg.det(basis))) != 1:
        raise ValueError("basis must be unimodular")
    inverse = np.rint(np.linalg.inv(basis)).astype(np.int64)
    return np.asarray(translations, np.int64) @ inverse


def surface_kpoints(kpoints, basis) -> np.ndarray:
    """Fractional k of the old reciprocal basis in the new one: k M^T."""
    return np.asarray(kpoints, float) @ np.asarray(basis, float).T


def cleave_fraction(heights) -> float:
    """The middle of the widest gap between the fractional heights (mod 1) of the atomic planes."""
    values = np.sort(np.mod(np.asarray(heights, float), 1.0))
    if values.size == 0:
        return 0.0
    gaps = np.diff(np.concatenate([values, [values[0] + 1.0]]))
    widest = int(np.argmax(gaps))
    return float(np.mod(values[widest] + gaps[widest] / 2, 1.0))


def rehome(translations, hopping, heights, cut: float):
    """The table with orbital i moved by s_i = floor(height_i - cut) cells along the third axis.

    H'_ij(R) = H_ij(R + (s_i - s_j) e3): every orbital then lies in [cut, cut + 1), and the cut
    plane is where an open slab or a semi-infinite stack of these cells ends. Rows come ordered
    by R3, so the hops between two layers are one contiguous block.
    """
    translations = np.asarray(translations, np.int64)
    hopping = np.asarray(hopping)
    shift = np.floor(np.asarray(heights, float) - cut).astype(np.int64)
    delta = shift[None, :] - shift[:, None]
    if not delta.any():
        order = np.lexsort((translations[:, 1], translations[:, 0], translations[:, 2]))
        return translations[order], hopping[order], shift
    table: dict[tuple[int, int, int], np.ndarray] = {}
    for value in np.unique(delta):
        mask = delta == value
        for r, h in zip(translations, hopping, strict=True):
            masked = np.where(mask, h, 0)
            if not masked.any():
                continue
            key = (int(r[0]), int(r[1]), int(r[2] + value))
            if key in table:
                table[key] = table[key] + masked
            else:
                table[key] = masked
    keys = sorted(table, key=lambda key: (key[2], key[0], key[1]))
    return np.array(keys, np.int64), np.array([table[key] for key in keys]), shift
