"""Band-touching nodes of an orthogonal tight-binding table.

Pure NumPy kernels for :func:`queer.observables.nodes.weyl_points`: Bloch
operators and their Cartesian derivatives, the two-band linearisation that a
Gauss-Newton step solves, the lattice-surface (Fukui-Hatsugai-Suzuki) Berry
flux through a closed cube, and the point group of a lattice.

The table is H(k) = sum_R exp(2 pi i k.R) H(R) with integer ``translations``
(NR,3) and ``hopping`` (NR,NB,NB); k-points are fractional rows and Cartesian
k = k_frac @ reciprocal, reciprocal = 2 pi inv(lattice).T (Angstrom^-1).
"""

from __future__ import annotations

from itertools import product
from typing import NamedTuple

import numpy as np

from .operators import assemble

# A plaquette flux below this (radian) is resolved by the lattice surface.
FLUX_RESOLVED = np.pi / 3
# Overlap determinants below this magnitude make a link ill-defined.
LINK_FLOOR = 1e-3


class Linearization(NamedTuple):
    """The band pair's two-band model h(k + q) ~ (E_mid + t.q) 1 + (d0 + J q).sigma.

    ``d0`` (M,3) eV, ``jacobian`` (M,3,3) eV*Angstrom with J[i, a] = d d_i / d q_a,
    ``tilt`` (M,3) eV*Angstrom, ``gap`` and ``mid`` (M,) eV, and the gaps to the
    neighbouring bands ``below`` (E_n - E_(n-1)) and ``above`` (E_(n+2) - E_(n+1)),
    infinite where the model has no such band.
    """

    d0: np.ndarray
    jacobian: np.ndarray
    tilt: np.ndarray
    gap: np.ndarray
    mid: np.ndarray
    below: np.ndarray
    above: np.ndarray


def bloch_hamiltonians(translations: np.ndarray, hopping: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Hermitian H(k) (Nk,NB,NB) at fractional ``points``."""
    matrices, _ = assemble(translations, hopping, np.asarray(points, float).reshape(-1, 3))
    return matrices


def bloch_derivatives(
    translations: np.ndarray, hopping: np.ndarray, lattice: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """Cartesian dH/dk_a (Nk,3,NB,NB) in eV*Angstrom, Hermitian."""
    points = np.asarray(points, float).reshape(-1, 3)
    vectors = np.asarray(translations, float) @ np.asarray(lattice, float)
    phase = np.exp(2j * np.pi * (points @ np.asarray(translations, float).T))
    flat = np.asarray(hopping).reshape(len(vectors), -1)
    nb = hopping.shape[1]
    # One product for the three axes: every product streams the whole table, and that
    # stream, not the arithmetic, is what a batch of a few points waits for.
    weights = phase[:, None, :] * (1j * vectors.T)[None, :, :]
    out = (weights.reshape(-1, len(vectors)) @ flat).reshape(len(points), 3, nb, nb)
    return 0.5 * (out + out.conj().swapaxes(-1, -2))


def pair_scan(
    translations: np.ndarray, hopping: np.ndarray, points: np.ndarray, lower: int, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Gap E_(lower+1) - E_lower and its midpoint at ``points``, with the bands around it.

    Returns ``(gap, mid, bands, below_max, above_min)``: ``bands`` (Nk, w) holds
    the bands lo..hi-1 around the pair (``window_bands``), ``below_max`` the
    highest energy of band lo-1 and ``above_min`` the lowest of band hi (+-inf
    when absent): the charge-neutral level is counted from ``bands`` only while
    it lies between the two.
    """
    values = np.linalg.eigvalsh(bloch_hamiltonians(translations, hopping, points))
    lo, hi = window_bands(values.shape[1], lower, window)
    below = float(values[:, lo - 1].max()) if lo > 0 else -np.inf
    above = float(values[:, hi].min()) if hi < values.shape[1] else np.inf
    gap = values[:, lower + 1] - values[:, lower]
    mid = 0.5 * (values[:, lower + 1] + values[:, lower])
    return gap, mid, values[:, lo:hi], below, above


def window_bands(n_bands: int, lower: int, window: int) -> tuple[int, int]:
    """The band range [lo, hi) of ``window`` bands on each side of the pair's middle."""
    return max(0, lower + 1 - window), min(n_bands, lower + 1 + window)


def linearize(
    energies: np.ndarray, vectors: np.ndarray, derivatives: np.ndarray, lower: int
) -> Linearization:
    """The pair (``lower``, ``lower + 1``)'s two-band model from eigenpairs and dH.

    ``energies`` (M,NB) ascending, ``vectors`` (M,NB,NB) columns, ``derivatives``
    (M,3,NB,NB). The 2x2 projection of dH on the pair is h_a = t_a 1 + J[:, a].sigma;
    its Pauli components are gauge covariant (a U(2) basis change rotates them by
    SO(3)), so sign det J and |J^-T t| are gauge invariant.
    """
    pair = vectors[:, :, lower : lower + 2]
    v = np.einsum("mia,mxij,mjb->mxab", pair.conj(), derivatives, pair, optimize=True)
    jacobian = np.empty((len(v), 3, 3))
    jacobian[:, 0, :] = v[:, :, 0, 1].real
    jacobian[:, 1, :] = -v[:, :, 0, 1].imag
    jacobian[:, 2, :] = 0.5 * (v[:, :, 0, 0].real - v[:, :, 1, 1].real)
    tilt = 0.5 * (v[:, :, 0, 0].real + v[:, :, 1, 1].real)
    d0 = np.zeros((len(v), 3))
    d0[:, 2] = 0.5 * (energies[:, lower] - energies[:, lower + 1])
    nb = energies.shape[1]
    below = energies[:, lower] - energies[:, lower - 1] if lower > 0 else np.full(len(v), np.inf)
    above = energies[:, lower + 2] - energies[:, lower + 1] if lower + 2 < nb else np.full(len(v), np.inf)
    return Linearization(
        d0=d0,
        jacobian=jacobian,
        tilt=tilt,
        gap=energies[:, lower + 1] - energies[:, lower],
        mid=0.5 * (energies[:, lower] + energies[:, lower + 1]),
        below=below,
        above=above,
    )


def linearize_points(
    translations: np.ndarray, hopping: np.ndarray, lattice: np.ndarray, points: np.ndarray, lower: int
) -> Linearization:
    """:func:`linearize` at fractional ``points`` of the table."""
    energies, vectors = np.linalg.eigh(bloch_hamiltonians(translations, hopping, points))
    derivatives = bloch_derivatives(translations, hopping, lattice, points)
    return linearize(energies, vectors, derivatives, lower)


def newton_steps(linear: Linearization, radius: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    """Cartesian Gauss-Newton steps q solving J q = -d0, shortened to ``radius`` (M,).

    A rank-deficient J takes the minimum-norm least-squares step.
    """
    steps = -np.einsum("mab,mb->ma", np.linalg.pinv(linear.jacobian, rcond=rcond), linear.d0)
    length = np.linalg.norm(steps, axis=1)
    scale = np.where(length > radius, radius / np.where(length > 0, length, 1.0), 1.0)
    return steps * scale[:, None]


def type_ii_ratio(jacobian: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    """|J^-T t| per node: above 1 the cone is tipped over (type II); NaN when J is singular."""
    out = np.full(len(jacobian), np.nan)
    for index, (matrix, vector) in enumerate(zip(jacobian, tilt, strict=True)):
        singular = np.linalg.svd(matrix, compute_uv=False)
        if singular[-1] > 1e-12 * max(singular[0], 1e-300):
            out[index] = float(np.linalg.norm(np.linalg.solve(matrix.T, vector)))
    return out


def periodic_minima(values: np.ndarray) -> np.ndarray:
    """Flat indices of the points of a periodic 3D grid no larger than any of their 26 neighbours."""
    grid = np.asarray(values, float)
    if grid.ndim != 3:
        raise ValueError("periodic_minima needs a 3D grid")
    keep = np.ones(grid.shape, bool)
    for shift in product((-1, 0, 1), repeat=3):
        if shift != (0, 0, 0):
            keep &= grid <= np.roll(grid, shift, axis=(0, 1, 2))
    return np.flatnonzero(keep)


def interior_minima(values: np.ndarray) -> np.ndarray:
    """Flat indices of interior points of a 3D grid no larger than any of their 26 neighbours."""
    grid = np.asarray(values, float)
    if grid.ndim != 3 or min(grid.shape) < 3:
        return np.empty(0, int)
    centre = grid[1:-1, 1:-1, 1:-1]
    keep = np.ones(centre.shape, bool)
    n0, n1, n2 = grid.shape
    for a, b, c in product((-1, 0, 1), repeat=3):
        if (a, b, c) != (0, 0, 0):
            keep &= centre <= grid[1 + a : n0 - 1 + a, 1 + b : n1 - 1 + b, 1 + c : n2 - 1 + c]
    index = np.argwhere(keep) + 1
    return np.asarray(np.ravel_multi_index(tuple(index.T), grid.shape), dtype=int).reshape(-1)


def cone_measure(values: np.ndarray, index: int, steps: np.ndarray) -> tuple[float, float]:
    """``(slope, half_diagonal)`` of a periodic grid minimum.

    ``steps`` (3,3) are the Cartesian mesh steps (rows, Angstrom^-1). ``slope``
    is the steepest rise from the point to one of its 26 neighbours per unit
    distance; ``half_diagonal`` half the longest neighbour distance. A linear
    cone whose vertex lies within the point's cell has value <= 2 * slope *
    half_diagonal (the factor covers anisotropy); a smooth avoided crossing
    usually does not.
    """
    grid = np.asarray(values, float)
    centre = np.unravel_index(int(index), grid.shape)
    value = grid[centre]
    slope, reach = 0.0, 0.0
    for shift in product((-1, 0, 1), repeat=3):
        if shift == (0, 0, 0):
            continue
        neighbour = tuple((c + s) % n for c, s, n in zip(centre, shift, grid.shape, strict=True))
        distance = float(np.linalg.norm(np.asarray(shift, float) @ steps))
        if distance > 0:
            slope = max(slope, (grid[neighbour] - value) / distance)
            reach = max(reach, distance)
    return slope, 0.5 * reach


def periodic_distance(first: np.ndarray, second: np.ndarray, reciprocal: np.ndarray) -> np.ndarray:
    """Cartesian distances (Angstrom^-1) between fractional points modulo reciprocal vectors.

    ``first`` (N,3) and ``second`` (M,3) give an (N,M) matrix; the shortest of
    the 27 images next to the rounded difference is taken.
    """
    a = np.asarray(first, float).reshape(-1, 3)
    b = np.asarray(second, float).reshape(-1, 3)
    delta = a[:, None, :] - b[None, :, :]
    delta -= np.round(delta)
    images = np.asarray(list(product((-1, 0, 1), repeat=3)), float)
    shifted = delta[:, :, None, :] + images[None, None, :, :]
    return np.linalg.norm(shifted @ np.asarray(reciprocal, float), axis=-1).min(axis=-1)


def cube_surface(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (V,3) in [-1, 1]^3 on a cube's surface and its plaquettes (P,4).

    Each face carries n x n plaquettes whose vertex loops run counterclockwise
    seen from outside, so every edge is traversed once in each direction.
    """
    if n < 1:
        raise ValueError("a cube face needs at least one plaquette per edge")
    axis = np.arange(n + 1)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    surface = grid[((grid == 0) | (grid == n)).any(axis=1)]
    lookup = -np.ones((n + 1,) * 3, int)
    lookup[tuple(surface.T)] = np.arange(len(surface))
    rows, cols = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    i, j = rows.ravel(), cols.ravel()
    loops = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for side in (n, 0):
            corners = []
            for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                index = np.empty((len(i), 3), int)
                index[:, a] = side
                index[:, b] = i + di
                index[:, c] = j + dj
                corners.append(lookup[tuple(index.T)])
            loop = np.stack(corners, axis=1)
            loops.append(loop if side == n else loop[:, ::-1])
    return 2.0 * surface / n - 1.0, np.concatenate(loops)


def surface_edges(plaquettes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique undirected edges (E,2) of the plaquettes, each side's edge index (P,4) and orientation (P,4).

    Orientation is +1 when the side runs from the edge's first vertex to its
    second, -1 otherwise.
    """
    start = plaquettes
    end = np.roll(plaquettes, -1, axis=1)
    low, high = np.minimum(start, end), np.maximum(start, end)
    pairs = np.stack([low.ravel(), high.ravel()], axis=1)
    edges, inverse = np.unique(pairs, axis=0, return_inverse=True)
    orientation = np.where(start == low, 1, -1)
    return edges, inverse.reshape(plaquettes.shape), orientation


def edge_links(states: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, float]:
    """Unit link variables det(psi_i^dagger psi_j)/|det| (E,) of the occupied states (V,NB,N).

    Returns the links and the smallest |det| (a link below :data:`LINK_FLOOR`
    is too coarse to carry a phase).
    """
    links = np.empty(len(edges), complex)
    smallest = np.inf
    for start in range(0, len(edges), 4096):
        block = edges[start : start + 4096]
        overlap = np.einsum("eai,eaj->eij", states[block[:, 0]].conj(), states[block[:, 1]], optimize=True)
        sign, logdet = np.linalg.slogdet(overlap)
        links[start : start + len(block)] = sign
        smallest = min(smallest, float(np.exp(logdet).min(initial=np.inf)))
    return links, smallest


def surface_flux(links: np.ndarray, sides: np.ndarray, orientation: np.ndarray) -> tuple[float, float]:
    """Total Berry flux / 2 pi through the closed surface and the largest |plaquette flux|.

    A plaquette's flux is -arg of its ordered link product (A = i<u|du>), so the
    occupied band below H = +k.sigma has flux +1. Each edge's link enters its
    two plaquettes conjugated once, which makes the total an integer whatever
    the mesh (Fukui, Hatsugai and Suzuki, J. Phys. Soc. Jpn. 74, 1674 (2005)).
    """
    oriented = np.where(orientation > 0, links[sides], links[sides].conj())
    flux = -np.angle(np.prod(oriented, axis=1))
    return float(flux.sum() / (2.0 * np.pi)), float(np.abs(flux).max(initial=0.0))


def lattice_point_group(lattice: np.ndarray, tolerance: float = 1e-5) -> list[np.ndarray]:
    """Cartesian rotations (proper and improper) that map the lattice onto itself.

    ``lattice`` rows are the lattice vectors (Angstrom). An operation is an
    integer matrix W (entries -2..2) with W^T G W = G for the metric G = A A^T;
    its Cartesian form R = A^T W A^-T is orthogonal and acts on Cartesian k the
    same way. The identity comes first.
    """
    a = np.asarray(lattice, float)
    metric = a @ a.T
    scale = float(np.abs(metric).max())
    vectors = np.asarray(list(product(range(-2, 3), repeat=3)), float)
    lengths = np.einsum("vi,ij,vj->v", vectors, metric, vectors)
    columns = [vectors[np.abs(lengths - metric[j, j]) <= tolerance * scale] for j in range(3)]
    inverse = np.linalg.inv(a.T)
    found = []
    for w0 in columns[0]:
        for w1 in columns[1]:
            for w2 in columns[2]:
                w = np.stack([w0, w1, w2], axis=1)
                if abs(abs(np.linalg.det(w)) - 1.0) > 1e-9:
                    continue
                if np.allclose(w.T @ metric @ w, metric, rtol=0, atol=tolerance * scale):
                    rotation = a.T @ w @ inverse
                    found.append(0.5 * (rotation + np.linalg.inv(rotation).T))
    found.sort(key=lambda r: (not np.allclose(r, np.eye(3), atol=1e-9), round(float(np.trace(r)), 6)))
    return found


def fractional_action(rotation: np.ndarray, reciprocal: np.ndarray) -> np.ndarray:
    """The matrix M with k'_frac = k_frac @ M for the Cartesian map k' = R k."""
    b = np.asarray(reciprocal, float)
    return b @ np.asarray(rotation, float).T @ np.linalg.inv(b)
