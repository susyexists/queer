"""Band curvatures of a Fourier table at many k-points at once.

:func:`~queer.physics.geometry.band_curvatures` evaluates one k-point from operators that
the model sums one after the other, each a pass over its table. Here a batch of k-points
shares one pass, and only the numbers the curvature needs are summed:

- every operator is taken Hermitian, so a table keeps its lower triangle;
- of the nine derivatives of the position operator only the curl enters.

With ``r`` the Hermitian part of the position operator, ``dS`` the derivative of the overlap
(zero in an orthogonal basis) and ``<n|X|m>`` taken between the states of H c = E S c,

    A_nm = i <n| dH - (E_n + E_m)/2 dS |m> / (E_m - E_n) + r_nm,    z_nm = r_nm - (i/2) dS_nm
    Omega_kubo,n   = -2 Im sum_m A_a,nm conj(A_b,nm)
    Omega_direct,n = Omega_kubo,n + <n| partial_a r_b - partial_b r_a |n> + 2 Im sum_m z_a,nm conj(z_b,nm)

The last two terms are the curvature of the basis itself. They cancel for positions that are
the centres of an orthogonal basis, the same at every k and diagonal. Curvatures are vectors
(yz, zx, xy) in Angstrom^2.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from .eigensystems import generalized_states
from .packed import phases, unpack
from .validation import NumericalError

# The dense assembly's absolute Hermiticity tolerance, here on a bound over every real k.
HERMITICITY = 1e-10
# The point-by-point geometry's tolerance on r - r^dagger = -i dS, on the same kind of bound.
COVARIANCE = 1e-7
# Working arrays of the k-points that share one pass, and of those rotated together.
BATCH_BYTES = 256 * 1024**2
ROTATION_BYTES = 32 * 1024**2
PLANES = ((1, 2), (2, 0), (0, 1))


class CurvatureTable(NamedTuple):
    """The lower triangles of H(R), r(R) and S(R), M = NB (NB + 1) / 2 elements per translation.

    ``translations`` (NR,3) are integers and ``vectors`` (NR,3) the same in Angstrom.
    ``hopping`` (eV), each of the three ``position`` components (Angstrom) and ``overlap`` are
    a dense (NR,M) array or a sparse (M,NR) one. ``position`` is None for a model whose
    positions are its ``centres`` (NB,3) alone, ``overlap`` None for an orthogonal basis.
    """

    translations: np.ndarray
    vectors: np.ndarray
    hopping: Any
    position: Any
    centres: np.ndarray | None
    n_bands: int
    overlap: Any = None


class _Operators(NamedTuple):
    """Packed operators at a batch of k-points: (Nk,M), and (Nk,3,M) for the vectors."""

    hamiltonian: np.ndarray
    gradient: np.ndarray
    position: np.ndarray | None
    curl: np.ndarray | None
    overlap: np.ndarray | None
    overlap_gradient: np.ndarray | None


def _lower_triangles(matrices, partner, row, column):
    """The averaged lower triangles (NR,M), and a bound of ``||X(k) - X(k)^dagger||_inf`` at real k.

    The upper triangle of the defect at R is the lower one at -R, so each counts twice.
    """
    rows = np.empty((len(matrices), len(row)), complex)
    bound = 0.0
    for index, other in enumerate(partner):
        lower = matrices[index][row, column]
        adjoint = matrices[other][column, row].conj()
        bound += float(np.linalg.norm(lower - adjoint))
        rows[index] = 0.5 * (lower + adjoint)
    return rows, 2.0 * bound * np.sqrt(matrices.shape[1])


def curvature_table(translations, hopping, lattice, position=None, centres=None) -> CurvatureTable | None:
    """Pack dense (NR,NB,NB) tables, or None for one that is not Hermitian or repeats a translation."""
    vectors = np.asarray(translations, dtype=np.int64).reshape(-1, 3)
    keys = [tuple(v) for v in vectors.tolist()]
    lookup = {key: index for index, key in enumerate(keys)}
    opposite = [lookup.get((-a, -b, -c)) for a, b, c in keys]
    partner = [index for index in opposite if index is not None]
    if len(lookup) != len(keys) or len(partner) != len(keys):
        return None
    n_bands = int(hopping.shape[1])
    row, column = np.tril_indices(n_bands)
    energies, bound = _lower_triangles(hopping, partner, row, column)
    if bound > HERMITICITY:
        return None
    packed = None
    if position is not None:
        packed = np.empty((3, len(keys), len(row)), complex)
        for axis in range(3):
            packed[axis], bound = _lower_triangles(position[..., axis], partner, row, column)
            if bound > HERMITICITY:
                return None
    return CurvatureTable(vectors, vectors @ np.asarray(lattice, float), energies, packed, centres, n_bands)


def sparse_curvature_table(
    hopping: Mapping[tuple[int, int, int], Any],
    overlap: Mapping[tuple[int, int, int], Any],
    position: Sequence[Mapping[tuple[int, int, int], Any]] | None,
    lattice,
    hermiticity: float = HERMITICITY,
) -> CurvatureTable | None:
    """Pack sparse NB x NB blocks keyed by translation.

    The positions obey ``r(R) - r(-R)^dagger = R S(R)``, as those of a nonorthogonal basis do.
    None where an identity fails, or where the basis needs positions and has none.
    """
    from scipy.sparse import csr_matrix, tril

    operators = [hopping, overlap, *(position or ())]
    present = {key for blocks in operators for key in blocks}
    keys = sorted(present | {(-a, -b, -c) for a, b, c in present})
    vectors = np.asarray(keys, dtype=np.int64).reshape(-1, 3)
    cartesian = vectors @ np.asarray(lattice, float)
    n_bands = int(next(iter(hopping.values())).shape[0])
    empty = csr_matrix((n_bands, n_bands), dtype=complex)

    def lower_triangles(blocks, shifts=None):
        """:func:`_lower_triangles` as a sparse (M,NR); ``shifts`` (NR,) times S(R) is no defect."""
        elements, places, columns, bound = [], [], [], 0.0
        for index, key in enumerate(keys):
            block = tril(blocks.get(key, empty), format="csr")
            adjoint = tril(blocks.get((-key[0], -key[1], -key[2]), empty).getH(), format="csr")
            defect = block - adjoint
            if shifts is not None:
                defect = defect - shifts[index] * tril(overlap.get(key, empty), format="csr")
            bound += float(np.linalg.norm(defect.data))
            average = (0.5 * (block + adjoint)).tocoo()
            row = average.row.astype(np.int64)
            elements.append(average.data)
            places.append(row * (row + 1) // 2 + average.col)
            columns.append(np.full(average.nnz, index))
        table = csr_matrix(
            (np.concatenate(elements), (np.concatenate(places), np.concatenate(columns))),
            shape=(n_bands * (n_bands + 1) // 2, len(keys)),
        )
        return table, 2.0 * bound * np.sqrt(n_bands)

    fixed = all(not any(key) or not block.count_nonzero() for key, block in overlap.items())
    if not position and not fixed:
        return None
    energies, bound = lower_triangles(hopping)
    metric, metric_bound = lower_triangles(overlap)
    if max(bound, metric_bound) > hermiticity:
        return None
    packed = None
    if position:
        packed = []
        for axis, blocks in enumerate(position):
            table, bound = lower_triangles(blocks, cartesian[:, axis])
            if bound > COVARIANCE:
                return None
            packed.append(table)
    home = overlap.get((0, 0, 0), empty)
    orthogonal = fixed and not np.any((home - csr_matrix(np.eye(n_bands))).data)
    return CurvatureTable(
        vectors, cartesian, energies, packed, None, n_bands, overlap=None if orthogonal else metric
    )


def point_bytes(table: CurvatureTable) -> int:
    """Working memory of one k-point of a batch, without the arrays of the rotation."""
    sums = 4 + (9 if table.position is not None else 0) + (4 if table.overlap is not None else 0)
    return 16 * (sums * (table.n_bands * (table.n_bands + 1) // 2) + 8 * len(table.translations))


def _sums(weights: np.ndarray, rows) -> np.ndarray:
    """``sum_R weights(..,R) X(R)`` of a dense (NR,M) or a sparse (M,NR) table, shaped (..,M)."""
    flat = weights.reshape(-1, weights.shape[-1])
    total = flat @ rows if isinstance(rows, np.ndarray) else (rows @ flat.T).T
    return np.asarray(total).reshape(*weights.shape[:-1], total.shape[1])


def _operators(table: CurvatureTable, points: np.ndarray) -> _Operators:
    phase = phases(table.translations, points)
    moments = 1j * table.vectors.T[:, None, :] * phase
    hamiltonian = _sums(phase, table.hopping)
    gradient = _sums(moments, table.hopping).swapaxes(0, 1)
    overlap = overlap_gradient = None
    if table.overlap is not None:
        overlap = _sums(phase, table.overlap)
        overlap_gradient = _sums(moments, table.overlap).swapaxes(0, 1)
    if table.position is None:
        if table.centres is not None:
            # <n|[H, tau]|m> = -(E_m - E_n) tau_nm: the centres enter the connection through dH.
            row, column = np.tril_indices(table.n_bands)
            offsets = np.asarray(table.centres)[column] - np.asarray(table.centres)[row]
            gradient = gradient + 1j * hamiltonian[:, None, :] * offsets.T
        return _Operators(hamiltonian, gradient, None, None, overlap, overlap_gradient)
    position = np.empty((len(points), 3, hamiltonian.shape[1]), complex)
    curl = np.zeros_like(position)
    for axis, rows in enumerate(table.position):
        position[:, axis] = _sums(phase, rows)
        before, after = (axis + 2) % 3, (axis + 1) % 3
        # r_axis enters the plane (before, axis) as +partial_before and (axis, after) as -partial_after.
        curl[:, after] += _sums(moments[before], rows)
        curl[:, before] -= _sums(moments[after], rows)
    return _Operators(hamiltonian, gradient, position, curl, overlap, overlap_gradient)


def _halves(packed: np.ndarray, n_bands: int) -> np.ndarray:
    """(..,NB,NB) lower triangles with half the diagonal: X = half + half^dagger."""
    full = unpack(packed.reshape(-1, packed.shape[-1]), n_bands)
    diagonal = np.arange(n_bands)
    full[:, diagonal, diagonal] *= 0.5
    return full.reshape(*packed.shape[:-1], n_bands, n_bands)


def _rotated(packed: np.ndarray, states: np.ndarray) -> np.ndarray:
    """<n|X|m> (Nk,3,NB,NB) of the packed Hermitian operators between the states (Nk,NB,NB)."""
    half = np.matmul(_halves(packed, states.shape[1]), states[:, None])
    half = np.matmul(states.conj().swapaxes(1, 2)[:, None], half)
    return half + half.conj().swapaxes(2, 3)


def _expectations(packed: np.ndarray, states: np.ndarray) -> np.ndarray:
    """<n|X|n> (Nk,3,NB)."""
    half = np.matmul(_halves(packed, states.shape[1]), states[:, None])
    return 2.0 * np.einsum("kin,kain->kan", states.conj(), half).real


def _plane_products(matrices: np.ndarray) -> np.ndarray:
    """-2 Im sum_m X_a,nm conj(X_b,nm) of (Nk,3,NB,NB) matrices for the planes yz, zx, xy: (Nk,3,NB)."""
    real, imaginary = matrices.real, matrices.imag
    return np.stack(
        [
            2.0
            * (
                np.einsum("knm,knm->kn", real[:, a], imaginary[:, b])
                - np.einsum("knm,knm->kn", imaginary[:, a], real[:, b])
            )
            for a, b in PLANES
        ],
        axis=1,
    )


def _states(hamiltonian, overlap, n_bands, points):
    """Energies (Nk,NB) and coefficients (Nk,NB,NB), normalized in the overlap when there is one."""
    if overlap is not None:
        energy_half, metric_half = _halves(hamiltonian, n_bands), _halves(overlap, n_bands)
        return generalized_states(
            energy_half + energy_half.conj().swapaxes(1, 2),
            metric_half + metric_half.conj().swapaxes(1, 2),
            points,
        )
    try:
        values, states = np.linalg.eigh(unpack(hamiltonian, n_bands), UPLO="L")
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            f"Hermitian eigensolver failed for k-points starting at {points[0].tolist()}"
        ) from error
    if not np.isfinite(values).all() or not np.isfinite(states).all():
        raise NumericalError("Hermitian eigensolver produced nonfinite eigenstates")
    return values, states


def table_curvatures(
    table: CurvatureTable, points: np.ndarray, degeneracy_tol: float, engine: str = "direct"
) -> tuple[np.ndarray, np.ndarray]:
    """Absolute energies (Nk,NB) and band curvatures (Nk,NB,3) at fractional ``points`` (Nk,3).

    Pairs of bands within ``degeneracy_tol`` carry no coefficient derivative: sum complete,
    equally occupied blocks, as with :func:`~queer.physics.geometry.band_curvatures`.
    """
    return table_bands(table, points, degeneracy_tol, engine)[:2]


def table_bands(
    table: CurvatureTable, points: np.ndarray, degeneracy_tol: float, engine: str = "direct"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`table_curvatures` with the band velocities dE/dk (Nk,NB,3) in eV Angstrom."""
    if engine not in {"direct", "kubo"}:
        raise ValueError("curvature engine must be 'direct' or 'kubo'")
    points = np.asarray(points, float).reshape(-1, 3)
    energies = np.empty((len(points), table.n_bands))
    curvatures = np.empty((len(points), table.n_bands, 3))
    velocities = np.empty((len(points), table.n_bands, 3))
    batch = max(1, BATCH_BYTES // point_bytes(table))
    step = max(1, ROTATION_BYTES // (16 * 24 * table.n_bands**2))
    for first in range(0, len(points), batch):
        operators = _operators(table, points[first : first + batch])
        for start in range(0, len(operators.hamiltonian), step):
            part = slice(start, start + step)
            to = slice(first + start, first + min(start + step, len(operators.hamiltonian)))
            chosen = operators._replace(
                **{name: x[part] for name, x in operators._asdict().items() if x is not None}
            )
            energies[to], curvatures[to], velocities[to] = _curvatures(
                chosen, table.n_bands, points[to], degeneracy_tol, engine
            )
    return energies, curvatures, velocities


def _curvatures(operators: _Operators, n_bands: int, points, degeneracy_tol: float, engine: str):
    values, states = _states(operators.hamiltonian, operators.overlap, n_bands, points)
    gaps = values[:, None, :] - values[:, :, None]
    inverse = np.zeros_like(gaps)
    np.divide(1.0, gaps, out=inverse, where=np.abs(gaps) > degeneracy_tol)
    links = _rotated(operators.gradient, states)
    stretch = None
    if operators.overlap_gradient is not None:
        stretch = _rotated(operators.overlap_gradient, states)
        links -= 0.5 * (values[:, None, :] + values[:, :, None])[:, None] * stretch
    velocities = np.einsum("kann->kna", links).real.copy()  # a view, and the links change in place
    links *= 1j * inverse[:, None]
    basis = None
    if operators.position is not None and operators.curl is not None:
        projected = _rotated(operators.position, states)
        links += projected
        if engine == "direct":
            if stretch is not None:
                projected -= 0.5j * stretch
            basis = _expectations(operators.curl, states) - _plane_products(projected)
    curvature = _plane_products(links)
    if basis is not None:
        curvature += basis
    return values, curvature.swapaxes(1, 2), velocities
