"""Which components of a photocurrent tensor a magnetic point group allows.

Written as complex tensors Hermitian in their light indices b, c, the shift tensor S and the
injection tensor eta obey Neumann's rule with time reversal: a unitary operation g with Cartesian
rotation R maps S -> R(x)R(x)R S and eta -> R(x)R(x)R eta; an antiunitary one, gT, maps
S -> R(x)R(x)R S* and eta -> -R(x)R(x)R eta*. For the four real tensors of
:func:`queer.observables.nonlinear.photocurrent` this reads T -> s R(x)R(x)R T, with s = 1 for
every unitary operation and, for an antiunitary one, s = 1 for ``shift_current`` and ``cpge``
and s = -1 for ``magnetic_shift_current`` and ``magnetic_injection_current``.

Operations are (R, antiunitary) pairs with R the 3x3 Cartesian matrix acting on column vectors.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

# Each tensor: does it change sign under an antiunitary operation, and is it symmetric in b, c.
TENSOR_KINDS = {
    "shift_current": (False, True),
    "cpge": (False, False),
    "magnetic_shift_current": (True, False),
    "magnetic_injection_current": (True, True),
}
# Matrices within this distance (max entry) are one operation; a group stops growing past the cap.
_SAME = 1e-6
_LARGEST_GROUP = 192
# An operation maps a k-mesh onto itself when its matrix on the mesh is this close to whole numbers.
_WHOLE = 1e-4


def cartesian_operations(operations: Iterable, lattice) -> list[tuple[np.ndarray, bool]]:
    """(R, antiunitary) pairs from operations with a fractional ``rotation`` acting on rows.

    ``x' = x @ W`` on fractional rows of a cell with lattice vectors in rows is
    ``r' = (A^-1 W A)^T r`` on Cartesian columns.
    """
    cell = np.asarray(lattice, float)
    inverse = np.linalg.inv(cell)
    return [
        ((inverse @ np.asarray(op.rotation, float) @ cell).T, bool(getattr(op, "antiunitary", False)))
        for op in operations
    ]


def _validated(operations: Iterable) -> list[tuple[np.ndarray, bool]]:
    checked = []
    for rotation, antiunitary in operations:
        matrix = np.asarray(rotation, float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("each operation needs a finite 3x3 Cartesian matrix")
        if np.abs(matrix @ matrix.T - np.eye(3)).max() > _SAME:
            raise ValueError("operations must be orthogonal Cartesian matrices")
        checked.append((matrix, bool(antiunitary)))
    if not checked:
        raise ValueError("at least one operation is required")
    return checked


def _index(group, matrix, antiunitary):
    for position, (other, flag) in enumerate(group):
        if flag == antiunitary and np.abs(other - matrix).max() <= _SAME:
            return position
    return None


def magnetic_group(operations: Iterable) -> list[tuple[np.ndarray, bool]]:
    """The group the operations generate: identity first, every product included."""
    generators = _validated(operations)
    group: list[tuple[np.ndarray, bool]] = [(np.eye(3), False)]
    position = 0
    # Right products with the generators reach every element: in a finite group inverses are powers.
    while position < len(group):
        matrix, antiunitary = group[position]
        position += 1
        for other, flag in generators:
            product = (matrix @ other, antiunitary != flag)
            if _index(group, *product) is None:
                group.append(product)
                if len(group) > _LARGEST_GROUP:
                    raise ValueError("the operations generate no finite crystallographic magnetic group")
    return group


def _projector(group, kind: str) -> np.ndarray:
    if kind not in TENSOR_KINDS:
        raise ValueError(f"kind must be one of {', '.join(TENSOR_KINDS)}")
    odd, symmetric = TENSOR_KINDS[kind]
    average = np.zeros((27, 27))
    for matrix, antiunitary in group:
        sign = -1.0 if odd and antiunitary else 1.0
        average += sign * np.kron(np.kron(matrix, matrix), matrix)
    average /= len(group)
    swap = np.eye(27).reshape(3, 3, 3, 27).swapaxes(1, 2).reshape(27, 27)
    pairing = 0.5 * (np.eye(27) + swap) if symmetric else 0.5 * (np.eye(27) - swap)
    return average @ pairing


def tensor_projector(operations: Iterable, kind: str) -> np.ndarray:
    """The 27x27 projector onto the tensors of ``kind`` the group of ``operations`` allows.

    Acts on tensors flattened as ``abc -> 9a + 3b + c``; its range has the light-index symmetry
    of ``kind`` built in.
    """
    return _projector(magnetic_group(operations), kind)


def magnetic_tensor_mask(operations: Iterable, kind: str, *, tolerance: float = 1e-9) -> dict:
    """The components of ``kind`` the magnetic point group of ``operations`` allows.

    Returns ``allowed`` (a (3, 3, 3) boolean mask of components not forced to zero),
    ``basis`` (an orthonormal basis of the allowed tensors, (n, 3, 3, 3)), ``independent``
    (n) and ``group_order``.
    """
    group = magnetic_group(operations)
    projector = _projector(group, kind)
    values, vectors = np.linalg.eigh(0.5 * (projector + projector.T))
    basis = vectors[:, values > 0.5].T
    allowed = np.abs(basis).max(axis=0, initial=0) > tolerance
    return {
        "allowed": allowed.reshape(3, 3, 3),
        "basis": basis.reshape(-1, 3, 3, 3),
        "independent": int(len(basis)),
        "group_order": len(group),
    }


def forbidden_residual(tensor, operations: Iterable, kind: str, scale: float | None = None) -> float | None:
    """How far ``tensor`` ([..., 3, 3, 3]) lies outside what the group allows, as a fraction of ``scale``.

    The largest entry of ``T - P T`` (P the projector of :func:`tensor_projector`) over
    ``scale``, by default the largest entry of ``T``. A group that forbids the whole tensor
    makes that default ratio 1 whatever T is: pass the size of a comparable allowed response
    then, such as the time-even partner in the same unit. None when the scale is zero.
    ``cpge`` is judged by its imaginary part.
    """
    values = np.asarray(tensor)
    if values.shape[-3:] != (3, 3, 3):
        raise ValueError("tensor must end in three Cartesian axes")
    if np.iscomplexobj(values):
        values = values.imag if kind == "cpge" else values.real
    flat = values.reshape(-1, 27)
    size = float(np.abs(flat).max(initial=0)) if scale is None else float(scale)
    if not np.isfinite(size) or size < 0:
        raise ValueError("scale must be finite and nonnegative")
    if size == 0:
        return None
    projector = tensor_projector(operations, kind)
    return float(np.abs(flat - flat @ projector.T).max(initial=0)) / size


def mesh_images(operations: Iterable, lattice, mesh: Sequence[int]) -> np.ndarray | None:
    """Integer matrices W: the row ``index @ W`` is the image of the Gamma-origin mesh point ``index``.

    A unitary operation takes k to R k, an antiunitary one to -R k. None when an operation does
    not map the mesh onto itself.
    """
    reciprocal = np.linalg.inv(np.asarray(lattice, float)).T
    count = np.asarray(mesh, float)
    images = []
    for matrix, antiunitary in _validated(operations):
        turned = (-1.0 if antiunitary else 1.0) * reciprocal @ matrix.T @ np.linalg.inv(reciprocal)
        exact = turned * count[None, :] / count[:, None]
        whole = np.round(exact)
        if np.abs(exact - whole).max() > _WHOLE:
            return None
        images.append(whole.astype(np.int64))
    return np.array(images)


def mesh_orbits(index, mesh: Sequence[int], images) -> tuple[np.ndarray, ...]:
    """One mesh point of each orbit of a group: ``(kept, size, orbit, through)``.

    ``index`` (n, 3) holds distinct integer mesh points, closed under the group whose
    :func:`mesh_images` are ``images``. ``kept`` are the rows that represent the orbits and
    ``size`` their point counts; the operation ``through[i]`` takes point ``i`` to its
    representative ``kept[orbit[i]]``. A sum over the points of a covariant tensor is the group
    average of the ``size``-weighted sum over the representatives.
    """
    index, count = np.asarray(index, np.int64), np.asarray(mesh, np.int64)

    def code(points):
        wrapped = points % count
        return (wrapped[:, 0] * count[1] + wrapped[:, 1]) * count[2] + wrapped[:, 2]

    own = code(index)
    present = np.sort(own)
    least, through = own.copy(), np.zeros(len(own), dtype=np.int16)
    for position, image in enumerate(images):
        moved = code(index @ image)
        if not np.array_equal(np.sort(moved), present):
            raise ValueError("the mesh points are not closed under the operations")
        lower = moved < least
        least[lower], through[lower] = moved[lower], position
    kept = np.flatnonzero(least == own)
    kept = kept[np.argsort(own[kept])]
    orbit = np.searchsorted(own[kept], least)
    if np.any(orbit == len(kept)) or not np.array_equal(own[kept][orbit], least):
        raise ValueError("the operations form no group")
    return kept, np.bincount(orbit, minlength=len(kept)), orbit, through


def component_image(operation: tuple[np.ndarray, bool], kind: str, names: Sequence[str]) -> np.ndarray:
    """The matrix taking the components ``names`` of a tensor of ``kind`` to those of its image.

    ``names`` such as ``"xxy"`` hold one of each pair b, c, c, b; the components left out must
    vanish or not mix with these under the operation.
    """
    matrix, antiunitary = _validated([operation])[0]
    odd, symmetric = TENSOR_KINDS[kind]
    sign = -1.0 if odd and antiunitary else 1.0
    places = [tuple("xyz".index(letter) for letter in name) for name in names]
    image = np.empty((len(places), len(places)))
    for row, (a, b, c) in enumerate(places):
        for column, (d, e, f) in enumerate(places):
            value = matrix[a, d] * matrix[b, e] * matrix[c, f]
            if e != f:
                value += (1.0 if symmetric else -1.0) * matrix[a, d] * matrix[b, f] * matrix[c, e]
            image[row, column] = sign * value
    return image


def components(mask: np.ndarray) -> list[str]:
    """The components a mask allows, as strings such as ``'xxy'``."""
    return ["xyz"[a] + "xyz"[b] + "xyz"[c] for a, b, c in np.argwhere(np.asarray(mask))]


def rotation(axis: Sequence[float], angle: float) -> np.ndarray:
    """The proper rotation by ``angle`` (radians) about ``axis``."""
    direction = np.asarray(axis, float)
    direction = direction / np.linalg.norm(direction)
    cross = np.array(
        [[0, -direction[2], direction[1]], [direction[2], 0, -direction[0]], [-direction[1], direction[0], 0]]
    )
    outer = np.outer(direction, direction)
    return np.cos(angle) * np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * outer
