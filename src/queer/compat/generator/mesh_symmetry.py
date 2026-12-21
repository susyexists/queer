"""Does a model keep, between the k-points of its Wannier run, the symmetries the run itself has?

The candidates are the operations that map the crystal's atoms onto one another, each with
and without time reversal. Which of them survive the magnetic order, the run's own levels
say: on its own mesh a Wannier model returns them however its hops are placed. Between the
mesh points only the interpolation decides, and there the model has to keep the same ones.
A coarse mesh cannot tell every operation from the rest (Γ and the M points look alike
under a rotation with and without time reversal); one it cannot tell is not judged.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ...physics.nodes import fractional_action, lattice_point_group
from .estimators import band_deviation

# An operation is a symmetry of the run when its levels on the mesh agree this well (meV, rms):
# the true ones of a DFT run agree far better, a broken one misses by more.
MESH_TOLERANCE_MEV = 0.5
MESH_POINTS = 48
BETWEEN_POINTS = 12
LATTICE_TOLERANCE = 1e-4
# Atoms map onto one another within this distance (Å); a distortion below it shows in the levels.
ATOM_TOLERANCE_A = 0.1


def _maps_onto_itself(turned: np.ndarray, atoms: np.ndarray, species: np.ndarray, cell: np.ndarray) -> bool:
    """Whether one translation brings every turned atom onto an atom of its species."""
    inverse = np.linalg.inv(cell)
    same = species[:, None] == species[None, :]
    rarest = min(set(species.tolist()), key=lambda name: int(np.count_nonzero(species == name)))
    members = np.flatnonzero(species == rarest)
    for target in members:
        gaps = (turned + atoms[target] - turned[members[0]])[:, None, :] - atoms[None, :, :]
        gaps -= np.round(gaps @ inverse) @ cell
        if np.all(np.any(same & (np.linalg.norm(gaps, axis=-1) < ATOM_TOLERANCE_A), axis=1)):
            return True
    return False


def crystal_operations(lattice, atoms, species: Sequence[str], periodic: Sequence[int]) -> list[np.ndarray]:
    """Integer maps ``k' = k @ M`` of fractional k the crystal allows, the identity first.

    Time reversal turns k around, so every rotation of the crystal counts with both signs.
    The operations of a film act in its plane, each once: what one does to the vacuum axis
    does not show in the levels.
    """
    cell = np.asarray(lattice, float)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    points, names = np.asarray(atoms, float), np.asarray(species)
    inside = list(periodic)
    vacuum = [axis for axis in range(3) if axis not in inside]
    found: dict[tuple[int, ...], np.ndarray] = {}
    for rotation in lattice_point_group(cell, LATTICE_TOLERANCE):
        action = np.round(fractional_action(rotation, reciprocal)).astype(int)
        if np.any(action[np.ix_(inside, vacuum)]) or np.any(action[np.ix_(vacuum, inside)]):
            continue
        if not _maps_onto_itself(points @ rotation.T, points, names, cell):
            continue
        for sign in (1, -1):
            image = sign * action
            image[np.ix_(vacuum, vacuum)] = np.eye(len(vacuum), dtype=int)
            found.setdefault(tuple(image.ravel()), image)
    return list(found.values())


def _subgroups(products: np.ndarray) -> set[frozenset[int]]:
    """Every group within a set of operations (0 the identity); ``products[a, b]`` is a then b, or -1."""

    def closed(members: frozenset[int]) -> frozenset[int] | None:
        while True:
            index = sorted(members)
            grown = members.union(products[np.ix_(index, index)].ravel().tolist())
            if -1 in grown:
                return None
            if grown == members:
                return members
            members = grown

    found = {frozenset([0])}
    waiting = list(found)
    while waiting:
        group = waiting.pop()
        for operation in set(range(len(products))) - group:
            larger = closed(group | {operation})
            if larger is not None and larger not in found:
                found.add(larger)
                waiting.append(larger)
    return found


def tested_operations(operations: Sequence[np.ndarray], images: np.ndarray) -> list[int]:
    """The operations the mesh points tell from the rest, as indices.

    ``images[n, k]`` is the mesh point operation n takes point k to, the identity first.
    A group that takes every point to the same places as all operations together explains
    the levels alone; only what every such group holds is shown by them.
    """
    everything = list(range(len(operations)))
    reached = [set(column) for column in np.asarray(images).T.tolist()]
    if max(map(len, reached)) == len(operations):  # a point in general position tells them all
        return everything
    index = {tuple(np.ravel(action).tolist()): n for n, action in enumerate(operations)}
    products = np.array(
        [[index.get(tuple(np.ravel(a @ b).tolist()), -1) for b in operations] for a in operations]
    )
    shown = set(everything)
    for group in _subgroups(products):
        columns = np.asarray(images)[sorted(group)].T.tolist()
        if all(set(column) == whole for column, whole in zip(columns, reached, strict=True)):
            shown &= group
    return sorted(shown)


def _worst(deviations: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """Root mean square and largest in-window deviation over several operations (meV)."""
    rms = [float(row["in_window_rms_meV"]) for row in deviations]
    return float(np.sqrt(np.mean(np.square(rms)))), max(float(row["in_window_max_meV"]) for row in deviations)


def symmetry_report(
    energies: Callable[[np.ndarray], np.ndarray],
    candidates: Sequence[np.ndarray],
    mesh: Sequence[int],
    periodic: Sequence[int],
    window: tuple[float, float],
) -> dict[str, Any]:
    """How far the model's levels move under the symmetries its Wannier run has.

    ``energies`` returns (NK,NB) levels at fractional k-points, ``candidates`` are the
    crystal's operations, ``mesh`` the divisions of the Γ-centred Wannier mesh and
    ``window`` the energies (same zero) that count. ``rms_meV`` and ``max_meV`` compare
    points between the mesh points with their images, ``mesh_rms_meV`` the run's own
    levels; all are ``None`` when only the identity is left. ``undecided`` counts the
    operations the mesh levels keep but cannot tell from the rest.
    """
    divisions = np.asarray(mesh, dtype=int)
    inside = list(periodic)
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in divisions], indexing="ij"), axis=-1).reshape(-1, 3)
    rng = np.random.default_rng(20261220)
    base = grid if len(grid) <= MESH_POINTS else grid[np.sort(rng.permutation(len(grid))[:MESH_POINTS])]
    operations, images = [], []
    for action in candidates:
        moved = base / divisions @ action * divisions
        if np.abs(moved - np.round(moved)).max() < 1e-6:  # else the mesh itself lacks the operation
            operations.append(action)
            images.append(np.ravel_multi_index((np.round(moved).astype(int) % divisions).T, tuple(divisions)))
    needed, where = np.unique(np.stack(images), return_inverse=True)
    levels = energies(grid[needed] / divisions)
    own = [levels[index] for index in where.reshape(len(images), -1)]
    on_mesh = [band_deviation(moved, own[0], window) for moved in own]
    agree = [n for n, row in enumerate(on_mesh) if n == 0 or row["in_window_rms_meV"] <= MESH_TOLERANCE_MEV]
    shown = tested_operations([operations[n] for n in agree], np.stack([images[n] for n in agree]))
    kept = [agree[n] for n in shown]
    report: dict[str, Any] = {
        "crystal_operations": len(candidates),
        "operations": len(kept),
        "undecided": len(agree) - len(kept),
        "mesh_rms_meV": None,
        "rms_meV": None,
        "max_meV": None,
    }
    if len(kept) > 1:
        samples = np.zeros((BETWEEN_POINTS, 3))
        samples[:, inside] = rng.uniform(-0.5, 0.5, size=(BETWEEN_POINTS, len(inside)))
        points = np.concatenate([samples @ operations[n] for n in kept])
        between = energies(points).reshape(len(kept), BETWEEN_POINTS, -1)
        report["mesh_rms_meV"] = _worst([on_mesh[n] for n in kept[1:]])[0]
        report["rms_meV"], report["max_meV"] = _worst(
            [band_deviation(moved, between[0], window) for moved in between[1:]]
        )
    return report
