"""A tight-binding table made to keep the symmetries of its crystal exactly.

Every Wannier function belongs to an atom, and an operation {W|t}, with or without time
reversal, carries the functions of an atom onto those of its image atom. How it mixes them is
fitted to the model's own Hamiltonian instead of being built from the projections: maximal
localisation turns atomic orbitals into hybrids that no longer transform like them, while the
hops still show how the functions map. Averaging the table over a group of such operations
(WannSymm's method, Zhi et al., CPC 271, 108196 (2022)) makes the model keep them between the
k-points of its run, where only the interpolation decided before.

Which operations count, the run's own levels decide: on the k-points of the Wannier run the
model has the DFT levels, and an operation is kept only if averaging the model with its image
leaves them in place. That tells a rotation from the same rotation with time reversal, and
drops the translations of a supercell that a magnetic order breaks.

Conventions: fractional rows, ``x' = x @ rotation + translation``; ``H[R][i, j]`` couples
function i in cell 0 with function j in cell R; a fractional k-point acts as ``k @ M``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import eigh

from .nodes import lattice_point_group

# Atoms map onto one another within this distance (Å); a distortion below it shows in the levels.
ATOM_TOLERANCE_A = 0.1
# A fitted block this much weaker than the mean leaves its atom unmapped: the fit failed there.
WEAK_BLOCK = 1e-3
# Averaging stops once every operation maps the table onto itself this closely (relative).
CONVERGED = 1e-10
MAX_ROUNDS = 8
# The fitted blocks are made to compose as their group does to this precision (relative).
COMPOSED = 1e-13
REPAIR_STEPS = 12


@dataclass(frozen=True, eq=False)
class SpaceOperation:
    """``x -> x @ rotation + translation``, after complex conjugation when ``antiunitary``.

    Atom a lands on atom ``permutation[a]`` in the cell ``offsets[a]``.
    """

    rotation: np.ndarray
    translation: np.ndarray
    permutation: np.ndarray
    offsets: np.ndarray
    antiunitary: bool = False

    @property
    def key(self) -> tuple[bytes, bytes, bool]:
        return (self.rotation.tobytes(), self.permutation.tobytes(), self.antiunitary)

    @property
    def is_identity(self) -> bool:
        return (
            not self.antiunitary
            and np.array_equal(self.rotation, np.eye(3, dtype=int))
            and np.array_equal(self.permutation, np.arange(len(self.permutation)))
            and not self.offsets.any()
        )

    def k_action(self) -> np.ndarray:
        """M with the image of a fractional k-point at ``k @ M``; time reversal turns k round."""
        action = np.round(np.linalg.inv(self.rotation).T).astype(int)
        return -action if self.antiunitary else action

    def with_time_reversal(self) -> SpaceOperation:
        return SpaceOperation(
            self.rotation, self.translation, self.permutation, self.offsets, not self.antiunitary
        )

    def then(self, other: SpaceOperation) -> SpaceOperation:
        """This operation followed by ``other``."""
        return SpaceOperation(
            self.rotation @ other.rotation,
            self.translation @ other.rotation + other.translation,
            other.permutation[self.permutation],
            other.offsets[self.permutation] + self.offsets @ other.rotation,
            self.antiunitary != other.antiunitary,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "rotation": self.rotation.tolist(),
            "translation": [round(float(x), 6) for x in self.translation],
            "antiunitary": bool(self.antiunitary),
            "k_map": self.k_action().tolist(),
        }


def space_operations(lattice, positions, species: Sequence[str], tolerance: float = ATOM_TOLERANCE_A):
    """The unitary operations that put every atom (fractional rows) on an atom of its species.

    The identity comes first; a supercell's own translations are among them.
    """
    cell = np.asarray(lattice, float)
    frac = np.asarray(positions, float).reshape(-1, 3)
    names = np.asarray(species)
    inverse = np.linalg.inv(cell)
    rarest = min(sorted(set(names.tolist())), key=lambda name: int(np.count_nonzero(names == name)))
    members = np.flatnonzero(names == rarest)
    same = names[:, None] == names[None, :]
    found: list[SpaceOperation] = []
    for turn in lattice_point_group(cell):
        rotation = np.round(cell @ turn.T @ inverse).astype(int)
        turned = frac @ rotation
        for target in members:
            translation = frac[target] - turned[members[0]]
            gaps = (turned + translation)[:, None, :] - frac[None, :, :]
            whole = np.round(gaps)
            near = same & (np.linalg.norm((gaps - whole) @ cell, axis=-1) < tolerance)
            if not np.all(near.sum(axis=1) == 1):
                continue
            permutation = near.argmax(axis=1)
            if len(set(permutation.tolist())) != len(frac):
                continue
            offsets = whole[np.arange(len(frac)), permutation].astype(int)
            found.append(SpaceOperation(rotation, translation, permutation, offsets))
    return found


def function_cells(places, atom_of, atoms, lattice) -> np.ndarray:
    """The lattice vector from each function's atom (Cartesian rows) to the image it sits on."""
    cell = np.asarray(lattice, float)
    offset = (np.asarray(places, float) - np.asarray(atoms, float)[np.asarray(atom_of)]) @ np.linalg.inv(cell)
    cells = np.round(offset).astype(int)
    if np.abs(offset - cells).max() > 1e-6:
        raise ValueError("a function's position is not an image of its atom")
    return cells


def shift_hops(translations, hopping, shifts) -> tuple[np.ndarray, np.ndarray]:
    """The table with element (i, j) of every H(R) moved to R + ``shifts[i, j]``; empty R dropped."""
    vectors = np.asarray(translations, dtype=np.int64)
    matrices = np.asarray(hopping)
    size = matrices.shape[1]
    keys, which = np.unique(np.asarray(shifts, dtype=np.int64).reshape(-1, 3), axis=0, return_inverse=True)
    which = which.reshape(size, size)
    moved = np.unique((vectors[:, None, :] + keys[None, :, :]).reshape(-1, 3), axis=0)
    index = _Index(moved)
    out = np.zeros((len(moved), size, size), dtype=matrices.dtype)
    for n, key in enumerate(keys):
        rows, cols = np.nonzero(which == n)
        targets = index(vectors + key)
        for source, target in enumerate(targets):
            out[target, rows, cols] = matrices[source, rows, cols]
    keep = np.abs(out).reshape(len(out), -1).max(axis=1) > 0
    return moved[keep], out[keep]


class _Index:
    """Row lookup of integer vectors in a fixed set; -1 for a vector outside it."""

    def __init__(self, vectors: np.ndarray):
        self.low = vectors.min(axis=0) if len(vectors) else np.zeros(3, dtype=np.int64)
        self.shape = tuple((vectors.max(axis=0) - self.low + 1).tolist()) if len(vectors) else (1, 1, 1)
        self.table = np.full(int(np.prod(self.shape)), -1, dtype=np.int64)
        if len(vectors):
            self.table[np.ravel_multi_index((vectors - self.low).T, self.shape)] = np.arange(len(vectors))

    def __call__(self, vectors: np.ndarray) -> np.ndarray:
        local = np.asarray(vectors, dtype=np.int64) - self.low
        inside = np.all((local >= 0) & (local < np.asarray(self.shape)), axis=1)
        result = np.full(len(local), -1, dtype=np.int64)
        result[inside] = self.table[np.ravel_multi_index(local[inside].T, self.shape)]
        return result


def bloch(translations, hopping, positions, points) -> np.ndarray:
    """H(k) (NK, N, N) at fractional ``points``, phased with the functions' fractional ``positions``.

    With every function at its atom the levels are those of any other convention, and an
    operation acts on H(k) through its blocks alone.
    """
    vectors = np.asarray(translations, float)
    matrices = np.asarray(hopping)
    k = np.asarray(points, float).reshape(-1, 3)
    phases = np.exp(2j * np.pi * (k @ vectors.T))
    summed = (phases @ matrices.reshape(len(matrices), -1)).reshape(len(k), *matrices.shape[1:])
    local = np.exp(2j * np.pi * (k @ np.asarray(positions, float).T))
    return summed * local.conj()[:, :, None] * local[:, None, :]


@dataclass
class Fit:
    """The blocks of one operation, how well they map the model onto itself, and how sure the fit is."""

    blocks: list[np.ndarray]
    residual: float
    uniqueness: float
    matrix: np.ndarray = field(repr=False)


def _dense(blocks: Sequence[np.ndarray], sites: Sequence[np.ndarray], permutation, size: int) -> np.ndarray:
    matrix = np.zeros((size, size), dtype=complex)
    for a, rows in enumerate(sites):
        if len(rows):
            matrix[np.ix_(sites[permutation[a]], rows)] = blocks[a]
    return matrix


def fit_blocks(source, target, sites: Sequence[np.ndarray], permutation) -> Fit | None:
    """The block-unitary B closest to ``B @ source[k] = target[k] @ B`` for every k.

    ``source`` holds H at the operation's preimages of the k-points (conjugated for an
    antiunitary one), ``target`` H at the k-points themselves; block a maps the functions of
    atom a onto those of ``permutation[a]``. None when the atoms' counts differ or the fit
    leaves an atom unmapped. ``residual`` is |B source - target B| relative to |target|;
    ``uniqueness`` the ratio of the next-best solution's misfit to the best one's.
    """
    sizes = [len(rows) for rows in sites]
    if any(sizes[permutation[a]] != n for a, n in enumerate(sizes)):
        return None
    start = np.concatenate([[0], np.cumsum([n * n for n in sizes])]).astype(int)
    normal = np.zeros((start[-1], start[-1]), dtype=complex)
    outer = np.einsum("kij,klj->il", source, source.conj())
    inner = np.einsum("kji,kjl->il", target.conj(), target)
    for a, rows in enumerate(sites):
        n = len(rows)
        if not n:
            continue
        here = slice(start[a], start[a + 1])
        image = sites[permutation[a]]
        normal[here, here] += np.kron(np.eye(n), outer[np.ix_(rows, rows)].conj())
        normal[here, here] += np.kron(inner[np.ix_(image, image)], np.eye(n))
        for b, cols in enumerate(sites):
            m = len(cols)
            if not m:
                continue
            there = slice(start[b], start[b + 1])
            moved = target[:, image[:, None], sites[permutation[b]][None, :]]
            cross = np.einsum("kij,kpq->ipjq", moved, source[:, rows[:, None], cols[None, :]].conj()).reshape(
                n * n, m * m
            )
            normal[here, there] -= cross
            normal[there, here] -= cross.conj().T
    values, vectors = eigh(normal, subset_by_index=[0, min(1, len(normal) - 1)])
    blocks, norms = [], []
    for a, n in enumerate(sizes):
        raw = vectors[start[a] : start[a + 1], 0].reshape(n, n)
        norms.append(np.linalg.norm(raw) / np.sqrt(max(n, 1)))
        u, _, vh = np.linalg.svd(raw) if n else (raw, None, raw)
        blocks.append(u @ vh if n else raw)
    present = [norm for norm, n in zip(norms, sizes, strict=True) if n]
    if min(present) < WEAK_BLOCK * float(np.mean(present)):
        return None
    matrix = _dense(blocks, sites, permutation, source.shape[1])
    misfit = np.einsum("ij,kjl->kil", matrix, source) - np.einsum("kij,jl->kil", target, matrix)
    residual = float(np.sqrt(np.sum(np.abs(misfit) ** 2) / max(np.sum(np.abs(target) ** 2), 1e-300)))
    best = max(float(values[0]), 1e-300)
    uniqueness = float(values[1] / best) if len(values) > 1 else float("inf")
    return Fit(blocks, residual, uniqueness, matrix)


def _pairs(matrices: np.ndarray, sites: Sequence[np.ndarray]) -> dict[tuple[int, int], np.ndarray]:
    """The R rows on which each pair of atoms has a hop."""
    found = {}
    for a, rows in enumerate(sites):
        for b, cols in enumerate(sites):
            if len(rows) and len(cols):
                present = np.flatnonzero(
                    np.abs(matrices[:, rows[:, None], cols[None, :]]).reshape(len(matrices), -1).max(axis=1)
                    > 0
                )
                if len(present):
                    found[(a, b)] = present
    return found


def average(
    translations, hopping, operations: Sequence[SpaceOperation], blocks: Sequence[Sequence[np.ndarray]], sites
) -> tuple[np.ndarray, np.ndarray]:
    """The table averaged over ``operations`` (a group), each acting through its blocks.

    The hop of atom a in cell 0 to atom b in cell R goes to ``permutation[a]`` and
    ``permutation[b]`` at R @ W + offsets[b] - offsets[a], carried by B_a ... B_b^+.
    """
    vectors = np.asarray(translations, dtype=np.int64)
    matrices = np.asarray(hopping, dtype=complex)
    pairs = _pairs(matrices, sites)

    def images(operation, a, b, present):
        return vectors[present] @ operation.rotation + operation.offsets[b] - operation.offsets[a]

    union = np.unique(
        np.concatenate([images(op, a, b, present) for op in operations for (a, b), present in pairs.items()]),
        axis=0,
    )
    index = _Index(union)
    out = np.zeros((len(union), *matrices.shape[1:]), dtype=complex)
    for operation, mapping in zip(operations, blocks, strict=True):
        for (a, b), present in pairs.items():
            targets = index(images(operation, a, b, present))
            part = matrices[present[:, None, None], sites[a][None, :, None], sites[b][None, None, :]]
            if operation.antiunitary:
                part = part.conj()
            moved = np.einsum("ij,rjk,lk->ril", mapping[a], part, mapping[b].conj())
            rows, cols = sites[operation.permutation[a]], sites[operation.permutation[b]]
            out[targets[:, None, None], rows[None, :, None], cols[None, None, :]] += moved
    out /= len(operations)
    keep = np.abs(out).reshape(len(out), -1).max(axis=1) > 0
    return union[keep], out[keep]


def largest_group(operations: Sequence[SpaceOperation]) -> list[int]:
    """Indices of a group within ``operations`` (the identity first): all of them if they close.

    Otherwise the operation with the most products outside the set goes, until the rest close.
    """
    members = list(range(len(operations)))
    while True:
        index = {operations[n].key: n for n in members}
        missing = {n: 0 for n in members}
        for a in members:
            for b in members:
                if operations[a].then(operations[b]).key not in index:
                    missing[a] += 1
                    missing[b] += 1
        worst = max((n for n in members if n), key=lambda n: missing[n], default=None)
        if worst is None or not missing[worst]:
            return members
        members.remove(worst)


def multiplication(operations: Sequence[SpaceOperation]) -> np.ndarray:
    """``product[g, h]``: the operation h followed by g, U_g U_h. Raises if the set is no group."""
    index = {op.key: n for n, op in enumerate(operations)}
    product = np.empty((len(operations), len(operations)), dtype=int)
    for g, outer in enumerate(operations):
        for h, inner in enumerate(operations):
            found = index.get(inner.then(outer).key)
            if found is None:
                raise ValueError("the operations do not form a group")
            product[g, h] = found
    return product


def _composition_defects(
    operations, blocks, sites, product
) -> tuple[list[list[list[np.ndarray]]], float] | None:
    """U_gh U_h^-1 U_g^-1 per atom for every g, h, its phase divided out; and the largest |. - 1|.

    In blocks, at atom x with y = π_g^-1(x) and z = π_h^-1(y): B^gh_z (B^h_z)^(*g)+ (B^g_y)+,
    the conjugate taken when g reverses time. None when a product is too far from a phase to
    tell which.
    """
    inverse = [np.argsort(op.permutation) for op in operations]
    size = sum(len(rows) for rows in sites)
    worst = 0.0
    defects: list[list[list[np.ndarray]]] = []
    for g, outer in enumerate(operations):
        row: list[list[np.ndarray]] = []
        for h in range(len(operations)):
            parts = []
            for x, rows in enumerate(sites):
                if not len(rows):
                    parts.append(np.zeros((0, 0), dtype=complex))
                    continue
                y = inverse[g][x]
                z = inverse[h][y]
                inner = blocks[h][z].conj() if outer.antiunitary else blocks[h][z]
                parts.append(blocks[product[g, h]][z] @ inner.conj().T @ blocks[g][y].conj().T)
            trace = sum(np.trace(part) for part in parts)
            if abs(trace) < 0.5 * size:
                return None
            phase = trace / abs(trace)
            parts = [part / phase for part in parts]
            error = np.sqrt(sum(np.sum(np.abs(part - np.eye(len(part))) ** 2) for part in parts) / size)
            worst = max(worst, float(error))
            row.append(parts)
        defects.append(row)
    return defects, worst


def exact_representation(
    operations: Sequence[SpaceOperation], blocks: Sequence[Sequence[np.ndarray]], sites: Sequence[np.ndarray]
) -> tuple[list[list[np.ndarray]], float | None, bool]:
    """The blocks nearest to ``blocks`` that compose as ``operations`` (a group) do, up to a phase.

    Fitted one operation at a time, the blocks compose only as closely as the model keeps its
    symmetry, or hardly at all where nearly degenerate functions leave the fit free; averaging
    over them is then no projection and creeps towards the symmetry instead of reaching it.
    Kazhdan's averaging over the group (Israel J. Math. 43, 315 (1982)) makes blocks that nearly
    compose a representation, converging quadratically; phases are divided out, as only B H B+
    counts. Returns the blocks, how far the given ones were from composing (None: too far to
    tell), and whether they now compose; where not, the given blocks come back unchanged.
    """
    product = multiplication(operations)
    given = [list(map(np.asarray, mapping)) for mapping in blocks]
    measured = _composition_defects(operations, given, sites, product)
    if measured is None:
        return given, None, False
    defects, first = measured
    current, worst = given, first
    for _ in range(REPAIR_STEPS):
        if worst <= COMPOSED:
            return current, first, True
        repaired = []
        for g, operation in enumerate(operations):
            turns = []
            for x, rows in enumerate(sites):
                if not len(rows):
                    turns.append(np.zeros((0, 0), dtype=complex))
                    continue
                mean = sum(defects[g][h][x] for h in range(len(operations))) / len(operations)
                u, _, vh = np.linalg.svd(mean)
                turns.append(u @ vh)
            repaired.append(
                [
                    turns[operation.permutation[a]] @ block if len(block) else block
                    for a, block in enumerate(current[g])
                ]
            )
        measured = _composition_defects(operations, repaired, sites, product)
        if measured is None:
            return given, first, False
        current = repaired
        defects, worst = measured
    if worst > COMPOSED:
        return given, first, False
    return current, first, True


def symmetric_positions(
    positions, sites: Sequence[np.ndarray], operations: Sequence[SpaceOperation]
) -> np.ndarray:
    """The functions' fractional positions averaged over ``operations`` (a group), atom by atom.

    Each operation's image of the atom that lands on an atom is one estimate of it; their mean
    keeps the group exactly. Every function of an atom sits at the atom.
    """
    given = np.asarray(positions, float)
    out = given.copy()
    for b, rows in enumerate(sites):
        if not len(rows):
            continue
        estimates = []
        for operation in operations:
            a = int(np.flatnonzero(operation.permutation == b)[0])
            estimates.append(
                given[sites[a][0]] @ operation.rotation + operation.translation - operation.offsets[a]
            )
        out[rows] = np.mean(estimates, axis=0)
    return out


@dataclass
class Symmetrization:
    """What :func:`symmetrize` kept, judged and changed, and the positions it used."""

    translations: np.ndarray
    hopping: np.ndarray
    operations: list[SpaceOperation]
    report: dict[str, Any]
    positions: np.ndarray


def _unfold(stack, points, divisions, positions) -> np.ndarray:
    """H at integer mesh ``points`` from H at their copies in the first cell: a reciprocal vector G
    turns H(k + G) into L* H(k) L, L = diag exp(2 pi i G.x), once the phases carry the positions.
    """
    turns = np.floor_divide(np.asarray(points), np.asarray(divisions))
    local = np.exp(2j * np.pi * (turns @ np.asarray(positions, float).T))
    return stack * local.conj()[:, :, None] * local[:, None, :]


def _group_blocks(operations, base, vectors, matrices, at, sites):
    """Each operation's blocks fitted to the current table, the identity's exact, made a
    representation where they nearly are one; the worst misfit, then as exact_representation."""
    own = at(base, vectors, matrices)
    blocks: list[list[np.ndarray]] = []
    worst = 0.0
    for operation in operations:
        if operation.is_identity:
            blocks.append([np.eye(len(rows), dtype=complex) for rows in sites])
            continue
        there = np.round(base @ np.linalg.inv(operation.k_action())).astype(int)
        source = at(there, vectors, matrices)
        fit = fit_blocks(
            source.conj() if operation.antiunitary else source, own, sites, operation.permutation
        )
        if fit is None:
            raise ValueError("an operation of the group stopped mapping the model while it was averaged")
        blocks.append(fit.blocks)
        worst = max(worst, fit.residual)
    blocks, defect, exact = exact_representation(operations, blocks, sites)
    return blocks, worst, defect, exact


@dataclass
class _Judged:
    """The group the run's levels keep, the report so far, and what averaging reuses."""

    operations: list[SpaceOperation]
    report: dict[str, Any]
    base: np.ndarray
    own_levels: np.ndarray
    here: np.ndarray


def _judged_operations(
    translations, hopping, positions, sites, candidates, mesh, levels, judge, tolerance, sample, seed
) -> _Judged:
    divisions = np.asarray(mesh, dtype=int)
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in divisions], indexing="ij"), axis=-1).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    base = grid if len(grid) <= sample else grid[np.sort(rng.permutation(len(grid))[:sample])]
    trials = [op for unitary in candidates for op in (unitary, unitary.with_time_reversal())]
    preimages = []
    for operation in trials:
        moved = base @ np.linalg.inv(operation.k_action())
        preimages.append(
            None if np.abs(moved - np.round(moved)).max() > 1e-6 else np.round(moved).astype(int)
        )
    report: dict[str, Any] = {
        "candidates": len(trials),
        "rejected": {"mesh": 0, "levels": 0, "fit": 0, "average": 0},
    }

    stacks = [p for p in preimages if p is not None]
    pool = np.unique(np.mod(np.concatenate([base, *stacks]), divisions), axis=0)
    lookup = {tuple(row): n for n, row in enumerate(pool.tolist())}
    table = bloch(translations, hopping, positions, pool / divisions)
    own_levels = levels(table)

    def rows(points):
        return np.array([lookup[tuple(row)] for row in np.mod(points, divisions).tolist()])

    here = rows(base)
    kept: list[SpaceOperation] = []
    judged: list[dict[str, Any]] = []
    for operation, preimage in zip(trials, preimages, strict=True):
        if preimage is None:
            report["rejected"]["mesh"] += 1
            continue
        there = rows(preimage)
        if judge(own_levels[there], own_levels[here]) > tolerance:
            report["rejected"]["levels"] += 1
            continue
        source = _unfold(table[there], preimage, divisions, positions)
        source = source.conj() if operation.antiunitary else source
        fit = fit_blocks(source, table[here], sites, operation.permutation)
        if fit is None:
            report["rejected"]["fit"] += 1
            continue
        averaged = 0.5 * (table[here] + fit.matrix @ source @ fit.matrix.conj().T)
        shift = judge(levels(averaged), own_levels[here])
        if shift > tolerance:
            report["rejected"]["average"] += 1
            continue
        kept.append(operation)
        judged.append(
            dict(
                operation.describe(),
                fit_residual=fit.residual,
                uniqueness=fit.uniqueness,
                level_shift_meV=shift,
            )
        )
    if not kept or not kept[0].is_identity:
        raise ValueError("the identity failed its own test: the levels or the sites are inconsistent")
    chosen = largest_group(kept)
    report["operations"] = [judged[n] for n in chosen]
    report["kept_outside_group"] = len(kept) - len(chosen)
    return _Judged([kept[n] for n in chosen], report, base, own_levels, here)


def magnetic_operations(
    translations,
    hopping,
    positions,
    sites: Sequence[np.ndarray],
    candidates: Sequence[SpaceOperation],
    mesh: Sequence[int],
    levels: Callable[[np.ndarray], np.ndarray],
    judge: Callable[[np.ndarray, np.ndarray], float],
    tolerance: float,
    *,
    sample: int = 48,
    seed: int = 20261222,
) -> tuple[list[SpaceOperation], dict[str, Any]]:
    """The group :func:`symmetrize` averages over, and its report, without averaging.

    The operations, unitary or antiunitary, that the run's own levels keep (the arguments as
    :func:`symmetrize`'s): the magnetic group the model's response tensors obey.
    """
    judged = _judged_operations(
        translations, hopping, positions, sites, candidates, mesh, levels, judge, tolerance, sample, seed
    )
    return judged.operations, judged.report


def symmetrize(
    translations,
    hopping,
    positions,
    sites: Sequence[np.ndarray],
    candidates: Sequence[SpaceOperation],
    mesh: Sequence[int],
    levels: Callable[[np.ndarray], np.ndarray],
    judge: Callable[[np.ndarray, np.ndarray], float],
    tolerance: float,
    *,
    sample: int = 48,
    seed: int = 20261222,
) -> Symmetrization:
    """The table averaged over the operations the run's own levels keep.

    ``positions`` are the functions' fractional positions, every function at its atom, and
    ``sites`` the functions of each atom. ``levels`` returns sorted levels (NK, NB) of a
    stack of H(k); ``judge(moved, own)`` how far two such sets lie apart (meV), compared with
    ``tolerance``. ``candidates`` are unitary operations of the crystal, the identity first;
    each is also tried with time reversal. The test points are up to ``sample`` k-points of the
    Γ-centred ``mesh``, the run's own.
    """
    judged = _judged_operations(
        translations, hopping, positions, sites, candidates, mesh, levels, judge, tolerance, sample, seed
    )
    operations, report = judged.operations, judged.report
    base, own_levels, here = judged.base, judged.own_levels, judged.here
    divisions = np.asarray(mesh, dtype=int)

    def at(points, vectors, matrices):
        # Reads ``positions`` when called: after the group average below, the averaged ones.
        needed, where = np.unique(np.mod(points, divisions), axis=0, return_inverse=True)
        stack = bloch(vectors, matrices, positions, needed / divisions)[where.reshape(-1)]
        return _unfold(stack, points, divisions, positions)

    vectors, matrices = np.asarray(translations, dtype=np.int64), np.asarray(hopping, dtype=complex)
    if len(operations) == 1:
        report.update(
            rounds=0, uncorrected_rounds=0, residual=0.0, representation_defect=0.0, mesh_shift_meV=0.0
        )
        return Symmetrization(vectors, matrices, operations, report, np.asarray(positions, float))
    # Positions read from a file keep its rounding, which breaks the group the hops keep and
    # leaves a floor of that size in every fit: the fits use them averaged over the group.
    positions = symmetric_positions(positions, sites, operations)
    rounds = uncorrected = 0
    while True:
        blocks, residual, defect, exact = _group_blocks(operations, base, vectors, matrices, at, sites)
        if not rounds:
            report["representation_defect"] = defect
        if residual <= CONVERGED or rounds == MAX_ROUNDS:
            break
        # Blocks too far from a representation still bring the table closer to the symmetry.
        uncorrected += not exact
        vectors, matrices = average(vectors, matrices, operations, blocks, sites)
        rounds += 1
    report.update(rounds=rounds, uncorrected_rounds=uncorrected, residual=float(residual))
    report["mesh_shift_meV"] = judge(levels(at(base, vectors, matrices)), own_levels[here])
    return Symmetrization(vectors, matrices, operations, report, positions)
