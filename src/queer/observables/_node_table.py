"""The parallel evaluation of a model's table for the node search.

:class:`NodeTable` answers the questions the search asks (the bands on a mesh, the gap
at scattered points, the pair's two-band model, the flux through a surface) in this
process or over a pool of worker processes:

- every worker holds its own copy of the packed table, as the ranks of WannierTools and
  postw90 do, so it reads its own memory domain;
- a batch of points is summed by the elements of a large table, not by the points: each
  worker sums its range of elements for the whole batch into memory all of them share,
  then diagonalises its range of the points. The batch costs one pass over the table,
  whatever the number of workers. A table that fits in a core's cache has no pass to
  save, so there each worker sums its own points;
- a mesh is cut into blocks of lines, each summed axis by axis
  (:func:`~queer.physics.packed.tensor_bands`), and its bands are kept: the band pairs
  of one search share every mesh;
- the states and the link determinants of a charge surface are spread over the workers,
  as WannierTools spreads the loops of its sphere. All occupied bands stay in.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..execution import ExecutionOptions
from ..physics import nodes as kernels
from ..physics import packed
from ._sampling import kmesh

# Below this much arithmetic (complex products) a batch runs in the caller.
INLINE_WORK = 2e7
# A task smaller than this costs more to hand out than to run.
TASK_WORK = 4e6
# The shared working arrays: matrices of one round, states of one surface tile.
MATRIX_BYTES = 512 * 1024**2
STATE_BYTES = 512 * 1024**2
MESH_CACHE_BYTES = 1024**3
# A table up to this size stays in a core's cache: cut its batches by points, in one round of tasks.
CACHED_TABLE_BYTES = 16 * 1024**2
SHARED_MEMORY = "/dev/shm"
# Bands on each side of the pair's middle that a scan returns.
SCAN_WINDOW = 2


class _Store:
    """A packed table with its working arrays: files every worker maps, or ``private`` to this process."""

    def __init__(
        self,
        table: packed.PackedTable,
        folder: str | None = None,
        private: tuple[str, ...] = ("matrices", "states"),
    ):
        self.table = table
        self.folder = folder
        self.private = private
        self._arrays: dict[str, np.ndarray] = {}

    def view(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        if name not in self.private:
            assert self.folder is not None
            # Mapped per task: a lasting map would count as the worker's own growing memory.
            return np.memmap(Path(self.folder) / name, complex, "r+", shape=shape)
        held = self._arrays.get(name)
        if held is None or held.shape != shape:
            held = self._arrays[name] = np.empty(shape, complex)
        return held


def _assemble(store: _Store, points, derivatives: bool, start: int, stop: int) -> None:
    weights = packed.operator_weights(store.table, points, derivatives)
    out = store.view("matrices", (len(weights), store.table.rows.shape[1]))
    packed.assemble(store.table, weights, start, stop, out)


def _own_points(store: _Store, function: Callable, points, derivatives: bool, *extra):
    """Sum and solve ``points`` in one task, the matrices kept to this process."""
    own = _Store(store.table, store.folder, (*store.private, "matrices"))
    _assemble(own, points, derivatives, 0, store.table.rows.shape[1])
    return function(own, len(points), 0, len(points), *extra)


def _energies(store: _Store, count: int, first: int, last: int, low: int, high: int) -> np.ndarray:
    matrices = store.view("matrices", (count, store.table.rows.shape[1]))
    return packed.band_energies(matrices[first:last], store.table.n_bands)[:, low:high]


def _pairs(store: _Store, count: int, first: int, last: int, lower: int) -> tuple[np.ndarray, np.ndarray]:
    size = store.table.rows.shape[1]
    matrices = store.view("matrices", (4 * count, size)).reshape(count, 4, size)[first:last]
    energies, states = packed.pair_states(matrices[:, 0], store.table.n_bands, lower)
    projected = [packed.project_pair(m[1:], s) for m, s in zip(matrices, states, strict=True)]
    return energies, np.asarray(projected)


def _states(store: _Store, count: int, first: int, last: int, occupied: int, offset: int, total: int):
    """Solve points ``first``..``last`` of the round and keep their occupied states; the smallest gap above."""
    n_bands = store.table.n_bands
    matrices = store.view("matrices", (count, store.table.rows.shape[1]))
    values, vectors = np.linalg.eigh(packed.unpack(matrices[first:last], n_bands), UPLO="L")
    states = store.view("states", (total, n_bands, occupied))
    states[offset + first : offset + last] = vectors[:, :, :occupied]
    return float((values[:, occupied] - values[:, occupied - 1]).min())


def _links(store: _Store, total: int, occupied: int, edges) -> tuple[np.ndarray, float]:
    return kernels.edge_links(store.view("states", (total, store.table.n_bands, occupied)), edges)


def _mesh(store: _Store, coordinates, low: int, high: int) -> np.ndarray:
    return packed.tensor_bands(store.table, coordinates, low, high)


_worker_store: _Store | None = None
_worker_limits: Any = None


def _start_worker(folder: str, shape: tuple[int, int], fields: tuple, private: bool, threads: int) -> None:
    """Open the shared table in a worker, as its own copy when the memory plan holds one per worker."""
    global _worker_store, _worker_limits
    import scipy.linalg  # noqa: F401  (its BLAS must be loaded before the thread limit)
    from threadpoolctl import threadpool_limits

    _worker_limits = threadpool_limits(limits=threads)
    rows = np.memmap(Path(folder) / "table", complex, "r", shape=shape)
    translations, vectors, n_bands, axes = fields
    table = packed.PackedTable(
        translations, vectors, np.array(rows) if private else np.asarray(rows), n_bands, axes
    )
    _worker_store = _Store(table, folder, ())


def _in_worker(function: Callable, *arguments):
    assert _worker_store is not None
    return function(_worker_store, *arguments)


def _shared_folder(needed: int) -> str:
    """A new folder for the shared arrays: in shared memory when it has the room, else the temp directory."""
    chosen = os.environ.get("JOBLIB_TEMP_FOLDER")
    if chosen is None and os.path.isdir(SHARED_MEMORY) and os.access(SHARED_MEMORY, os.W_OK):
        if shutil.disk_usage(SHARED_MEMORY).free > 1.2 * needed:
            chosen = SHARED_MEMORY
    return tempfile.mkdtemp(prefix="queer-nodes-", dir=chosen)


def _ranges(count: int, work: float, workers: int) -> list[tuple[int, int]]:
    """``count`` items of ``work`` in all, cut into at most one even range per worker."""
    parts = max(1, min(workers, count, math.ceil(work / TASK_WORK)))
    edges = np.linspace(0, count, parts + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


class NodeTable:
    """The model's table and the bounded parallel evaluation of its bands near a pair.

    A context manager: leaving it stops the workers and removes the shared files. One
    table serves every band pair of a search; :meth:`cover` names the pairs ahead, so
    the meshes keep the bands all of them need.
    """

    def __init__(self, model, execution: ExecutionOptions | None = None):
        for name in ("translations", "hopping_matrices", "lattice", "g_vec"):
            if getattr(model, name, None) is None:
                raise ValueError(f"weyl_points needs a tight-binding table with {name}")
        self.lattice = np.asarray(model.lattice, float)
        self.reciprocal = np.asarray(model.g_vec, float)
        self.inverse = np.linalg.inv(self.reciprocal)
        self.fermi = float(model.fermi_energy)
        self.options = (execution or getattr(model, "execution", None) or ExecutionOptions()).resolved()
        hopping = np.asarray(model.hopping_matrices)
        self.nbnd = int(hopping.shape[1])
        # The packed table is Hermitian by construction: refuse here one that was not.
        probe = np.random.default_rng(20261219).random((4, 3))
        kernels.bloch_hamiltonians(np.asarray(model.translations), hopping, probe)
        finest_first = np.argsort(-np.linalg.norm(self.reciprocal, axis=1), kind="stable")
        self.packed = packed.pack(model.translations, hopping, self.lattice, finest_first.tolist())
        self.spent: dict[str, list[float]] = {}
        self._span: tuple[int, int] | None = None
        self._meshes: dict[tuple, tuple[int, int, np.ndarray]] = {}
        self._local = _Store(self.packed)
        self._executor: Any = None
        self._folder: str | None = None
        self._sizes: dict[str, int] = {}
        self._limits: Any = None

    # ---------------------------------------------------------------- the pool

    def __enter__(self) -> NodeTable:
        from threadpoolctl import threadpool_limits

        self._limits = threadpool_limits(limits=self.options.native_threads)
        return self

    def __exit__(self, *_error) -> None:
        self.close()

    def close(self) -> None:
        """Stop the workers and remove the shared files."""
        if self._limits is not None:
            self._limits.restore_original_limits()
            self._limits = None
        if self._executor is not None:
            self._executor.shutdown(wait=True, kill_workers=True)
            self._executor = None
        if self._folder is not None:
            from joblib.externals.loky.backend import resource_tracker

            shutil.rmtree(self._folder, ignore_errors=True)
            resource_tracker.unregister(self._folder, "folder")
            self._folder = None

    def _limit(self, name: str) -> int:
        """Bytes of one shared working array: an eighth of a stated memory budget at most."""
        wanted = MATRIX_BYTES if name == "matrices" else STATE_BYTES
        if self.options.memory_mb is None:
            return wanted
        return int(min(wanted, self.options.memory_mb * 1024**2 / 8))

    def _open(self) -> None:
        # joblib's Parallel polls for results every 10 ms; the executor under it does not.
        from joblib.externals.loky import ProcessPoolExecutor
        from joblib.externals.loky.backend import resource_tracker

        rows = self.packed.rows
        folder = _shared_folder(rows.nbytes + self._limit("matrices") + self._limit("states"))
        self._folder = folder
        # The tracker removes the folder when this process is killed before it can.
        resource_tracker.register(folder, "folder")
        shared = np.memmap(Path(folder) / "table", complex, "w+", shape=rows.shape)
        shared[:] = rows
        shared.flush()
        budget = self.options.memory_mb
        private = budget is None or self.options.workers * rows.nbytes <= 0.25 * budget * 1024**2
        fields = (self.packed.translations, self.packed.vectors, self.packed.n_bands, self.packed.axes)
        threads = self.options.native_threads
        names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
        self._executor = ProcessPoolExecutor(
            max_workers=self.options.workers,
            initializer=_start_worker,
            initargs=(folder, rows.shape, fields, private, threads),
            env={name: str(threads) for name in names},
        )

    def _room(self, name: str, shape: tuple[int, ...]) -> None:
        """Let the shared file ``name`` hold ``shape`` complex numbers."""
        needed = 16 * math.prod(shape)
        if self._folder is not None and needed > self._sizes.get(name, 0):
            with open(Path(self._folder) / name, "ab") as stream:
                stream.truncate(needed)
            self._sizes[name] = needed

    def _pooled(self, work: float) -> bool:
        if self.options.workers == 1 or work <= INLINE_WORK:
            return False
        if self._executor is None:
            self._open()
        return True

    def _run(self, pooled: bool, function: Callable, tasks: Sequence[tuple]) -> list:
        if not pooled:
            return [function(self._local, *task) for task in tasks]
        futures = [self._executor.submit(_in_worker, function, *task) for task in tasks]
        return [future.result() for future in futures]

    def _count(self, kind: str, points: int, started: float) -> None:
        entry = self.spent.setdefault(kind, [0, 0, 0.0])
        entry[0] += 1
        entry[1] += points
        entry[2] += time.perf_counter() - started

    def take_spent(self) -> str:
        """What each kind of evaluation has cost since the last call, as one line."""
        parts = [
            f"{kind} {seconds:.1f} s ({int(calls)} calls, {int(points)} k)"
            for kind, (calls, points, seconds) in self.spent.items()
        ]
        self.spent = {}
        return ", ".join(parts)

    # ------------------------------------------------------- scattered points

    def _solve(self, points: np.ndarray, derivatives: bool, pooled: bool, function: Callable, *extra) -> list:
        """``function`` over the points, after the sums of each round of them."""
        size = self.packed.rows.shape[1]
        orders = 4 if derivatives else 1
        round_size = max(1, self._limit("matrices") // (16 * size * orders))
        workers = self.options.workers if pooled else 1

        def more(start: int) -> list:
            return [value(start) if callable(value) else value for value in extra]

        if pooled and self.packed.rows.nbytes <= CACHED_TABLE_BYTES:
            cuts = _ranges(len(points), self._work(len(points), orders), workers)
            small = max(1, round_size // workers)
            cuts = [(c, min(c + small, b)) for a, b in cuts for c in range(a, b, small)]
            tasks = [(function, points[a:b], derivatives, *more(a)) for a, b in cuts]
            return self._run(pooled, _own_points, tasks)
        out = []
        for offset in range(0, len(points), round_size):
            part = points[offset : offset + round_size]
            count = len(part)
            if pooled:
                self._room("matrices", (count * orders, size))
            sums = float(count * orders * len(self.packed.rows) * size)
            cuts = _ranges(size, sums, workers)
            self._run(pooled, _assemble, [(part, derivatives, a, b) for a, b in cuts])
            cuts = _ranges(count, count * self.nbnd**3, workers)
            out += self._run(pooled, function, [(count, a, b, *more(offset)) for a, b in cuts])
        return out

    def _work(self, count: int, orders: int) -> float:
        return float(count) * (self.nbnd**3 + orders * self.packed.rows.size)

    def scan(self, points: np.ndarray, lower: int, window: int = SCAN_WINDOW):
        """Gap E_(lower+1) - E_lower and its midpoint at ``points``, with the bands around it.

        Returns ``(gap, mid, bands, below_max, above_min)``: ``bands`` (Nk, w) holds
        the bands lo..hi-1 around the pair (``window_bands``), ``below_max`` the
        highest energy of band lo-1 and ``above_min`` the lowest of band hi (+-inf
        when absent): the charge-neutral level is counted from ``bands`` only while
        it lies between the two.
        """
        started = time.perf_counter()
        points = np.asarray(points, float).reshape(-1, 3)
        if not len(points):
            empty = np.empty(0)
            return empty, empty, np.empty((0, 2 * window)), -np.inf, np.inf
        low, high = self._margins(lower, window)
        pooled = self._pooled(self._work(len(points), 1))
        energies = np.concatenate(self._solve(points, False, pooled, _energies, low, high))
        self._count("points", len(points), started)
        return self._around(energies, low, lower, window)

    def _margins(self, lower: int, window: int) -> tuple[int, int]:
        """The scan window's bands with one more on each side."""
        lo, hi = kernels.window_bands(self.nbnd, lower, window)
        return max(0, lo - 1), min(self.nbnd, hi + 1)

    def _around(self, energies: np.ndarray, low: int, lower: int, window: int):
        """The pair's quantities from ``energies`` (Nk,w), whose first band is ``low``."""
        lo, hi = kernels.window_bands(self.nbnd, lower, window)
        below = float(energies[:, lo - 1 - low].max()) if lo > 0 else -np.inf
        above = float(energies[:, hi - low].min()) if hi < self.nbnd else np.inf
        first, second = energies[:, lower - low], energies[:, lower + 1 - low]
        return second - first, 0.5 * (second + first), energies[:, lo - low : hi - low], below, above

    def linearize(self, points: np.ndarray, lower: int) -> kernels.Linearization:
        """The pair's two-band model at fractional ``points``."""
        started = time.perf_counter()
        points = np.asarray(points, float).reshape(-1, 3)
        pooled = self._pooled(self._work(len(points), 4))
        parts = self._solve(points, True, pooled, _pairs, lower)
        self._count("pair models", len(points), started)
        return kernels.linearize(
            np.concatenate([energies for energies, _ in parts]), np.concatenate([p for _, p in parts])
        )

    # ------------------------------------------------------------------ meshes

    def cover(self, lowest: int, highest: int) -> None:
        """Keep on every mesh the bands that the pairs ``lowest``..``highest`` need."""
        self._span = (self._margins(lowest, SCAN_WINDOW)[0], self._margins(highest, SCAN_WINDOW)[1])

    def mesh_bands(self, divisions: Sequence[int], offset: np.ndarray, low: int, high: int) -> np.ndarray:
        """Bands ``low``..``high`` - 1 on a mesh shifted by ``offset`` steps, (Nk, high - low)."""
        key = (*map(int, divisions), *map(float, offset))
        held = self._meshes.get(key)
        if held is None or low < held[0] or high > held[1]:
            started = time.perf_counter()
            span = self._span or (low, high)
            first, last = min(low, span[0]), max(high, span[1])
            axes = [(np.arange(int(n)) + float(o)) / int(n) for n, o in zip(divisions, offset, strict=True)]
            energies = self._product([axes], first, last)[0].reshape(-1, last - first)
            held = (first, last, energies)
            kept = sum(entry[2].nbytes for entry in self._meshes.values())
            if kept + energies.nbytes <= MESH_CACHE_BYTES:
                self._meshes[key] = held
            self._count("meshes", len(energies), started)
        return held[2][:, low - held[0] : high - held[0]]

    def mesh(self, divisions: Sequence[int], offset: np.ndarray, lower: int) -> dict[str, Any]:
        """The scan of the pair on a whole mesh: its points, gap grid and neighbouring bands."""
        low, high = self._margins(lower, SCAN_WINDOW)
        energies = self.mesh_bands(divisions, offset, low, high)
        gap, mid, bands, below, above = self._around(energies, low, lower, SCAN_WINDOW)
        return {
            "points": kmesh(divisions) + np.asarray(offset, float) / np.asarray(divisions, float),
            "gap": gap.reshape(tuple(divisions)),
            "mid": mid,
            "bands": bands,
            "below": below,
            "above": above,
        }

    def submesh_gaps(self, centres: np.ndarray, offsets: Sequence[np.ndarray], lower: int) -> np.ndarray:
        """The pair's gap on the product of three ``offsets`` around every centre, (C,N0,N1,N2)."""
        started = time.perf_counter()
        grids = [[centre[a] + offsets[a] for a in range(3)] for centre in centres]
        energies = np.asarray(self._product(grids, lower, lower + 2))
        self._count("sub-meshes", int(np.prod(energies.shape[:-1])), started)
        return energies[..., 1] - energies[..., 0]

    def _product(self, grids: Sequence[Sequence[np.ndarray]], low: int, high: int) -> list[np.ndarray]:
        """Bands on one product mesh per entry of ``grids``, cut into blocks of mesh lines."""
        _, middle, outer = self.packed.axes
        shapes = [tuple(len(axis) for axis in grid) for grid in grids]
        work = float(sum(math.prod(shape) for shape in shapes)) * self.nbnd**3
        pooled = self._pooled(work)
        workers = min(float(self.options.workers), work / TASK_WORK) if pooled else 1.0
        planes = sum(shape[outer] for shape in shapes)
        out = [np.empty((*shape, high - low)) for shape in shapes]
        tasks, places = [], []
        for number, (grid, shape) in enumerate(zip(grids, shapes, strict=True)):
            # Each value on the outer axis is one pass over the table: cut there freely (the last
            # tasks then end together), and cut a plane's lines only to keep every worker busy.
            cuts = max(1, min(shape[outer], math.ceil(3.0 * workers * shape[outer] / planes)))
            lines = max(1, min(shape[middle], math.ceil(workers / planes)))
            if not pooled:
                cuts = lines = 1
            for far in np.array_split(np.arange(shape[outer]), cuts):
                for near in np.array_split(np.arange(shape[middle]), lines):
                    place = [slice(None)] * 3
                    place[outer] = slice(far[0], far[-1] + 1)
                    place[middle] = slice(near[0], near[-1] + 1)
                    coordinates = [axis[cut] for axis, cut in zip(grid, place, strict=True)]
                    tasks.append((coordinates, low, high))
                    places.append((number, tuple(place)))
        for (number, where), part in zip(places, self._run(pooled, _mesh, tasks), strict=True):
            out[number][where] = part
        return out

    # ---------------------------------------------------------------- surfaces

    def surface_flux(
        self, points: np.ndarray, plaquettes: np.ndarray, occupied: int, floor: float
    ) -> tuple[tuple[float, float] | None, float]:
        """The flux of bands 1..``occupied`` through a closed surface, and the smallest gap above them.

        ``((flux / 2 pi, largest plaquette flux), gap)``; the flux is None when the gap
        is not above ``floor`` and NaN where a link is undefined. A plaquette's flux does
        not depend on the states' phases, so a surface whose states do not fit in memory
        is summed tile by tile.
        """
        started = time.perf_counter()
        pooled = self._pooled(self._work(len(points), 1))
        total, largest, gap = 0.0, 0.0, math.inf
        for tile in self._tiles(plaquettes, 16 * self.nbnd * occupied):
            used, local = np.unique(tile, return_inverse=True)
            count = len(used)
            if pooled:
                self._room("states", (count, self.nbnd, occupied))
            gaps = self._solve(points[used], False, pooled, _states, occupied, lambda offset: offset, count)
            gap = min(gap, *gaps)
            if gap <= floor:
                break
            edges, sides, orientation = kernels.surface_edges(local.reshape(tile.shape))
            cuts = _ranges(
                len(edges), float(len(edges)) * self.nbnd * occupied**2, self.options.workers if pooled else 1
            )
            parts = self._run(pooled, _links, [(count, occupied, edges[a:b]) for a, b in cuts])
            if min(smallest for _, smallest in parts) < kernels.LINK_FLOOR:
                total, largest = math.nan, math.inf
                continue
            value, highest = kernels.surface_flux(np.concatenate([p[0] for p in parts]), sides, orientation)
            total, largest = total + value, max(largest, highest)
        self._count("surfaces", len(points), started)
        return (None if gap <= floor else (total, largest)), gap

    def _tiles(self, plaquettes: np.ndarray, point_bytes: int) -> list[np.ndarray]:
        """The plaquettes in runs whose vertices' states fit in one shared array."""
        room = max(4, self._limit("states") // point_bytes)
        count = 1
        while True:
            tiles = np.array_split(plaquettes, count)
            worst = max(len(np.unique(tile)) for tile in tiles)
            if worst <= room or count >= len(plaquettes):
                return tiles
            count = min(len(plaquettes), max(count + 1, math.ceil(count * worst / room)))

    # ------------------------------------------------------------- coordinates

    def cartesian(self, fractional: np.ndarray) -> np.ndarray:
        return np.asarray(fractional, float) @ self.reciprocal

    def fractional(self, cartesian: np.ndarray) -> np.ndarray:
        return np.asarray(cartesian, float) @ self.inverse
