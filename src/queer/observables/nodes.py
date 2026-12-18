"""Weyl points of a tight-binding model: where the occupied manifold's top band touches the next.

:func:`weyl_points` finds the nodes of the band pair (N, N+1), N the occupied
band count, and gives each its energy, chirality and type. Every threshold
comes from the model's own data:

1. **Scan.** The gap Delta(k) = E_(N+1) - E_N on a Gamma-origin mesh of
   ``mesh_spacing`` (Angstrom^-1); its periodic local minima are the seeds. A
   minimum whose value a cone vertex inside its cell could explain (Delta <=
   2 x the steepest rise to a neighbour x the half cell diagonal) also seeds a
   ``refine_factor``-times finer sub-mesh around it, so two nodes in one cell
   are both seeded. With ``offset_pass`` the scan repeats on the half-step
   shifted mesh; a node only it finds marks the search incomplete.
2. **Refinement.** A Gauss-Newton step of the pair's two-band model
   h(k + q) = (E + t.q) 1 + (d0 + J q).sigma solves J q = -d0 inside a trust
   region, accepted only when the gap shrinks; it converges quadratically at
   a linear node (Delta^2 is smooth there, Gosalbez-Martinez, Souza and
   Vanderbilt, PRB 92, 085138 (2015)). Stalled seeds fall back to a compass
   search on Delta^2. A node is a point with Delta <= ``gap_tol``.
3. **Symmetry.** Candidate operations are the lattice's point group; one is
   kept only when the spectrum near the pair is invariant at 64 random k
   within ``sym_tol`` and within a tenth of the pair's median splitting there
   (an operation that moves the bands by more than the pair is split says
   nothing about where the pair touches), so magnetism or a symmetry-breaking
   Wannier fit drops operations by itself. A dropped operation broken by less than the
   pair's median splitting is listed in ``near_operations``: a fit that breaks a true
   symmetry looks like that, and the pair's nodes can move under it. Images of every node
   seed the search again (orbit
   completion) and group the nodes into orbits. Chiralities of images are
   computed, never inferred: a k-map does not say whether an operation is
   unitary or antiunitary.
4. **Chirality.** The Berry flux of the occupied manifold (bands 1..N, or the
   block of top occupied bands isolated on the surface when the full set does
   not fit in memory) through a cube around the node, from Fukui-Hatsugai-
   Suzuki link variables: an integer by construction. The surface is the cube
   in the node's own metric, q = r V diag(s_min / s) V^T v for J = U S V^T, so
   a cone opens the same gap 2 r s_min on every face however anisotropic it
   is; r is at most 0.4 x the distance to the nearest other node. Face meshes
   double until two levels agree with every plaquette flux below pi/3, and the
   surface of half the size must give the same integer. The surface halves
   while the gap on it is below a quarter of the cone's, the flux does not
   converge or the half-size copy disagrees (Z2Pack and WloopPHI: relative
   criteria, and the smaller surface is the easier one). Nodes nearest the
   energy of interest go first. Where no flux is had (not converged, or the
   time budget ended) a full-rank crossing of two isolated bands takes its
   charge sign det J from the local model, marked ``local_model``.
   Convention: H = +k.sigma has +1.
5. **Classes.** ``weyl`` (|chi| = 1), ``higher_order`` (|chi| >= 2),
   ``zero_charge`` (chi = 0, e.g. a fourfold Dirac point), ``nodal_line``
   (Newton started off the node along J's null direction lands elsewhere on
   the touching set) and ``unresolved``. Type II when |J^-T t| > 1.
6. **Status.** ``complete`` needs the chiralities to sum to zero (Nielsen-
   Ninomiya; over the whole zone only, so not asked of an ``energy_window``
   search), every symmetry image to hold a node, the last mesh pass to find
   nothing new (the half-step offset pass, then meshes of half the spacing
   while a pass still adds nodes, up to ``mesh_refinements``), no cone-like seed dropped, every chirality from a flux and no
   stage skipped. A mesh search cannot prove absence: ``exhaustive`` is always
   false. Once touching points are known a spent time budget skips the
   remaining stages instead of discarding the points.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..execution import ExecutionOptions, execution_session
from ..physics import nodes as kernels
from ._sampling import kmesh
from .result import ObservableResult

CLASSES = ("weyl", "higher_order", "zero_charge", "nodal_line", "unresolved")
FLUX_LEVELS = (6, 12, 24, 48)
SCAN_WINDOW = 2
ORIGINS = ("primary", "offset", "symmetry", "refined")
SYMMETRY_SAMPLES = 64
NEWTON_ITERATIONS = 80
K_TOLERANCE = 1e-9
DEDUPE_INV_A = 1e-6
FALLBACK_SEEDS = 64
STATE_BYTES_LIMIT = 512 * 1024**2
# A batch below this many (k-points x bands^3) is diagonalised in the caller: a pool costs more.
INLINE_WORK = 1e8
SOURCES = ("none", "flux", "local_model")
SHRINKS = 8
# The surface gap a linear cone would show, and the share of it that must be there.
SURFACE_GAP_SHARE = 0.25
# A symmetry must hold to this share of the pair's typical splitting to carry its nodes.
SYMMETRY_GAP_SHARE = 0.1
# Avoided minima closer than this share of a mesh step are one minimum.
FEATURE_SHARE = 0.05
# The line test starts this share of a coarse mesh step off the point.
LINE_STEP_SHARE = 0.25
LINE_ITERATIONS = 30
# Softest over stiffest velocity above which a cone still shapes its own surface.
SOFT_SHARE = 1e-6
COMPASS_ITERATIONS = 200
COMPASS_STEP_MIN = 1e-8
SUBMESH_POINT_LIMIT = 4_000_000


class _Table:
    """The model's table and the bounded parallel evaluation of its band pair."""

    def __init__(self, model, execution: ExecutionOptions | None):
        for name in ("translations", "hopping_matrices", "lattice", "g_vec"):
            if getattr(model, name, None) is None:
                raise ValueError(f"weyl_points needs a tight-binding table with {name}")
        self.translations = np.asarray(model.translations)
        self.hopping = np.asarray(model.hopping_matrices)
        self.lattice = np.asarray(model.lattice, float)
        self.reciprocal = np.asarray(model.g_vec, float)
        self.inverse = np.linalg.inv(self.reciprocal)
        self.fermi = float(model.fermi_energy)
        self.nbnd = int(self.hopping.shape[1])
        self.options = (execution or getattr(model, "execution", None) or ExecutionOptions()).resolved()

    def _chunks(self, points: np.ndarray, matrices_per_k: int) -> list[np.ndarray]:
        per_k = 16 * self.nbnd**2 * matrices_per_k + 32 * len(self.translations)
        size = self.options.bounded_batch_size(per_k)
        if self.options.workers > 1 and len(points) * self.nbnd**3 > INLINE_WORK:
            size = min(size, max(1, math.ceil(len(points) / self.options.workers)))
        return [points[start : start + size] for start in range(0, len(points), size)]

    def _map(self, function: Callable, points: np.ndarray, matrices_per_k: int, *extra) -> list:
        chunks = self._chunks(np.asarray(points, float).reshape(-1, 3), matrices_per_k)
        tasks = [(self.translations, self.hopping, chunk, *extra) for chunk in chunks]
        if self.options.workers == 1 or len(tasks) <= 1:
            from threadpoolctl import threadpool_limits

            with threadpool_limits(limits=self.options.native_threads):
                return [function(*task) for task in tasks]
        from joblib import delayed

        with execution_session(self.options) as session:
            return list(session.parallel()(delayed(function)(*task) for task in tasks))

    def scan(self, points: np.ndarray, lower: int, window: int = SCAN_WINDOW):
        """``(gap, mid, bands, below_max, above_min)`` over ``points`` (see :func:`pair_scan`)."""
        if not len(points):
            empty = np.empty(0)
            return empty, empty, np.empty((0, 2 * window)), -np.inf, np.inf
        parts = self._map(kernels.pair_scan, points, 3, lower, window)
        return (
            np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
            max(p[3] for p in parts),
            min(p[4] for p in parts),
        )

    def linearize(self, points: np.ndarray, lower: int) -> kernels.Linearization:
        parts = self._map(_linearize_task, points, 6, self.lattice, lower)
        return kernels.Linearization(
            *(np.concatenate([getattr(p, f) for p in parts]) for f in parts[0]._fields)
        )

    def states(self, points: np.ndarray, block: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Every band energy and the eigenvectors of bands ``block`` at ``points``."""
        parts = self._map(_states_task, points, 3, block)
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def cartesian(self, fractional: np.ndarray) -> np.ndarray:
        return np.asarray(fractional, float) @ self.reciprocal

    def fractional(self, cartesian: np.ndarray) -> np.ndarray:
        return np.asarray(cartesian, float) @ self.inverse


def _linearize_task(translations, hopping, points, lattice, lower):
    return kernels.linearize_points(translations, hopping, lattice, points, lower)


def _states_task(translations, hopping, points, block):
    energies, vectors = np.linalg.eigh(kernels.bloch_hamiltonians(translations, hopping, points))
    return energies, vectors[:, :, block[0] : block[1]]


def _expired(deadline: float | None) -> bool:
    return deadline is not None and time.time() > deadline


def _deadline(deadline: float | None, stage: str) -> None:
    if _expired(deadline):
        raise TimeoutError(f"the node search ran out of its time budget during {stage}")


def weyl_points(
    model,
    *,
    occupied_bands: int,
    mesh_spacing: float = 0.03,
    gap_tol: float = 1e-6,
    symmetry: bool = True,
    sym_tol: float = 0.01,
    offset_pass: bool = True,
    mesh_refinements: int = 2,
    refine_factor: int = 4,
    max_seeds: int = 4000,
    chirality_radius: float = 0.02,
    energy_window: tuple[float, float] | None = None,
    execution: ExecutionOptions | None = None,
    deadline: float | None = None,
    log: Callable[[str], None] | None = None,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> ObservableResult:
    """Nodes of the band pair (``occupied_bands``, ``occupied_bands`` + 1) of a 3D table model.

    ``model`` exposes ``translations``, ``hopping_matrices``, ``lattice``,
    ``g_vec`` and ``fermi_energy`` (a :class:`~queer.models.wannier.WannierModel`).
    Energies in the result are relative to ``fermi_energy`` (eV), lengths in
    Angstrom^-1. ``energy_window`` (eV, relative) keeps only nodes inside it.
    While a pass finds nodes the one before missed, the mesh is halved up to
    ``mesh_refinements`` times.
    ``deadline`` (epoch seconds) raises :class:`TimeoutError` while no touching
    point is known; after that the remaining stages are skipped and the result
    says so. ``checkpoint`` receives the touching points as soon as they are
    refined, before any chirality.
    See the module docstring for the method and the result's metadata.
    """
    table = _Table(model, execution)
    # One pool for the whole search: every batch below reuses it and its copy of the table.
    with execution_session(table.options):
        return _search(
            table,
            occupied_bands,
            mesh_spacing,
            gap_tol,
            symmetry,
            sym_tol,
            offset_pass,
            mesh_refinements,
            refine_factor,
            max_seeds,
            chirality_radius,
            energy_window,
            deadline,
            log,
            checkpoint,
        )


def pairs_near_fermi(
    model,
    *,
    fermi_range: float,
    mesh_spacing: float = 0.03,
    occupied_bands: int | None = None,
    execution: ExecutionOptions | None = None,
) -> dict[str, Any]:
    """The band pairs (N, N+1) that can touch within ``fermi_range`` (eV) of the Fermi energy.

    A node at energy E holds both bands of its pair at E, so a pair is kept when
    band N reaches up to the window's bottom and band N+1 down to its top somewhere
    on the scan mesh. ``pairs`` lists each kept N with the smallest gap of its
    pair on the mesh and the energy there. The order is by the distance of N from
    ``filling_at_fermi``, the mean number of bands below E_F on the mesh: the pair
    the Fermi level cuts comes first.

    ``occupied_bands``, the charge-neutral band count, adds the band edges at that
    filling and the level that holds it on the mesh (``charge_neutral_eV``). When
    band N's top lies below band N+1's bottom the model is gapped there: the window
    becomes VBM - range .. CBM + range and the order starts from N, because a coarse
    DFT mesh can put E_F anywhere in or near a narrow gap. Otherwise the window
    stays E_F +- range.
    """
    if not math.isfinite(float(fermi_range)) or float(fermi_range) <= 0:
        raise ValueError("fermi_range must be positive")
    if not math.isfinite(float(mesh_spacing)) or float(mesh_spacing) <= 0:
        raise ValueError("mesh_spacing must be positive")
    table = _Table(model, execution)
    if occupied_bands is not None and not 1 <= int(occupied_bands) < table.nbnd:
        raise ValueError(f"occupied_bands must lie in [1, {table.nbnd - 1}]")
    divisions = [max(2, math.ceil(float(np.linalg.norm(b)) / mesh_spacing)) for b in table.reciprocal]
    with execution_session(table.options):
        bands = table.scan(kmesh(divisions), 0, window=table.nbnd)[2] - table.fermi
    top, bottom = bands.max(axis=0), bands.min(axis=0)
    filling = float((bands < 0).sum(axis=1).mean())
    low, high = -float(fermi_range), float(fermi_range)
    reference: float = filling
    extra: dict[str, Any] = {"anchor": "fermi_energy"}
    if occupied_bands is not None:
        n_occ = int(occupied_bands)
        values = np.sort(bands.ravel())
        count = n_occ * len(bands)
        vbm, cbm = float(top[n_occ - 1]), float(bottom[n_occ])
        extra.update(
            occupied_bands=n_occ,
            band_edges={"vbm_eV": vbm, "cbm_eV": cbm, "gap_eV": max(0.0, cbm - vbm)},
            charge_neutral_eV=float(0.5 * (values[count - 1] + values[count])),
        )
        if cbm > vbm:
            low, high = vbm - float(fermi_range), cbm + float(fermi_range)
            reference = n_occ
            extra.update(anchor="band_edges", fermi_in_gap=bool(vbm <= 0.0 <= cbm))
    pairs = []
    for lower in range(table.nbnd - 1):
        if top[lower] < low or bottom[lower + 1] > high:
            continue
        gap = bands[:, lower + 1] - bands[:, lower]
        where = int(np.argmin(gap))
        pairs.append(
            {
                "occupied_bands": lower + 1,
                "min_gap_eV": float(gap[where]),
                "energy_at_min_gap_eV": float(0.5 * (bands[where, lower] + bands[where, lower + 1])),
                "band_top_eV": float(top[lower]),
                "next_band_bottom_eV": float(bottom[lower + 1]),
            }
        )
    pairs.sort(key=lambda item: (abs(item["occupied_bands"] - reference), item["occupied_bands"]))
    return {
        "fermi_range_eV": float(fermi_range),
        "fermi_energy_eV": table.fermi,
        "filling_at_fermi": filling,
        "window_eV": [low, high],
        **extra,
        "mesh": list(map(int, divisions)),
        "pairs": pairs,
    }


def _search(
    table,
    occupied_bands,
    mesh_spacing,
    gap_tol,
    symmetry,
    sym_tol,
    offset_pass,
    mesh_refinements,
    refine_factor,
    max_seeds,
    chirality_radius,
    energy_window,
    deadline,
    log,
    checkpoint,
) -> ObservableResult:
    started = time.time()
    if (
        isinstance(mesh_refinements, bool)
        or int(mesh_refinements) != mesh_refinements
        or mesh_refinements < 0
    ):
        raise ValueError("mesh_refinements must be a non-negative integer")
    n_occ = _validated(
        table,
        occupied_bands,
        mesh_spacing,
        gap_tol,
        sym_tol,
        refine_factor,
        max_seeds,
        chirality_radius,
        energy_window,
    )
    lower = n_occ - 1
    say = log or (lambda _message: None)
    timings: dict[str, float] = {}
    divisions = [max(2, math.ceil(float(np.linalg.norm(b)) / mesh_spacing)) for b in table.reciprocal]
    steps = table.reciprocal / np.asarray(divisions, float)[:, None]
    radius0 = float(np.linalg.norm(steps, axis=1).max())
    window = None if energy_window is None else (float(energy_window[0]), float(energy_window[1]))

    primary = _scan(table, divisions, lower, np.zeros(3))
    seeds, seed_stats = _seeds(table, primary, divisions, steps, lower, refine_factor, max_seeds, window)
    cnp = _charge_neutral(primary, n_occ, table)
    timings["scan_s"] = time.time() - started
    say(f"node scan: mesh {divisions}, {seed_stats['minima']} minima, {len(seeds)} seeds")
    _deadline(deadline, "the scan")

    nodes, avoided = _converge(table, seeds, lower, radius0, gap_tol, window)
    origin = ["primary"] * len(nodes)
    # The pass that found each node: 0 primary, 1 offset, 2.. the finer meshes, -1 a symmetry image.
    passes = [0] * len(nodes)
    levels: list[dict[str, Any]] = []
    before = 0
    timings["refine_s"] = time.time() - started - timings["scan_s"]
    say(f"node refinement: {len(nodes)} touching points, {len(avoided)} avoided minima")
    _deadline(deadline, "the refinement")

    skipped: list[str] = []
    save = checkpoint or (lambda _state: None)
    feature = FEATURE_SHARE * radius0
    save(_found(table, nodes, lower, "refinement"))

    offset_stats: dict[str, Any] | None = None
    if offset_pass and _expired(deadline):
        skipped.append("the offset pass")
    elif offset_pass:
        shifted = _scan(table, divisions, lower, np.full(3, 0.5))
        extra, offset_stats = _seeds(
            table, shifted, divisions, steps, lower, refine_factor, max_seeds, window
        )
        found, more_avoided = _converge(table, extra, lower, radius0, gap_tol, window)
        nodes, added = _merge(table, nodes, found)
        origin += ["offset"] * added
        passes += [1] * added
        avoided = avoided + more_avoided
        say(f"offset pass: {len(found)} touching points, {added} new")
        save(_found(table, nodes, lower, "offset pass"))
        # A pass that still finds nodes says the mesh is too coarse for this pair: halve it.
        # A finer pass that finds no fewer new nodes is not converging (touching points
        # that are not isolated): the next mesh would cost eight times more to say the same.
        for level in range(1, int(mesh_refinements) + 1):
            if not added or (levels and added >= before):
                break
            before = added
            if _expired(deadline):
                skipped.append("the mesh refinement")
                break
            finer = [d * 2**level for d in divisions]
            finer_steps = steps / 2**level
            scan = _scan(table, finer, lower, np.zeros(3))
            extra, stats = _seeds(table, scan, finer, finer_steps, lower, refine_factor, max_seeds, window)
            reach = float(np.linalg.norm(finer_steps, axis=1).max())
            found, more_avoided = _converge(table, extra, lower, reach, gap_tol, window)
            nodes, added = _merge(table, nodes, found)
            origin += ["refined"] * added
            passes += [level + 1] * added
            avoided = avoided + more_avoided
            levels.append({"mesh": list(map(int, finer)), "new": int(added), **stats})
            say(f"mesh {finer}: {len(found)} touching points, {added} new")
            save(_found(table, nodes, lower, "mesh refinement"))

    operations, sym_scale = _symmetry(table, lower) if symmetry else (_identity(), None)
    sym_used = sym_tol if sym_scale is None else min(sym_tol, SYMMETRY_GAP_SHARE * sym_scale)
    kept = [op for op in operations if op["deviation_eV"] <= sym_used]
    # Broken by less than the pair is split: a fit that breaks a true symmetry looks like this, and
    # so does a weak physical breaking; either can move the pair's nodes.
    near = [op for op in operations if sym_scale is not None and sym_used < op["deviation_eV"] < sym_scale]
    completion_new = 0
    # Images of touching points the mesh has not settled are as unsettled, and many times more.
    unsettled = bool(levels and levels[-1]["new"])
    for _ in range(3):
        if unsettled:
            break
        if _expired(deadline):
            skipped.append("the symmetry completion")
            break
        images = _missing_images(table, nodes, kept)
        if not len(images):
            break
        found, _ = _converge(table, images, lower, radius0, gap_tol, window)
        nodes, added = _merge(table, nodes, found)
        origin += ["symmetry"] * added
        passes += [-1] * added
        completion_new += added
        if not added:
            break
    if completion_new:
        save(_found(table, nodes, lower, "symmetry completion"))
    timings["search_s"] = time.time() - started

    centre = 0.0 if window is None else 0.5 * (window[0] + window[1])
    records = _characterize(table, nodes, n_occ, gap_tol, chirality_radius, radius0, deadline, centre)
    say(f"chirality: {sum(1 for r in records if r['source'] == 'flux')} of {len(records)} from the flux")
    point = np.asarray([r["class"] != "nodal_line" for r in records], bool)
    orbits, missing = _orbits(table, nodes, kept, point)
    offset_new = sum(1 for o, p in zip(origin, point, strict=True) if o == "offset" and p)
    last_pass = max(passes, default=0) if not levels else len(levels) + 1
    if levels and not levels[-1]["new"]:
        last_new = 0
    else:
        last_new = sum(1 for n, p in zip(passes, point, strict=True) if n == last_pass and n > 0 and p)
    lines = _line_groups(table, nodes, ~point, radius0)
    timings["total_s"] = time.time() - started
    return _assemble(
        table,
        nodes,
        records,
        orbits,
        dict(
            n_occ=n_occ,
            divisions=divisions,
            mesh_spacing=mesh_spacing,
            gap_tol=gap_tol,
            sym_tol=sym_tol,
            sym_used=sym_used,
            sym_scale=sym_scale,
            skipped=skipped,
            feature=feature,
            energy_window=window,
            seed_stats=seed_stats,
            offset_stats=offset_stats,
            offset_new=offset_new,
            last_new=last_new,
            levels=levels,
            completion_new=completion_new,
            operations=operations,
            kept=len(kept),
            near=near,
            missing_images=missing,
            lines=lines,
            origin=origin,
            avoided=avoided,
            cnp=cnp,
            timings=timings,
        ),
    )


def _validated(table, occupied, spacing, gap_tol, sym_tol, refine, max_seeds, radius, window) -> int:
    if isinstance(occupied, bool) or int(occupied) != occupied:
        raise ValueError("occupied_bands must be an integer")
    n_occ = int(occupied)
    if not 1 <= n_occ < table.nbnd:
        raise ValueError(f"occupied_bands must lie in 1..{table.nbnd - 1} for a {table.nbnd}-band model")
    for value, name in (
        (spacing, "mesh_spacing"),
        (gap_tol, "gap_tol"),
        (sym_tol, "sym_tol"),
        (radius, "chirality_radius"),
    ):
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be positive")
    if isinstance(refine, bool) or int(refine) != refine or refine < 2:
        raise ValueError("refine_factor must be an integer of at least 2")
    if isinstance(max_seeds, bool) or int(max_seeds) != max_seeds or max_seeds < 1:
        raise ValueError("max_seeds must be a positive integer")
    if window is not None and (len(window) != 2 or not float(window[0]) < float(window[1])):
        raise ValueError("energy_window must be an ordered (low, high) pair in eV")
    return n_occ


# ---------------------------------------------------------------- scan and seeds


def _scan(table: _Table, divisions, lower: int, offset: np.ndarray) -> dict[str, Any]:
    points = kmesh(divisions) + offset / np.asarray(divisions, float)
    gap, mid, bands, below, above = table.scan(points, lower)
    return {
        "points": points,
        "gap": gap.reshape(divisions),
        "mid": mid,
        "bands": bands,
        "below": below,
        "above": above,
    }


def _in_window(window, energy: float, slack: float = 0.0) -> bool:
    return window is None or window[0] - slack <= energy <= window[1] + slack


def _seeds(table, scan, divisions, steps, lower, refine, max_seeds, window) -> tuple[np.ndarray, dict]:
    """Seeds from the grid's local minima, cone-like ones first, plus their sub-mesh minima."""
    grid = scan["gap"]
    minima = kernels.periodic_minima(grid)
    ranked = []
    for index in minima:
        value = float(grid.flat[index])
        slope, half = kernels.cone_measure(grid, int(index), steps)
        cone = value <= 2.0 * slope * half
        energy = float(scan["mid"][index]) - table.fermi
        if not _in_window(window, energy, 2.0 * slope * half):
            continue
        ranked.append((not cone, value, int(index), cone))
    ranked.sort()
    chosen = ranked[:max_seeds]
    dropped_cone = sum(1 for item in ranked[max_seeds:] if item[3])
    seeds = [scan["points"][index] for _, _, index, _ in chosen]
    cone_points = np.asarray([scan["points"][index] for _, _, index, cone in chosen if cone]).reshape(-1, 3)
    sub = _submesh_seeds(table, cone_points, divisions, lower, refine)
    combined = np.concatenate([np.asarray(seeds).reshape(-1, 3), sub])
    stats = {
        "minima": int(len(minima)),
        "cone_like": int(sum(1 for item in ranked if item[3])),
        "refined": int(len(chosen)),
        "dropped_cone_like": int(dropped_cone),
        "submesh_seeds": int(len(sub)),
    }
    return combined, stats


def _submesh_seeds(table, centres, divisions, lower, refine) -> np.ndarray:
    """Interior minima of a ``refine``-times finer mesh spanning one coarse step around each centre."""
    if not len(centres):
        return np.empty((0, 3))
    axis = np.arange(-refine, refine + 1) / refine
    offsets = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    offsets = offsets / np.asarray(divisions, float)
    per = len(offsets)
    keep = max(1, SUBMESH_POINT_LIMIT // per)
    centres = centres[:keep]
    points = (centres[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    gap = table.scan(points, lower)[0].reshape(len(centres), *(2 * refine + 1,) * 3)
    found = []
    for block, centre in zip(gap, centres, strict=True):
        for index in kernels.interior_minima(block):
            found.append(centre + offsets[index])
    return np.asarray(found).reshape(-1, 3)


def _charge_neutral(scan, n_occ: int, table: _Table) -> dict[str, Any]:
    """The level that holds ``n_occ`` bands on average over the scan mesh, if the window brackets it."""
    bands = scan["bands"]
    lo, _ = kernels.window_bands(table.nbnd, n_occ - 1, SCAN_WINDOW)
    count = len(scan["mid"]) * (n_occ - lo)
    values = np.sort(bands.ravel())
    if not 0 < count < len(values):
        return {"energy_eV": None, "valid": False}
    level = 0.5 * (values[count - 1] + values[count])
    valid = bool(scan["below"] < level < scan["above"])
    return {"energy_eV": float(level - table.fermi), "valid": valid, "k_points": int(len(scan["mid"]))}


# ------------------------------------------------------------------ refinement


def _newton(table: _Table, starts: np.ndarray, lower: int, radius0: float, gap_tol: float):
    points = np.asarray(starts, float).reshape(-1, 3).copy()
    if not len(points):
        return points, None
    linear = table.linearize(points, lower)
    radius = np.full(len(points), radius0)
    active = np.ones(len(points), bool)
    for _ in range(NEWTON_ITERATIONS):
        index = np.flatnonzero(active)
        if not len(index):
            break
        sub = kernels.Linearization(*(field[index] for field in linear))
        steps = kernels.newton_steps(sub, radius[index])
        length = np.linalg.norm(steps, axis=1)
        finished = ((sub.gap <= gap_tol) & (length <= K_TOLERANCE)) | (radius[index] < 1e-13)
        active[index[finished]] = False
        index, steps = index[~finished], steps[~finished]
        if not len(index):
            break
        trial = points[index] + table.fractional(steps)
        candidate = table.linearize(trial, lower)
        better = candidate.gap <= linear.gap[index]
        accepted, rejected = index[better], index[~better]
        points[accepted] = trial[better]
        for name, values in zip(linear._fields, candidate, strict=True):
            getattr(linear, name)[accepted] = values[better]
        radius[accepted] = np.minimum(2.0 * radius[accepted], radius0)
        radius[rejected] *= 0.5
    return points, linear


def _compass(table: _Table, starts: np.ndarray, lower: int, step: float) -> np.ndarray:
    """Compass search on the gap from every start at once: one batch of stencils per iteration."""
    from ..compat.generator.occupation import stencil

    offsets = np.asarray(stencil([0, 1, 2]), float)[1:]
    centres = np.asarray(starts, float).reshape(-1, 3).copy()
    if not len(centres):
        return centres
    best = table.scan(centres, lower)[0].copy()
    size = np.full(len(centres), float(step))
    for _ in range(COMPASS_ITERATIONS):
        active = np.flatnonzero(size >= COMPASS_STEP_MIN)
        if not len(active):
            break
        trial = centres[active, None, :] + size[active, None, None] * offsets[None, :, :]
        got = table.scan(trial.reshape(-1, 3), lower)[0].reshape(len(active), len(offsets))
        nearest = got.argmin(axis=1)
        value = got[np.arange(len(active)), nearest]
        better = value < best[active]
        centres[active[better]] = trial[better, nearest[better]]
        best[active[better]] = value[better]
        size[active[~better]] *= 0.5
    return centres


def _converge(table, seeds, lower, radius0, gap_tol, window) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Touching points (deduplicated, fractional) reached from ``seeds`` and the lowest avoided minima."""
    points, linear = _newton(table, seeds, lower, radius0, gap_tol)
    if linear is None:
        return np.empty((0, 3)), []
    stalled = np.flatnonzero(linear.gap > gap_tol)
    if len(stalled):
        order = stalled[np.argsort(linear.gap[stalled])][:FALLBACK_SEEDS]
        step = radius0 / float(np.linalg.norm(table.reciprocal, axis=1).min())
        moved = _compass(table, points[order], lower, step)
        again, relinear = _newton(table, moved, lower, radius0, gap_tol)
        points[order] = again
        for name, values in zip(linear._fields, relinear, strict=True):
            getattr(linear, name)[order] = values
    touching = np.flatnonzero(linear.gap <= gap_tol)
    if window is not None:
        energies = linear.mid[touching] - table.fermi
        touching = touching[(energies >= window[0]) & (energies <= window[1])]
    nodes, _ = _merge(table, np.empty((0, 3)), points[touching])
    open_ = np.flatnonzero(linear.gap > gap_tol)
    avoided = [
        {
            "kpoint": _centred(points[index]).tolist(),
            "gap_eV": float(linear.gap[index]),
            "energy_eV": float(linear.mid[index] - table.fermi),
        }
        for index in open_
    ]
    return nodes, _distinct_avoided(table, avoided, FEATURE_SHARE * radius0)


def _distinct_avoided(table: _Table, avoided: list[dict[str, Any]], feature: float) -> list[dict[str, Any]]:
    """The ten lowest avoided minima, one per cluster of ``feature`` (Angstrom^-1)."""
    kept: list[dict[str, Any]] = []
    for item in sorted(avoided, key=lambda entry: entry["gap_eV"]):
        if kept:
            others = np.asarray([entry["kpoint"] for entry in kept], float)
            near = kernels.periodic_distance(np.asarray(item["kpoint"], float), others, table.reciprocal)
            if float(np.min(near)) < feature:
                continue
        kept.append(item)
        if len(kept) == 10:
            break
    return kept


def _found(table: _Table, nodes: np.ndarray, lower: int, stage: str) -> dict[str, Any]:
    """The touching points known after ``stage``: what a checkpoint keeps before any chirality."""
    centred = np.asarray([_centred(k) for k in nodes]).reshape(-1, 3)
    state: dict[str, Any] = {"stage": stage, "kpoints": centred, "band_pair": [lower + 1, lower + 2]}
    if len(centred):
        linear = table.linearize(centred, lower)
        state["energy"] = linear.mid - table.fermi
        state["gap"] = linear.gap
        state["kpoints_cartesian"] = np.asarray([_shortest(table, k) for k in centred])
    else:
        state["energy"] = state["gap"] = np.empty(0)
        state["kpoints_cartesian"] = np.empty((0, 3))
    return state


def _centred(fractional: np.ndarray) -> np.ndarray:
    return np.asarray(fractional, float) - np.floor(np.asarray(fractional, float) + 0.5)


def _merge(table: _Table, nodes: np.ndarray, found: np.ndarray) -> tuple[np.ndarray, int]:
    """``nodes`` with every point of ``found`` farther than the dedupe distance from all others."""
    merged = [np.asarray(p, float) for p in np.asarray(nodes).reshape(-1, 3)]
    added = 0
    for point in np.asarray(found, float).reshape(-1, 3):
        point = _centred(point)
        if (
            merged
            and kernels.periodic_distance(point, np.asarray(merged), table.reciprocal).min() < DEDUPE_INV_A
        ):
            continue
        merged.append(point)
        added += 1
    return np.asarray(merged).reshape(-1, 3), added


# -------------------------------------------------------------------- symmetry


def _identity() -> list[dict[str, Any]]:
    return [{"rotation": np.eye(3).tolist(), "det": 1, "deviation_eV": 0.0}]


def _symmetry(table: _Table, lower: int) -> tuple[list[dict[str, Any]], float]:
    """Lattice point-group operations with the spectrum's largest change under each (eV).

    Also the median pair gap at the samples: the scale an operation's change is judged against.
    """
    rng = np.random.default_rng(20261207)
    samples = rng.random((SYMMETRY_SAMPLES, 3))
    sampled = table.scan(samples, lower)
    reference, scale = sampled[2], float(np.median(sampled[0]))
    operations = []
    for rotation in kernels.lattice_point_group(table.lattice):
        action = kernels.fractional_action(rotation, table.reciprocal)
        moved = table.scan(samples @ action, lower)[2]
        operations.append(
            {
                "rotation": np.round(rotation, 12).tolist(),
                "det": int(round(float(np.linalg.det(rotation)))),
                "deviation_eV": float(np.abs(moved - reference).max()),
            }
        )
    return operations, scale


def _actions(table: _Table, operations) -> list[np.ndarray]:
    return [kernels.fractional_action(np.asarray(op["rotation"]), table.reciprocal) for op in operations]


def _match_radius(table: _Table, nodes: np.ndarray) -> float:
    if len(nodes) < 2:
        return 1e-3
    distance = kernels.periodic_distance(nodes, nodes, table.reciprocal)
    np.fill_diagonal(distance, np.inf)
    return float(max(1e-5, 0.25 * distance.min()))


def _missing_images(table: _Table, nodes: np.ndarray, operations) -> np.ndarray:
    if not len(nodes) or len(operations) <= 1:
        return np.empty((0, 3))
    radius = _match_radius(table, nodes)
    images = np.concatenate([nodes @ action for action in _actions(table, operations)])
    distance = kernels.periodic_distance(images, nodes, table.reciprocal).min(axis=1)
    lonely = images[distance > radius]
    unique, _ = _merge(table, np.empty((0, 3)), lonely)
    return unique


def _orbits(table: _Table, nodes: np.ndarray, operations, point: np.ndarray) -> tuple[np.ndarray, int]:
    """Orbit labels of the point nodes (-1 for points of a nodal line) and their unmatched images."""
    labels_out = np.full(len(nodes), -1, int)
    index = np.flatnonzero(point)
    sub, missing = _point_orbits(table, nodes[index], operations)
    labels_out[index] = sub
    return labels_out, missing


def _point_orbits(table: _Table, nodes: np.ndarray, operations) -> tuple[np.ndarray, int]:
    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    missing = 0
    if len(nodes):
        radius = _match_radius(table, nodes)
        for action in _actions(table, operations):
            distance = kernels.periodic_distance(nodes @ action, nodes, table.reciprocal)
            nearest = distance.argmin(axis=1)
            for i, j in enumerate(nearest):
                if distance[i, j] <= radius:
                    parent[find(i)] = find(int(j))
                else:
                    missing += 1
    roots = [find(i) for i in range(len(nodes))]
    labels = {root: n for n, root in enumerate(dict.fromkeys(roots))}
    return np.asarray([labels[root] for root in roots], int).reshape(-1), missing


def _line_groups(table: _Table, nodes: np.ndarray, line: np.ndarray, step: float) -> list[dict[str, Any]]:
    """Connected groups of nodal-line points (within two coarse mesh steps of each other)."""
    index = np.flatnonzero(line)
    if not len(index):
        return []
    distance = kernels.periodic_distance(nodes[index], nodes[index], table.reciprocal)
    parent = list(range(len(index)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(distance <= 2.0 * step), strict=True):
        parent[find(int(i))] = find(int(j))
    groups: dict[int, list[int]] = {}
    for position, node in enumerate(index):
        groups.setdefault(find(position), []).append(int(node))
    return [{"points": len(members), "nodes": members} for members in groups.values()]


# ------------------------------------------------------------------ chirality


def _surface_shape(singular: np.ndarray, right: np.ndarray, shaped: bool) -> np.ndarray:
    """The map from the unit cube to the surface around a node, in units of its half extent.

    With J = U S V^T the box q = r V diag(s_min / s) V^T v has |J q| = r s_min |v|: the
    cone's gap is the same on every face however anisotropic its velocities are. The
    map is symmetric positive, so the surface keeps its orientation.
    """
    if not shaped:
        return np.eye(3)
    return right.T @ np.diag(singular[-1] / singular) @ right


def _characterize(
    table, nodes, n_occ, gap_tol, radius_max, radius0, deadline, centre
) -> list[dict[str, Any]]:
    lower = n_occ - 1
    if not len(nodes):
        return []
    linear = table.linearize(nodes, lower)
    distance = kernels.periodic_distance(nodes, nodes, table.reciprocal)
    np.fill_diagonal(distance, np.inf)
    isolation = 100.0 * gap_tol
    ratios = kernels.type_ii_ratio(linear.jacobian, linear.tilt)
    records: list[dict[str, Any] | None] = [None] * len(nodes)
    # Nearest the energy of interest first: a time budget then spends itself where it matters.
    for i in np.argsort(np.abs(linear.mid - table.fermi - centre), kind="stable"):
        node = nodes[i]
        jacobian = linear.jacobian[i]
        _, singular, right = np.linalg.svd(jacobian)
        full_rank = bool(singular[-1] > 1e-3 * max(singular[0], 1e-300))
        # A very soft cone still has a surface of its own shape; an exactly flat direction has none.
        shaped = bool(singular[-1] > SOFT_SHARE * max(singular[0], 1e-300))
        multifold = bool(min(linear.below[i], linear.above[i]) <= isolation)
        radius = min(radius_max, 0.4 * float(distance[i].min()), radius0)
        shape = _surface_shape(singular, right, shaped)
        # A linear cone opens 2 r s_min on the shaped surface; without one the old absolute floor.
        slope = 2.0 * SURFACE_GAP_SHARE * float(singular[-1]) if shaped else 0.0
        late = _expired(deadline)
        # A flat direction is tested for a line first, on the scale of the mesh: the points of
        # one line crowd each other, and a surface sized by that spacing says nothing.
        line = (
            not late
            and not full_rank
            and _on_line(table, node, right, LINE_STEP_SHARE * radius0, lower, gap_tol)
        )
        if late or line:
            flux = {**_no_flux(n_occ, radius), "resolved": False, "differs": False}
        else:
            flux = _cube_chirality(table, node, n_occ, radius, shape, slope, isolation, deadline)
            if full_rank and not flux["resolved"]:
                line = _on_line(table, node, right, 0.5 * flux["radius"], lower, gap_tol)
        determinant = float(np.linalg.det(jacobian))
        chi, source = 0, "none"
        if line:
            kind = "nodal_line"
        elif flux["resolved"]:
            chi, source = int(flux["chirality"]), "flux"
            kind = "weyl" if abs(chi) == 1 else ("higher_order" if abs(chi) >= 2 else "zero_charge")
        elif full_rank and not multifold:
            # A linear crossing of two isolated bands has the charge sign det J exactly.
            chi, source, kind = int(np.sign(determinant)), "local_model", "weyl"
        else:
            kind = "unresolved"
        records[i] = {
            "class": kind,
            "chirality": chi,
            "source": source,
            "resolved": source == "flux",
            "not_reached": late,
            "larger_surface_differs": bool(flux["differs"]),
            "chirality_det": int(np.sign(determinant)) if shaped else 0,
            "full_rank": full_rank,
            "velocity": singular,
            "tilt": linear.tilt[i],
            "type_ii_ratio": float(ratios[i]),
            "energy": float(linear.mid[i] - table.fermi),
            "gap": float(linear.gap[i]),
            "below": float(linear.below[i]),
            "above": float(linear.above[i]),
            "multifold": multifold,
            "radius": float(flux["radius"]),
            "mesh": int(flux["mesh"]),
            "max_flux": float(flux["max_flux"]),
            "surface_gap": float(flux["surface_gap"]),
            "bands": list(flux["bands"]),
        }
    return [record for record in records if record is not None]


def _no_flux(n_occ: int, radius: float) -> dict[str, Any]:
    return {
        "chirality": None,
        "mesh": 0,
        "max_flux": math.inf,
        "surface_gap": 0.0,
        "bands": (0, n_occ),
        "radius": radius,
    }


def _occupied_block(energies: np.ndarray, n_occ: int, floor: float, n_vertices: int, nbnd: int):
    """Bands [lo, n_occ) whose lowest is separated from the band below on the whole surface."""
    if n_vertices * nbnd * n_occ * 16 <= STATE_BYTES_LIMIT:
        return 0, n_occ
    for lo in range(n_occ - 1, 0, -1):
        if float((energies[:, lo] - energies[:, lo - 1]).min()) > floor:
            return lo, n_occ
    return 0, n_occ


def _flux_at(table, centre_cart, radius, shape, n_occ, n, floor, isolation):
    vertices, plaquettes = kernels.cube_surface(n)
    points = table.fractional(centre_cart + radius * vertices @ shape.T)
    if len(points) * table.nbnd * n_occ * 16 <= STATE_BYTES_LIMIT:
        block = (0, n_occ)
        energies, states = table.states(points, block)
    else:
        energies = table.scan(points, n_occ - 1, window=table.nbnd)[2]
        block = _occupied_block(energies, n_occ, isolation, len(points), table.nbnd)
        states = None
    gap = float((energies[:, n_occ] - energies[:, n_occ - 1]).min())
    if gap <= floor:
        return None, gap, (0, n_occ)
    if states is None:
        _, states = table.states(points, block)
    edges, sides, orientation = kernels.surface_edges(plaquettes)
    links, smallest = kernels.edge_links(states, edges)
    if smallest < kernels.LINK_FLOOR:
        return (math.nan, math.inf), gap, block
    return kernels.surface_flux(links, sides, orientation), gap, block


def _cube_value(table, centre_cart, radius, shape, n_occ, floor, isolation) -> dict[str, Any] | None:
    """The converged flux through one surface, or None when the gap closes on it."""
    previous = None
    for n in FLUX_LEVELS:
        result, gap, block = _flux_at(table, centre_cart, radius, shape, n_occ, n, floor, isolation)
        if result is None:
            return None
        value, largest = result
        if math.isfinite(value) and largest <= kernels.FLUX_RESOLVED:
            rounded = int(round(value))
            if previous is not None and previous == rounded:
                return {
                    "chirality": rounded,
                    "mesh": n,
                    "max_flux": largest,
                    "surface_gap": gap,
                    "bands": block,
                    "radius": radius,
                }
            previous = rounded
    return {**_no_flux(n_occ, radius), "mesh": FLUX_LEVELS[-1], "surface_gap": gap, "bands": block}


def _cube_chirality(table, node, n_occ, radius, shape, slope, isolation, deadline) -> dict[str, Any]:
    """The flux through the largest surface whose half-size copy carries the same integer.

    The surface halves while the gap closes on it, the flux does not converge or the
    half-size copy disagrees: a small surface is the easy one, and one that holds a
    second degeneracy never gives the node's own charge.
    """
    centre = table.cartesian(node)
    cache: dict[float, dict[str, Any] | None] = {}

    def value(size: float) -> dict[str, Any] | None:
        if size not in cache:
            floor = max(slope * size, 1e-9) if slope else isolation
            cache[size] = _cube_value(table, centre, size, shape, n_occ, floor, isolation)
        return cache[size]

    last = _no_flux(n_occ, radius)
    seen: int | None = None
    for _ in range(SHRINKS):
        if _expired(deadline):
            break
        outer = value(radius)
        if outer is not None:
            last = outer
        if outer is not None and outer["chirality"] is not None:
            inner = value(0.5 * radius)
            if inner is not None and inner["chirality"] == outer["chirality"]:
                differs = seen is not None and seen != outer["chirality"]
                return {**outer, "resolved": True, "differs": differs}
            if seen is None:
                seen = outer["chirality"]
        radius *= 0.5
    return {**last, "chirality": last["chirality"] or 0, "resolved": False, "differs": False}


def _on_line(table, node, right, step, lower, gap_tol) -> bool:
    """Whether the touching set goes on along the softest direction of ``node``, both ways.

    From a start ``step`` along that direction, Gauss-Newton moves only across it. On a
    line it closes the gap again; beside a point node, however soft, the gap stays open.
    """
    if step <= 0:
        return False
    along, across = np.asarray(right[-1], float), np.asarray(right[:2], float)
    for sign in (1.0, -1.0):
        point = np.asarray(node, float) + table.fractional((sign * step * along)[None, :])[0]
        closed = False
        for _ in range(LINE_ITERATIONS):
            linear = table.linearize(point[None, :], lower)
            if linear.gap[0] <= gap_tol:
                closed = True
                break
            move = -np.linalg.lstsq(linear.jacobian[0] @ across.T, linear.d0[0], rcond=1e-10)[0] @ across
            length = float(np.linalg.norm(move))
            if length < K_TOLERANCE:
                break
            point = point + table.fractional((move * min(1.0, step / length))[None, :])[0]
        if not closed:
            return False
    return True


# ------------------------------------------------------------------- result


def _assemble(table, nodes, records, orbits, info) -> ObservableResult:
    count = len(records)
    centred = np.asarray([_centred(k) for k in nodes]).reshape(-1, 3)
    cartesian = np.asarray([_shortest(table, k) for k in centred]).reshape(-1, 3)
    classes = np.asarray([CLASSES.index(r["class"]) for r in records], int)
    chirality = np.asarray([r["chirality"] for r in records], int)
    counted = np.isin(classes, [CLASSES.index("weyl"), CLASSES.index("higher_order")])
    net = int(chirality[counted].sum()) if count else 0
    weyl = classes == CLASSES.index("weyl")
    source = np.asarray([SOURCES.index(r["source"]) for r in records], int)
    from_flux = source == SOURCES.index("flux")
    disagree = int(
        np.sum(weyl & from_flux & (np.asarray([r["chirality_det"] for r in records], int) != chirality))
    )
    unresolved = int(np.sum(classes == CLASSES.index("unresolved")))
    local = int(np.sum(source == SOURCES.index("local_model")))
    not_reached = sum(1 for r in records if r["not_reached"])
    differs = sum(1 for r in records if r["larger_surface_differs"])
    windowed = info["energy_window"] is not None
    reasons = []
    # The charges cancel over the whole zone only: a window keeps some nodes of a set.
    if net and not windowed:
        reasons.append(f"the chiralities sum to {net}, not zero (Nielsen-Ninomiya): nodes are missing")
    for stage in info["skipped"]:
        reasons.append(f"the time budget ended before {stage}")
    if not_reached:
        reasons.append(f"the time budget ended before the flux of {not_reached} nodes")
    if local:
        reasons.append(f"{local} nodes have their chirality from the local two-band model, not from a flux")
    if differs:
        reasons.append(
            f"{differs} nodes: a larger surface carries another flux, so a degeneracy near them was not found"
        )
    if info["missing_images"]:
        reasons.append(f"{info['missing_images']} symmetry images hold no node")
    if info["last_new"] and info["levels"]:
        finest = "x".join(map(str, info["levels"][-1]["mesh"]))
        reasons.append(
            f"the finest mesh ({finest}) still found {info['last_new']} new nodes: not converged in the mesh"
        )
    elif info["last_new"]:
        reasons.append(f"the offset mesh found {info['offset_new']} nodes the primary mesh missed")
    dropped = info["seed_stats"]["dropped_cone_like"] + (
        info["offset_stats"]["dropped_cone_like"] if info["offset_stats"] else 0
    )
    if dropped:
        reasons.append(f"{dropped} cone-like seeds were not refined (max_seeds)")
    if unresolved:
        reasons.append(f"{unresolved} nodes have an unresolved chirality")
    if disagree:
        reasons.append(f"{disagree} Weyl nodes have sign det J different from their flux")
    orbit_summary = []
    for label in range(int(orbits.max(initial=-1)) + 1):
        members = np.flatnonzero(orbits == label)
        energies = [records[m]["energy"] for m in members]
        orbit_summary.append(
            {
                "orbit": label,
                "size": int(len(members)),
                "class": records[members[0]]["class"],
                "chirality": sorted(int(chirality[m]) for m in members),
                "energy_eV": float(np.mean(energies)),
                "energy_spread_eV": float(np.ptp(energies)),
                "distance_from_gamma_invA": float(np.linalg.norm(cartesian[members[0]])),
            }
        )
    by_class = {name: int(np.sum(classes == i)) for i, name in enumerate(CLASSES)}
    arrays = {
        "kpoints": centred,
        "kpoints_cartesian": cartesian,
        "energy": np.asarray([r["energy"] for r in records], float),
        "gap": np.asarray([r["gap"] for r in records], float),
        "chirality": chirality,
        "chirality_resolved": np.asarray([r["resolved"] for r in records], bool),
        "chirality_det": np.asarray([r["chirality_det"] for r in records], int),
        "chirality_source": source,
        "larger_surface_differs": np.asarray([r["larger_surface_differs"] for r in records], bool),
        "node_class": classes,
        "orbit": orbits,
        "origin": np.asarray([ORIGINS.index(o) for o in info["origin"]], int),
        "velocity": np.asarray([r["velocity"] for r in records], float).reshape(-1, 3),
        "tilt": np.asarray([r["tilt"] for r in records], float).reshape(-1, 3),
        "type_ii_ratio": np.asarray([r["type_ii_ratio"] for r in records], float),
        "multifold": np.asarray([r["multifold"] for r in records], bool),
        "isolation_below": np.asarray([r["below"] for r in records], float),
        "isolation_above": np.asarray([r["above"] for r in records], float),
        "cube_half_edge": np.asarray([r["radius"] for r in records], float),
        "flux_mesh": np.asarray([r["mesh"] for r in records], int),
        "surface_gap": np.asarray([r["surface_gap"] for r in records], float),
    }
    dims = {name: ("node",) for name in arrays}
    for name in ("kpoints", "kpoints_cartesian", "velocity", "tilt"):
        dims[name] = ("node", "component")
    units = {
        "kpoints": "fractional_reciprocal",
        "kpoints_cartesian": "1/Angstrom",
        "energy": "eV",
        "gap": "eV",
        "chirality": "1",
        "velocity": "eV*Angstrom",
        "tilt": "eV*Angstrom",
        "type_ii_ratio": "1",
        "isolation_below": "eV",
        "isolation_above": "eV",
        "cube_half_edge": "1/Angstrom",
        "surface_gap": "eV",
    }
    metadata = {
        "observable": "weyl_points",
        "status": "complete" if not reasons else "incomplete",
        "reasons": reasons,
        "exhaustive": False,
        "classes": list(CLASSES),
        "counts": by_class,
        "net_chirality": net,
        "net_chirality_scope": "energy_window" if windowed else "zone",
        "chirality_sources": list(SOURCES),
        "skipped_stages": list(info["skipped"]),
        "band_pair": [info["n_occ"], info["n_occ"] + 1],
        "energy_reference": "fermi_energy",
        "fermi_energy_eV": table.fermi,
        "charge_neutral": info["cnp"],
        "mesh": list(map(int, info["divisions"])),
        "mesh_spacing_invA": float(info["mesh_spacing"]),
        "gap_tol_eV": float(info["gap_tol"]),
        "sym_tol_eV": float(info["sym_tol"]),
        "sym_tol_used_eV": float(info["sym_used"]),
        "pair_gap_median_eV": info["sym_scale"],
        "energy_window_eV": None if info["energy_window"] is None else list(info["energy_window"]),
        "seeds": info["seed_stats"],
        "offset_seeds": info["offset_stats"],
        "offset_new": int(info["offset_new"]),
        "mesh_levels": info["levels"],
        "mesh_converged": not info["last_new"],
        "symmetry_completion_new": int(info["completion_new"]),
        "operations": info["operations"],
        "operations_kept": int(info["kept"]),
        "near_operations": info["near"],
        "symmetry_breaking_eV": min((op["deviation_eV"] for op in info["near"]), default=None),
        "missing_images": int(info["missing_images"]),
        "orbits": orbit_summary,
        "nodal_lines": info["lines"],
        "origins": list(ORIGINS),
        "avoided": _distinct_avoided(table, info["avoided"], info["feature"]),
        "timings": info["timings"],
        "chirality_convention": "outward Berry flux / 2pi of bands 1..N (A = i<u|du>); H = +k.sigma has +1",
        "classes_note": "nodal_line and unresolved nodes carry chirality 0 and are not counted in the sum",
        "cube_half_edge_note": "the half extent along the node's softest direction; stiffer ones are shorter",
    }
    return ObservableResult(arrays, dims, units, metadata)


def _shortest(table: _Table, fractional: np.ndarray) -> np.ndarray:
    """The Cartesian image of a fractional point closest to Gamma (Wigner-Seitz fold)."""
    from itertools import product

    images = np.asarray(list(product((-1, 0, 1), repeat=3)), float) + np.asarray(fractional, float)
    cartesian = images @ table.reciprocal
    return cartesian[np.argmin(np.linalg.norm(cartesian, axis=1))]
