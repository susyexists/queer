"""Wilson-loop topology of reciprocal planes: Chern numbers, WCC flows and Z2.

Loops run along k_a = i/n_loop (i = 0..n_loop-1, the endpoint excluded) on the
plane k_c = value, one loop per transverse point k_b = j/n_t, with (a, b, c)
cyclic. Each loop is :func:`queer.observables.geometry.wilson_loop`: links are
occupied overlaps through the model's basis overlap, which for Wannier centres
without position matrices is the exact diagonal embedding, and the loop closes
on the first point's eigenvectors at the lifted point k + G without any extra
closing phase. These links equal PythTB's cell-periodic (convention I) links.

Next to a gap closing the curvature sits in spots narrower than the points along
any loop: :func:`chern_cells` follows it there, for the Chern number and for Z2.
"""

from __future__ import annotations

import numpy as np

from ..physics.topology import chern_from_phases, kramers_phase_sum, plane_axes, steep_midpoints, z2_from_wcc
from .geometry import _loops, wilson_loop
from .result import ObservableResult

# A plane's winding counts as resolved when every transverse Berry-phase step is
# below pi/2 and the summed winding lies this close to an integer.
CHERN_INTEGER_TOL = 0.05
# A cell that holds more of a flux quantum than this is quartered,
CELL_FLUX = 0.02
# and so is one along whose edges a filled state keeps less than this of itself (the smallest singular
# value of the overlap): a whole quantum in one cell leaves no phase, but turns the states around it.
CELL_LINK = 0.9
# The edges of half a time-reversal-invariant plane are lines, where closer points cost little: their
# Wilson loops are to give each centre, not only the sum.
LINE_LINK = 0.99
# Centres are Kramers pairs while less than this part of the circle lies inside the pairs.
KRAMERS_SPLIT = 0.1

__all__ = [
    "CHERN_INTEGER_TOL",
    "chern_cells",
    "plane_axes",
    "plane_kpoints",
    "plane_loops",
    "topology_planes",
    "trim_points",
    "wilson_plane",
]


def _periodic(periodic_axes):
    axes = sorted({int(axis) for axis in periodic_axes})
    if any(axis not in (0, 1, 2) for axis in axes):
        raise ValueError("periodic axes must be reciprocal axis indices 0, 1 or 2")
    return axes


def topology_planes(periodic_axes) -> list[tuple[int, float]]:
    """Planes (fixed axis, value) whose invariants characterise the model.

    Two periodic axes give the one plane of the layer, with the vacuum axis
    fixed at 0. Three give k_c = 0 and 1/2 for c = 3, 1, 2 (zero-based 2, 0, 1),
    which hold the strong and weak Z2 indices.
    """
    axes = _periodic(periodic_axes)
    if len(axes) == 2:
        return [(next(axis for axis in range(3) if axis not in axes), 0.0)]
    if len(axes) == 3:
        return [(axis, value) for axis in (2, 0, 1) for value in (0.0, 0.5)]
    raise ValueError("topology planes need two or three periodic axes")


def trim_points(periodic_axes) -> np.ndarray:
    """Time-reversal-invariant momenta: 0 and 1/2 on periodic axes, 0 elsewhere."""
    axes = _periodic(periodic_axes)
    values = [[0.0, 0.5] if axis in axes else [0.0] for axis in range(3)]
    grid = np.meshgrid(*values, indexing="ij")
    return np.stack([g.ravel() for g in grid], axis=1)


def plane_kpoints(fixed_axis: int, value: float, mesh: int, *, centred: bool = False) -> np.ndarray:
    """``mesh x mesh`` fractional points on k_fixed = value, the loop axis outermost.

    The plane's axes span [0, 1), or [-1/2, 1/2) when ``centred``.
    """
    a, b = plane_axes(fixed_axis)
    if isinstance(mesh, bool) or int(mesh) != mesh or mesh < 1:
        raise ValueError("mesh must be a positive integer")
    count = int(mesh)
    axis = np.arange(count) / count - (0.5 if centred else 0.0)
    first, second = np.meshgrid(axis, axis, indexing="ij")
    points = np.zeros((count * count, 3))
    points[:, a] = first.ravel()
    points[:, b] = second.ravel()
    points[:, fixed_axis] = value
    return points


def plane_loops(fixed_axis: int, value: float, transverse, loop_points: int) -> np.ndarray:
    """Closed loops (n_t, loop_points, 3) along k_a at the given transverse k_b values.

    At least three points are needed: ``wilson_loop`` finds the closing lattice
    translation by rounding the loop's span (n - 1)/n, which must exceed 1/2.
    """
    a, b = plane_axes(fixed_axis)
    if isinstance(loop_points, bool) or int(loop_points) != loop_points or loop_points < 3:
        raise ValueError("loop_points must be an integer of at least three")
    t = np.asarray(transverse, float).reshape(-1)
    loops = np.zeros((len(t), int(loop_points), 3))
    loops[:, :, a] = np.arange(int(loop_points)) / int(loop_points)
    loops[:, :, b] = t[:, None]
    loops[:, :, fixed_axis] = value
    return loops


def _integer(value, name, minimum):
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def _reversal_plane(value) -> bool:
    return abs(value) < 1e-9 or abs(value - 0.5) < 1e-9


def chern_cells(
    model,
    fixed_axis: int,
    value: float = 0.0,
    *,
    occupied_bands: int,
    cells: int = 60,
    max_halvings: int = 20,
    max_cells: int = 60_000,
    z2: bool = False,
    execution=None,
) -> ObservableResult:
    """Chern number and optional Z2 of the plane k_fixed = value from the Berry flux of cells.

    The flux of a cell is the Berry phase around its four corners. The plane starts in ``cells x
    cells`` cells, and a cell is quartered when it holds more than ``CELL_FLUX`` of a quantum or when
    its occupied states turn along an edge (an overlap below ``CELL_LINK``). Around a gap closing they
    turn by a whole angle, so a cell that holds one shows it at any size; the quarters settle the
    sign, which hangs on the gap at the closing itself. The phase alone would miss a quadratic
    touching: its whole quantum is a phase of 2 pi. A Wilson loop cannot follow either: its points
    keep their distance, and where that exceeds the spot's width the loops on either side can agree on
    the wrong sign.

    Where a quartered cell meets a whole one, the phase of the corner between them is taken off, so
    ``chern_raw`` is an integer but for rounding. Between two quartered cells it cancels and is left
    out: a closing on their edge makes it half a quantum, which each side could round to its own sign.
    ``converged`` says that no cell is left to quarter: after ``max_halvings`` rounds or ``max_cells``
    cells the rest stay as they are.

    With ``z2`` the flux F of the half plane 0 <= k_b <= 1/2 also gives the Z2 index of an even number
    of bands on a time-reversal-invariant plane (value 0 or 1/2; elsewhere ``z2`` is left out). F is
    the sum of the Wannier centres on k_b = 0 less that on k_b = 1/2, modulo 1. On these two lines
    time reversal pairs the centres, which makes their sum P one modulo 2
    (:func:`~queer.physics.topology.kramers_phase_sum`), and Z2 = P(0) - P(1/2) - F modulo 2: whether
    the centres change partners in between. The loops of the lines take points until the filled states
    keep ``LINE_LINK`` of themselves from one to the next. ``z2_converged`` says that cells and lines
    are settled, the Chern number is 0 and the centres are pairs: ``kramers_split``, the part of the
    circle inside them, lies below ``KRAMERS_SPLIT``. ``cells`` is rounded up to an even number, so
    that k_b = 1/2 and every time-reversal-invariant momentum is a corner.
    """
    a, b = plane_axes(fixed_axis)
    count = _integer(occupied_bands, "occupied_bands", 1)
    start = _integer(cells, "cells", 3)
    want_z2 = bool(z2) and _reversal_plane(float(value)) and count % 2 == 0
    if want_z2:
        start += start % 2
    halvings = _integer(max_halvings, "max_halvings", 0)
    most = _integer(max_cells, "max_cells", 1)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    # The four edges of a cell: the corner each starts from, its axis and its sense on the way around.
    starts, axes, senses = np.array([[0, 0], [1, 0], [0, 1], [0, 0]]), [0, 1, 0, 1], [1, 1, -1, -1]
    # Flux of the midpoints of edges on k_b = 0 and 1/2, by line, corners per turn and place.
    on_lines: dict[tuple[float, int, int], float] = {}

    def flux(points):
        """Berry phase over 2 pi around each closed polygon (polygon, corner, 2), and its smallest overlap."""
        loops = np.full((*points.shape[:2], 3), float(value))
        loops[:, :, [a, b]] = points
        around = _loops(model, loops, occupied_bands=count, execution=execution)
        return np.array([item[1] for item in around]) / (2.0 * np.pi), np.array([item[3] for item in around])

    def corner_flux(lower, per_turn):
        """Flux between the outer edges of these cells and the same edges by way of their midpoints.

        Of all of them and of those in the half k_b < 1/2, whose outer edges include the two lines.
        """
        first = np.mod(lower[:, None] + starts, per_turn).reshape(-1, 2)
        keys = np.column_stack((np.tile(axes, len(lower)), first))
        edges, which = np.unique(keys, axis=0, return_inverse=True)
        around = np.tile(senses, len(lower))
        below = around * np.repeat(want_z2 & (2 * lower[:, 1] < per_turn), 4)
        sense = np.stack([np.bincount(which.ravel(), part) for part in (around, below)])
        outer = sense.any(axis=0)
        edges, sense = edges[outer], sense[:, outer]
        if not len(edges):
            return np.zeros(2)
        first, step = edges[:, 1:], np.eye(2)[edges[:, 0]]
        phases = flux(np.stack((first, first + 0.5 * step, first + step), axis=1) / per_turn)[0]
        for (axis, x, y), phase in zip(edges.tolist(), phases.tolist()):
            if want_z2 and axis == 0 and 2 * y in (0, per_turn):
                on_lines[y / per_turn, per_turn, x] = phase
        return sense @ phases

    def summed(values, lower, per_turn):
        """Sum over cells: all of them, and those in the half k_b < 1/2."""
        return np.array([values.sum(), values[2 * lower[:, 1] < per_turn].sum()])

    def line(at):
        """The loop k_b = at: sum of its paired centres, their split, smallest link, points, settled or not.

        The pairs are those of the loop through every point. Off their sum goes the phase the added
        points bring: the flux of the cells closes on the loop through the ``start`` corners. Where the
        cells quartered at that edge too, it is the phase they took: a closing there makes it half a
        quantum, of either sign. An edge and its time-reversed one are halved together, which keeps the
        pairs exact.
        """
        index, per_turn, added, taken = np.arange(start), start, 0.0, start
        kept: list[np.ndarray] = []
        for halving in range(halvings + 1):
            along = np.stack((index, index + 0.5, index + 1), axis=1) / per_turn
            held, links = flux(np.stack((along, np.full_like(along, at)), axis=-1))
            weak = links < LINE_LINK
            weak |= weak[::-1]
            if not weak.any() or halving == halvings or taken + weak.sum() > most:
                break
            taken += int(weak.sum())
            kept.append(along[~weak, 0])
            added += sum(
                on_lines.get((at, per_turn, place), phase)
                for place, phase in zip(index[weak].tolist(), held[weak].tolist())
            )
            index, per_turn = (2 * index[weak][:, None] + [0, 1]).ravel(), 2 * per_turn
        points = np.sort(np.concatenate([*kept, along[:, 0]]))
        loop = np.full((1, len(points), 3), float(value))
        loop[0, :, a], loop[0, :, b] = points, at
        ((centres, _, _, link),) = _loops(model, loop, occupied_bands=count, execution=execution)
        paired, split = kramers_phase_sum(centres)
        return paired - added, split, link, len(points), not weak.any()

    # Corners are counted in steps of 1 / per_turn, so that neighbours name a shared edge alike.
    lower = np.stack(np.meshgrid(*2 * (np.arange(start),), indexing="ij"), axis=-1).reshape(-1, 2)
    per_turn, totals, computed = start, np.zeros(2), 0
    for halving in range(halvings + 1):
        held, links = flux((lower[:, None] + corners) / per_turn)
        computed += len(lower)
        large = (np.abs(held) > CELL_FLUX) | (links < CELL_LINK)
        if not large.any() or halving == halvings or computed + 4 * large.sum() > most:
            break
        totals += summed(held[~large], lower[~large], per_turn) - corner_flux(lower[large], per_turn)
        lower, per_turn = (2 * lower[large][:, None] + corners).reshape(-1, 2), 2 * per_turn
    total, half = (totals + summed(held, lower, per_turn)).tolist()
    chern = int(round(total))
    arrays = {
        "chern": np.asarray(chern),
        "chern_raw": np.asarray(total),
        "largest_cell_flux": np.asarray(float(np.abs(held).max())),
        "smallest_link": np.asarray(float(links.min())),
        "converged": np.asarray(bool(not large.any() and abs(total - chern) < CHERN_INTEGER_TOL)),
    }
    lines = [line(at) for at in (0.0, 0.5)] if want_z2 else []
    if want_z2:
        switches = lines[0][0] - lines[1][0] - half
        split = max(item[1] for item in lines)
        settled = bool(arrays["converged"]) and all(item[4] for item in lines)
        settled = settled and abs(switches - round(switches)) < CHERN_INTEGER_TOL
        arrays.update(
            z2=np.asarray(int(round(switches)) % 2),
            z2_raw=np.asarray(switches),
            z2_converged=np.asarray(settled and chern == 0 and split < KRAMERS_SPLIT),
            kramers_split=np.asarray(split),
            smallest_line_link=np.asarray(min(item[2] for item in lines)),
        )
    return ObservableResult(
        arrays,
        dict.fromkeys(arrays, ()),
        dict.fromkeys(arrays, "1"),
        {
            "observable": "chern_cells",
            "fixed_axis": int(fixed_axis),
            "value": float(value),
            "cells": start,
            "computed_cells": computed,
            "smallest_cell": 1.0 / per_turn,
            "occupied_bands": count,
            "z2_computed": want_z2,
            "line_points": [item[3] for item in lines],
            "chern_convention": "C = (1/2pi) sum of the cells' phases, positive from axis a to axis b",
        },
    )


def wilson_plane(
    model,
    fixed_axis: int,
    value: float = 0.0,
    *,
    occupied_bands: int,
    loop_points: int = 81,
    transverse_points: int = 61,
    max_refinements: int = 2,
    z2: bool = False,
    z2_pos_tol: float = 0.01,
    execution=None,
    refinement: str = "doubling",
) -> ObservableResult:
    """WCC flow, Chern number and optional Z2 of the plane k_fixed = value.

    ``transverse_points`` is rounded up to an even count so t = 1/2 is sampled.
    The phase-winding Chern number is resolved when every Berry-phase step is
    below pi/2 and C lies within ``CHERN_INTEGER_TOL`` of an integer. Until it
    is, at most ``max_refinements`` times:

    - ``refinement="doubling"``: the transverse sampling doubles, reusing the
      loops already evaluated;
    - ``refinement="adaptive"``: loops go only into the intervals whose phase
      steps by pi/4 or more (:func:`~queer.physics.topology.steep_midpoints`),
      and refinement goes on until every step is below pi/4, for margin: a
      small gap's flux sits in a strip far narrower than a uniform spacing,
      which doubling never resolves.

    With ``z2`` on a time-reversal-invariant plane (value 0 or 1/2), the
    largest-gap rule runs over t in [0, 1/2] and an ambiguous flow also refines
    (every interval, when adaptive). Its flag knows the centres as the loops give
    them: next to a gap closing between their points, or between two of them, the
    Z2 can be wrong with no ambiguity, and ``chern_cells(z2=True)`` tells.
    """
    if refinement not in ("doubling", "adaptive"):
        raise ValueError("refinement must be 'doubling' or 'adaptive'")
    a, b = plane_axes(fixed_axis)
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("plane value must be finite")
    count = _integer(occupied_bands, "occupied_bands", 1)
    if count > model.nbnd:
        raise ValueError("occupied_bands exceeds the model band count")
    loops_per_plane = _integer(transverse_points, "transverse_points", 1)
    refinements = _integer(max_refinements, "max_refinements", 0)
    tolerance = float(z2_pos_tol)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("z2_pos_tol must be finite and nonnegative")
    loop_count = _integer(loop_points, "loop_points", 3)
    want_z2 = bool(z2) and _reversal_plane(value)

    def evaluate(transverse):
        result = wilson_loop(
            model,
            plane_loops(fixed_axis, value, transverse, loop_count),
            occupied_bands=count,
            execution=execution,
        )
        return result["berry_phase"], result["phases"]

    n_t = loops_per_plane + loops_per_plane % 2
    transverse_values = np.arange(n_t) / n_t
    phases, centres = evaluate(transverse_values)
    attempts = 1
    while True:
        chern, max_step = chern_from_phases(phases)
        half = transverse_values <= 0.5 + 1e-12
        flow = z2_from_wcc(centres[half], tolerance) if want_z2 else None
        converged = max_step < np.pi / 2 and abs(chern - round(chern)) < CHERN_INTEGER_TOL
        settled = converged and (refinement == "doubling" or max_step < np.pi / 4)
        if (settled and not (flow is not None and flow.ambiguous)) or attempts > refinements:
            break
        if refinement == "adaptive":
            extra = steep_midpoints(transverse_values, phases, everywhere=flow is not None and flow.ambiguous)
            if not len(extra):
                break
            added_phases, added_centres = evaluate(extra)
            order = np.argsort(np.concatenate([transverse_values, extra]), kind="stable")
            transverse_values = np.concatenate([transverse_values, extra])[order]
            phases = np.concatenate([phases, added_phases])[order]
            centres = np.concatenate([centres, added_centres])[order]
            attempts += 1
            continue
        n_t *= 2
        added_phases, added_centres = evaluate((np.arange(n_t) / n_t)[1::2])
        merged_phases = np.empty(n_t)
        merged_centres = np.empty((n_t, centres.shape[1]))
        merged_phases[0::2], merged_phases[1::2] = phases, added_phases
        merged_centres[0::2], merged_centres[1::2] = centres, added_centres
        phases, centres = merged_phases, merged_centres
        transverse_values = np.arange(n_t) / n_t
        attempts += 1
    arrays: dict[str, np.ndarray] = {
        "transverse": transverse_values,
        "berry_phase": phases,
        "wcc": centres,
        "chern": np.asarray(int(round(chern))),
        "chern_raw": np.asarray(chern),
        "max_phase_step": np.asarray(max_step),
        "converged": np.asarray(bool(converged)),
    }
    dims: dict[str, tuple[str, ...]] = {
        "transverse": ("transverse",),
        "berry_phase": ("transverse",),
        "wcc": ("transverse", "occupied_band"),
        "chern": (),
        "chern_raw": (),
        "max_phase_step": (),
        "converged": (),
    }
    units = {
        "transverse": "fractional",
        "berry_phase": "radian",
        "wcc": "1",
        "chern": "1",
        "chern_raw": "1",
        "max_phase_step": "radian",
        "converged": "1",
    }
    if flow is not None:
        arrays.update(
            gap_midpoints=flow.gap_midpoints,
            z2=np.asarray(flow.z2),
            z2_crossings=np.asarray(flow.crossings),
            z2_ambiguous=np.asarray(flow.ambiguous),
        )
        dims.update(gap_midpoints=("half_transverse",), z2=(), z2_crossings=(), z2_ambiguous=())
        units.update(gap_midpoints="1", z2="1", z2_crossings="1", z2_ambiguous="1")
    return ObservableResult(
        arrays,
        dims,
        units,
        {
            "observable": "wilson_plane",
            "fixed_axis": int(fixed_axis),
            "value": value,
            "loop_axis": a,
            "transverse_axis": b,
            "loop_points": loop_count,
            "transverse_points": int(len(transverse_values)),
            "refinement": refinement,
            "attempts": attempts,
            "occupied_bands": count,
            "z2_computed": flow is not None,
            "min_largest_gap": None if flow is None else flow.min_largest_gap,
            "position_link": getattr(model, "metadata", {}).get("position_link"),
            "wcc_convention": "sorted -arg(eig W)/2pi modulo 1 along the loop lattice vector",
            "chern_convention": "C = -(1/2pi) sum_t wrap(dphi), phi = -Im ln det W",
        },
    )
