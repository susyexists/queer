"""The occupied Berry curvature integrated over a mesh whose cells split where the error is.

A k-point of a uniform mesh stands for the cell around it. Two things it can get wrong,
both read from the model at that point and in the units of the answer:

- **What it sees.** The integrand differs from the neighbouring point's by a step ``dF``, as
  across a Fermi surface or on the flank of a curvature peak. A step at an unknown place
  inside a cell of volume ``V`` is an error of ``V dF / sqrt(12)`` rms.
- **What it cannot see.** Two neighbouring bands meet, or nearly do, between the points. With
  the velocities at the point, the gap can close within the cell when it is smaller than
  its linear change to the cell's boundary, the energy scale postw90's adaptive smearing takes
  from the same velocities. A crossing opened by any mass carries half a quantum of Hall
  conductance per plane, at the energies its two bands can reach.

The errors of the cells add in quadrature. The cells with the largest ones are split into
three along every axis, with the old point the centre of the new ones, until the sum is
below the target or the points run out. Neither rule holds a curvature, a gap or a number
of cells to choose for a material.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from itertools import product
from typing import NamedTuple

import numpy as np

from ..execution import ExecutionOptions
from ..geometry.lattice import reciprocal_lattice
from ..models.evaluation import degeneracy_tolerance, spin_degeneracy
from ..physics.constants import E2_H, KB_EV
from ..physics.hall import BATCH_BYTES, point_bytes, table_bands
from ..physics.statistics import occupations
from ..physics.validation import NumericalError
from ._sampling import _run_tasks

SPLIT = 3
# A step at a uniformly distributed place in a cell: the rms error of its midpoint rule.
STEP_RMS = 1.0 / math.sqrt(12.0)
# The digits Wannier90 prints of H (eV): bands closer than this over a whole cell are not told apart.
ENERGY_RESOLUTION_EV = 1e-6
# The energies the errors are followed at, when more are asked for.
MAX_PROBES = 11
# Each round leaves at most this share of the target (in quadrature: a quarter) to the unsplit cells.
ROUND_SHARE = 0.5


class RefinedHall(NamedTuple):
    """``values`` and ``uniform`` (Nmu,C): on the refined cells and on the mesh alone; ``error`` (C,)
    the estimate for ``values``, the largest over the probed energies; ``stop`` ``target``, ``points``
    or ``time``; ``depth`` how often the smallest cell was split."""

    values: np.ndarray
    uniform: np.ndarray
    error: np.ndarray
    points: int
    refined_cells: int
    depth: int
    stop: str


class _Frame(NamedTuple):
    """What every task shares; ``projection`` (3,C) takes a curvature vector to the answer's units."""

    tables: tuple
    mus: np.ndarray
    probes: np.ndarray
    temperature: float
    degeneracy: float
    projection: np.ndarray
    reciprocal: np.ndarray
    axes: tuple[int, ...]


def hidden_crossings(energies, velocities, widths, frame: _Frame) -> np.ndarray:
    """The Hall conductance (Nk,Nprobe) that band crossings between the k-points could carry, in quanta
    per plane (2D), or in quanta per plane times the cell's largest width over 2 pi (3D, 1/Angstrom)."""
    edges = 0.5 * widths[:, frame.axes, None] * frame.reciprocal[list(frame.axes)]  # (Nk,axis,xyz)
    along = np.einsum("knx,kax->kna", velocities, edges)
    gaps = np.diff(energies, axis=1)
    reach = np.abs(np.diff(along, axis=1)).sum(axis=2)
    out = np.zeros((len(energies), len(frame.probes)))
    k, n = np.nonzero((gaps <= reach) & (reach > ENERGY_RESOLUTION_EV))
    if not len(k):
        return out
    gap = gaps[k, n]
    middle = 0.5 * (energies[k, n] + energies[k, n + 1])
    drift = 0.5 * np.abs(along[k, n] + along[k, n + 1]).sum(axis=1)
    size = np.full(len(k), 0.5)
    if len(frame.axes) == 3:
        size *= 2.0 * np.linalg.norm(edges[k], axis=2).max(axis=1) / (2.0 * np.pi)
    window = drift + 0.5 * gap
    if frame.temperature > 0:
        thermal = KB_EV * frame.temperature
        size *= np.minimum(1.0, gap / (8.0 * thermal))
        window = window + 4.0 * thermal
    reached = np.abs(frame.mus[frame.probes][None] - middle[:, None]) <= window[:, None]
    np.add.at(out, k, reached * size[:, None])
    return out


def _evaluate(frame: _Frame, points, widths):
    """The integrand (Nk,Nmu,C) and the hidden part (Nk,Nprobe), both in the answer's units."""
    values = np.zeros((len(points), len(frame.mus), frame.projection.shape[1]))
    hidden = np.zeros((len(points), len(frame.probes)))
    for table in frame.tables:
        energies, curvatures, velocities = table_bands(table, points, frame.degeneracy)
        filling = occupations(energies[:, :, None], frame.mus[None, None], frame.temperature)
        values += np.matmul(filling.swapaxes(1, 2), curvatures @ frame.projection)
        hidden += hidden_crossings(energies, velocities, widths, frame)
    return values, hidden


def _mesh_task(frame, points, widths):
    values, hidden = _evaluate(frame, points, widths)
    return values.sum(axis=0), values[:, frame.probes].astype(np.float32), hidden.astype(np.float32)


def _split_task(frame, offsets, points, widths, volumes):
    """Split cells: what the split adds to the integral, and the probed values and hidden parts of the parts."""
    inner = widths / np.where(np.isin(np.arange(3), frame.axes), SPLIT, 1)
    children = (points[:, None] + offsets[None] * widths[:, None]).reshape(-1, 3)
    values, hidden = _evaluate(frame, children, np.repeat(inner, len(offsets), axis=0))
    values = values.reshape(len(points), len(offsets), *values.shape[1:])
    change = values.mean(axis=1) - values[:, len(offsets) // 2]
    return (
        np.tensordot(volumes, change, axes=(0, 0)),
        values[:, :, frame.probes].astype(np.float32),
        hidden.reshape(len(points), len(offsets), -1).astype(np.float32),
    )


def _largest_steps(values: np.ndarray, axes: Sequence[int], periodic: bool) -> np.ndarray:
    """The largest change of ``values`` to a neighbour along ``axes``, at every point."""
    largest = np.zeros_like(values)
    for axis in axes:
        if values.shape[axis] < 2:
            continue
        if periodic:
            step = np.abs(np.roll(values, -1, axis) - values)
            np.maximum(largest, step, out=largest)
            np.maximum(largest, np.roll(step, 1, axis), out=largest)
            continue
        step = np.abs(np.diff(values, axis=axis))
        for part in (slice(0, -1), slice(1, None)):
            where = tuple(part if a == axis else slice(None) for a in range(values.ndim))
            np.maximum(largest[where], step, out=largest[where])
    return largest


def _cells_to_split(errors: np.ndarray, target: float) -> np.ndarray:
    """The smallest set of cells, by their largest error, that leaves ``ROUND_SHARE target`` to the rest."""
    order = np.argsort(-errors.max(axis=1), kind="stable")
    needed = 0
    for column in errors.T:
        rest = np.cumsum(np.square(column[order[::-1]], dtype=float))  # of the last 1, 2, .. cells
        needed = max(
            needed, len(order) - int(np.searchsorted(rest, (ROUND_SHARE * target) ** 2, side="right"))
        )
    return order[:needed]


def refined_hall(
    model,
    mesh: Sequence[int],
    chemical_potentials,
    *,
    target: Callable[[np.ndarray], float],
    probes: Sequence[int] | np.ndarray | None = None,
    max_refined_points: int | None = None,
    temperature_kelvin: float = 0.0,
    dimension: int = 3,
    plane: Sequence[int] = (0, 1),
    execution: ExecutionOptions | None = None,
    deadline: float | None = None,
) -> RefinedHall:
    """The intrinsic Hall conductivity on ``mesh``, its cells split where the error sits.

    The columns are sigma_yz, sigma_zx, sigma_xy in S/cm for ``dimension`` 3, and for 2 the sheet
    conductance about the normal of ``plane`` in e^2/h. ``target(values)`` is the error to reach, from
    the values so far; ``probes`` the energies (indices) it holds at, by default all.
    ``max_refined_points`` bounds the points beyond the mesh, 0 leaves it as it is; by default they are
    the points that the mesh of half the spacing would add. No round starts that ``deadline`` (a
    ``time.time()``) would cut.
    """
    tables = tuple(model.curvature_tables())
    if not tables:
        raise NumericalError("the refined Hall integral needs Hermitian operators at every translation")
    mus = np.asarray(chemical_potentials, dtype=float)
    axes = (0, 1, 2) if dimension == 3 else tuple(int(a) for a in plane)
    shape = tuple(int(n) for n in mesh)
    if any(shape[a] != 1 for a in range(3) if a not in axes):
        raise ValueError("a layer's mesh has one point along its open axis")
    reciprocal = reciprocal_lattice(model.lattice)
    scale = -float(spin_degeneracy(model)) / (2.0 * np.pi)
    if dimension == 3:
        zone = abs(float(np.linalg.det(reciprocal))) / (2.0 * np.pi)
        projection = scale * zone * E2_H * 1e8 * np.eye(3)
        quantum = E2_H * 1e8
    else:
        normal = np.cross(reciprocal[axes[0]], reciprocal[axes[1]])
        projection = scale * normal[:, None]  # the area of the zone times its unit normal
        quantum = 1.0
    quantum *= float(spin_degeneracy(model))
    chosen = np.arange(len(mus)) if probes is None else np.asarray(probes, dtype=int)
    if len(chosen) > MAX_PROBES:
        chosen = chosen[np.unique(np.linspace(0, len(chosen) - 1, MAX_PROBES).round().astype(int))]
    frame = _Frame(
        tables,
        mus,
        chosen,
        float(temperature_kelvin),
        degeneracy_tolerance(model),
        projection,
        reciprocal,
        axes,
    )
    options = (execution or getattr(model, "execution", None) or ExecutionOptions()).resolved()
    columns = projection.shape[1]
    per_point = max(
        point_bytes(t) + 8 * (len(mus) * (t.n_bands + 2 * columns) + 9 * t.n_bands) for t in tables
    )
    largest = max(1, min(options.bounded_batch_size(per_point), BATCH_BYTES // per_point))

    def run(task, count, *arrays, points_each=1, shared=()):
        size = max(1, min(largest // points_each, math.ceil(count / options.workers)))
        tasks = [
            (frame, *shared, *(a[start : start + size] for a in arrays)) for start in range(0, count, size)
        ]
        return _run_tasks(task, tasks, options)

    count = math.prod(shape)
    begun = time.time()
    index = np.stack(np.unravel_index(np.arange(count), shape), axis=1)
    centres = index / np.asarray(shape, dtype=float)
    active = np.isin(np.arange(3), axes)
    width = np.where(active, 1.0 / np.asarray(shape, dtype=float), 0.0)
    parts = run(_mesh_task, count, centres, np.broadcast_to(width, (count, 3)))
    uniform = np.sum([part[0] for part in parts], axis=0) / count
    values = uniform.copy()
    seen = np.concatenate([part[1] for part in parts]).reshape(*shape, -1)
    hidden = np.concatenate([part[2] for part in parts])
    del parts, index
    errors = np.empty((count, seen.shape[-1]), dtype=np.float32)
    for column in range(seen.shape[-1]):
        steps = _largest_steps(seen[..., column], axes, periodic=True).reshape(-1)
        errors[:, column] = np.hypot(
            steps * (STEP_RMS / count), hidden[:, column // columns] * np.float32(quantum)
        )
    del seen, hidden
    volumes = np.full(count, 1.0 / count)
    widths = np.broadcast_to(width, (count, 3))
    depths = np.zeros(count, dtype=np.int16)
    axis_offsets = (np.arange(SPLIT) - (SPLIT - 1) / 2) / SPLIT
    offsets = np.array(list(product(*(axis_offsets if a in axes else (0.0,) for a in range(3)))))
    if max_refined_points is None:
        max_refined_points = (2 ** len(axes) - 1) * count
    block = [SPLIT if a in axes else 1 for a in range(3)]
    spent, cells, stop = 0, 0, "target"
    while True:
        error = np.sqrt(np.square(errors.astype(float)).sum(axis=0))
        aim = float(target(values))
        if error.max() <= aim or max_refined_points == 0:
            break
        split = _cells_to_split(errors, aim)
        room = (max_refined_points - spent) // len(offsets)
        stop = "points"
        if deadline is not None:
            rate = (time.time() - begun) / (count + spent)
            in_time = int(max(0.0, deadline - time.time()) / rate) // len(offsets)
            if in_time < min(room, len(split)):
                room, stop = in_time, "time"
        split = split[: max(0, room)]
        if not len(split):
            break
        stop = "target"
        parts = run(
            _split_task,
            len(split),
            centres[split],
            widths[split],
            volumes[split],
            points_each=len(offsets),
            shared=(offsets,),
        )
        values = values + np.sum([part[0] for part in parts], axis=0)
        inner = np.concatenate([part[1] for part in parts])
        steps = _largest_steps(inner.reshape(len(split), *block, -1), (1, 2, 3), periodic=False)
        volume = np.repeat(volumes[split] / len(offsets), len(offsets))
        found = steps.reshape(-1, inner.shape[2] * columns) * (STEP_RMS * volume[:, None])
        concealed = np.concatenate([part[2] for part in parts]).reshape(len(volume), -1) * quantum
        found = np.hypot(found, np.repeat(concealed, columns, axis=1)).astype(np.float32)
        children = (centres[split][:, None] + offsets[None] * widths[split][:, None]).reshape(-1, 3)
        narrowed = np.repeat(widths[split] / np.where(active, SPLIT, 1), len(offsets), axis=0)
        kept = np.ones(len(volumes), dtype=bool)
        kept[split] = False
        depths = np.concatenate([depths[kept], np.repeat(depths[split] + 1, len(offsets)).astype(np.int16)])
        centres = np.concatenate([centres[kept], children])
        widths = np.concatenate([widths[kept], narrowed])
        volumes = np.concatenate([volumes[kept], volume])
        errors = np.concatenate([errors[kept], found])
        spent += len(children)
        cells += len(split)
    return RefinedHall(
        values,
        uniform,
        error.reshape(-1, columns).max(axis=0),
        count + spent,
        cells,
        int(np.max(depths)),
        stop,
    )
