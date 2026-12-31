"""The QUEER_TOPOLOGY step: Chern numbers, Wannier-centre flows and Z2 with the PythTB driver's semantics.

:func:`run_topology` follows the Generator driver's ``run_topology`` on the
model of :class:`~queer.compat.generator.wannier_steps.WannierStepContext`:

- the occupied set comes from :meth:`~WannierStepContext.resolve_occupation`;
  without a gapped set, or when its refined smallest direct gap to the next
  band does not isolate it, the step reports ``applicable = false`` with the
  driver's reason and computes nothing else;
- time reversal: the levels at the time-reversal-invariant momenta must pair
  within ``kramers_tol_meV``. ``z2 = auto`` computes Z2 for a spinor model
  whose levels pair, ``on`` always (with a warning when that check fails),
  ``off`` never;
- planes: ``planes`` when given, else the layer of a 2D model or k_c = 0 and 1/2
  for c = 3, 1, 2 of a 3D one. Each plane is scanned by
  :func:`~queer.observables.topology.wilson_plane` with ``loop_points`` per
  loop and ``transverse_points`` loops rounded up to an even count, with loops
  added where the Berry phase jumps for at most ``max_refinements`` rounds
  until the winding is resolved and the Z2 flow unambiguous (adaptive
  refinement). Its links are exact diagonal-embedding overlaps that close on the
  first point's states at k + G, which equals the driver's closing phase;
- the Chern number and Z2 are not the loops': a gap of a few meV gathers the
  curvature in a spot that can pass between a loop's points, or between two
  loops, with the wrong sign, in a flow that looks resolved. ``chern``, ``converged``, ``z2`` and
  ``z2_ambiguous`` come from :func:`~queer.observables.topology.chern_cells`,
  whose cells shrink there (``chern_cells``); ``chern_raw`` stays the loops'
  winding, ``z2_crossings`` their count and ``wilson_loops`` their own verdict.
  Where the two differ the flow misses the spot, and a warning says so. A plane
  whose cells tell no Z2 (no Kramers pairs, a Chern number, cells left to
  quarter) keeps the loops' one, ambiguous;
- a 3D model with Z2 reports the strong and weak indices; a 2D model reports
  ``nu``, the first plane's Z2 as computed even when it is ambiguous.

Each plane writes ``Out/wcc_k{c}_{v}.json`` (``t``, ``berry_phase``, ``wcc``,
``gap_midpoints``) and its WCC-flow figure. A Wilson loop QUEER refuses (a
degenerate occupied boundary, a singular link) fails the step with
``queer_numerical_error``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ...observables.result import ObservableResult
from ...observables.topology import chern_cells, topology_planes, trim_points, wilson_plane
from ...physics.topology import kramers_degenerate, plane_axes, z2_indices
from . import occupation as filling
from .plots import new_figure, save_figure
from .results import (
    ERR_NUMERICAL,
    OUT_DIR,
    WARN_FLOW_UNRESOLVED,
    WARN_PLOT_SKIPPED,
    WARN_Z2_FORCED,
    RunnerError,
    write_json_atomic,
)
from .wannier_steps import WannierStepContext

NOT_GAPPED_REASON = (
    "No gapped occupied manifold at E_F (the model is metallic); set "
    "occupied_bands to the band count of an isolated group."
)
Z2_FORCED_WARNING = "Z2 forced on without Kramers degeneracy: it is not a well-defined invariant here."
# Cells of the Chern number along each axis at the start: a multiple of 3 puts K on a corner.
CHERN_CELLS = 60


def step_planes(requested: Any, periodic: Sequence[int]) -> list[tuple[int, float]]:
    """The planes (fixed axis, value) to scan: ``planes`` when given, else :func:`topology_planes`."""
    if requested:
        planes = []
        for entry in requested:
            if isinstance(entry, Mapping):
                planes.append((int(entry.get("fixed_axis", 2)), float(entry.get("value", 0.0))))
            else:
                planes.append((int(entry[0]), float(entry[1])))
        return planes
    return topology_planes(periodic)


def wcc_name(fixed: int, value: float) -> str:
    """``wcc_k{c}_{v}`` of a plane, with ``p`` for the decimal point (``wcc_k3_0p5``)."""
    return f"wcc_k{fixed + 1}_{value:g}".replace(".", "p")


def plane_chern(
    context: WannierStepContext, fixed: int, value: float, occupied: int, z2: bool = False
) -> ObservableResult:
    """The plane's Chern number, and Z2, from cells that shrink where the curvature gathers.

    A refusal is a numerical error.
    """
    name = f"k{fixed + 1}={value:g}"
    options = context.parallel(f"Chern number, {name}", 3, 4 * CHERN_CELLS**2, chunk=4)
    try:
        return chern_cells(
            context.model,
            fixed,
            value,
            occupied_bands=occupied,
            cells=CHERN_CELLS,
            z2=z2,
            execution=options,
        )
    except ValueError as error:
        raise RunnerError(ERR_NUMERICAL, f"The Chern number on the plane {name} failed: {error}") from error


def cells_record(counted: ObservableResult) -> dict[str, Any]:
    """How far the cells of :func:`plane_chern` went, for the results document.

    With ``z2``: the index (None when they tell none), the points of its two lines and
    the part of the circle inside the Kramers pairs of their centres.
    """
    record: dict[str, Any] = {
        "largest_cell": 1.0 / int(counted.metadata["cells"]),
        "computed": int(counted.metadata["computed_cells"]),
        "smallest_cell": float(counted.metadata["smallest_cell"]),
        "largest_cell_flux": float(counted["largest_cell_flux"]),
        "smallest_link": float(counted["smallest_link"]),
    }
    if "z2" in counted.arrays:
        record["z2"] = int(counted["z2"]) if bool(counted["z2_converged"]) else None
        record["line_points"] = [int(points) for points in counted.metadata["line_points"]]
        record["kramers_split"] = float(counted["kramers_split"])
    return record


def flow_warning(plane: Mapping[str, Any]) -> str:
    """Why the Wannier-centre flow of a plane does not carry its Chern number or Z2."""
    name, winding = f"k{plane['fixed_axis'] + 1} = {plane['value']:g}", plane["chern_raw"]
    lost = "Wannier-centre flow and Z2" if plane.get("z2_ambiguous") else "Wannier-centre flow"
    head = f"the Wilson loops on the plane {name} "
    loops = plane["wilson_loops"]
    if loops["converged"] and loops["chern"] == plane["chern"]:
        if loops["z2_ambiguous"]:
            return (
                f"{head}leave Z2 open, and it is {plane['z2']}: do not read it off their {lost}; raise "
                "max_refinements or loop_points"
            )
        return (
            f"{head}give Z2 = {loops['z2']}, but it is {plane['z2']}: the states beside a small gap turn "
            f"between the {plane['loop_points']} points of a loop or between two loops, and their {lost} "
            "misses it; raise loop_points or transverse_points"
        )
    if not loops["converged"]:
        return (
            f"{head}have not settled (winding {winding:+.3f}; the Chern number is {plane['chern']}): do not "
            f"rely on their {lost}; raise max_refinements or loop_points"
        )
    return (
        f"{head}give {loops['chern']}, but the Chern number is {plane['chern']}: the curvature "
        f"beside a small gap passes between the {plane['loop_points']} points of a loop and is missing from "
        f"their {lost}; raise loop_points"
    )


def run_topology(context: WannierStepContext) -> None:
    """Per plane its Wannier-centre flow, Chern number and, with time reversal, Z2."""
    params = context.params
    record = context.record
    occupation = context.resolve_occupation()
    topology: dict[str, Any] = {"occupation": occupation, "planes": []}
    record.results["topology"] = topology
    occupied = occupation.get("n_occ")
    if not occupied:
        topology["applicable"] = False
        topology["reason"] = NOT_GAPPED_REASON
        return
    if not occupation.get("isolated"):
        topology["applicable"] = False
        topology["reason"] = filling.not_isolated_reason(
            occupied, occupation, params.get("isolation_threshold_meV")
        )
        return
    topology["applicable"] = True

    trim_energies = context.model.energies(trim_points(context.periodic)).T
    kramers, split = kramers_degenerate(
        trim_energies, float(params.driver_value("kramers_tol_meV", 1.0)) / 1000.0
    )
    mode = str(params.driver_value("z2", "auto")).lower()
    want_z2 = mode == "on" or (mode == "auto" and context.spinors and kramers)
    topology["time_reversal"] = {
        "spinors": context.spinors,
        "kramers_degenerate_at_trims": kramers,
        "max_kramers_split_meV": split * 1000.0 if math.isfinite(split) else None,
        "z2_computed": want_z2,
    }
    if mode == "on" and not (context.spinors and kramers):
        record.warn(WARN_Z2_FORCED, Z2_FORCED_WARNING)

    loop_points = int(params.driver_value("loop_points", 81))
    transverse = int(params.driver_value("transverse_points", 61))
    refinements = int(params.driver_value("max_refinements", 0))
    tolerance = float(params.driver_value("z2_pos_tol", 0.01))
    z2_by_plane: dict[tuple[int, float], int | None] = {}
    for fixed, value in step_planes(params.get("planes"), context.periodic):
        a, b = plane_axes(fixed)
        # A loop is one task: its points are never split across workers.
        options = context.parallel(
            f"Wilson loops, k{fixed + 1}={value:g}",
            3,
            (transverse + transverse % 2) * loop_points,
            chunk=loop_points,
        )
        try:
            flow = wilson_plane(
                context.model,
                fixed,
                value,
                occupied_bands=occupied,
                loop_points=loop_points,
                transverse_points=transverse,
                max_refinements=refinements,
                z2=want_z2,
                z2_pos_tol=tolerance,
                execution=options,
                refinement="adaptive",
            )
        except ValueError as error:
            raise RunnerError(
                ERR_NUMERICAL, f"Wilson loops on the plane k{fixed + 1} = {value:g} failed: {error}"
            ) from error
        counted = plane_chern(context, fixed, value, occupied, z2=want_z2)
        converged, resolved = bool(counted["converged"]), bool(flow["converged"])
        followed = converged and resolved and int(flow["chern"]) == int(counted["chern"])
        plane: dict[str, Any] = {
            "fixed_axis": fixed,
            "value": value,
            "loop_axis": a,
            "transverse_axis": b,
            "chern": int(counted["chern"]) if converged else None,
            # The loops' winding: no integer when they are unresolved.
            "chern_raw": float(flow["chern_raw"]),
            "max_phase_step": float(flow["max_phase_step"]),
            "converged": converged,
            "transverse_points": int(flow.metadata["transverse_points"]),
            "loop_points": loop_points,
            "wilson_loops": {"chern": int(flow["chern"]) if resolved else None, "converged": resolved},
            "chern_cells": cells_record(counted),
        }
        midpoints = None
        if "z2" in flow.arrays:
            midpoints = flow["gap_midpoints"]
            index = plane["chern_cells"].setdefault("z2", None)  # an odd set has no pairs to count
            loops_z2 = int(flow["z2"])
            plane["wilson_loops"].update(z2=loops_z2, z2_ambiguous=bool(flow["z2_ambiguous"]))
            plane["z2"] = loops_z2 if index is None else index
            plane["z2_ambiguous"] = index is None
            plane["z2_crossings"] = int(flow["z2_crossings"])
            z2_by_plane[(fixed, value)] = index
            followed = followed and index in (None, loops_z2)
        name = wcc_name(fixed, value)
        data_file = f"{OUT_DIR}/{name}.json"
        transverse_values = flow["transverse"]
        write_json_atomic(
            context.workspace / data_file,
            {
                "t": transverse_values,
                "berry_phase": flow["berry_phase"],
                "wcc": flow["wcc"],
                "gap_midpoints": midpoints,
            },
        )
        plane["file"] = data_file
        record.add_output(data_file, f"Wilson loop, k{fixed + 1} = {value:g} (data)", "data")
        plot_wcc(context, name, fixed, value, transverse_values, flow["wcc"], midpoints)
        topology["planes"].append(plane)
        if converged and not followed:
            record.warn(WARN_FLOW_UNRESOLVED, flow_warning(plane))
        context.log(
            f"plane k{fixed + 1}={value}: C={plane['chern']} (loops {plane['chern_raw']:+.4f})"
            + (f", Z2={plane['z2']}" if midpoints is not None else "")
        )

    if want_z2 and len(context.periodic) == 3:
        topology["z2_indices"] = z2_indices(z2_by_plane)
    elif want_z2 and topology["planes"]:
        topology["z2_indices"] = {"nu": topology["planes"][0].get("z2")}


def plot_wcc(
    context: WannierStepContext, name: str, fixed: int, value: float, transverse, wcc, midpoints
) -> None:
    """``wcc_k{c}_{v}.png``: the Wannier charge centres along the transverse axis, with the Z2 midpoints."""
    figure = new_figure((6, 4.5))
    if figure is None:
        return
    a, b = plane_axes(fixed)
    try:
        axes = figure.subplots()
        centres = np.asarray(wcc)
        axes.scatter(
            np.repeat(np.asarray(transverse), centres.shape[1]), centres.ravel(), s=3, color="#0072b2"
        )
        if midpoints is not None:
            axes.plot(
                np.asarray(transverse)[: len(midpoints)],
                midpoints,
                "D",
                ms=3,
                color="#d55e00",
                label="largest-gap midpoint",
            )
            axes.legend(loc="upper right", fontsize=8)
        axes.set_xlim(0, 1)
        axes.set_ylim(0, 1)
        axes.set_xlabel(f"k{b + 1} (loop along k{a + 1})")
        axes.set_ylabel("Wannier charge centre")
        axes.set_title(f"WCC flow, k{fixed + 1} = {value:g}")
        save_figure(
            context.record, figure, f"{name}.png", f"Wannier charge centres, k{fixed + 1} = {value:g}"
        )
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"WCC plot skipped: {error}")
