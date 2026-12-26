"""The QUEER_WANNIER_AHC step: the anomalous Hall conductivity of a Wannier model.

:func:`~queer.observables.integrated.ahc` (direct engine) on the model of
:class:`~queer.compat.generator.wannier_steps.WannierStepContext`, over the energies
``ahc_energy_range_eV`` around E_F in steps of ``ahc_energy_step_meV``:

- **Positions.** ``position_operator`` ``auto`` takes the position matrices of the
  WANNIER run's ``wannier90_tb.dat`` when it is staged and the Wannier centres alone
  otherwise, with a warning; ``full`` refuses to run without the file. The file is
  checked against ``_hr.dat`` and ``_centres.xyz``. Its H is used too, which ``_hr.dat``
  rounds to 1e-6 eV, and the Hermitian part of its positions, as postw90 does.
- **Hops.** Each is shared among the supercell images wannier90 itself chose, from its
  ``_wsvec.dat`` or recomputed by its rule, so that postw90 and WannierBerri integrate
  the same model (:attr:`~queer.compat.generator.wannier_steps.WannierStepContext.image_rule`).
- **Meshes.** The first Gamma-origin mesh has the spacing ``ahc_mesh_spacing_invA``; each
  refinement halves it, at most ``ahc_max_refinements`` times. On every mesh the cells with
  the largest errors are split (:func:`~queer.observables.hall_refinement.refined_hall`)
  until the estimated error near E_F is a third of the tolerance, the mesh of half the
  spacing would cost no more, or the splits have :data:`MAX_MESH_POINTS` points.
  ``ahc_local_refinement`` off leaves the meshes uniform.
- **Convergence.** The step is ``converged`` when the last halving changed every component,
  at every energy within :data:`NEIGHBOURHOOD_EV` of E_F, by no more than the tolerance,
  ``ahc_tolerance_S_cm`` (``ahc_tolerance_e2_h`` for a layer) or ``ahc_tolerance_rel``
  times the largest component at E_F, whichever is larger, and the estimated error is
  below it too. Two meshes can agree and both miss a crossing between their points; the
  estimate counts what such a crossing could carry. A mesh that would not fit in the time
  budget is not started. Without convergence the status is ``not_converged``, with the
  reason and the warning ``ahc_unconverged``; the result is then the finest mesh's.

A 3D model gives the vector (sigma_yz, sigma_zx, sigma_xy) in S/cm; a model periodic in
two directions gives the sheet conductance about its layer normal in e^2/h. The step
writes the ``ahc`` and ``integration`` blocks of ``queer_results.json``, ``Out/ahc.dat``
(rewritten after every mesh, so a killed job keeps the last one) and ``Out/ahc.png``.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ...geometry.lattice import reciprocal_lattice
from ...io.wannier import read_tb
from ...models.wannier import WannierModel
from ...observables.hall_refinement import refined_hall
from ...physics.operators import hermitian_part
from ...physics.validation import NumericalError
from .plots import new_figure, save_figure
from .results import (
    ERR_BAD_PARAMS,
    ERR_NUMERICAL,
    ERR_POSITION_MISMATCH,
    ERR_POSITION_UNAVAILABLE,
    OUT_DIR,
    WARN_AHC_NO_SOC,
    WARN_AHC_UNCONVERGED,
    WARN_PLOT_SKIPPED,
    WARN_POSITION_ANTIHERMITIAN,
    WARN_POSITION_DIAGONAL_ONLY,
    RunnerError,
)
from .wannier_steps import ONSITE_IMAG_TOL_EV, WannierStepContext

TB_FILENAME = "wannier90_tb.dat"
DATA_FILE = f"{OUT_DIR}/ahc.dat"
COMPONENTS = ("yz", "zx", "xy")
# The energies around E_F whose change decides the convergence: one energy can agree by chance.
NEIGHBOURHOOD_EV = 0.05
MAX_ENERGIES = 2001
# The points of one mesh are held at once, and so are those its splits add: at most this many of either,
# as splitting takes up to 1 kB a point.
MAX_MESH_POINTS = 30_000_000
# Matrices of n_orb^2 a k-point holds at once in the batched curvature.
MATRICES_PER_K = 24
# The estimated error to reach on a mesh, as a share of the tolerance: the errors of the two
# meshes that are compared then stay below half of it together.
ERROR_SHARE = 1.0 / 3.0
# What a mesh may cost beyond the time its number of points predicts.
TIME_MARGIN = 1.2
# The checks of the position file, as the quantum-geometry step makes them.
TB_H_TOLERANCE_EV = 2e-6
TB_CENTRE_TOLERANCE_A = 2e-5
TB_LATTICE_TOLERANCE_A = 1e-5
ANTI_HERMITIAN_WARN = 0.15
FULL_POSITION_NOTE = (
    "Full position matrices in the Wannier basis (wannier90_tb.dat, their Hermitian part): the Berry "
    "curvature is complete within the Wannier space, to the finite-difference accuracy of the positions."
)
SIGN = "sigma_ab = -(e^2/hbar) int f Omega_ab d^3k/(2 pi)^3, carrier charge -e"


def energies_around_fermi(params) -> np.ndarray:
    """The energies of the scan against E_F (eV): whole steps inside the range, zero among them."""
    low, high = (float(x) for x in params.driver_value("ahc_energy_range_eV", (-0.5, 0.5)))
    step = float(params.driver_value("ahc_energy_step_meV", 10.0)) * 1e-3
    if not low <= 0.0 <= high:
        raise RunnerError(ERR_BAD_PARAMS, f"ahc_energy_range_eV [{low}, {high}] must contain 0 (E_F)")
    first, last = math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9)
    if last - first + 1 > MAX_ENERGIES:
        raise RunnerError(
            ERR_BAD_PARAMS, f"the energy scan has {last - first + 1} energies (at most {MAX_ENERGIES})"
        )
    return step * np.arange(first, last + 1)


def first_mesh(context: WannierStepContext, spacing: float) -> tuple[int, int, int]:
    """Divisions of the first mesh: at most ``spacing`` (1/A) apart along each periodic axis."""
    lengths = np.linalg.norm(reciprocal_lattice(context.lattice), axis=1)
    n = [max(1, math.ceil(lengths[a] / spacing - 1e-9)) if a in context.periodic else 1 for a in range(3)]
    return n[0], n[1], n[2]


def refined(mesh: tuple[int, int, int], periodic: list[int]) -> tuple[int, int, int]:
    """The mesh with half the spacing along every periodic axis."""
    n = [2 * count if axis in periodic else count for axis, count in enumerate(mesh)]
    return n[0], n[1], n[2]


def tb_operators(context: WannierStepContext) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """H (NR,N,N) and the positions (NR,N,N,3) on the context's table, and their report.

    ``queer_position_mismatch`` when the file is not of the run that wrote ``_hr.dat``.
    """

    def mismatch(text: str) -> RunnerError:
        return RunnerError(ERR_POSITION_MISMATCH, f"{TB_FILENAME}: {text}")

    started = time.time()
    try:
        data = read_tb(context.workspace / TB_FILENAME)
    except (OSError, ValueError) as error:
        raise mismatch(f"unreadable: {error}") from error
    context.record.record_input(TB_FILENAME)
    if data.position is None or data.lattice is None:
        raise mismatch("it holds no position matrices")
    if data.nbnd != context.n_orb:
        raise mismatch(f"num_wann {data.nbnd} differs from _hr.dat's {context.n_orb}")
    off = float(np.abs(data.lattice - context.lattice).max())
    if off > TB_LATTICE_TOLERANCE_A:
        raise mismatch(f"its lattice differs from the .win's by {off:.2e} A")
    degeneracy = {
        tuple(vector): int(count)
        for vector, count in zip(data.translations.tolist(), data.degeneracies, strict=True)
    }
    if degeneracy != context.hr_degeneracy:
        raise mismatch("another R set or other degeneracies than wannier90_hr.dat: not the same run")
    # The context's table is in lexicographic translation order; the file need not be.
    order = np.lexsort(data.translations.T[::-1])
    translations = data.translations[order]
    weight = data.degeneracies[order].astype(float)[:, None, None]
    hopping, positions = data.hopping[order] / weight, data.position[order] / weight[..., None]
    del data
    positions, left_out = hermitian_part(translations, positions)
    if left_out is None:
        raise mismatch("a translation has no opposite one")
    home = int(np.flatnonzero(~translations.any(axis=1))[0])
    diagonal = np.arange(context.n_orb)
    # wannier90 may move a centre by a lattice vector between its files. Across an open direction its
    # single k-plane leaves the phase of an orbital near half the cell undefined, and no k-derivative
    # reads that component: only the periodic directions are compared.
    shift = (positions[home][diagonal, diagonal].real - context.centres) @ np.linalg.inv(context.lattice)
    shift -= np.round(shift)
    open_axes = [axis for axis in range(3) if axis not in context.periodic]
    shift[:, open_axes] = 0.0
    centre_error = float(np.abs(shift @ context.lattice).max())
    if centre_error > TB_CENTRE_TOLERANCE_A:
        raise mismatch(f"r_ii(0) differs from the Wannier centres by {centre_error:.3g} A")
    largest = 0.0
    for index, block in enumerate(positions):
        size = np.abs(block)
        if index == home:
            size[diagonal, diagonal] = 0.0
        largest = max(largest, float(size.max()))
    stack = np.concatenate([hopping[..., None], positions], axis=-1)
    del hopping, positions
    vectors, stack = context.ws_apply(translations, stack)
    if vectors.shape != context.table_R.shape or not np.array_equal(vectors, context.table_R):
        raise mismatch("it unfolds onto another R set than wannier90_hr.dat")
    h_error = float(np.abs(stack[..., 0] - context.table_H).max())
    if h_error > TB_H_TOLERANCE_EV:
        raise mismatch(f"its Hamiltonian differs from wannier90_hr.dat by {h_error * 1e3:.3g} meV")
    relative = left_out / largest if largest > 0 else 0.0
    if relative > ANTI_HERMITIAN_WARN:
        context.record.warn(
            WARN_POSITION_ANTIHERMITIAN,
            f"the position matrices are {relative:.0%} anti-Hermitian before their Hermitian part is taken: "
            "a coarse ab-initio k-mesh; the positions are approximate",
        )
    context.log(
        f"{TB_FILENAME}: H vs hr {h_error * 1e3:.2g} meV, centres {centre_error:.2g} A, anti-Hermitian part "
        f"{left_out:.2g} A of {largest:.2g} A ({time.time() - started:.1f}s)"
    )
    return (
        stack[..., 0],
        stack[..., 1:],
        {
            "mode": "full",
            "source": "wannier90_tb_dat",
            "checks": {
                "h_vs_hr_max_meV": h_error * 1e3,
                "centres_max_A": centre_error,
                "antihermitian_max_A": left_out,
                "antihermitian_rel": relative,
            },
        },
    )


def hall_model(context: WannierStepContext) -> tuple[WannierModel, dict[str, Any]]:
    """The model the step integrates, with the position matrices ``position_operator`` asks for."""
    mode = str(context.params.driver_value("position_operator", "auto"))
    diagonal = {"mode": "diagonal", "source": "wannier90_centres"}
    cutoffs = [key for key in ("min_hopping_norm", "max_distance") if context.params.get(key) is not None]
    if mode == "diagonal":
        return context.model, diagonal
    if cutoffs:
        if mode == "full":
            raise RunnerError(
                ERR_BAD_PARAMS, f"{' and '.join(cutoffs)} apply to position_operator = diagonal only"
            )
        reason = f"{' and '.join(cutoffs)} removes hops, which the position matrices do not follow"
    elif not (context.workspace / TB_FILENAME).exists():
        if mode == "full":
            raise RunnerError(
                ERR_POSITION_UNAVAILABLE,
                f"no {TB_FILENAME}: re-run the WANNIER step (new runs write it by default) or choose "
                "position_operator = diagonal",
            )
        reason = f"the WANNIER job has no {TB_FILENAME}; re-run the WANNIER step for it"
    else:
        hopping, positions, report = tb_operators(context)
        model = WannierModel.from_table(
            context.table_R,
            hopping,
            lattice=context.lattice,
            centres=context.centres,
            position=positions,
            fermi_energy=context.fermi,
            hermitize="average",
            imag_onsite_tol=ONSITE_IMAG_TOL_EV,
        )
        context.results["model"]["approximation"] = FULL_POSITION_NOTE
        context.results["approximation"] = FULL_POSITION_NOTE
        return model, report
    context.record.warn(
        WARN_POSITION_DIAGONAL_ONLY, f"the Wannier centres alone stand for the positions: {reason}"
    )
    return context.model, diagonal


class _Quantity:
    """What the step reports: the bulk vector in S/cm, or a layer's conductance in e^2/h."""

    def __init__(self, context: WannierStepContext):
        self.dimension = len(context.periodic)
        self.plane = tuple(context.periodic) if self.dimension == 2 else (0, 1)
        self.bulk = self.dimension == 3
        self.names = COMPONENTS if self.bulk else ("sheet",)
        self.key = "sigma_S_cm" if self.bulk else "sigma_e2_h"
        self.units = "S/cm" if self.bulk else "e^2/h"
        g = reciprocal_lattice(context.lattice)
        normal = np.cross(g[self.plane[0]], g[self.plane[1]])
        self.normal = normal / np.linalg.norm(normal)
        params = context.params
        self.absolute = float(
            params.driver_value("ahc_tolerance_S_cm", 1.0)
            if self.bulk
            else params.driver_value("ahc_tolerance_e2_h", 0.01)
        )
        self.relative = float(params.get("ahc_tolerance_rel", 0.01))

    def tolerance(self, at_fermi: np.ndarray) -> float:
        return max(self.absolute, self.relative * float(np.abs(at_fermi).max()))


def data_text(offsets: np.ndarray, values: np.ndarray, quantity: _Quantity, mesh, fermi: float) -> str:
    """``Out/ahc.dat``: one line per energy, E - E_F and the components."""
    names = "".join(f"{'sigma_' + name:>18s}" for name in quantity.names)
    lines = [
        f"# anomalous Hall conductivity in {quantity.units}, k-mesh {' x '.join(str(n) for n in mesh)}",
        f"# E_F = {fermi:.6f} eV; {SIGN if quantity.bulk else 'about the layer normal'}",
        f"# {'E-E_F (eV)':>12s}{names}",
    ]
    for offset, row in zip(offsets, values, strict=True):
        lines.append(f"{offset:14.6f}" + "".join(f"{value:18.8f}" for value in row))
    return "\n".join(lines) + "\n"


def run_wannier_ahc(context: WannierStepContext) -> None:
    """Integrate the Hall conductivity on finer and finer meshes until it settles."""
    params, record = context.params, context.record
    started = time.time()
    budget = float(params.driver_value("time_budget_s", 0) or 0)
    offsets = energies_around_fermi(params)
    zero = int(np.argmin(np.abs(offsets)))
    quantity = _Quantity(context)
    if not context.spinors:
        record.warn(
            WARN_AHC_NO_SOC,
            "the Wannier functions are not spinors: without spin-orbit coupling a collinear or nonmagnetic "
            "crystal has no intrinsic anomalous Hall conductivity, and the model holds one spin channel",
        )
    model, position = hall_model(context)
    mus = context.fermi + offsets
    temperature = float(params.driver_value("ahc_temperature_K", 0.0) or 0.0)
    near = np.abs(offsets) <= NEIGHBOURHOOD_EV + 1e-9
    refinements = int(params.get("ahc_max_refinements", 4))
    local = bool(params.get("ahc_local_refinement", True))
    mesh = first_mesh(context, float(params.driver_value("ahc_mesh_spacing_invA", 0.1)))
    growth = 2 ** len(context.periodic)
    if math.prod(mesh) > MAX_MESH_POINTS:
        raise RunnerError(
            ERR_BAD_PARAMS,
            f"ahc_mesh_spacing_invA starts with {math.prod(mesh)} k-points (at most {MAX_MESH_POINTS})",
        )
    levels: list[dict[str, Any]] = []
    values = previous = None
    change = tolerance = error = None
    reason = None
    target = record.workspace / DATA_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    while True:
        points = math.prod(mesh)
        begun = time.time()
        execution = context.parallel(f"AHC {'x'.join(map(str, mesh))}", MATRICES_PER_K, points)
        try:
            result = refined_hall(
                model,
                mesh,
                mus,
                target=lambda values: ERROR_SHARE * quantity.tolerance(values[zero]),
                probes=np.flatnonzero(near),
                max_refined_points=min((growth - 1) * points, MAX_MESH_POINTS) if local else 0,
                temperature_kelvin=temperature,
                dimension=quantity.dimension,
                plane=quantity.plane,
                execution=execution,
                deadline=started + budget if budget else None,
            )
        except (NumericalError, np.linalg.LinAlgError) as failure:
            raise RunnerError(ERR_NUMERICAL, f"the Hall integration failed: {failure}") from failure
        previous, values = values, result.values
        error = float(result.error.max())
        seconds = time.time() - begun
        level: dict[str, Any] = {
            "mesh": list(mesh),
            "points": result.points,
            "refined_cells": result.refined_cells,
            "refinement_depth": result.depth,
            "seconds": round(seconds, 2),
            "at_fermi": dict(zip(quantity.names, values[zero].tolist(), strict=True)),
            "error_estimate": error,
        }
        if previous is not None:
            change = np.abs(values - previous).max(axis=1)
            tolerance = quantity.tolerance(values[zero])
            level["change_near_fermi"] = float(change[near].max())
            level["tolerance"] = tolerance
        levels.append(level)
        target.write_text(data_text(offsets, values, quantity, mesh, context.fermi), encoding="utf-8")
        context.log(
            f"AHC {'x'.join(map(str, mesh))}: {np.round(values[zero], 4).tolist()} {quantity.units} at E_F"
            + ("" if change is None else f", change near E_F {float(change[near].max()):.3g}")
            + f", estimated error {error:.2g}; {result.points} points, {result.refined_cells} cells split"
            + f" ({seconds:.1f}s)"
        )
        if change is not None and tolerance is not None and max(change[near].max(), error) <= tolerance:
            break
        if len(levels) > refinements:
            reason = f"the mesh limit was reached (ahc_max_refinements = {refinements})"
        elif points * growth > MAX_MESH_POINTS:
            reason = f"the next mesh has more than {MAX_MESH_POINTS} k-points"
        elif (
            budget
            and time.time() - started + TIME_MARGIN * growth * seconds * points / result.points > budget
        ):
            reason = f"the next mesh does not fit in the time budget ({budget:.0f} s)"
        if reason is not None:
            break
        mesh = refined(mesh, context.periodic)
    converged = reason is None
    if not converged:
        last = (
            "one mesh only" if change is None else f"the last halving changed it by {change[near].max():.3g}"
        )
        record.warn(
            WARN_AHC_UNCONVERGED,
            f"the Hall conductivity near E_F has not settled: {last} {quantity.units}, "
            f"its estimated error is {error:.3g}; {reason}",
        )
    assert values is not None
    at_fermi = dict(zip(quantity.names, values[zero].tolist(), strict=True))
    record.results["ahc"] = {
        "engine": "direct",
        "status": "converged" if converged else "not_converged",
        "reason": reason,
        "dimension": quantity.dimension,
        "units": quantity.units,
        "temperature_K": temperature,
        "mu_eV": mus.tolist(),
        "energy_offsets_eV": offsets.tolist(),
        "components": list(quantity.names),
        quantity.key: {name: values[:, i].tolist() for i, name in enumerate(quantity.names)},
        "change_last_halving": None if change is None else change.tolist(),
        "error_estimate": error,
        "at_fermi": at_fermi if quantity.bulk else None,
        "at_fermi_e2_h": None if quantity.bulk else at_fermi["sheet"],
        "layer_normal": None if quantity.bulk else quantity.normal.tolist(),
        "position": position,
        "convention": SIGN,
    }
    record.results["integration"] = {
        "mode": "nested_meshes",
        "points": levels[-1]["points"],
        "mesh": levels[-1]["mesh"],
        "refinement": f"{len(levels) - 1} halvings of the first mesh",
        "local_refinement": local,
        "levels": levels,
        "neighbourhood_eV": NEIGHBOURHOOD_EV,
        "tolerance_absolute": quantity.absolute,
        "tolerance_relative": quantity.relative,
    }
    record.add_output(DATA_FILE, f"Anomalous Hall conductivity ({quantity.units})", "data")
    plot_scan(context, offsets, values, change, quantity)


def plot_scan(context: WannierStepContext, offsets, values, change, quantity: _Quantity) -> None:
    """``Out/ahc.png``: the components against the energy, with what the last halving changed as a band."""
    figure = new_figure((6.0, 4.0))
    if figure is None or len(offsets) < 2:
        return
    try:
        axis = figure.subplots()
        colors = ("#0072B2", "#E69F00", "#009E73")
        for index, name in enumerate(quantity.names):
            line = values[:, index]
            label = f"σ$_{{{name}}}$" if quantity.bulk else "σ (about the layer normal)"
            axis.plot(offsets, line, color=colors[index], linewidth=1.5, label=label)
            if change is not None:
                axis.fill_between(
                    offsets, line - change, line + change, color=colors[index], alpha=0.2, linewidth=0
                )
        axis.axvline(0.0, color="#888888", linewidth=0.8, linestyle="--")
        axis.set_xlim(offsets[0], offsets[-1])
        axis.set_xlabel("E − E$_F$ (eV)")
        axis.set_ylabel("Anomalous Hall conductivity (S/cm)" if quantity.bulk else "Hall conductance (e²/h)")
        axis.legend(frameon=False)
        save_figure(context.record, figure, "ahc.png", "Anomalous Hall conductivity")
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"ahc.png skipped: {error}")
