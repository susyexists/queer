"""The model of a Wannier step made to keep exactly the symmetries its run's levels have.

``symmetrize_model`` averages the hopping table over the operations the DFT levels on the run's
own k-points keep (:mod:`queer.physics.model_symmetry`). Unsymmetrised functions and hop images
break them between those k-points by up to meV, which moves or splits nodes a symmetry pins.
The step keeps the table as it was, with a warning, when a function sits off the atoms, the
averaging does not converge or it moves the run's own levels.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from ...io.wannier import site_positions
from ...physics.model_symmetry import function_cells, shift_hops, space_operations, symmetrize
from .estimators import band_deviation, comparison_window
from .mesh_symmetry import MESH_TOLERANCE_MEV
from .results import WARN_MODEL_NOT_SYMMETRIZED

if TYPE_CHECKING:
    from .wannier_steps import WannierStepContext

# An averaged table this far from mapping onto itself (relative) did not settle into a group.
SETTLED = 1e-8


def symmetrize_model(context: WannierStepContext) -> dict[str, Any]:
    """Average ``context``'s table over the run's symmetries and rebuild its model, or say why not."""
    started = time.time()
    block: dict[str, Any] = {"applied": False}
    context.results["model_symmetrization"] = block
    reason = _refusal(context)
    if reason is None:
        block.update(_averaged(context))
        reason = block.pop("reason", None)
    if reason is not None:
        block["reason"] = reason
        context.record.warn(WARN_MODEL_NOT_SYMMETRIZED, f"The model was not symmetrised: {reason}")
    block["seconds"] = round(time.time() - started, 1)
    context.log(
        f"model symmetrisation: {'applied' if block['applied'] else 'not applied'}, "
        f"{len(block.get('operations', []))} operations ({block['seconds']:.1f}s)"
    )
    return block


def _refusal(context: WannierStepContext) -> str | None:
    if len(context.periodic) != 3:
        return "only a model periodic in three directions is symmetrised."
    if not len(context.atoms):
        return "neither the centres file nor the structure lists the atoms."
    return None


def _averaged(context: WannierStepContext) -> dict[str, Any]:
    mesh = context.win.mp_grid
    if not mesh:
        return {"reason": "the .win file gives no mp_grid, so the run's own k-points are unknown."}
    lattice = np.asarray(context.lattice, float)
    places, atom_of = site_positions(context.centres, context.atoms, lattice)
    if np.any(atom_of < 0):
        return {
            "reason": f"{int(np.count_nonzero(atom_of < 0))} Wannier functions sit between atoms, where no "
            "operation of the crystal can be told to carry them."
        }
    cells = function_cells(places, atom_of, context.atoms, lattice)
    shifts = cells[None, :, :] - cells[:, None, :]
    vectors, matrices = shift_hops(context.table_R, context.table_H, shifts)
    atoms = np.asarray(context.atoms, float) @ np.linalg.inv(lattice)
    sites = [np.flatnonzero(atom_of == a) for a in range(len(atoms))]
    window = comparison_window(context.windows, context.fermi)

    def levels(stack):
        return np.linalg.eigvalsh(stack) - context.fermi

    def judge(moved, own) -> float:
        deviation = band_deviation(moved, own, window)
        return float(deviation.get("in_window_rms_meV", deviation["rms_meV"]))

    try:
        result = symmetrize(
            vectors,
            matrices,
            atoms[atom_of],
            sites,
            space_operations(lattice, atoms, context.atom_species),
            mesh,
            levels,
            judge,
            MESH_TOLERANCE_MEV,
        )
    except ValueError as error:  # an inconsistency the averaging found: the step goes on unsymmetrised
        return {"reason": str(error)}
    report: dict[str, Any] = dict(result.report, tolerance_meV=MESH_TOLERANCE_MEV)
    moved = (result.positions - atoms[atom_of]) @ lattice
    report["atom_shift_A"] = float(np.linalg.norm(moved, axis=1).max())
    if len(result.operations) == 1:
        return dict(report, reason="the run's levels keep no operation besides the identity.")
    if report["residual"] > SETTLED:
        return dict(report, reason=f"the averaging did not settle (residual {report['residual']:.1e}).")
    if report["mesh_shift_meV"] > MESH_TOLERANCE_MEV:
        return dict(
            report,
            reason=f"averaging moved the run's own levels by {report['mesh_shift_meV']:.2f} meV (rms), more "
            f"than the {MESH_TOLERANCE_MEV} meV its symmetries are judged by.",
        )
    context.table_R, context.table_H = shift_hops(result.translations, result.hopping, -shifts)
    context.rebuild_model()
    context.results["model"].update(
        n_R_model=int(len(context.table_R)), cutoffs=dict(context.model.metadata["cutoffs"])
    )
    report["applied"] = True
    report["symmetry_after"] = context.model_symmetry()
    return report
