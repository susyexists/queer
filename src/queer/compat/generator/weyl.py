"""The QUEER_WEYL step: the Weyl points of a 3D Wannier model.

:func:`~queer.observables.nodes.weyl_points` on the model of
:class:`~queer.compat.generator.wannier_steps.WannierStepContext`, for the band
pair (N, N+1):

- **N** is ``occupied_bands`` when set, else the charge-neutral filling the DFT
  run's NELECT implies, verified against the staged ``.eig``
  (:meth:`~WannierStepContext.electron_count`). A semimetal has no isolated
  filled set, so the count at E_F is never used: without either, or for a
  model that is not periodic in 3D, the step reports ``applicable: false``.
- **The search** runs on the step's worker plan with ``weyl_mesh_spacing_invA``,
  ``weyl_gap_tol_meV``, ``weyl_symmetry`` and ``weyl_sym_tol_meV``,
  ``weyl_offset_pass``, ``weyl_refine_factor``, ``weyl_max_seeds``,
  ``weyl_chirality_radius_invA`` and ``weyl_energy_window_eV`` (relative to
  E_F). It stops with ``queer_time_budget`` once ``time_budget_s`` is spent.

The step writes the ``weyl`` block of ``queer_results.json`` (status and its
reasons, counts by class, net chirality, orbits, E_F and the model's
charge-neutral level), ``Out/weyl_nodes.json`` (every node: fractional and
Cartesian k, energy against E_F and the charge-neutral level, gap, chirality
from the flux and from sign det J, class, type, velocities and the flux cube)
and ``Out/weyl_nodes_bz.png``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ...observables.nodes import CLASSES, weyl_points
from .plots import new_figure, save_figure
from .results import (
    ERR_BAD_PARAMS,
    ERR_NUMERICAL,
    ERR_TIME_BUDGET,
    OUT_DIR,
    WARN_PLOT_SKIPPED,
    RunnerError,
    write_json_atomic,
)
from .wannier_steps import WannierStepContext

NODES_FILE = f"{OUT_DIR}/weyl_nodes.json"
CHECKPOINT_FILE = f"{OUT_DIR}/weyl_nodes_checkpoint.json"
ORIGINS = ("primary", "offset", "symmetry")
# Matrices of n_orb^2 a k-point holds at once in the search (H, its three
# derivatives and the eigenvectors).
MATRICES_PER_K = 8


def settings(params) -> dict[str, Any]:
    """The search options from the step settings (``params.get``: false and zero are real values)."""
    window = params.get("weyl_energy_window_eV")
    return {
        "mesh_spacing": float(params.get("weyl_mesh_spacing_invA", 0.03)),
        "gap_tol": float(params.get("weyl_gap_tol_meV", 0.001)) * 1e-3,
        "symmetry": bool(params.get("weyl_symmetry", True)),
        "sym_tol": float(params.get("weyl_sym_tol_meV", 10.0)) * 1e-3,
        "offset_pass": bool(params.get("weyl_offset_pass", True)),
        "refine_factor": int(params.get("weyl_refine_factor", 4)),
        "max_seeds": int(params.get("weyl_max_seeds", 4000)),
        "chirality_radius": float(params.get("weyl_chirality_radius_invA", 0.02)),
        "energy_window": None if window is None else (float(window[0]), float(window[1])),
    }


def filling(context: WannierStepContext) -> tuple[int | None, dict[str, Any]]:
    """N and where it came from: ``occupied_bands``, else the verified electron count."""
    chosen = context.params.get("occupied_bands")
    if chosen:
        return int(chosen), {"n_occ": int(chosen), "source": "occupied_bands"}
    count = context.electron_count()
    info: dict[str, Any] = {"n_occ": None, "source": None, "electron_count": count}
    if count and count.get("verified") and count.get("n_occ"):
        info.update(n_occ=int(count["n_occ"]), source="electron_count")
        return int(count["n_occ"]), info
    return None, info


def run_weyl(context: WannierStepContext) -> None:
    """Nodes of the pair (N, N+1), their chiralities, orbits and types."""
    params = context.params
    record = context.record
    started = time.time()
    block: dict[str, Any] = {"applicable": False}
    record.results["weyl"] = block
    if len(context.periodic) != 3:
        block["reason"] = (
            f"Weyl points are nodes of a 3D band structure; the model is periodic along "
            f"{list(context.periodic)} only."
        )
        return
    n_occ, occupation = filling(context)
    block["occupation"] = occupation
    if n_occ is None:
        why = (occupation.get("electron_count") or {}).get("reason") or "NELECT of the DFT run is unknown"
        block["reason"] = (
            f"No band count: {why}. A semimetal's filling cannot be read at E_F; set occupied_bands."
        )
        return
    if not 1 <= n_occ < context.n_orb:
        block["reason"] = f"N = {n_occ} leaves no band pair (N, N+1) in a {context.n_orb}-band model."
        return
    options = settings(params)
    budget = float(params.driver_value("time_budget_s", 0) or 0)
    spacing = options["mesh_spacing"]
    reciprocal = np.asarray(context.model.g_vec, dtype=float)
    points = int(np.prod([max(2, np.ceil(np.linalg.norm(b) / spacing)) for b in reciprocal]))
    execution = context.parallel("Weyl node search", MATRICES_PER_K, points)

    def checkpoint(state: dict[str, Any]) -> None:
        # The touching points reach the disk before any chirality: a killed job keeps them.
        write_json_atomic(
            context.workspace / CHECKPOINT_FILE,
            {
                "stage": state["stage"],
                "band_pair": state["band_pair"],
                "k_frac": np.asarray(state["kpoints"], float),
                "k_cart_invA": np.asarray(state["kpoints_cartesian"], float),
                "energy_eV": np.asarray(state["energy"], float),
                "gap_eV": np.asarray(state["gap"], float),
                "note": "touching points before chirality; weyl_nodes.json replaces this file",
            },
        )

    try:
        result = weyl_points(
            context.model,
            occupied_bands=n_occ,
            execution=execution,
            deadline=started + budget if budget else None,
            log=context.log,
            checkpoint=checkpoint,
            **options,
        )
    except TimeoutError as error:
        raise RunnerError(
            ERR_TIME_BUDGET, f"{error} ({budget:.0f} s); a coarser weyl_mesh_spacing_invA finishes sooner"
        ) from None
    except np.linalg.LinAlgError as error:
        raise RunnerError(ERR_NUMERICAL, f"the node search failed: {error}") from error
    except ValueError as error:
        raise RunnerError(ERR_BAD_PARAMS, f"the node search refused its settings: {error}") from error
    nodes = node_records(result)
    meta = result.metadata
    cnp = meta["charge_neutral"]
    counted = [n for n in nodes if n["class"] in ("weyl", "higher_order")]
    energies = [n["energy_eV"] for n in counted]
    block.update(
        applicable=True,
        status=meta["status"],
        reasons=meta["reasons"],
        exhaustive=meta["exhaustive"],
        band_pair=meta["band_pair"],
        n_nodes=len(counted),
        counts=meta["counts"],
        net_chirality=meta["net_chirality"],
        net_chirality_scope=meta["net_chirality_scope"],
        chirality_from_local_model=sum(1 for n in nodes if n["chirality_source"] == "local_model"),
        skipped_stages=meta["skipped_stages"],
        sym_tol_used_eV=meta["sym_tol_used_eV"],
        pair_gap_median_eV=meta["pair_gap_median_eV"],
        n_type_ii=sum(1 for n in counted if n["type"] == "II"),
        energy_range_eV=[min(energies), max(energies)] if energies else None,
        fermi_energy_eV=meta["fermi_energy_eV"],
        charge_neutral=cnp,
        orbits=meta["orbits"],
        nodal_lines=meta["nodal_lines"],
        mesh=meta["mesh"],
        seeds=meta["seeds"],
        offset_new=meta["offset_new"],
        operations=len(meta["operations"]),
        operations_kept=meta["operations_kept"],
        missing_images=meta["missing_images"],
        settings={**options, "energy_window": meta["energy_window_eV"]},
        timings=meta["timings"],
        chirality_convention=meta["chirality_convention"],
        seconds=time.time() - started,
    )
    write_json_atomic(
        context.workspace / NODES_FILE,
        {
            "nodes": nodes,
            "reciprocal_vectors_invA": np.asarray(context.model.g_vec, float),
            "lattice_vectors_A": np.asarray(context.model.lattice, float),
            "operations": meta["operations"],
            "avoided": meta["avoided"],
            "conventions": {
                "k_frac": "reduced coordinates of the model's reciprocal vectors, centred in [-1/2, 1/2)",
                "k_cart_invA": "Cartesian, the image closest to Gamma (2 pi included)",
                "energy_eV": "relative to the step's E_F",
                "energy_cnp_eV": "relative to the model's charge-neutral level on the scan mesh",
                "chirality": meta["chirality_convention"],
                "chirality_source": "flux: the integer surface flux; local_model: sign det J of the "
                "two-band model at the node (no flux was had); none: undetermined",
                "type": "II when |J^-T t| > 1 (the cone tips over), I otherwise",
            },
        },
    )
    (context.workspace / CHECKPOINT_FILE).unlink(missing_ok=True)
    record.add_output(NODES_FILE, "Weyl points (data)", "data")
    plot_nodes(context, nodes)
    context.log(
        f"Weyl points: {len(counted)} nodes in pair {meta['band_pair']}, net chirality "
        f"{meta['net_chirality']}, {meta['counts']['nodal_line']} nodal-line points, {meta['status']}"
    )


def node_records(result) -> list[dict[str, Any]]:
    """One JSON record per touching point of the search result."""
    cnp = result.metadata["charge_neutral"]
    shift = cnp["energy_eV"] if cnp.get("valid") else None
    nodes = []
    for i in range(len(result["energy"])):
        cls = CLASSES[int(result["node_class"][i])]
        ratio = float(result["type_ii_ratio"][i])
        energy = float(result["energy"][i])
        nodes.append(
            {
                "index": i,
                "orbit": int(result["orbit"][i]),
                "class": cls,
                "chirality": int(result["chirality"][i]),
                "chirality_det_J": int(result["chirality_det"][i]),
                "chirality_resolved": bool(result["chirality_resolved"][i]),
                "chirality_source": result.metadata["chirality_sources"][int(result["chirality_source"][i])],
                "larger_surface_differs": bool(result["larger_surface_differs"][i]),
                "k_frac": [float(x) for x in result["kpoints"][i]],
                "k_cart_invA": [float(x) for x in result["kpoints_cartesian"][i]],
                "energy_eV": energy,
                "energy_cnp_eV": None if shift is None else energy - shift,
                "gap_eV": float(result["gap"][i]),
                "type": None
                if cls == "nodal_line" or not np.isfinite(ratio)
                else ("II" if ratio > 1 else "I"),
                "type_ii_ratio": ratio,
                "velocity_eV_A": [float(x) for x in result["velocity"][i]],
                "tilt_eV_A": [float(x) for x in result["tilt"][i]],
                "multifold": bool(result["multifold"][i]),
                "isolation_below_eV": float(result["isolation_below"][i]),
                "isolation_above_eV": float(result["isolation_above"][i]),
                "cube_half_edge_invA": float(result["cube_half_edge"][i]),
                "flux_mesh": int(result["flux_mesh"][i]),
                "surface_gap_eV": float(result["surface_gap"][i]),
                "found_by": ORIGINS[int(result["origin"][i])],
            }
        )
    return nodes


# Red and blue poles (validated for colour-blind separation); the marker shape repeats the sign.
STYLE = {1: ("#ec4647", "^", "chirality > 0"), -1: ("#257de0", "v", "chirality < 0")}
NEUTRAL = "#8c8c8c"
SHARED = ("#5b4a8a", "D", "+ and - share the projection")


def shared_projection(points: np.ndarray, sign: np.ndarray, tol: float) -> np.ndarray:
    """Which projected points coincide with a point of the opposite chirality sign.

    Mirror partners of opposite charge project onto one point, where either marker would hide the other.
    """
    if len(points) > 4000:
        return np.zeros(len(points), dtype=bool)
    near = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1) <= tol
    opposite = (sign[:, None] * sign[None, :]) < 0
    return np.asarray((near & opposite).any(axis=1))


def plot_nodes(context: WannierStepContext, nodes: list[dict[str, Any]]) -> None:
    """Three Cartesian projections of the nodes, coloured and shaped by the sign of the chirality."""
    if not nodes:
        return
    figure = new_figure((12, 4.8))
    if figure is None:
        return
    try:
        figure.set_layout_engine("constrained")
        k = np.asarray([n["k_cart_invA"] for n in nodes])
        sign = np.sign([n["chirality"] if n["class"] in ("weyl", "higher_order") else 0 for n in nodes])
        size = np.where(np.abs([n["chirality"] for n in nodes]) > 1, 150, 70)
        # One symmetric range for every panel, so distances read alike across them.
        limit = 1.15 * max(float(np.abs(k).max()), 0.05)
        axes = figure.subplots(1, 3)
        legend: dict[str, Any] = {}
        for ax, (a, b) in zip(axes, ((0, 1), (0, 2), (1, 2)), strict=True):
            other = sign == 0
            shared = shared_projection(k[:, (a, b)], sign, 2e-3 * limit)
            if other.any():
                ax.scatter(
                    k[other, a], k[other, b], s=14, color=NEUTRAL, label="uncounted (line, unresolved)"
                )
            series = [(sign == value) & ~shared for value in STYLE] + [shared]
            for mask, (color, marker, label) in zip(series, (*STYLE.values(), SHARED), strict=True):
                if mask.any():
                    ax.scatter(
                        k[mask, a],
                        k[mask, b],
                        s=size[mask],
                        color=color,
                        marker=marker,
                        edgecolors="white",
                        linewidths=1.5,
                        label=label,
                    )
            for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
                legend.setdefault(label, handle)
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_aspect("equal")
            ax.set_xlabel(f"k{'xyz'[a]} (1/A)")
            ax.set_ylabel(f"k{'xyz'[b]} (1/A)")
            ax.grid(color="#e5e5e5", linewidth=0.6)
            ax.set_axisbelow(True)
        figure.legend(
            list(legend.values()), list(legend), loc="outside lower center", ncols=len(legend), fontsize=8
        )
        figure.suptitle(
            f"{len(nodes)} nodes of the band pair, projected (larger markers: |chirality| > 1)", fontsize=10
        )
        save_figure(context.record, figure, "weyl_nodes_bz.png", "Weyl points in the Brillouin zone")
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"weyl_nodes_bz.png skipped: {error}")
