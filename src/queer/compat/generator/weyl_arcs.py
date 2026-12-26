"""Fermi arcs of a QUEER_WEYL run: surface spectral weight at one energy over a plane's surface zone.

Opt-in with ``weyl_arc_surface`` = (h, k, l) of the model's own reciprocal basis. After the node
search the model is re-expressed in a cell stacked along that plane and cleaved at the widest gap
between its atomic layers (:func:`queer.observables.arcs.surface_cell`; each Wannier function goes
with the atom its hops are placed by). At ``weyl_arc_energy_eV`` (vs E_F, default 0) on a
``weyl_arc_mesh`` x ``weyl_arc_mesh`` grid over the surface zone, Sancho-Rubio decimation gives the
weight of the outermost principal layer of both faces the cleave leaves, ``surface`` (outward
normal along h b1 + k b2 + l b3) and ``opposite``, and of the bulk, broadened by
``weyl_arc_eta_meV``. The run's counted nodes are projected into the zone, one group per band pair
and place, with their net chirality: the net number of arcs that end there. Arcs of one pair live in
that pair's gap, so ends are counted pair by pair, and the figure marks the pair with the node
nearest the map's energy.

Writes ``Out/weyl_arcs.json`` and ``Out/weyl_arcs.png`` and the ``weyl.arcs`` block. A map that
cannot be made, or that a few timed k-points say would not finish within what is left of
``time_budget_s``, warns ``weyl_arcs_skipped`` and leaves the nodes as found.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from ...observables.arcs import project_nodes, surface_cell, surface_spectra
from .memory import model_fixed_bytes
from .plots import new_figure, save_figure
from .results import ERR_BAD_PARAMS, OUT_DIR, WARN_PLOT_SKIPPED, RunnerError, write_json_atomic
from .wannier_steps import WannierStepContext

ARCS_FILE = f"{OUT_DIR}/weyl_arcs.json"
WARN_ARCS_SKIPPED = "weyl_arcs_skipped"
# Matrices of a principal layer's size one k-point holds: its blocks, the decimation's work and
# three Green functions.
ARC_MATRICES_PER_K = 12
# A cost estimate samples k-points until they take this long.
SAMPLE_SECONDS = 0.25
# Nodes closer than this in the surface zone (1/Angstrom) land together.
PROJECTION_TOLERANCE_INVA = 1e-3
COUNTED = ("weyl", "higher_order")


def arc_settings(params) -> dict[str, Any] | None:
    """The arc map's options, or None when no surface was asked for."""
    surface = params.get("weyl_arc_surface")
    if surface is None or (isinstance(surface, (list, tuple)) and len(surface) == 0):
        return None
    try:
        miller = tuple(int(round(float(x))) for x in surface)
    except (TypeError, ValueError) as error:
        raise RunnerError(ERR_BAD_PARAMS, f"weyl_arc_surface must be three integers: {error}") from error
    if len(miller) != 3 or miller == (0, 0, 0):
        raise RunnerError(ERR_BAD_PARAMS, "weyl_arc_surface must be three integers, not all zero")
    mesh = int(params.get("weyl_arc_mesh", 151))
    eta = float(params.get("weyl_arc_eta_meV", 2.0)) * 1e-3
    if mesh < 11 or eta <= 0:
        raise RunnerError(ERR_BAD_PARAMS, "weyl_arc_mesh must be at least 11 and weyl_arc_eta_meV positive")
    return {
        "miller": miller,
        "energy": float(params.get("weyl_arc_energy_eV", 0.0)),
        "mesh": mesh,
        "eta": eta,
    }


def zone_grid(mesh: int) -> tuple[np.ndarray, np.ndarray]:
    """The surface zone's axis samples (fractional, both edges included) and its points, k1 fastest."""
    axis = np.linspace(-0.5, 0.5, mesh)
    k1, k2 = np.meshgrid(axis, axis, indexing="xy")
    return axis, np.column_stack([k1.ravel(), k2.ravel()])


def _seconds_per_point(cell, points, options) -> float:
    """Mean wall time of one k-point of the map on one worker, from a sample spread over ``points``."""

    def seconds(count: int) -> float:
        sample = points[np.linspace(0, len(points) - 1, count).astype(int)]
        begin = time.perf_counter()
        surface_spectra(cell, sample, [options["energy"]], eta=options["eta"])
        return time.perf_counter() - begin

    # The first call pays for set-up, which on a small model is many times the point itself.
    count, elapsed = 1, seconds(1)
    while elapsed < SAMPLE_SECONDS and count < len(points):
        count = min(4 * count, len(points))
        elapsed = seconds(count)
    return elapsed / count


def run_arcs(context: WannierStepContext, nodes_file, step_started: float) -> None:
    """The arc map of ``weyl_arc_surface`` with the nodes of ``nodes_file`` projected into it.

    ``step_started`` is when the step began, against which ``time_budget_s`` is counted.
    """
    options = arc_settings(context.params)
    if options is None:
        return
    record = context.record
    started = time.time()
    budget = float(context.params.driver_value("time_budget_s", 0) or 0)
    try:
        nodes = [
            n
            for n in json.loads(nodes_file.read_text())["nodes"]
            if n["class"] in COUNTED and n.get("chirality")
        ]
        planes = context.atoms if len(context.atoms) else None
        cell = surface_cell(
            context.model, options["miller"], positions=context.image_positions, planes=planes
        )
        axis, points = zone_grid(options["mesh"])
        execution = context.parallel(
            f"Fermi arcs on ({' '.join(map(str, options['miller']))}), {cell.nbnd} orbitals a principal layer",
            ARC_MATRICES_PER_K,
            len(points),
            n_orb=cell.nbnd,
            fixed_bytes=model_fixed_bytes(len(cell.translations), int(cell.hopping.shape[1])),
        )
        if budget:
            # A principal layer grows with the longest hop along t; a few points say what the map costs.
            needed = _seconds_per_point(cell, points, options) * len(points) / execution.workers
            left = step_started + budget - time.time()
            if needed > left:
                record.warn(
                    WARN_ARCS_SKIPPED,
                    f"the Fermi-arc map would take about {needed:.0f} s on {execution.workers} workers "
                    f"({cell.nbnd} orbitals a principal layer), more than the {max(left, 0):.0f} s left of "
                    "time_budget_s; a smaller weyl_arc_mesh shortens it as its square",
                )
                return
        spectra = surface_spectra(cell, points, [options["energy"]], eta=options["eta"], execution=execution)
        groups = []
        for pair in sorted({tuple(n["band_pair"]) for n in nodes}):
            members = [n for n in nodes if tuple(n["band_pair"]) == pair]
            for group in project_nodes(
                cell,
                [m["k_frac"] for m in members],
                [m["chirality"] for m in members],
                tolerance_invA=PROJECTION_TOLERANCE_INVA,
            ):
                group["members"] = [members[i]["index"] for i in group["members"]]
                group["band_pair"] = list(pair)
                group["energy_eV"] = float(
                    np.mean([n["energy_eV"] for n in members if n["index"] in group["members"]])
                )
                groups.append(group)
        pairs = pair_counts(nodes, groups, options["energy"])
    except (ValueError, np.linalg.LinAlgError, RuntimeError) as error:
        record.warn(WARN_ARCS_SKIPPED, f"the Fermi-arc map was not made: {error}")
        return
    shape = (options["mesh"], options["mesh"])
    faces = {face: np.asarray(spectra[face][0]).reshape(shape) for face in ("surface", "opposite", "bulk")}
    summary = {
        "miller": list(options["miller"]),
        "basis": cell.basis.tolist(),
        "cut": cell.cut,
        "principal_layer_cells": cell.layers,
        "energy_eV": options["energy"],
        "eta_eV": options["eta"],
        "mesh": options["mesh"],
        "band_pair": pairs[0]["band_pair"] if pairs else None,
        "projected_nodes": pairs[0]["projected_nodes"] if pairs else 0,
        "arc_ends": pairs[0]["arc_ends"] if pairs else 0,
        "pairs": pairs,
        "largest_iterations": int(np.max(spectra["iterations"])),
        "seconds": time.time() - started,
        "file": ARCS_FILE,
    }
    record.results.setdefault("weyl", {})["arcs"] = summary
    write_json_atomic(
        context.workspace / ARCS_FILE,
        {
            **summary,
            "lattice_vectors_A": cell.lattice,
            "plane_frame": cell.plane_frame,
            "plane_reciprocal_invA": cell.plane_reciprocal,
            "k_axis": axis,
            "surface": np.round(faces["surface"], 6),
            "opposite": np.round(faces["opposite"], 6),
            "bulk": np.round(faces["bulk"], 6),
            "nodes": groups,
            "conventions": {
                "basis": "rows u, v, t: integer combinations of the model's lattice vectors; u and v span the "
                "plane, t leaves it (h t1 + k t2 + l t3 = 1)",
                "cut": "the cleave, as a fraction of t from the cell origin; every orbital lies in [cut, cut + 1)",
                "k_axis": "fractional coordinate along each of the surface zone's reciprocal vectors; maps are "
                "[k2][k1]",
                "surface": "states/eV in the outermost principal layer of the face whose outward normal is "
                "h b1 + k b2 + l b3",
                "opposite": "the same for the other face of the cleave",
                "bulk": "the same for a principal layer deep inside",
                "plane_reciprocal_invA": "the zone's reciprocal vectors (rows, 2 pi included) in plane_frame, "
                "whose rows are Cartesian unit vectors in the plane, the first along u",
                "nodes": "the counted nodes of each band pair projected into the zone (k_plane fractional in "
                "[-1/2, 1/2), k_cart_invA in plane_frame), coincident ones merged; net_chirality is the net "
                "number of arcs that end there",
                "energy_eV": "relative to the step's E_F",
                "band_pair": "the pair with the node nearest the map's energy: projected_nodes and arc_ends are "
                "its counts, and pairs lists every pair, nearest first",
            },
        },
    )
    record.add_output(ARCS_FILE, "Fermi arcs (data)", "data")
    marked = [g for g in groups if g["band_pair"] == summary["band_pair"]]
    plot_arcs(context, cell, axis, faces, marked, options)
    context.log(
        f"Fermi arcs on ({' '.join(map(str, options['miller']))}) at E_F{options['energy']:+.3f} eV: "
        f"bands {summary['band_pair']}, {summary['projected_nodes']} projected node groups, "
        f"{summary['arc_ends']} arc ends ({summary['seconds']:.0f}s)"
    )


def pair_counts(nodes, groups, energy: float) -> list[dict[str, Any]]:
    """Projected groups and arc ends of each band pair, the pair with the node nearest ``energy`` first."""
    counts = []
    for pair in sorted({tuple(n["band_pair"]) for n in nodes}):
        mine = [g for g in groups if tuple(g["band_pair"]) == pair]
        counts.append(
            {
                "band_pair": list(pair),
                "projected_nodes": len(mine),
                "arc_ends": sum(abs(g["net_chirality"]) for g in mine),
                "nearest_node_eV": min(
                    (n["energy_eV"] - energy for n in nodes if tuple(n["band_pair"]) == pair), key=abs
                ),
            }
        )
    return sorted(counts, key=lambda c: abs(c["nearest_node_eV"]))


def _neighbours(reciprocal) -> np.ndarray:
    """The reciprocal vectors whose bisectors bound the zone of a reduced plane basis."""
    steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    return np.array(steps) @ np.asarray(reciprocal, float)


def zone_outline(reciprocal) -> np.ndarray:
    """Corners (1/A) of the plane's Wigner-Seitz zone, counterclockwise."""
    vectors = _neighbours(reciprocal)
    half = 0.5 * np.sum(vectors**2, axis=1)
    slack = 1e-9 * float(np.max(half))
    corners: list[np.ndarray] = []
    for i in range(len(vectors)):
        for j in range(i):
            pair = vectors[[i, j]]
            if abs(np.linalg.det(pair)) < slack:
                continue
            corner = np.linalg.solve(pair, half[[i, j]])
            inside = np.all(vectors @ corner <= half + slack)
            if inside and all(np.linalg.norm(corner - c) > 1e-6 for c in corners):
                corners.append(corner)
    return np.array(sorted(corners, key=lambda c: np.arctan2(c[1], c[0])))


def zone_images(k_plane, reciprocal) -> np.ndarray:
    """Every image (1/A) of a fractional point inside the zone; one on its edge appears on each edge it touches."""
    vectors = _neighbours(reciprocal)
    half = 0.5 * np.sum(vectors**2, axis=1)
    shifts = np.array([(a, b) for a in range(-2, 3) for b in range(-2, 3)])
    images = (np.asarray(k_plane, float) + shifts) @ np.asarray(reciprocal, float)
    return images[np.all(images @ vectors.T <= half + 1e-5 * np.sqrt(half), axis=1)]


def plot_arcs(context, cell, axis, faces, groups, options) -> None:
    """Both faces' weight over the zone on a log scale, the projected nodes marked by net chirality."""
    figure = new_figure((11, 5))
    if figure is None:
        return
    try:
        from matplotlib.colors import LogNorm
        from matplotlib.patches import Polygon

        from .weyl import NEUTRAL, STYLE

        figure.set_layout_engine("constrained")
        k1, k2 = np.meshgrid(axis, axis, indexing="xy")
        cart = np.stack([k1, k2], axis=-1) @ cell.plane_reciprocal
        outline = zone_outline(cell.plane_reciprocal)
        shifts = np.concatenate([np.zeros((1, 2)), _neighbours(cell.plane_reciprocal)])
        floor = max(float(np.percentile(faces["bulk"], 5)), 1e-3)
        top = max(float(max(faces["surface"].max(), faces["opposite"].max())), 10 * floor)
        miller = "".join(f"{x}" if x >= 0 else f"-{-x}" for x in options["miller"])
        for ax, face, title in zip(
            figure.subplots(1, 2),
            ("surface", "opposite"),
            (f"({miller}) face", "opposite face"),
            strict=True,
        ):
            zone = ax.add_patch(Polygon(outline, fill=False, edgecolor="black", linewidth=1.0, zorder=2))
            # The map covers one reciprocal cell: its images fill the zone, which clips them.
            for shift in shifts:
                mesh = ax.pcolormesh(
                    cart[..., 0] + shift[0],
                    cart[..., 1] + shift[1],
                    np.clip(faces[face], floor, None),
                    norm=LogNorm(vmin=floor, vmax=top),
                    cmap="inferno",
                    shading="gouraud",
                    rasterized=True,
                )
                mesh.set_clip_path(zone)
            for group in groups:
                charge = group["net_chirality"]
                color, marker, _ = STYLE.get(int(np.sign(charge)), (NEUTRAL, "o", ""))
                images = zone_images(group["k_plane"], cell.plane_reciprocal)
                ax.scatter(
                    images[:, 0],
                    images[:, 1],
                    s=90 if abs(charge) > 1 else 50,
                    color=color,
                    marker=marker,
                    edgecolors="white",
                    linewidths=1.2,
                    clip_on=False,
                    zorder=3,
                )
            reach = 1.04 * np.abs(outline).max(axis=0)
            ax.set(xlim=(-reach[0], reach[0]), ylim=(-reach[1], reach[1]), aspect="equal")
            ax.set_xlabel("k along u (1/A)")
            ax.set_ylabel("k in plane, normal to u (1/A)")
            ax.set_title(f"{title}, E - E_F = {1e3 * options['energy']:+.0f} meV", fontsize=10)
        figure.colorbar(mesh, ax=figure.axes, shrink=0.8, label="states/eV (outermost principal layer)")
        save_figure(context.record, figure, "weyl_arcs.png", "Fermi arcs")
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"weyl_arcs.png skipped: {error}")
