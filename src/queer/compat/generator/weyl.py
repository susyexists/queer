"""The QUEER_WEYL step: the Weyl points of a 3D Wannier model.

:func:`~queer.observables.nodes.weyl_points` on the model of
:class:`~queer.compat.generator.wannier_steps.WannierStepContext`, for the band
pair (N, N+1):

- **N** is ``occupied_bands`` when set. Else ``weyl_fermi_range_eV`` (0.5 eV; 0
  turns it off) searches every pair whose two bands both come within that range
  (:func:`~queer.observables.nodes.pairs_near_fermi`), the pair at the Fermi level or
  gap first and at most ``weyl_max_pairs``, keeping the nodes inside the range. The
  range is about E_F, or, when the model is gapped at its charge-neutral filling, from
  the valence top minus the range to the conduction bottom plus it: a coarse SCF
  mesh can leave E_F anywhere in or near a narrow gap (``fermi_outside_model_gap``
  says so). With the range off, or no pair inside it, N is the charge-neutral filling
  the DFT run's NELECT implies, verified against the staged ``.eig``
  (:meth:`~WannierStepContext.electron_count`). Without any of these, or for a model
  that is not periodic in 3D, the step reports ``applicable: false``.
- **The search** runs on the step's worker plan with ``weyl_mesh_spacing_invA``,
  ``weyl_gap_tol_meV``, ``weyl_symmetry`` and ``weyl_sym_tol_meV``,
  ``weyl_offset_pass``, ``weyl_mesh_refinements``, ``weyl_refine_factor``, ``weyl_max_seeds``,
  ``weyl_chirality_radius_invA`` and ``weyl_energy_window_eV`` (relative to
  E_F). It stops with ``queer_time_budget`` once ``time_budget_s`` is spent.

The step writes the ``weyl`` block of ``queer_results.json`` (status and its
reasons, counts by class, net chirality, orbits, E_F and the model's
charge-neutral level at its electron count), ``Out/weyl_nodes.json`` (every node:
fractional and Cartesian k, energy against E_F and the charge-neutral level, gap,
chirality from the flux and from sign det J, class, type, velocities, the flux
cube, and how far the model's smallest near-symmetry breaking can move it, with
``cuts``: bands N-1..N+2 along kx, ky and kz through one node of each family, the
families nearest E_F first, as Xu et al. draw the cones of TaP) and
``Out/weyl_nodes_bz.png``. With ``weyl_arc_surface`` the Fermi arcs of that plane follow
(:mod:`.weyl_arcs`). ``weyl_near_symmetry`` marks a pair whose nodes such a
breaking can move farther than their nearest neighbour: their number and places
are not settled at the model's accuracy.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ...observables._node_table import SCAN_WINDOW, NodeTable
from ...observables.nodes import CLASSES, ORIGINS, node_table, pairs_near_fermi, weyl_points
from ...physics.nodes import window_bands
from .model_symmetrization import symmetrize_model
from .plots import new_figure, save_figure
from .results import (
    ERR_BAD_PARAMS,
    ERR_NUMERICAL,
    ERR_TIME_BUDGET,
    OUT_DIR,
    WARN_FERMI_OUTSIDE_GAP,
    WARN_NEAR_SYMMETRY,
    WARN_PLOT_SKIPPED,
    RunnerError,
    write_json_atomic,
)
from .wannier_steps import WannierStepContext
from .weyl_arcs import arc_settings, run_arcs

NODES_FILE = f"{OUT_DIR}/weyl_nodes.json"
CHECKPOINT_FILE = f"{OUT_DIR}/weyl_nodes_checkpoint.json"
# Matrices of n_orb^2 a k-point holds at once in the search (H, its three
# derivatives and the eigenvectors).
MATRICES_PER_K = 8
# Band lines through the nodes: the families of a pair nearest E_F, the samples of a line
# (odd, so one sits on the node) and its half-width bounds (1/A).
CUT_FAMILIES = 8
CUT_POINTS = 41
CUT_WIDTH = (0.01, 0.1)
CUT_AXES = ("kx", "ky", "kz")


def settings(params) -> dict[str, Any]:
    """The search options from the step settings (``params.get``: false and zero are real values)."""
    window = params.get("weyl_energy_window_eV")
    return {
        "mesh_spacing": float(params.get("weyl_mesh_spacing_invA", 0.03)),
        "gap_tol": float(params.get("weyl_gap_tol_meV", 0.001)) * 1e-3,
        "symmetry": bool(params.get("weyl_symmetry", True)),
        "sym_tol": float(params.get("weyl_sym_tol_meV", 10.0)) * 1e-3,
        "offset_pass": bool(params.get("weyl_offset_pass", True)),
        "mesh_refinements": int(params.get("weyl_mesh_refinements", 2)),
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


def mesh_points(context: WannierStepContext, spacing: float) -> int:
    """The k-points of the scan mesh at ``spacing`` (1/Angstrom)."""
    reciprocal = np.asarray(context.model.g_vec, dtype=float)
    return int(np.prod([max(2, np.ceil(np.linalg.norm(b) / spacing)) for b in reciprocal]))


def selection(
    context: WannierStepContext, table: NodeTable | None = None
) -> tuple[list[int], dict[str, Any]]:
    """The band counts N to search and how they were chosen.

    ``occupied_bands`` names one pair. Else ``weyl_fermi_range_eV`` takes every
    pair that can touch within that range of E_F, or of the band edges of a model
    gapped at its verified electron count, nearest first and at most ``weyl_max_pairs``.
    With the range off, or no pair inside it, the pair of the verified electron count.
    ``table`` is the search's own, which keeps the mesh this scans for the first pair.
    """
    params = context.params
    fermi_range = params.get("weyl_fermi_range_eV")
    if not params.get("occupied_bands") and fermi_range:
        n_occ, occupation = filling(context)
        spacing = float(params.get("weyl_mesh_spacing_invA", 0.03))
        found = pairs_near_fermi(
            context.model,
            fermi_range=float(fermi_range),
            mesh_spacing=spacing,
            occupied_bands=n_occ,
            table=table,
        )
        limit = max(1, int(params.get("weyl_max_pairs", 32)))
        candidates = [pair["occupied_bands"] for pair in found["pairs"]]
        info: dict[str, Any] = {
            "source": "fermi_range",
            "fermi_range_eV": found["fermi_range_eV"],
            "anchor": found["anchor"],
            "window_eV": found["window_eV"],
            "filling_at_fermi": found["filling_at_fermi"],
        }
        for key in ("band_edges", "charge_neutral_eV", "fermi_in_gap"):
            if key in found:
                info[key] = found[key]
        if "electron_count" in occupation:
            info["electron_count"] = occupation["electron_count"]
        if n_occ is not None:
            info["n_occ"] = n_occ
        info.update(candidates=found["pairs"], searched=candidates[:limit], not_searched=candidates[limit:])
        if candidates:
            return candidates[:limit], info
        # A metal with every pair outside the range: its charge-neutral pair is still searched.
        if n_occ is None:
            return [], info
        return [n_occ], {**occupation, "fermi_range_eV": found["fermi_range_eV"], "pairs_in_fermi_range": 0}
    n_occ, occupation = filling(context)
    return ([] if n_occ is None else [n_occ]), occupation


def budget_share(pairs_left: int) -> float:
    """The share of the remaining time budget the next pair may use.

    The pairs come nearest the Fermi level first. Each may take half of what is left
    and never less than an equal share, so a wide range with many far pairs cannot
    cut the near ones short; what a pair leaves unused goes to the next.
    """
    return max(0.5, 1.0 / max(1, int(pairs_left)))


def run_weyl(context: WannierStepContext) -> None:
    """Nodes of each selected pair (N, N+1), their chiralities, orbits and types."""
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
    # Asked-for arcs are checked before the search, so a bad surface fails in seconds.
    arc_settings(params)
    if params.get("symmetrize_model"):
        symmetrize_model(context)
    spacing = settings(params)["mesh_spacing"]
    execution = context.parallel("Weyl node search", MATRICES_PER_K, mesh_points(context, spacing))
    # One table for the band selection and every pair: they share its workers and its meshes.
    with node_table(context.model, execution) as table:
        _search_pairs(context, table, block, started)
    run_arcs(context, context.workspace / NODES_FILE, started)


def _search_pairs(
    context: WannierStepContext, table: NodeTable, block: dict[str, Any], started: float
) -> None:
    """Choose the pairs, search each on ``table`` and write the step's results."""
    params = context.params
    record = context.record
    try:
        chosen, occupation = selection(context, table)
    except ValueError as error:
        raise RunnerError(ERR_BAD_PARAMS, f"the band selection refused its settings: {error}") from error
    block["occupation"] = occupation
    if not chosen and occupation.get("source") == "fermi_range":
        block["reason"] = (
            f"No band pair can touch within {occupation['fermi_range_eV']} eV of E_F; "
            f"widen weyl_fermi_range_eV."
        )
        return
    if not chosen:
        why = (occupation.get("electron_count") or {}).get("reason") or "NELECT of the DFT run is unknown"
        block["reason"] = (
            f"No band count: {why}. A semimetal's filling cannot be read at E_F; set occupied_bands "
            f"or weyl_fermi_range_eV."
        )
        return
    if not all(1 <= n < context.n_orb for n in chosen):
        block["reason"] = f"N = {chosen} leaves no band pair (N, N+1) in a {context.n_orb}-band model."
        return
    options = settings(params)
    if occupation.get("source") == "fermi_range" and options["energy_window"] is None:
        # The range that chose the pairs is also where their nodes are wanted.
        options["energy_window"] = tuple(occupation["window_eV"])
    if occupation.get("anchor") == "band_edges" and not occupation.get("fermi_in_gap"):
        edges = occupation["band_edges"]
        side = "below the valence top" if edges["vbm_eV"] > 0 else "above the conduction bottom"
        record.warn(
            WARN_FERMI_OUTSIDE_GAP,
            f"E_F ({context.fermi:.4f} eV) lies {max(edges['vbm_eV'], -edges['cbm_eV']):.3f} eV {side} of the "
            f"model, gapped at its {occupation['n_occ']} charge-neutral bands; the Fermi range is taken from "
            f"the band edges ({edges['vbm_eV']:+.3f} and {edges['cbm_eV']:+.3f} eV against E_F), and "
            f"energy_cnp_eV gives each node against the mid-gap level.",
        )
    budget = float(params.driver_value("time_budget_s", 0) or 0)
    table.cover(min(chosen) - 1, max(chosen) - 1)
    results: list[Any] = []
    for position, n_occ in enumerate(chosen):

        def checkpoint(state: dict[str, Any], done=tuple(results)) -> None:
            # The touching points reach the disk before any chirality: a killed job keeps them.
            write_json_atomic(
                context.workspace / CHECKPOINT_FILE,
                {
                    "stage": state["stage"],
                    "band_pair": state["band_pair"],
                    "pairs_finished": [r.metadata["band_pair"] for r in done],
                    "k_frac": np.asarray(state["kpoints"], float),
                    "k_cart_invA": np.asarray(state["kpoints_cartesian"], float),
                    "energy_eV": np.asarray(state["energy"], float),
                    "gap_eV": np.asarray(state["gap"], float),
                    "note": "touching points before chirality; weyl_nodes.json replaces this file",
                },
            )

        left = started + budget - time.time()
        deadline = time.time() + left * budget_share(len(chosen) - position) if budget else None
        try:
            results.append(
                weyl_points(
                    context.model,
                    occupied_bands=n_occ,
                    table=table,
                    deadline=deadline,
                    log=context.log,
                    checkpoint=checkpoint,
                    **options,
                )
            )
        except TimeoutError as error:
            if results:
                occupation.setdefault("timed_out", []).append(n_occ)
                continue
            raise RunnerError(
                ERR_TIME_BUDGET, f"{error} ({budget:.0f} s); a coarser weyl_mesh_spacing_invA finishes sooner"
            ) from None
        except np.linalg.LinAlgError as error:
            raise RunnerError(ERR_NUMERICAL, f"the node search failed: {error}") from error
        except ValueError as error:
            raise RunnerError(ERR_BAD_PARAMS, f"the node search refused its settings: {error}") from error
    first = results[0].metadata
    neutral = charge_neutral(occupation, first)
    nodes: list[dict[str, Any]] = []
    orbits: list[dict[str, Any]] = []
    pairs = []
    for result in results:
        meta = result.metadata
        pair = meta["band_pair"]
        mine = node_records(
            result, context.model.g_vec, neutral["energy_eV"] if neutral.get("valid") else None
        )
        for node in mine:
            node.update(index=len(nodes), band_pair=pair, orbit=node["orbit"] + len(orbits))
            nodes.append(node)
        counted = [n for n in mine if n["class"] in ("weyl", "higher_order")]
        energies = [n["energy_eV"] for n in counted]
        pairs.append(
            {
                "band_pair": pair,
                "status": meta["status"],
                "reasons": meta["reasons"],
                "n_nodes": len(counted),
                "counts": meta["counts"],
                "net_chirality": meta["net_chirality"],
                "net_chirality_scope": meta["net_chirality_scope"],
                "n_type_ii": sum(1 for n in counted if n["type"] == "II"),
                "energy_range_eV": [min(energies), max(energies)] if energies else None,
                "mesh": meta["mesh"],
                "mesh_levels": meta["mesh_levels"],
                "mesh_converged": meta["mesh_converged"],
                "seeds": meta["seeds"],
                "offset_new": meta["offset_new"],
                "operations_kept": meta["operations_kept"],
                "missing_images": meta["missing_images"],
                "sym_tol_used_eV": meta["sym_tol_used_eV"],
                "pair_gap_median_eV": meta["pair_gap_median_eV"],
                "near_operations": meta["near_operations"],
                "symmetry_breaking_eV": meta["symmetry_breaking_eV"],
                "skipped_stages": meta["skipped_stages"],
                "smallest_avoided_gap_eV": min((a["gap_eV"] for a in meta["avoided"]), default=None),
                "timings": meta["timings"],
            }
        )
        orbits += [
            {**orbit, "orbit": orbit["orbit"] + len(orbits), "band_pair": pair} for orbit in meta["orbits"]
        ]
        unsettled = [n for n in counted if n["position_unsettled"]]
        if unsettled:
            record.warn(
                WARN_NEAR_SYMMETRY,
                f"bands {pair[0]}/{pair[1]}: {len(unsettled)} of {len(counted)} nodes can move farther than "
                f"their nearest neighbour under {meta['symmetry_breaking_eV'] * 1e3:.2g} meV, the smallest "
                f"breaking of a lattice operation in the model, which is below the pair's median splitting "
                f"({meta['pair_gap_median_eV'] * 1e3:.2g} meV); a fit that breaks a true symmetry looks like "
                f"this. Their number and places are not settled at the model's accuracy; a symmetrised "
                f"model settles them.",
            )
    several = len(results) > 1
    counted = [n for n in nodes if n["class"] in ("weyl", "higher_order")]
    energies = [n["energy_eV"] for n in counted]
    reasons = [
        f"bands {p['band_pair'][0]}/{p['band_pair'][1]}: {reason}" if several else reason
        for p in pairs
        for reason in p["reasons"]
    ]
    for n_occ in occupation.get("timed_out", []):
        reasons.append(
            f"bands {n_occ}/{n_occ + 1}: the time budget ended before any touching point was known"
        )
    if occupation.get("not_searched"):
        reasons.append(
            f"{len(occupation['not_searched'])} more pairs lie in the range and were not searched (weyl_max_pairs)"
        )
    block.update(
        applicable=True,
        status="complete" if not reasons else "incomplete",
        reasons=reasons,
        exhaustive=False,
        band_pair=first["band_pair"],
        pairs=pairs,
        n_nodes=len(counted),
        counts={name: sum(p["counts"][name] for p in pairs) for name in first["counts"]},
        net_chirality=sum(p["net_chirality"] for p in pairs),
        net_chirality_scope="pairs" if several else first["net_chirality_scope"],
        chirality_from_local_model=sum(1 for n in nodes if n["chirality_source"] == "local_model"),
        skipped_stages=sorted({stage for p in pairs for stage in p["skipped_stages"]}),
        sym_tol_used_eV=first["sym_tol_used_eV"],
        pair_gap_median_eV=first["pair_gap_median_eV"],
        n_type_ii=sum(p["n_type_ii"] for p in pairs),
        energy_range_eV=[min(energies), max(energies)] if energies else None,
        fermi_energy_eV=first["fermi_energy_eV"],
        charge_neutral=neutral,
        orbits=orbits,
        nodal_lines=[line for r in results for line in r.metadata["nodal_lines"]],
        mesh=first["mesh"],
        mesh_levels=first["mesh_levels"],
        mesh_converged=all(p["mesh_converged"] for p in pairs),
        seeds=first["seeds"],
        offset_new=sum(p["offset_new"] for p in pairs),
        operations=len(first["operations"]),
        operations_kept=first["operations_kept"],
        missing_images=sum(p["missing_images"] for p in pairs),
        settings={**options, "energy_window": first["energy_window_eV"]},
        timings=first["timings"],
        chirality_convention=first["chirality_convention"],
        seconds=time.time() - started,
    )
    write_json_atomic(
        context.workspace / NODES_FILE,
        {
            "nodes": nodes,
            "cuts": band_cuts(table, nodes),
            "pairs": [p["band_pair"] for p in pairs],
            "reciprocal_vectors_invA": np.asarray(context.model.g_vec, float),
            "lattice_vectors_A": np.asarray(context.model.lattice, float),
            "operations": first["operations"],
            "avoided": [
                {**a, "band_pair": r.metadata["band_pair"]} for r in results for a in r.metadata["avoided"]
            ],
            "conventions": {
                "k_frac": "reduced coordinates of the model's reciprocal vectors, centred in [-1/2, 1/2)",
                "k_cart_invA": "Cartesian, the image closest to Gamma (2 pi included)",
                "energy_eV": "relative to the step's E_F",
                "energy_cnp_eV": "relative to the model's charge-neutral level on the scan mesh (mid-gap when gapped)",
                "position_sensitivity_invA": "the smallest near-symmetry breaking of the pair over the node's "
                "softest velocity: how far a perturbation that size moves it",
                "position_unsettled": "position_sensitivity_invA exceeds the distance to the nearest other "
                "counted node of the pair (nearest_node_invA)",
                "band_pair": "the node is a touching of bands N and N+1; its chirality is the flux of bands 1..N",
                "chirality": first["chirality_convention"],
                "chirality_source": "flux: the integer surface flux; local_model: sign det J of the "
                "two-band model at the node (no flux was had); none: undetermined",
                "type": "II when |J^-T t| > 1 (the cone tips over), I otherwise",
                "cuts": "bands (counted from 1) along a Cartesian axis through the node `node`: "
                "offsets_invA from it, energies_eV[band][point] relative to E_F; half-width twice "
                "nearest_node_invA, within 0.01-0.1 1/A",
            },
        },
    )
    (context.workspace / CHECKPOINT_FILE).unlink(missing_ok=True)
    record.add_output(NODES_FILE, "Weyl points (data)", "data")
    plot_nodes(context, nodes)
    context.log(
        f"Weyl points: {len(counted)} nodes in {len(pairs)} band pair(s) "
        f"{[p['band_pair'] for p in pairs]}, net chirality {block['net_chirality']}, {block['status']}"
    )


def cut_half_width(nearest: float | None) -> float:
    """Twice the distance to the nearest node, so the line shows the cone and its partner."""
    if nearest is None or not np.isfinite(nearest):
        return CUT_WIDTH[1]
    return float(np.clip(2.0 * nearest, *CUT_WIDTH))


def cut_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One node of each family (orbit of counted nodes), the one nearest Gamma; per pair
    the ``CUT_FAMILIES`` families whose mean energy is nearest E_F."""
    families: dict[tuple[int, ...], dict[int, list[dict[str, Any]]]] = {}
    for node in nodes:
        if node["class"] in ("weyl", "higher_order"):
            families.setdefault(tuple(node["band_pair"]), {}).setdefault(node["orbit"], []).append(node)
    chosen = []
    for pair in sorted(families):
        ranked = sorted(
            families[pair].values(), key=lambda members: abs(np.mean([n["energy_eV"] for n in members]))
        )
        for members in ranked[:CUT_FAMILIES]:
            chosen.append(min(members, key=lambda n: (float(np.linalg.norm(n["k_cart_invA"])), n["index"])))
    return chosen


def band_cuts(table: NodeTable, nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bands N-1..N+2 (E - E_F) along kx, ky and kz through the nodes of :func:`cut_nodes`."""
    steps = np.linspace(-1.0, 1.0, CUT_POINTS)
    cuts: list[dict[str, Any]] = []
    chosen = cut_nodes(nodes)
    for pair in sorted({tuple(n["band_pair"]) for n in chosen}):
        lines = [
            (node, axis, cut_half_width(node["nearest_node_invA"]))
            for node in chosen
            if tuple(node["band_pair"]) == pair
            for axis in range(3)
        ]
        cartesian = np.concatenate(
            [
                np.asarray(node["k_cart_invA"], float) + np.outer(width * steps, np.eye(3)[axis])
                for node, axis, width in lines
            ]
        )
        # One scan per pair on the search's own workers; its window is the pair and a band each side.
        lower = pair[0] - 1
        bands = table.scan(table.fractional(cartesian), lower)[2] - table.fermi
        lo, hi = window_bands(table.nbnd, lower, SCAN_WINDOW)
        for i, (node, axis, width) in enumerate(lines):
            block = bands[i * CUT_POINTS : (i + 1) * CUT_POINTS]
            cuts.append(
                {
                    "node": node["index"],
                    "orbit": node["orbit"],
                    "band_pair": list(pair),
                    "bands": list(range(lo + 1, hi + 1)),
                    "direction_cart": np.eye(3)[axis].tolist(),
                    "label": CUT_AXES[axis],
                    "offsets_invA": [round(float(x), 7) for x in width * steps],
                    "energies_eV": [[round(float(e), 7) for e in band] for band in block.T],
                }
            )
    return cuts


def charge_neutral(occupation: dict[str, Any], first: dict[str, Any]) -> dict[str, Any]:
    """The level that holds the model's charge-neutral bands on the scan mesh, against E_F.

    From the band selection at the verified electron count when it ran, else the
    first pair's own level (its N is the count unless a pair was named).
    """
    if occupation.get("charge_neutral_eV") is not None:
        return {
            "energy_eV": occupation["charge_neutral_eV"],
            "valid": True,
            "occupied_bands": occupation["n_occ"],
            "source": "electron_count",
        }
    return {**first["charge_neutral"], "occupied_bands": first["band_pair"][0], "source": "band_pair"}


def nearest_counted(result, reciprocal) -> np.ndarray:
    """Each touching point's distance (1/Angstrom) to the nearest other counted node of its pair."""
    counted = np.isin([CLASSES[int(c)] for c in result["node_class"]], ("weyl", "higher_order"))
    points = np.asarray(result["kpoints"], float).reshape(-1, 3)
    if len(points) > 4000 or counted.sum() < 2:
        return np.full(len(points), np.inf)
    delta = points[:, None, :] - points[None, counted, :]
    distance = np.linalg.norm((delta - np.round(delta)) @ np.asarray(reciprocal, float), axis=-1)
    distance[distance < 1e-12] = np.inf
    return np.asarray(distance.min(axis=1))


def node_records(result, reciprocal, shift: float | None = None) -> list[dict[str, Any]]:
    """One JSON record per touching point; ``shift`` is the charge-neutral level against E_F."""
    if shift is None:
        cnp = result.metadata["charge_neutral"]
        shift = cnp["energy_eV"] if cnp.get("valid") else None
    breaking = result.metadata.get("symmetry_breaking_eV")
    nearest = nearest_counted(result, reciprocal)
    nodes = []
    for i in range(len(result["energy"])):
        cls = CLASSES[int(result["node_class"][i])]
        ratio = float(result["type_ii_ratio"][i])
        energy = float(result["energy"][i])
        softest = float(np.min(result["velocity"][i]))
        reach = breaking / softest if breaking and softest > 0 else None
        counts = cls in ("weyl", "higher_order")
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
                "position_sensitivity_invA": reach,
                "nearest_node_invA": float(nearest[i]) if np.isfinite(nearest[i]) else None,
                # Moved farther than its neighbour, a node may merge with it or change partners.
                "position_unsettled": bool(counts and reach is not None and reach > nearest[i]),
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
            f"{len(nodes)} touching points, projected (larger markers: |chirality| > 1)", fontsize=10
        )
        save_figure(context.record, figure, "weyl_nodes_bz.png", "Weyl points in the Brillouin zone")
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"weyl_nodes_bz.png skipped: {error}")
