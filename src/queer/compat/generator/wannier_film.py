"""What a layer's photocurrents come from, beside :mod:`.wannier_photocurrent`'s spectra.

- **Gap map.** The direct gap over the zone, for every gapped layer: ``Out/photocurrent_gap.npz``.
- **Bands in a field.** Along the band path, without the field and at every field of the step:
  ``Out/photocurrent_bands.json``.
- **Field sweep** (``photocurrent_field_range_mV_A``). At each field inside the layer the four
  spectra, the smallest gaps and the Chern number of the occupied bands, on the mesh before the
  spectra's last one, and how far they moved from the mesh of half as many points. The
  fields run from the ends inwards, so a job that stops early still spans the range:
  ``Out/photocurrent_field.json`` and ``.npz``, rewritten after every field. The film keeps its
  electrons, or the Fermi level stays put (``photocurrent_field_level_meV``, or ``occupation``
  ``fermi``): the gaps and the Chern number are then still those of its own electrons. Where that
  changes, the Berry curvature at the first field beyond: ``Out/photocurrent_berry.npz``.
- **Spin** (``photocurrent_spin_energy_eV``). The spin of the states on a constant-energy contour:
  ``Out/photocurrent_spin.npz``. The Wannier functions are taken to keep the spin of the up and
  down projections they started from, which their minimisation does not enforce, so the spin is
  approximate.

The energies count from the model's E_F.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...io.wannier import site_positions
from ...models.transforms import time_reversal_matrix
from ...models.wannier import WannierModel
from ...observables.geometry import berry_plane
from ...observables.nonlinear import photocurrent
from ...observables.topology import wilson_plane
from ...physics.topology import plane_axes
from . import wannier_photocurrent as step
from .estimators import k_distance, uniform_mesh
from .plots import LINE_PALETTE, new_figure, save_figure, tick_marks
from .results import (
    ERR_BAD_PARAMS,
    ERR_NUMERICAL,
    OUT_DIR,
    WARN_PHOTOCURRENT_COARSE,
    WARN_PHOTOCURRENT_LEVEL,
    WARN_PHOTOCURRENT_SPIN,
    WARN_PHOTOCURRENT_SWEEP,
    WARN_PLOT_SKIPPED,
    RunnerError,
    write_json_atomic,
)
from .wannier_hall import first_mesh
from .wannier_steps import WannierStepContext

GAP_FILE = f"{OUT_DIR}/photocurrent_gap.npz"
BANDS_FILE = f"{OUT_DIR}/photocurrent_bands.json"
FIELD_FILE = f"{OUT_DIR}/photocurrent_field.json"
FIELD_ARRAYS = f"{OUT_DIR}/photocurrent_field.npz"
BERRY_FILE = f"{OUT_DIR}/photocurrent_berry.npz"
SPIN_FILE = f"{OUT_DIR}/photocurrent_spin.npz"
MAX_FIELDS = 101
# The sweep's mesh is called too coarse for a field where a tensor's error is above this share of its largest value.
SWEEP_TOLERANCE = 0.1
# Point spacings (1/Angstrom) of the maps over the zone, and along a contour.
GAP_SPACING_INVA = 0.01
BERRY_SPACING_INVA = 0.02
CONTOUR_SPACING_INVA = 0.004
# The spin's figure: arrows over half its width, and the colours of -1/2, 0 and 1/2.
ARROWS_PER_REACH, SPIN_COLOURS = 40, ("#1f3fa8", "#b0b0b0", "#b3141a")
# The Berry map halves a cell's sides while it holds more than this flux (of 2 pi), at most so many times.
BERRY_CELL_FLUX, BERRY_HALVINGS = 1e-3, 7
# Bands kept on each side of the filling along the path.
PATH_BANDS = 12
# Wilson loops of the Chern number: points of a loop, loops, and rounds of new loops where the phase is steep.
LOOP_POINTS, LOOPS, LOOP_ROUNDS = 81, 61, 8
# Below this direct gap (eV) the occupied bands have no Chern number.
CLOSED_GAP_EV = 1e-6
# Matrices of n_orb^2 a k-point holds: eigenvectors, and the velocities of the curvature.
STATE_MATRICES, CURVATURE_MATRICES = 3, 14
# Where both orders of up and down functions fit the atoms, the right one leaves less than this share of
# the other's part odd under time reversal.
PAIRING_MARGIN = 0.5


@dataclass
class FilmRun:
    """What the spectra settled on, for the layer's other results."""

    context: WannierStepContext
    model: WannierModel
    normal: int
    field: float
    omega: np.ndarray
    eta: float
    widest_block: float
    occupation: dict[str, Any]
    info: dict[str, Any]
    group: Any
    reduce: bool
    allowed: dict[str, list[str]] | None
    meshes: list[tuple[int, int, int]]
    error_share: float
    deadline: float | None
    zero: WannierModel | None = None

    @property
    def occupied(self) -> int | None:
        """The bands the electrons fill, also where a field makes them overlap the next ones."""
        count = self.occupation.get("occupied_bands") or self.info.get("n_occ")
        return None if not count else int(count)

    def without_field(self) -> WannierModel:
        if self.zero is None:
            self.zero = step.step_model(self.context, self.normal, 0.0)[0] if self.field else self.model
        return self.zero

    def at(self, value: float) -> WannierModel:
        return self.model if value == self.field else step.in_field(self.without_field(), self.normal, value)


def sweep_fields(params) -> list[float]:
    """The fields (V/Angstrom) of ``photocurrent_field_range_mV_A``, both ends included, rising."""
    limits = params.get("photocurrent_field_range_mV_A")
    if not limits:
        return []
    low, high = (float(x) for x in limits)
    spacing = float(params.driver_value("photocurrent_field_step_mV_A", 1.0))
    count = math.floor((high - low) / spacing + 1e-9) + 1
    if count > MAX_FIELDS:
        raise RunnerError(ERR_BAD_PARAMS, f"the field sweep has {count} fields (at most {MAX_FIELDS})")
    return [1e-3 * round(low + spacing * i, 9) for i in range(count)]


def held_level(run: FilmRun) -> float | None:
    """The Fermi level (eV from the model's) a sweep holds; None for a film that keeps its electrons."""
    params = run.context.params
    above = params.get("photocurrent_field_level_meV")
    fixed = str(params.driver_value("occupation", "auto")).lower() == "fermi"
    if above is None:
        return 0.0 if fixed else None
    info = step.filling(run.context, run.model, run.field, 0.0)[1]["info"] if fixed else run.info
    if not info.get("n_occ"):
        run.context.record.warn(
            WARN_PHOTOCURRENT_LEVEL,
            "photocurrent_field_level_meV counts from the valence top in the step's own field, where the "
            "filled bands are unknown: the sweep "
            f"{'holds fermi_energy' if fixed else 'keeps the electrons'} instead (set occupied_bands)",
        )
        return 0.0 if fixed else None
    return float(info["vbm_eV"]) + 1e-3 * float(above)


def from_the_ends(count: int) -> list[int]:
    """0 .. count - 1 with the ends first, then midpoints: every prefix spans the range."""
    order = [0, count - 1] if count > 1 else [0]
    gaps = [(0, count - 1)]
    while gaps:
        low, high = gaps.pop(0)
        if high - low > 1:
            middle = (low + high) // 2
            order.append(middle)
            gaps += [(low, middle), (middle, high)]
    return order


def film_figures(run: FilmRun) -> None:
    """Everything of this module the step's settings ask for."""
    context = run.context
    block = context.record.results["photocurrent"]
    if run.occupied:
        gap_map(run)
    fields = sweep_fields(context.params)
    energy = context.params.get("photocurrent_spin_energy_eV")
    if energy is not None:
        block["spin"] = spin_contours(run, float(energy))
    if fields or run.field:
        field_bands(run, fields)
    if fields:
        block["field_sweep"] = field_sweep(run, fields)


def zone_points(run: FilmRun, spacing: float) -> tuple[tuple[int, int], np.ndarray]:
    """The Gamma-origin mesh of the plane with points at most ``spacing`` apart."""
    mesh = first_mesh(run.context, spacing)
    a, b = run.context.periodic
    return (mesh[a], mesh[b]), uniform_mesh(list(mesh), run.context.periodic)


def save_arrays(run: FilmRun, path: str, title: str, listed: bool = True, **arrays: Any) -> None:
    target = run.context.workspace / path
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    if listed:
        run.context.record.add_output(path, title, "data")


# --- drawing over the zone ---------------------------------------------------------------------------


def plane_basis(run: FilmRun) -> tuple[np.ndarray, list[int]]:
    """The two reciprocal vectors (1/Angstrom, with 2 pi) on the two Cartesian axes of the plane."""
    plane = [axis for axis in range(3) if axis != run.normal]
    reciprocal = 2.0 * np.pi * np.linalg.inv(np.asarray(run.context.lattice, float)).T
    return reciprocal[np.ix_(list(run.context.periodic), plane)], plane


def zone_outline(basis: np.ndarray) -> np.ndarray:
    """The corners of the first Brillouin zone of a plane lattice, closed."""
    steps = [(i, j) for i in range(-2, 3) for j in range(-2, 3) if (i, j) != (0, 0)]
    planes = np.array(steps) @ basis
    corners = []
    for i in range(len(planes)):
        for j in range(i):
            pair = planes[[i, j]]
            if abs(np.linalg.det(pair)) < 1e-9:
                continue
            point = np.linalg.solve(pair, 0.5 * np.sum(pair**2, axis=1))
            if np.all(planes @ point <= 0.5 * np.sum(planes**2, axis=1) + 1e-9):
                corners.append(point)
    angle = np.arctan2(*np.array(corners).T[::-1])
    ring = np.array(corners)[np.argsort(angle)]
    apart = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1) > 1e-7
    ring = ring[apart]
    return np.vstack((ring, ring[:1]))


def draw_zone(axis, run: FilmRun, grid: np.ndarray, reach: float | None = None):
    """Cartesian coordinates and values of ``grid`` (over [0, 1)^2) around Gamma, with the zone drawn."""
    basis = zone_axes(axis, run, reach)
    count = grid.shape
    rows, columns = np.meshgrid(*(np.arange(-n, n + 1) for n in count), indexing="ij")
    k = rows[..., None] / count[0] * basis[0] + columns[..., None] / count[1] * basis[1]
    return k[..., 0], k[..., 1], grid[rows % count[0], columns % count[1]]


def zone_axes(axis, run: FilmRun, reach: float | None = None) -> np.ndarray:
    """The axes of a map around Gamma, out to ``reach`` or over the zone; returns the plane's basis."""
    basis, plane = plane_basis(run)
    outline = zone_outline(basis)
    axis.plot(outline[:, 0], outline[:, 1], color="#444444", linewidth=0.8)
    limit = 1.03 * np.abs(outline).max() if reach is None else reach
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    axis.set_xlabel(f"k$_{step.CARTESIAN[plane[0]]}$ (1/Å)")
    axis.set_ylabel(f"k$_{step.CARTESIAN[plane[1]]}$ (1/Å)")
    return basis


def drawn(run: FilmRun, name: str, title: str, size: tuple[float, float], draw) -> None:
    """``draw(figure)`` saved as ``Out/name``; a plot never fails a run."""
    figure = new_figure(size)
    if figure is None:
        return
    try:
        draw(figure)
        save_figure(run.context.record, figure, name, title)
    except Exception as error:
        run.context.record.warn(WARN_PLOT_SKIPPED, f"{name} skipped: {error}")


# --- gap map -----------------------------------------------------------------------------------------


def gap_map(run: FilmRun) -> None:
    """The energy between the highest filled and the lowest empty band at every k."""
    occupied = run.occupied
    assert occupied is not None
    if occupied >= run.model.nbnd:
        return
    shape, points = zone_points(run, GAP_SPACING_INVA)
    options = run.context.parallel("gap map", 2, len(points))
    lower, upper = run.model.energies(points, bands=range(occupied - 1, occupied + 1), execution=options)
    gap = (upper - lower).reshape(shape)
    save_arrays(
        run,
        GAP_FILE,
        "Direct gap over the zone (data)",
        mesh=np.asarray(shape),
        gap_eV=gap,
        valence_eV=lower.reshape(shape),
        conduction_eV=upper.reshape(shape),
        field_mV_A=1e3 * run.field,
    )

    def draw(figure) -> None:
        axis = figure.subplots()
        x, y, values = draw_zone(axis, run, gap)
        top = float(gap.max())
        spacing = next((s for s in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0) if top / s <= 16), 2.0)
        levels = np.arange(0.0, top + spacing, spacing)
        filled = axis.contourf(x, y, values, levels=levels, cmap="viridis")
        lines = axis.contour(x, y, values, levels=levels[1:], colors="white", linewidths=0.4)
        axis.clabel(lines, fontsize=6, fmt="%g")
        figure.colorbar(filled, ax=axis, label="direct gap (eV)")

    drawn(run, "photocurrent_gap.png", "Direct gap over the zone", (6, 5), draw)


# --- bands in the field ------------------------------------------------------------------------------


def path_window(run: FilmRun) -> tuple[int, int, int]:
    """The first and last band kept along the path, and how many of them are filled."""
    filled = run.occupied
    if filled is None:
        gamma = np.ravel(run.without_field().energies(np.zeros((1, 3))))
        filled = int(np.count_nonzero(gamma < 0.0))
    low, high = max(filled - PATH_BANDS, 0), min(filled + PATH_BANDS, run.model.nbnd)
    return low, high, filled - low


def field_bands(run: FilmRun, fields: list[float]) -> None:
    """The bands along the path at every field, zero included."""
    context = run.context
    try:
        path = context.band_path()
    except RunnerError as error:
        context.log(f"no bands in the field: {error}")
        return
    low, high, filled = path_window(run)
    points = np.asarray(path["kpoints"], dtype=float)
    values = sorted({0.0, run.field, *fields})
    options = context.parallel("bands in the field", 2, len(points))
    bands = np.array([run.at(v).energies(points, bands=range(low, high), execution=options) for v in values])
    distance = k_distance(points, context.lattice, path["break_indices"])
    positions, labels = tick_marks(path, distance.tolist())
    write_json_atomic(
        context.workspace / BANDS_FILE,
        {
            "k_distance": [round(float(x), 6) for x in distance],
            "tick_positions": positions,
            "tick_labels": labels,
            "fields_mV_A": [round(1e3 * v, 6) for v in values],
            "first_band": low + 1,
            "filled_shown": filled,
            "energies_eV": np.round(bands, 5).tolist(),
        },
    )
    context.record.add_output(BANDS_FILE, "Bands in the field (data)", "data")

    def draw(figure) -> None:
        wide, near = figure.subplots(1, 2)
        shown = [v for v in values if v] if len(values) > 2 else values
        colours = _field_colours(shown)
        edges = bands[:, [filled - 1, filled]] if 0 < filled < bands.shape[1] else None
        for value, levels in zip(values, bands):
            if value not in shown:
                continue
            style = {"color": colours[value], "linewidth": 0.8, "zorder": 2 if value else 1}
            for axis in (wide, near):
                axis.plot(distance, levels[0], label=f"{1e3 * value:g} mV/Å", **style)
                axis.plot(distance, levels[1:].T, **style)
        for axis in (wide, near):
            for position in positions:
                axis.axvline(position, color="#cccccc", linewidth=0.6, zorder=0)
            axis.axhline(0.0, color="#888888", linewidth=0.6, zorder=0)
            axis.set_xticks(positions, labels)
            axis.set_xlim(distance[0], distance[-1])
        wide.set(ylim=(-0.5, 0.5), ylabel="E − E$_F$ (eV)")
        if edges is not None:
            _zoom(near, distance, edges)
        if len(shown) <= 6:
            wide.legend(frameon=False, fontsize=7)
        else:
            _field_bar(figure, near, shown)

    drawn(run, "photocurrent_bands.png", "Bands in the field", (10, 4.4), draw)


def _zoom(axis, distance: np.ndarray, edges: np.ndarray) -> None:
    """Around the smallest gap: as far along the path as an edge band stays within the energies shown."""
    gap = edges[:, 1] - edges[:, 0]
    middle = 0.5 * float(edges[:, 1].min(axis=1).mean() + edges[:, 0].max(axis=1).mean())
    half = max(1.25 * float(gap.min(axis=1).max()), 0.02)
    axis.set_ylim(middle - half, middle + half)
    at = int(gap.min(axis=0).argmin())
    inside = np.any((np.abs(edges - middle) < half), axis=(0, 1))
    left, right = at, at
    while left > 0 and inside[left - 1]:
        left -= 1
    while right < len(inside) - 1 and inside[right + 1]:
        right += 1
    if distance[right] > distance[left]:
        axis.set_xlim(distance[left], distance[right])


def _field_colours(values) -> dict[float, Any]:
    if len(values) <= 6:
        named = dict(zip([v for v in values if v], LINE_PALETTE))
        return {v: named.get(v, "#999999") for v in values}
    from matplotlib import colormaps

    low, high = min(values), max(values)
    return {v: colormaps["viridis"]((v - low) / (high - low)) for v in values}


def _field_bar(figure, axis, values) -> None:
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    scale = ScalarMappable(Normalize(1e3 * min(values), 1e3 * max(values)), "viridis")
    figure.colorbar(scale, ax=axis, label="field inside the layer (mV/Å)")


# --- field sweep -------------------------------------------------------------------------------------


def chern_number(run: FilmRun, model: WannierModel, occupied: int) -> dict[str, Any]:
    """The Chern number of the ``occupied`` lowest bands from Wilson loops, denser where the phase is steep."""
    fixed = run.context.folded_axes[0]
    options = run.context.parallel("Chern number", 3, LOOPS * LOOP_POINTS, chunk=LOOP_POINTS)
    flow = wilson_plane(
        model,
        fixed,
        0.0,
        occupied_bands=occupied,
        loop_points=LOOP_POINTS,
        transverse_points=LOOPS,
        max_refinements=LOOP_ROUNDS,
        execution=options,
        refinement="adaptive",
    )
    return {"chern": int(round(float(flow["chern_raw"]))), "chern_converged": bool(flow["converged"])}


def sweep_points(mesh: tuple[int, int, int]) -> list[np.ndarray]:
    """The integer points of ``mesh``: those of the mesh of half as many first, where there is one."""
    if any(n % 2 for n in mesh if n > 1):
        return [step.new_points(mesh, True)]
    first, second, third = (n // 2 if n > 1 else 1 for n in mesh)
    return [2 * step.new_points((first, second, third), True), step.new_points(mesh, False)]


def spectra_at(run: FilmRun, model: WannierModel, occupation, info, reduction, mesh, passes):
    """The four spectra of ``model`` on ``mesh``, one point per orbit when ``reduction`` is given.

    ``passes`` lists the points with their orbits; the spectra keep what the last pass changed.
    """
    context = run.context
    spectra, computed, total = step._Spectra(run.normal), 0, 0
    for index, orbits in passes:
        points, weights = index, None
        if reduction is not None:
            kept, weights = orbits[:2]
            points = index[kept]
        name = f"field sweep {'x'.join(map(str, mesh))}"
        result = photocurrent(
            model,
            run.omega,
            eta=run.eta,
            kpoints=points / np.asarray(mesh),
            weights=weights,
            degeneracy_tol=step.block_tolerance(run.widest_block, occupation, info),
            accumulation="binned",
            sheet_axis=context.folded_axes[0],
            execution=context.parallel(name, step.MATRICES_PER_K, len(points)),
            **occupation,
        )
        computed += len(points)
        total += len(index)
        spectra.add(result, len(index) / total, None if reduction is None else reduction.projectors)
    return spectra, computed


def last_change(run: FilmRun, spectra, components) -> tuple[dict[str, float] | None, bool | None]:
    """What the last halving did to each tensor in the plane, and whether the error it leaves is small."""
    if spectra.change is None:
        return None, None
    resolved = run.omega >= run.eta - 1e-12
    change: dict[str, float] = {}
    settled = True
    for name, names in components.items():
        at = [spectra.names[name].index(text) for text in names]
        largest, moved = (
            float(np.abs(spectra.columns(name, source)[resolved][:, at]).max(initial=0.0))
            for source in (None, spectra.change)
        )
        change[name] = float(f"{moved:.4g}")
        error = run.error_share * moved
        settled = settled and error <= max(SWEEP_TOLERANCE * largest, step.FLOORS[name])
    return change, settled


def field_sweep(run: FilmRun, fields: list[float]) -> dict[str, Any]:
    """The spectra, gaps and Chern number at every field, and the curvature beyond a transition."""
    context, record = run.context, run.context.record
    mesh = run.meshes[-2] if len(run.meshes) > 1 else run.meshes[-1]
    strongest = max(fields, key=abs)
    allowed, reduction = run.allowed, None
    group = run.group
    if bool(run.field) != bool(strongest):
        symmetry, group = step.symmetry_block(context, run.at(strongest), strongest)
        allowed = symmetry.get("allowed")
    if run.reduce:
        reduction = step.usable_reduction(
            context, group, {"reason": "the symmetry in the field is unknown"}, mesh
        )
    passes = [
        (index, None if reduction is None else reduction.orbits(index, mesh)) for index in sweep_points(mesh)
    ]
    plain = {name: step.component_names(spec["light"], run.normal) for name, spec in step.TENSORS.items()}
    components = {
        name: [text for text in names if step.CARTESIAN[run.normal] not in text]
        for name, names in plain.items()
    }
    rows: dict[int, dict[str, Any]] = {}
    data: dict[int, dict[str, np.ndarray]] = {}
    report: dict[str, Any] = {
        "mesh": list(mesh),
        "computed_points": 0,
        "error_per_change": round(run.error_share, 4),
        "requested": len(fields),
        "complete": False,
        "data_file": FIELD_FILE,
        "arrays_file": FIELD_ARRAYS,
    }
    held = held_level(run)
    if held is not None:
        report["level_eV"] = held
    slowest = 0.0
    for number in from_the_ends(len(fields)):
        begun = time.time()
        if run.deadline and begun + step.TIME_MARGIN * slowest > run.deadline:
            record.warn(
                WARN_PHOTOCURRENT_SWEEP,
                f"the field sweep stopped after {len(rows)} of {len(fields)} fields: the next does not fit in "
                "the time budget",
            )
            break
        value = fields[number]
        model = run.at(value)
        occupation, filled = step.filling(context, model, value, held)
        info = filled["info"]
        try:
            spectra, computed = spectra_at(run, model, occupation, info, reduction, mesh, passes)
            row = {"field_mV_A": round(1e3 * value, 6), **_gaps(run, model, info)}
        except (ValueError, np.linalg.LinAlgError) as failure:
            raise RunnerError(
                ERR_NUMERICAL, f"the field sweep failed at {1e3 * value:g} mV/A: {failure}"
            ) from failure
        row["filling"] = filled["mode"]
        row["change_last_halving"], row["settled"] = last_change(run, spectra, components)
        rows[number] = row
        data[number] = {
            name: np.stack(
                [spectra.values[name][(slice(None), *step._index(text))] for text in names], axis=1
            )
            for name, names in components.items()
        }
        report["computed_points"] = computed
        seconds = time.time() - begun
        slowest = max(slowest, seconds)
        done = sorted(rows)
        arrays = {name: np.array([data[i][name] for i in done]) for name in components}
        chosen = _write_sweep(run, [rows[i] for i in done], arrays, components, allowed)
        context.log(
            f"field {row['field_mV_A']:g} mV/A: direct gap {row['direct_gap_meV'] or 0:.2f} meV, "
            f"Chern {row['chern']} ({seconds:.1f}s)"
        )
    done = sorted(rows)
    report["fields"] = [rows[i] for i in done]
    report["complete"] = len(done) == len(fields)
    coarse = [row["field_mV_A"] for row in report["fields"] if row["settled"] is False]
    if coarse:
        record.warn(
            WARN_PHOTOCURRENT_COARSE,
            f"the sweep's mesh is coarse at {', '.join(f'{value:g}' for value in coarse)} mV/A: a tensor is "
            f"off by an estimated {SWEEP_TOLERANCE:.0%} of its largest value or more. Compute such a field on "
            "its own, or raise photocurrent_max_refinements",
        )
    report["transitions"] = transitions(report["fields"])
    report["components"] = {name: components[name][i] for name, i in chosen.items()} if done else {}
    record.add_output(FIELD_FILE, "Photocurrents against the field (data)", "data")
    record.add_output(FIELD_ARRAYS, "Photocurrents against the field, every component", "data")
    if done:
        plot_sweep(run, report["fields"], arrays, components, chosen)
        plot_gaps(run, report["fields"])
    if report["transitions"] and run.occupied:
        beyond = 1e-3 * report["transitions"][0]["to_field_mV_A"]
        report["berry"] = berry_map(run, beyond)
    return report


def _gaps(run: FilmRun, model: WannierModel, info: dict[str, Any]) -> dict[str, Any]:
    direct, indirect = info.get("direct_gap_eV"), info.get("gap_eV")
    row: dict[str, Any] = {
        "direct_gap_meV": None if direct is None else 1e3 * float(direct),
        "indirect_gap_meV": None if indirect is None else 1e3 * float(indirect),
        "metal": bool(info.get("metal")),
        "chern": None,
        "chern_converged": None,
    }
    occupied = info.get("n_occ") or run.occupied
    if occupied and direct is not None and float(direct) > CLOSED_GAP_EV:
        row.update(chern_number(run, model, int(occupied)))
    return row


def transitions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neighbouring fields between which the Chern number changes, nearest zero field first."""
    known = [row for row in rows if row["chern"] is not None and row["chern_converged"]]
    found = []
    for lower, upper in zip(known, known[1:]):
        if lower["chern"] != upper["chern"]:
            near, far = sorted((lower, upper), key=lambda row: abs(row["field_mV_A"]))
            found.append(
                {
                    "from_field_mV_A": near["field_mV_A"],
                    "to_field_mV_A": far["field_mV_A"],
                    "from_chern": near["chern"],
                    "to_chern": far["chern"],
                }
            )
    return sorted(found, key=lambda entry: abs(entry["to_field_mV_A"]))


def _write_sweep(run: FilmRun, rows, arrays, components, allowed) -> dict[str, int]:
    """The leading component of every tensor as JSON, every in-plane one as arrays."""
    flat = {name: values.reshape(1, 1, -1, values.shape[-1]) for name, values in arrays.items()}
    chosen = step.map_components(flat, components, allowed)
    omega = [round(float(x), 9) for x in run.omega]
    unit = step._Spectra(run.normal).unit
    write_json_atomic(
        run.context.workspace / FIELD_FILE,
        {
            "omega_eV": omega,
            "fields": rows,
            "tensors": {
                name: {
                    "label": step.TENSORS[name]["label"],
                    "component": components[name][at],
                    "unit": unit(name),
                    "values": [step._significant(line) for line in arrays[name][..., at]],
                }
                for name, at in chosen.items()
            },
        },
    )
    save_arrays(
        run,
        FIELD_ARRAYS,
        "",
        listed=False,
        omega_eV=run.omega,
        fields_mV_A=np.array([row["field_mV_A"] for row in rows]),
        **{name: values.astype(np.float32) for name, values in arrays.items()},
        **{f"{name}_components": np.asarray(names) for name, names in components.items()},
    )
    return chosen


def plot_sweep(run: FilmRun, rows, arrays, components, chosen: dict[str, int]) -> None:
    fields = np.array([row["field_mV_A"] for row in rows])
    if len(fields) < 2 or len(run.omega) < 2 or not chosen:
        return

    def draw(figure) -> None:
        axes = figure.subplots(1, len(chosen), squeeze=False)[0]
        unit = step._Spectra(run.normal).unit
        for axis, (name, at) in zip(axes, chosen.items()):
            values = arrays[name][..., at]
            limit = float(np.quantile(np.abs(values), 0.995)) or 1.0
            image = axis.pcolormesh(
                run.omega,
                fields,
                values,
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                shading="nearest",
                rasterized=True,
            )
            figure.colorbar(image, ax=axis, label=step.unit_text(unit(name)))
            axis.set_xlabel("Photon energy (eV)")
            axis.set_title(f"{step.TENSORS[name]['label']} {components[name][at]}", fontsize=9)
        axes[0].set_ylabel("Field inside the layer (mV/Å)")
        figure.tight_layout()

    drawn(run, "photocurrent_field.png", "Photocurrents against the field", (5.2 * len(chosen), 4.2), draw)


def plot_gaps(run: FilmRun, rows) -> None:
    shown = [row for row in rows if row["direct_gap_meV"] is not None]
    if len(shown) < 2:
        return

    def draw(figure) -> None:
        axis = figure.subplots()
        x = [row["field_mV_A"] for row in shown]
        axis.plot(
            x,
            [row["direct_gap_meV"] for row in shown],
            color=LINE_PALETTE[0],
            marker="o",
            ms=3,
            label="direct",
        )
        if all(row["indirect_gap_meV"] is not None for row in shown):
            indirect = [row["indirect_gap_meV"] for row in shown]
            axis.plot(x, indirect, color=LINE_PALETTE[1], marker="s", ms=3, linewidth=1.0, label="indirect")
        axis.axhline(0.0, color="#888888", linewidth=0.8)
        for row in shown:
            text = "" if row["chern"] is None else f"{row['chern']}"
            axis.annotate(
                text,
                (row["field_mV_A"], row["direct_gap_meV"]),
                (0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
        axis.set(xlabel="Field inside the layer (mV/Å)", ylabel="Gap (meV); Chern number at each point")
        axis.legend(frameon=False, fontsize=8)

    drawn(run, "photocurrent_field_gap.png", "Gap and Chern number against the field", (5.6, 4.0), draw)


def berry_map(run: FilmRun, value: float) -> dict[str, Any]:
    """The Berry curvature of the occupied bands over the zone at the field ``value``.

    Past a closing the curvature sits in spots as narrow as the gap over the band velocity, so the
    zone starts in coarse cells and each one that holds much flux is quartered.
    """
    occupied = run.occupied
    assert occupied is not None
    shape, points = zone_points(run, BERRY_SPACING_INVA)
    axes = plane_axes(run.context.folded_axes[0])
    in_plane = list(run.context.periodic)
    model = run.at(value)
    side = np.tile(1.0 / np.asarray(shape), (len(points), 1))
    corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
    kept: list[tuple[np.ndarray, ...]] = []
    computed = 0
    for halving in range(BERRY_HALVINGS + 1):
        options = run.context.parallel("Berry curvature in the field", CURVATURE_MATRICES, len(points))
        try:
            curvature = berry_plane(model, points, plane=axes, occupied_bands=occupied, execution=options)
        except ValueError as error:
            return {"field_mV_A": 1e3 * value, "skipped": str(error)}
        computed += len(points)
        flux = np.asarray(curvature["omega_reduced"], dtype=float) * side.prod(axis=1) / (2.0 * np.pi)
        large = np.abs(flux) > BERRY_CELL_FLUX
        if halving == BERRY_HALVINGS or not large.any():
            large[:] = False
        done = ~large
        omega = np.asarray(curvature["omega_cartesian"], dtype=float)
        kept.append((points[done][:, in_plane], side[done], omega[done], flux[done]))
        if not large.any():
            break
        centres = np.repeat(points[large], 4, axis=0)
        side = np.repeat(side[large], 4, axis=0) / 2.0
        centres[:, in_plane] += 0.5 * np.tile(corners, (int(large.sum()), 1)) * side
        points = centres
    centre, side, omega, flux = (np.concatenate(part) for part in zip(*kept, strict=True))
    basis = plane_basis(run)[0]
    k = centre - np.round(centre)
    images = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    around = (k[:, None] + images) @ basis
    nearest = np.linalg.norm(around, axis=-1).argmin(axis=1)
    k_cartesian = around[np.arange(len(k)), nearest]
    save_arrays(
        run,
        BERRY_FILE,
        "Berry curvature beyond the transition (data)",
        k_cartesian=k_cartesian,
        cell_sides=side,
        reciprocal=basis,
        omega_A2=omega,
        flux_over_2pi=flux,
        field_mV_A=1e3 * value,
    )
    weight = np.abs(flux)

    def share(of: np.ndarray, part: float) -> float:
        """The value of ``of`` below which ``part`` of the total flux, sign aside, lies."""
        order = np.argsort(of)
        total = np.cumsum(weight[order])
        return float(of[order][np.searchsorted(total, part * total[-1])])

    def draw(figure) -> None:
        from matplotlib.collections import PolyCollection

        axis = figure.subplots()
        zone = float(np.abs(zone_outline(basis)).max())
        reach = 1.4 * share(np.linalg.norm(k_cartesian, axis=1), 0.9)
        zone_axes(axis, run, reach if reach < zone else None)
        limit = share(np.abs(omega), 0.8) or 1.0
        # The cells with their images: the zone's edge cuts through some.
        cells = (0.5 * corners[None] * side[:, None]) @ basis + k_cartesian[:, None]
        shown = (cells[:, None] + (images @ basis)[None, :, None]).reshape(-1, 4, 2)
        values = np.repeat(omega, len(images))
        inside = np.abs(shown.mean(axis=1)).max(axis=1) < 1.2 * min(reach, zone)
        patches = PolyCollection(
            list(shown[inside]), array=values[inside], cmap="RdBu_r", edgecolors="face", linewidths=0.2
        )
        patches.set_clim(-limit, limit)
        patches.set_rasterized(True)
        axis.add_collection(patches)
        figure.colorbar(patches, ax=axis, label="Ω (Å²)", extend="both")

    drawn(run, "photocurrent_berry.png", f"Berry curvature at {1e3 * value:g} mV/Å", (6, 5), draw)
    return {
        "field_mV_A": round(1e3 * value, 6),
        "mesh": list(shape),
        "computed_points": computed,
        "smallest_cell_invA": float((side * np.linalg.norm(basis, axis=1)).min()),
        "largest_A2": float(np.abs(omega).max()),
        "integral_over_2pi": float(flux.sum()),
        "data_file": BERRY_FILE,
    }


# --- spin on a contour -------------------------------------------------------------------------------


def spin_pairs(run: FilmRun) -> tuple[np.ndarray, np.ndarray, str] | str:
    """The up and the down function of every orbital, and their order in the run; or why they are unknown.

    Wannier codes write the spinor projections either pairwise or all up before all down. The atoms
    must repeat accordingly; where both orders do, time reversal decides: with the right pairs only the
    magnetism is odd under it.
    """
    context, model = run.context, run.model
    count = model.nbnd
    if not context.spinors or count % 2:
        return "the Wannier functions are not spinors"
    half = count // 2
    orders = {
        "interleaved": (np.arange(0, count, 2), np.arange(1, count, 2)),
        "blocked": (np.arange(half), np.arange(half, count)),
    }
    if len(context.atoms):
        _, atom_of = site_positions(context.centres, context.atoms, np.asarray(context.lattice, float))
        orders = {
            name: pair for name, pair in orders.items() if np.array_equal(atom_of[pair[0]], atom_of[pair[1]])
        }
    if not orders:
        return "the up and down functions do not sit on the same atoms in either order"
    hopping = np.asarray(model.hopping_matrices)
    size = float(np.linalg.norm(hopping - _levels(hopping, model)))
    odd = {}
    for name in orders:
        matrix = time_reversal_matrix(count, name)
        odd[name] = float(np.linalg.norm(hopping - matrix @ hopping.conj() @ matrix.conj().T)) / (
            2 * size or 1.0
        )
    best = min(odd, key=lambda name: odd[name])
    if len(odd) == 2 and min(odd.values()) > PAIRING_MARGIN * max(odd.values()):
        return "neither order of the up and down functions stands out"
    return (*orders[best], best)


def _levels(hopping: np.ndarray, model: WannierModel) -> np.ndarray:
    """The mean level on the home cell's diagonal, which says nothing about the spin."""
    home = int(np.flatnonzero(~model.translations.any(axis=1))[0])
    level = np.zeros_like(hopping)
    np.fill_diagonal(level[home], np.trace(hopping[home]) / model.nbnd)
    return level


def contours(run: FilmRun, energy: float, spacing: float) -> list[tuple[int, np.ndarray]]:
    """(band, fractional k along a line) of every line where a band crosses ``energy``, around Gamma."""
    from contourpy import contour_generator

    shape, points = zone_points(run, GAP_SPACING_INVA)
    options = run.context.parallel("constant-energy contour", 2, len(points))
    levels = run.model.energies(points, execution=options)
    crossed = np.flatnonzero((levels.min(axis=1) < energy) & (levels.max(axis=1) > energy))
    rows, columns = np.meshgrid(*(np.arange(-(n // 2), n - n // 2 + 1) for n in shape), indexing="ij")
    basis, _ = plane_basis(run)
    a, b = run.context.periodic
    lines = []
    for band in crossed.tolist():
        grid = levels[band].reshape(shape)[rows % shape[0], columns % shape[1]]
        for line in contour_generator(columns / shape[1], rows / shape[0], grid).lines(energy):
            pair = np.asarray(line)[:, ::-1]
            along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pair @ basis, axis=0), axis=1))))
            if along[-1] < spacing:
                continue
            at = np.linspace(0.0, along[-1], max(int(along[-1] / spacing), 8) + 1)
            k = np.zeros((len(at), 3))
            k[:, a], k[:, b] = (np.interp(at, along, pair[:, i]) for i in (0, 1))
            lines.append((band, k))
    return lines


def spin_of_states(model: WannierModel, k, bands, up, down, tolerance: float, execution) -> np.ndarray:
    """<S> / hbar (point, 3) of band ``bands[i]`` at ``k[i]``, averaged over the levels within ``tolerance``."""
    solution = model.eigenstates(k, execution=execution)
    spin = np.empty((len(k), 3))
    for i, band in enumerate(bands):
        level = solution.energies[:, i]
        block = np.flatnonzero(np.abs(level - level[band]) <= tolerance)
        states = np.asarray(solution.coefficients[i])[:, block]
        upper, lower = states[up], states[down]
        across = np.sum(upper.conj() * lower)
        spin[i] = np.array([across.real, across.imag, 0.5 * np.sum(np.abs(upper) ** 2 - np.abs(lower) ** 2)])
        spin[i] /= len(block)
    return spin


def spin_window(lines: list[np.ndarray]) -> float | None:
    """How far a figure of these contours (Cartesian) looks: over the closed ones around Gamma, else the zone."""
    reach = 0.0
    for line in lines:
        angle = np.unwrap(np.arctan2(line[:, 1], line[:, 0]))
        if abs(abs(angle[-1] - angle[0]) - 2.0 * np.pi) < 1e-3:
            reach = max(reach, float(np.abs(line).max()))
    return 1.3 * reach or None


def spin_contours(run: FilmRun, energy: float) -> dict[str, Any]:
    """The spin along the contours of ``energy`` (eV from E_F)."""
    context = run.context
    report: dict[str, Any] = {"energy_eV": energy, "field_mV_A": 1e3 * run.field, "approximate": True}

    def skipped(reason: str) -> dict[str, Any]:
        context.record.warn(WARN_PHOTOCURRENT_SPIN, f"the spin at {energy:g} eV was not computed: {reason}")
        return {**report, "skipped": reason}

    pairs = spin_pairs(run)
    if isinstance(pairs, str):
        return skipped(pairs)
    up, down, order = pairs
    try:
        lines = contours(run, energy, CONTOUR_SPACING_INVA)
    except ImportError as error:
        return skipped(str(error))
    if not lines:
        return skipped("no band crosses this energy")
    k = np.concatenate([points for _, points in lines])
    bands = np.concatenate([np.full(len(points), band) for band, points in lines])
    number = np.concatenate([np.full(len(points), i) for i, (_, points) in enumerate(lines)])
    execution = context.parallel("spin on the contour", STATE_MATRICES, len(k))
    spin = spin_of_states(run.model, k, bands, up, down, run.widest_block, execution)
    basis, _ = plane_basis(run)
    cartesian = k[:, list(context.periodic)] @ basis
    save_arrays(
        run,
        SPIN_FILE,
        "Spin on the constant-energy contour (data)",
        energy_eV=energy,
        field_mV_A=1e3 * run.field,
        k_cartesian=cartesian,
        band=bands + 1,
        line=number,
        spin_hbar=spin,
    )
    report.update(
        lines=len(lines),
        bands=sorted({int(band) + 1 for band, _ in lines}),
        largest_out_of_plane=float(np.abs(spin[:, run.normal]).max()),
        largest_in_plane=float(np.linalg.norm(np.delete(spin, run.normal, axis=1), axis=1).max()),
        function_order=order,
        data_file=SPIN_FILE,
    )

    def draw(figure) -> None:
        from matplotlib.colors import LinearSegmentedColormap

        own_lines = [cartesian[number == i] for i in range(len(lines))]
        reach = spin_window(own_lines) or 1.03 * float(np.abs(zone_outline(basis)).max())
        every = max(round(reach / ARROWS_PER_REACH / CONTOUR_SPACING_INVA), 1)
        plane = [i for i in range(3) if i != run.normal]
        colours = LinearSegmentedColormap.from_list("spin", SPIN_COLOURS)
        axes = figure.subplots(1, 2, sharex=True, sharey=True)
        panels = ((1.0, "as calculated"), (-1.0, "magnetic order reversed"))
        for axis, (sign, label) in zip(axes, panels, strict=True):
            zone_axes(axis, run, reach)
            for shift in np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ basis:
                for i, line in enumerate(own_lines):
                    own = sign * line + shift
                    if np.abs(own).max(axis=1).min() > reach:
                        continue
                    axis.plot(own[:, 0], own[:, 1], color="#222222", linewidth=0.7)
                    arrows = axis.quiver(
                        *own[::every].T,
                        *(sign * spin[number == i][::every][:, [*plane, run.normal]]).T,
                        cmap=colours,
                        clim=(-0.5, 0.5),
                        width=0.003,
                        scale=5.0,
                    )
            axis.set_title(label, fontsize=9)
        axes[1].set_ylabel("")
        figure.tight_layout()
        figure.colorbar(arrows, ax=axes, label=f"S$_{step.CARTESIAN[run.normal]}$ (ħ)", shrink=0.85)

    drawn(run, "photocurrent_spin.png", f"Spin at {energy:g} eV", (10, 4.8), draw)
    return report
