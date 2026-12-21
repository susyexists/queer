"""The QUEER_LZ_HALL step: the Landau-Zener Hall response of a 2D Wannier model.

The quasistatic sheet Hall current J_H(E) of a film in an in-plane field E and
its harmonics under a drive E0 sin(theta) (the HHH response, Eqs. 7-13), from
:mod:`queer.finite_field` on the model of
:class:`~queer.compat.generator.wannier_steps.WannierStepContext`. Nothing in it
is specific to a material:

- **The band pair** is the last filled and the first empty band of the filling
  :meth:`~WannierStepContext.resolve_occupation` picks (the charge-neutral one
  when the DFT run's NELECT is known); the set must be isolated. A spinor model
  counts each band once, a spin-unpolarized model twice.
- **The field** lies in the layer at ``field_angle_deg`` from the first in-plane
  lattice vector; the transverse axis is the layer normal times the field, so
  the Hall sign follows the cell's orientation.
- **The valleys** come from the model, not from a guess at Gamma. On a
  ``lz_scan_mesh`` x ``lz_scan_mesh`` grid over the zone, the local Eq. 8 field
  E_c(k) = pi eps_g / (4 sqrt(g^cv_ss)) of the pair is evaluated, its lowest
  local minima are refined, and the drive range ``hall_field_max_V_m`` defaults
  to twice the smallest E_c, or the largest range below it at which the
  valleys stay separate and local. Every k whose tunnelling probability at the
  strongest drive, exp(-E_c / E_max), reaches 1e-6 is active (each valley's own
  layout then runs to HHH's p_cut within its window); each connected active region of the periodic grid is a valley, with
  its plane origin at the region's centroid (Gamma for a ring of minima around
  it, K and K' for a gapped honeycomb lattice) and its crossing window 1.5 times
  its extent plus three grid steps. Overlapping windows merge. Each valley is
  then resolved on a grid of its own (the zone grid may be coarser than the
  valley), and its window grows along the field until the population injected
  at a crossing has decayed to 1e-2 at the strongest drive (the relaxation
  length e E_max T1 / hbar), short of the next valley on its lines; the weight
  left outside is in ``window_tail_weight``. A default drive range is lowered to
  where the windows hold that population (``field_max_source`` then says
  ``relaxation_window``); a drive asked for beyond it runs with a warning. No window may
  hold a point together with its periodic image (2 sqrt 2 W below the shortest
  reciprocal vector), and the active regions may not pass a quarter of the
  zone: a drive asked for beyond that is no local avoided crossing,
  ``lz_hall_not_local``. A drive asked for at which no k-point reaches 1e-6 gives
  a zero response with no valleys and the warning ``lz_no_tunnelling``.
- **The response** of each valley is prepared on its own plane
  (:class:`~queer.finite_field.api.PreparedHallResponse`, ``hall_preset``,
  ``relaxation_T1_ps`` / ``relaxation_T2_ps``, ``quadrature_du``); lines run on
  the step's worker plan and are checkpointed under ``.lz_hall_cache``, so a
  requeued job resumes. J_H on +-``hall_field_points`` fields up to the drive
  range and the sine and cosine harmonics up to ``hall_harmonics_max`` are summed
  over the valleys (both are linear in J_H).
- **The readouts** of that one preparation are stored per band in
  ``Out/lz_hall_readouts.json``: Eqs. 10-11 with Omega_c, with Omega_v and with
  their difference (the electron and the hole it leaves). The arrays of
  ``Out/lz_hall.json`` stay the preset's own band. ``hall_metric_dipole`` adds the
  field-induced curvature of the same tunnelled population: its total (the
  polarizability of each band against every other band of the model), the
  quantum-metric-dipole term (the band's metric over the gap to its pair partner)
  and their difference, the additional interband contribution. It is first order
  in (pi/2) E / E_c, about doubles the line preparation, and is defined
  on the populations of Eqs. 7, 8, 10 and 11 only (not ``hall_preset`` physical).

``lz_origin_frac`` and ``lz_window_invA`` (API only) fix one valley by hand, to
reproduce a published layout. The step writes ``Out/lz_hall.json`` (the valleys,
their lines' crossings, the current and the harmonics, and Omega_c, Omega_v and
g^cv along each valley's field line through its origin), ``Out/lz_scan.json``
(the E_c map), their figures and ``Out/lz_hall_readouts.json``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np

from ...capabilities import CapabilityError
from ...execution import ExecutionOptions, execution_session
from ...finite_field import NativePlaneModel
from ...finite_field.api import PreparedHallResponse
from ...finite_field.native import FieldPlane
from ...finite_field.transport.hall import READOUT_BANDS
from ...finite_field.units import critical_field, eE, hall_prefactor, kappa
from .occupation import refine_minimum
from .plots import new_figure, save_figure
from .pythtb_params import DEFAULT_PARAMS
from .results import (
    ERR_BAD_PARAMS,
    ERR_NUMERICAL,
    ERR_TIME_BUDGET,
    OUT_DIR,
    WARN_LZ_CANCELS,
    WARN_LZ_INDUCED,
    WARN_LZ_NO_TUNNELLING,
    WARN_LZ_WINDOW,
    WARN_PLOT_SKIPPED,
    RunnerError,
    write_json_atomic,
)
from .wannier_steps import WannierStepContext

PRESETS = {
    "paper": "paper",
    "paper_figures": "paper_figures",
    "physical": "physical",
    "physical_eq8": "physical_eq8",
}
# Presets whose populations depend on the phases and the branch-point exponent: the
# metric-dipole readout is defined on the populations of Eqs. 7, 8, 10 and 11 only.
NO_METRIC_DIPOLE = ("physical",)
READOUTS_FILE = "lz_hall_readouts.json"
READOUTS_SCHEMA = "queer.lz_hall.readouts.v1"
READOUT_ARRAYS = ("current_A_per_m", "current_minus_field_A_per_m", "a_A_per_m", "b_A_per_m")
# The metric-dipole readouts by the name they are stored under.
DIPOLE_READOUTS = (("total", "metric_dipole"), ("qmd", "metric_dipole_qmd"), ("aic", "metric_dipole_aic"))
# The metric-dipole readout dresses the bands to first order in (pi/2) E / E_c.
VALIDITY_LIMIT = 1.0
# Less than this share left of the lines' contributions is reported as a cancellation.
CANCELLED_SHARE = 0.05
# A valley's window is this many times its active extent, plus grid steps.
WINDOW_FACTOR = 1.5
WINDOW_STEPS = 3
# An active region larger than this share of the zone is no local crossing.
LOCAL_SHARE = 0.25
# A k-point is active while its Landau-Zener probability at the strongest drive,
# exp(-E_c / E_max), is at least this: beyond it the integrand is negligible
# (each valley's own layout still runs to HHH's p_cut within its window).
ACTIVE_WEIGHT = 1e-6
# Local minima of E_c refined, lowest first.
MINIMA_REFINED = 8
# A valley is re-scanned on its own grid of this many points per axis until its
# active region spans at least RESOLVED_STEPS of that grid's steps from its centre:
# the zone grid alone can put a valley smaller than its cell a whole step off.
LOCAL_POINTS = 33
RESOLVED_STEPS = 6
LOCAL_ROUNDS = 16
# A window ends where the population injected at a crossing has decayed to this.
TAIL_WEIGHT = 1e-2
CACHE_DIR = ".lz_hall_cache"
LINE_SAMPLES = 401
NOT_LOCAL = "lz_hall_not_local"
NOTHING_TUNNELS = "no k-point tunnels within the drive range"


# ------------------------------------------------------------------ geometry


def field_axes(lattice, periodic: Sequence[int], angle_deg: float):
    """Unit field direction, transverse direction and layer normal (Cartesian).

    The field is ``angle_deg`` from the first periodic lattice vector, within
    the layer; transverse = normal x field, normal = b_a x b_b / |b_a x b_b|.
    """
    lattice = np.asarray(lattice, dtype=float)
    reciprocal = 2.0 * np.pi * np.linalg.inv(lattice).T
    a, b = periodic
    normal = np.cross(reciprocal[a], reciprocal[b])
    normal /= np.linalg.norm(normal)
    first = lattice[a] - (lattice[a] @ normal) * normal
    first /= np.linalg.norm(first)
    theta = math.radians(float(angle_deg))
    direction = math.cos(theta) * first + math.sin(theta) * np.cross(normal, first)
    return direction, np.cross(normal, direction), normal


def plane_coordinates(fractional, reciprocal, direction, transverse):
    """(s, t) in 1/A of fractional points, from the plane origin at Gamma."""
    cartesian = np.asarray(fractional, dtype=float) @ reciprocal
    return cartesian @ direction, cartesian @ transverse


def _scan_chunk(view, s, t):
    """eps_g and g^cv_ss of the band pair at plane points (a worker's share)."""
    geometry = view.geometry(np.asarray(s), np.asarray(t))
    return np.asarray(geometry.eps_c - geometry.eps_v), np.asarray(geometry.g_cv)[..., 0]


def local_critical_field(gap, metric):
    """Eq. 8 at every k (V/m): infinite where the pair has no metric along the field."""
    with np.errstate(divide="ignore", invalid="ignore"):
        field = critical_field(np.maximum(gap, 0.0), metric)
    return np.where(np.isfinite(field) & (metric > 0), field, np.inf)


def periodic_components(mask: np.ndarray) -> list[np.ndarray]:
    """Connected True regions of a periodic 2D grid (4-neighbours), as flat indices."""
    n0, n1 = mask.shape
    label = np.full(mask.shape, -1, dtype=int)
    regions: list[np.ndarray] = []
    for start in zip(*np.nonzero(mask)):
        if label[start] >= 0:
            continue
        stack, members = [start], []
        label[start] = len(regions)
        while stack:
            i, j = stack.pop()
            members.append(i * n1 + j)
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p, q = (i + di) % n0, (j + dj) % n1
                if mask[p, q] and label[p, q] < 0:
                    label[p, q] = len(regions)
                    stack.append((p, q))
        regions.append(np.asarray(sorted(members)))
    return regions


def region_valley(fractional, reciprocal, step_invA: float) -> dict[str, Any]:
    """A region's periodic centroid, extent and window: its points unwrapped to the
    image nearest the first one, then averaged."""
    points = np.asarray(fractional, dtype=float)
    unwrapped = points - np.round(points - points[0])
    centre = unwrapped.mean(axis=0)
    radius = float(np.max(np.linalg.norm((unwrapped - centre) @ reciprocal, axis=1)))
    return {
        "origin_frac": np.mod(centre + 0.5, 1.0) - 0.5,
        "extent_invA": radius,
        "window_invA": WINDOW_FACTOR * radius + WINDOW_STEPS * step_invA,
        "points": unwrapped,
    }


def merge_overlapping(valleys: list[dict[str, Any]], reciprocal, step_invA: float) -> list[dict[str, Any]]:
    """Valleys whose windows overlap (nearest images) become one."""
    valleys = list(valleys)
    merged = True
    while merged and len(valleys) > 1:
        merged = False
        for i in range(len(valleys)):
            for j in range(i + 1, len(valleys)):
                d = valleys[i]["origin_frac"] - valleys[j]["origin_frac"]
                d -= np.round(d)
                if np.linalg.norm(d @ reciprocal) < valleys[i]["window_invA"] + valleys[j]["window_invA"]:
                    points = np.concatenate([valleys[i]["points"], valleys[j]["points"]])
                    joined = region_valley(points, reciprocal, step_invA)
                    joined["minima"] = valleys[i].get("minima", []) + valleys[j].get("minima", [])
                    valleys = [v for k, v in enumerate(valleys) if k not in (i, j)] + [joined]
                    merged = True
                    break
            if merged:
                break
    return valleys


# ------------------------------------------------------------------ the step


def run_lz_hall(context: WannierStepContext) -> None:
    """Valleys of the band pair's local critical field, then J_H and its harmonics."""
    params = context.params
    record = context.record
    started = time.time()
    if len(context.periodic) != 2:
        raise RunnerError(
            ERR_BAD_PARAMS,
            "the Landau-Zener Hall response is a film's: the model must be 2D "
            f"(it is periodic along {list(context.periodic)})",
        )
    occupation = context.resolve_occupation()
    block: dict[str, Any] = {"occupation": occupation}
    record.results["lz_hall"] = block
    occupied = occupation.get("n_occ")
    if not occupied or not occupation.get("isolated"):
        block["applicable"] = False
        block["reason"] = (
            "No isolated filled band set: the response needs a last filled and a first empty "
            "band separated everywhere (set occupied_bands, or check the gap)."
        )
        return
    pair = (int(occupied) - 1, int(occupied))
    preset = str(params.driver_value("hall_preset", DEFAULT_PARAMS["hall_preset"])).lower()
    if preset not in PRESETS:
        raise RunnerError(ERR_BAD_PARAMS, f"hall_preset must be one of {sorted(PRESETS)}")
    metric_dipole = bool(params.get("hall_metric_dipole", False))
    if metric_dipole and preset in NO_METRIC_DIPOLE:
        allowed = sorted(name for name in PRESETS if name not in NO_METRIC_DIPOLE)
        raise RunnerError(
            ERR_BAD_PARAMS,
            f"hall_metric_dipole is not available with hall_preset {preset}: the readout is defined on "
            f"the populations of Eqs. 7, 8, 10 and 11 (use one of {allowed})",
        )
    lattice = np.asarray(context.lattice, dtype=float)
    reciprocal = 2.0 * np.pi * np.linalg.inv(lattice).T
    direction, transverse, normal = field_axes(
        lattice, context.periodic, float(params.driver_value("field_angle_deg", 0.0))
    )
    degeneracy = 1 if context.spinors else 2
    plane = FieldPlane(origin=(0.0, 0.0, 0.0), direction=tuple(direction), transverse=tuple(transverse))
    native = _native(context, plane, pair, degeneracy)
    scan = scan_critical_field(context, native, reciprocal, direction, transverse)
    if not math.isfinite(scan["Ec_min_V_m"]):
        block["applicable"] = False
        block["reason"] = "The band pair has no finite critical field anywhere in the zone."
        return
    from ...finite_field.config import preset as named_preset

    cut = min(float(named_preset(PRESETS[preset]).quadrature.p_cut), math.log(1.0 / ACTIVE_WEIGHT))
    field_max, field_source, valleys = choose_valleys(context, scan, reciprocal, cut)
    if not valleys:
        record.warn(
            WARN_LZ_NO_TUNNELLING,
            f"no k-point tunnels at {field_max:.4g} V/m: the smallest critical field of the zone, "
            f"{scan['Ec_min_V_m']:.4g} V/m, leaves a probability of at most {math.exp(-cut):.0e}. "
            "The stored current and harmonics are zero.",
        )
    elif params.get("lz_origin_frac") is None:
        t1 = float(params.driver_value("relaxation_T1_ps", 2.0)) * 1e-12
        cap = window_cap(reciprocal, context.periodic)

        def laid_out(found, field):
            centred = centre_valleys(
                context, native, found, scan, cut * field, reciprocal, direction, transverse
            )
            return relax_windows(
                centred, reciprocal, context.periodic, direction, transverse, float(kappa(field, t1)), cap
            )

        valleys = laid_out(valleys, field_max)
        if not params.get("hall_field_max_V_m"):
            # A default drive must be one the windows hold: lower it to where they do
            # (a few rounds, since a valley's extent follows the drive).
            for _ in range(LOCAL_ROUNDS):
                held = field_in_windows(valleys, field_max, t1)
                lower = held < field_max * (1.0 - 1e-6)
                fewer = valleys_at(scan, reciprocal, cut * held, cap)[0] if lower else []
                if not fewer:
                    break
                field_max, field_source, valleys = held, "relaxation_window", laid_out(fewer, held)
        outside = max(float(v["window_tail_weight"]) for v in valleys)
        if outside > TAIL_WEIGHT * (1.0 + 1e-6):
            record.warn(
                WARN_LZ_WINDOW,
                f"the Landau-Zener windows leave {100 * outside:.0f}% of the tunnelled population "
                f"outside at {field_max:.4g} V/m: its carriers cross more of the zone than a local "
                "avoided crossing holds, so the strongest drives are not converged "
                "(lower hall_field_max_V_m or relaxation_T1_ps)",
            )
    record_scan(context, scan, cut * field_max)
    options = _options(params, preset, field_max)
    block.update(
        applicable=True,
        band_pair=[pair[0] + 1, pair[1] + 1],
        spin_degeneracy=degeneracy,
        preset=preset,
        plane={
            "field_direction_cart": direction.tolist(),
            "transverse_cart": transverse.tolist(),
            "normal_cart": normal.tolist(),
            "field_angle_deg": float(params.driver_value("field_angle_deg", 0.0)),
        },
        Ec_min_V_m=scan["Ec_min_V_m"],
        field_max_V_m=field_max,
        field_max_source=field_source,
    )
    count = int(params.driver_value("hall_field_points", DEFAULT_PARAMS["hall_field_points"]))
    # The last amplitude is the prepared E_max exactly (the harmonics refuse one beyond).
    fields = np.minimum(np.linspace(field_max / count, field_max, count), field_max)
    n_max = int(params.driver_value("hall_harmonics_max", 31))
    total_plus = np.zeros(len(fields))
    total_minus = np.zeros(len(fields))
    b_total = a_total = None
    valley_records = []
    readouts = converged = sizes = None
    statistics = []
    budget = float(params.driver_value("time_budget_s", 0) or 0)
    for index, valley in enumerate(valleys):
        began = time.time()
        response, lines_record = _prepare_valley(
            context, valley, direction, transverse, pair, degeneracy, options, started, budget, index
        )
        context.log(
            f"Landau-Zener lines, valley {index + 1}: {len(lines_record)} lines ready in "
            f"{time.time() - began:.1f} s"
        )
        began = time.time()
        current = np.asarray(response.hall(np.concatenate([fields, -fields]))["current"], dtype=float)
        harmonic = response.harmonics(fields, n_max)
        context.log(
            f"Landau-Zener readout berry, band {options['conventions'].berry} (top level), "
            f"valley {index + 1}: {time.time() - began:.1f} s"
        )
        b, a = np.asarray(harmonic["b"], dtype=float), np.asarray(harmonic["a"], dtype=float)
        orders = np.asarray(harmonic["orders"], dtype=int)
        total_plus += current[: len(fields)]
        total_minus += current[len(fields) :]
        b_total = b if b_total is None else b_total + b
        a_total = a if a_total is None else a_total + a
        own = (_readout_arrays(current, a, b, len(fields)), bool(harmonic.metadata.get("converged", True)))
        found, reached = valley_readouts(context, response, fields, n_max, own, metric_dipole, index)
        readouts = _merged(readouts, found, np.add)
        converged = _merged(converged, reached, np.logical_and)
        sizes = _merged(sizes, uncancelled_sizes(response, fields, metric_dipole), np.add)
        if metric_dipole:
            statistics.append(induced_statistics(response))
        # After the last evaluation: a field scan may add response flags.
        diagnostics = response.calculator.diagnostics()
        valley_records.append(
            {
                "origin_frac": [float(x) for x in valley["origin_frac"]],
                "origin_cart": [float(x) for x in valley["origin_frac"] @ reciprocal],
                "window_invA": float(valley["window_invA"]),
                "extent_invA": float(valley["extent_invA"]),
                "relaxation_length_invA": valley.get("relaxation_length_invA"),
                "window_tail_weight": valley.get("window_tail_weight"),
                "window_limit": valley.get("window_limit"),
                "minima": valley.get("minima", []),
                "n_lines": len(response.lines),
                "t_max_invA": [float(x) for x in np.ravel(response.layout.t_max)],
                "harmonics_converged": bool(harmonic.metadata.get("converged", True)),
                "flags": valley_flags(diagnostics),
                "lines": lines_record,
                "along_field": along_field(
                    native_for(context, valley, direction, transverse, pair, degeneracy),
                    float(valley["window_invA"]),
                ),
                "current_A_per_m": current[: len(fields)].tolist(),
                "b_A_per_m": b.tolist(),
            }
        )
    if not valleys:
        orders = np.arange(n_max + 1)
        readouts, converged, sizes = zero_readouts(len(fields), len(orders), metric_dipole)
        a_total, b_total = (readouts["berry"]["c"][key] for key in ("a_A_per_m", "b_A_per_m"))
    block.update(
        n_valleys=len(valley_records),
        n_lines=int(sum(v["n_lines"] for v in valley_records)),
        fields_V_m=fields.tolist(),
        b1_at_max_A_per_m=_at_order(b_total, orders, 1),
        b3_at_max_A_per_m=_at_order(b_total, orders, 3),
        seconds=time.time() - started,
    )
    conventions = conventions_record(options["conventions"], degeneracy, metric_dipole)
    data = {
        "valleys": valley_records,
        "fields_V_m": fields,
        "current_A_per_m": total_plus,
        "current_minus_field_A_per_m": total_minus,
        "orders": orders,
        "b_A_per_m": b_total,
        "a_A_per_m": a_total,
        "conventions": conventions,
    }
    stored = {
        "schema": READOUTS_SCHEMA,
        "fields_V_m": fields,
        "orders": orders,
        "top_level": {"readout": "berry", "band": options["conventions"].berry},
        "conventions": conventions,
        "readouts": readouts,
        "harmonics_converged": converged,
        "surviving_share": surviving_shares(readouts, sizes),
    }
    block.update(readouts_file=f"{OUT_DIR}/{READOUTS_FILE}", metric_dipole=metric_dipole)
    if metric_dipole:
        summary = {
            "validity": 0.5 * math.pi * field_max / scan["Ec_min_V_m"],
            **induced_summary(statistics, field_max),
        }
        stored["metric_dipole"] = {
            "fd_step_invA": float(options["dk_induced"]),
            **summary,
            "definitions": INDUCED_DEFINITIONS,
        }
        shares = stored["surviving_share"]["metric_dipole"]["total"]
        block.update({f"metric_dipole_{name}": value for name, value in summary.items()})
        block.update(metric_dipole_surviving_share=shares)
        if valleys:
            warn_metric_dipole(record, summary, shares, field_max, scan["Ec_min_V_m"])
    write_json_atomic(context.workspace / OUT_DIR / "lz_hall.json", data)
    record.add_output(f"{OUT_DIR}/lz_hall.json", "Landau-Zener Hall response (data)", "data")
    plot_response(context, fields, total_plus, b_total)
    if valleys:
        plot_lines(context, valley_records)
    write_json_atomic(context.workspace / OUT_DIR / READOUTS_FILE, stored)
    record.add_output(f"{OUT_DIR}/{READOUTS_FILE}", "Landau-Zener Hall readouts per band (data)", "data")
    context.log(
        f"Landau-Zener Hall: {len(valley_records)} valley(s), {block['n_lines']} lines, "
        f"E_c min {scan['Ec_min_V_m']:.4g} V/m, field max {field_max:.4g} V/m"
    )


def _at_order(b, orders, order: int) -> float | None:
    hit = np.flatnonzero(orders == order)
    return float(b[-1, hit[0]]) if len(hit) else None


# ------------------------------------------------------------------ readouts

INDUCED_DEFINITIONS: Mapping[str, str] = MappingProxyType(
    {
        "current": (
            "J = -charge_sign * 2 * eE * J_HHH[W_X]: Eqs. 10-11 with the kernel W of band X in place of "
            "its Berry curvature, with the same populations, drift direction and prefactor; "
            "eE = e E in eV/Angstrom, signed"
        ),
        "kernel": (
            "W = d_s K_ts - d_t K_ss (Angstrom^3/eV) by central differences of step fd_step_invA, "
            "s along the field and t along the transverse axis"
        ),
        "total": (
            "K = the band's polarizability, G_ab = sum over the other bands m of the model of "
            "Re(A_a^{nm} A_b^{mn}) / (eps_n - eps_m)"
        ),
        "qmd": (
            "K = the band's quantum metric over its gap to the pair partner, g_ab / (eps_n - eps_partner): "
            "the quantum-metric-dipole term"
        ),
        "aic": "total - qmd: the additional interband contribution, from the bands other than the partner",
        "bands": "c: the first empty band; v: the last filled band; c_minus_v: c minus v",
        "fd_step_invA": "step of the central differences (1/Angstrom)",
        "fd_change": (
            "largest |W(step) - W(2 step)| of the total kernel over the largest |W(step)|, bands c and v, "
            "on every eighth node of every line of the run"
        ),
        "other_band_share": (
            "share of the plane integral of |W| (K of qmd) on nodes where a band other than the pair "
            "partner is the nearest in energy to the carrier band: there the split into qmd and aic "
            "differs from one taken with the nearest band (the total does not depend on the split)"
        ),
        "validity": (
            "(pi/2) * field_max / Ec_min, twice the first-order amplitude the field admixes across the "
            "pair gap where E_c is smallest: the readout is first order in this number and quantitative "
            "only where it and other_band_validity are well below 1"
        ),
        "other_band_validity": (
            "the same number for the bands other than the partner, per carrier band, as an upper bound: "
            "2 eE sqrt(g_ss - g^cv_ss) / (distance to the nearest of them) at field_max, averaged over "
            "the plane with the weight |W| of total. Beyond 1 a splitting to another band, not the pair "
            "gap, limits total and aic"
        ),
    }
)


def conventions_record(conventions, degeneracy: int, metric_dipole: bool) -> dict[str, Any]:
    """The signs and normalizations of the stored arrays, as both data files state them."""
    critical = "Eq. 8, pi eps_g / (4 |e| sqrt(g^cv_ss)) at the avoided crossing (V/m)"
    if conventions.ec_method == "ddp":
        critical = (
            "Ec_V_m of a line is the Dykhne-Davis-Pechukas exponent of its crossing's branch point (V/m); "
            f"Ec_min_V_m and the scan are {critical}"
        )
    kubo = hall_prefactor("e2_2pi_h") / (hall_prefactor(conventions.prefactor) * conventions.figure_scale)
    readouts = {
        "berry": (
            "J_HHH[Omega_X], Eqs. 10-11 with the Berry curvature of band X: J(E) = G E Int dt Sum_j rho_j "
            "Int ds exp(-|s - s_j| / lambda_1) Omega_X(s, t), G = prefactor * figure_scale * spin_degeneracy"
        ),
        "bands": (
            "c: the first empty band; v: the last filled band; c_minus_v: Omega_c - Omega_v, the electron "
            "and the hole it leaves, stored as c minus v"
        ),
        "surviving_share": (
            "largest |J| over the fields against its largest value if every field line added with one sign: "
            "near 0 the lines cancel, as where a symmetry forbids the readout, and J is their remainder"
        ),
    }
    if metric_dipole:
        readouts.update(
            metric_dipole_total=(
                "-charge_sign * 2 * eE * J_HHH[W_X], W = d_s K_ts - d_t K_ss with K the band's "
                "polarizability against every other band of the model; eE = e E in eV/Angstrom, signed"
            ),
            metric_dipole_qmd="the same with K the band's quantum metric over its gap to the pair partner",
            metric_dipole_aic="total minus qmd, the additional interband contribution",
        )
    return {
        "current": "sheet Hall current along the transverse axis (A/m), Eqs. 10-11",
        "harmonics": "J(E0 sin theta) = sum_N a_N cos(N theta) + b_N sin(N theta)",
        "Ec": critical,
        "charge_sign": int(conventions.charge_sign),
        "prefactor": str(conventions.prefactor),
        "figure_scale": float(conventions.figure_scale),
        "spin_degeneracy": int(degeneracy),
        "kubo_factor": kubo,
        "berry_band": str(conventions.berry),
        "metric": str(conventions.metric),
        "ec_method": str(conventions.ec_method),
        "drift": "k moves along charge_sign * sign(E) times the field axis (plane.field_direction_cart)",
        "transverse_axis": (
            "t = normal x field (plane.transverse_cart), the normal being the cross product of the two "
            "periodic reciprocal vectors, normalized; the current is the one along t"
        ),
        "berry_curvature": (
            "Omega = d_s A_t - d_t A_s = -2 Im <d_s u|d_t u>, s along the field and t along the "
            "transverse axis"
        ),
        "dc": (
            "a_0 is twice the DC current: J(E0 sin theta) = a_0 / 2 + sum_{N >= 1} (a_N cos(N theta) + "
            "b_N sin(N theta)), and column 0 of a_A_per_m is a_0"
        ),
        "electron_relation": (
            "J[charge_sign -1](E) = -J[charge_sign +1](-E) for the same band and the same prefactor * "
            "figure_scale * spin_degeneracy, for every readout: the odd harmonics agree, the even harmonics "
            "and the DC current change sign. In the Kubo normalization, prefactor e2_2pi_h at figure_scale "
            "1, the electron's current is kubo_factor * J(E) at charge_sign -1 and -kubo_factor * J(-E) at +1"
        ),
        "readouts": readouts,
    }


def valley_flags(diagnostics: Mapping[str, Any]) -> list[str]:
    """The flags of a valley's lines, layout and field scans, from its calculator's diagnostics."""
    names: set[str] = set()
    for key in ("line_flags", "layout_flags", "response_flags"):
        names.update(str(flag) for flag in diagnostics.get(key) or ())
    return sorted(names)


def crossing_fields(crossings, metric: str, key: str) -> list[float]:
    """E_c of a line's crossings (V/m) under the calculator's key: the branch-point
    exponent for ``ddp``, else Eq. 8 with ``metric``."""
    return [float(value) for value in crossings.Ec(metric, "ddp" if key == "ddp" else "eq8")]


def _readout_arrays(current, a, b, count: int) -> dict[str, np.ndarray]:
    return {
        "current_A_per_m": current[:count],
        "current_minus_field_A_per_m": current[count:],
        "a_A_per_m": a,
        "b_A_per_m": b,
    }


def zero_readouts(amplitudes: int, orders: int, metric_dipole: bool):
    """The stored readouts of a drive at which nothing tunnels, their convergence and their sizes."""
    rows = (amplitudes, orders)

    def arrays() -> dict[str, np.ndarray]:
        return _readout_arrays(np.zeros(2 * amplitudes), np.zeros(rows), np.zeros(rows), amplitudes)

    def each_band(make) -> dict[str, Any]:
        return {band: make() for band in READOUT_BANDS}

    def size() -> np.ndarray:
        return np.zeros(2 * amplitudes)

    settled = {"c": True, "v": True}
    readouts: dict[str, Any] = {"berry": each_band(arrays)}
    converged: dict[str, Any] = {"berry": settled}
    sizes: dict[str, Any] = {"berry": each_band(size)}
    if metric_dipole:
        readouts["metric_dipole"] = {name: each_band(arrays) for name, _ in DIPOLE_READOUTS}
        converged["metric_dipole"] = {name: settled for name, _ in DIPOLE_READOUTS[:2]}
        sizes["metric_dipole"] = {name: each_band(size) for name, _ in DIPOLE_READOUTS}
    return readouts, converged, sizes


def _difference(first, second) -> dict[str, np.ndarray]:
    return {key: first[key] - second[key] for key in READOUT_ARRAYS}


def _merged(total, part, combine):
    """A valley's nested readout values folded into the run's. Out of place: the
    preset's own band shares its arrays with the top-level ones."""
    if isinstance(part, dict):
        return {
            key: _merged(None if total is None else total[key], value, combine) for key, value in part.items()
        }
    return np.array(part) if total is None else combine(total, part)


def _readout_pass(context, response, fields, n_max, readout: str, band: str, index: int):
    """One readout of a prepared valley, as the top-level arrays are formed: J at
    +-``fields`` and the harmonics at ``fields``; and whether the harmonics converged."""
    began = time.time()
    current = np.asarray(
        response.hall(np.concatenate([fields, -fields]), readout=readout, band=band)["current"], dtype=float
    )
    harmonic = response.harmonics(fields, n_max, readout=readout, band=band)
    arrays = _readout_arrays(
        current, np.asarray(harmonic["a"], dtype=float), np.asarray(harmonic["b"], dtype=float), len(fields)
    )
    context.log(
        f"Landau-Zener readout {readout}, band {band}, valley {index + 1}: {time.time() - began:.1f} s"
    )
    return arrays, bool(harmonic.metadata.get("converged", True))


def valley_readouts(context, response, fields, n_max, own, metric_dipole, index):
    """Every stored readout of one prepared valley, and the convergence of its harmonics.

    ``own`` is the (arrays, converged) of the preset's own band, already evaluated
    for the top-level arrays; the other band of c and v is evaluated, and
    c_minus_v is their difference. With ``metric_dipole`` the total and the
    quantum-metric-dipole term are evaluated for c and v, and c_minus_v and the
    additional interband contribution are differences of the stored arrays.
    """
    band_of_preset = response.options.conventions.berry
    berry, reached = {}, {}
    for band in ("c", "v"):
        if band == band_of_preset:
            berry[band], reached[band] = own
        else:
            berry[band], reached[band] = _readout_pass(context, response, fields, n_max, "berry", band, index)
    berry["c_minus_v"] = _difference(berry["c"], berry["v"])
    found: dict[str, Any] = {"berry": berry}
    converged: dict[str, Any] = {"berry": reached}
    if metric_dipole:
        parts: dict[str, Any] = {}
        converged["metric_dipole"] = {}
        for name, readout in DIPOLE_READOUTS[:2]:
            parts[name], converged["metric_dipole"][name] = {}, {}
            for band in ("c", "v"):
                parts[name][band], converged["metric_dipole"][name][band] = _readout_pass(
                    context, response, fields, n_max, readout, band, index
                )
            parts[name]["c_minus_v"] = _difference(parts[name]["c"], parts[name]["v"])
        parts["aic"] = {band: _difference(parts["total"][band], parts["qmd"][band]) for band in READOUT_BANDS}
        found["metric_dipole"] = parts
    return found, converged


def uncancelled_sizes(response, fields, metric_dipole: bool) -> dict[str, Any]:
    """|J| at +-``fields`` of every stored readout if the valley's lines added with one sign."""
    both = np.concatenate([fields, -fields])

    def bands(readout: str) -> dict[str, np.ndarray]:
        return {
            band: response.calculator.uncancelled(both, readout=readout, band=band) for band in READOUT_BANDS
        }

    sizes: dict[str, Any] = {"berry": bands("berry")}
    if metric_dipole:
        sizes["metric_dipole"] = {name: bands(readout) for name, readout in DIPOLE_READOUTS}
    return sizes


def surviving_shares(readouts, sizes) -> Any:
    """Each stored readout's largest |J| over the fields against its largest uncancelled
    size; 0 where nothing contributes."""
    if READOUT_ARRAYS[0] in readouts:
        largest = float(np.max(sizes))
        left = max(float(np.max(np.abs(readouts[name]))) for name in READOUT_ARRAYS[:2])
        return left / largest if largest > 0 else 0.0
    return {key: surviving_shares(value, sizes[key]) for key, value in readouts.items()}


_LINE_SUMS = ("wsum_", "wsum_other_", "wtotal_", "wdressed_")


def induced_statistics(response) -> dict[str, float]:
    """A valley's part of the run's metric-dipole numbers, from its lines' statistics.

    The step check keeps the largest difference and the largest kernel apart: on a
    line where the kernel vanishes by symmetry their ratio is rounding over rounding.
    The kernel weights are summed with the lines' transverse weights, as plane integrals.
    """
    sums = dict.fromkeys(("fd_diff", "fd_scale", *(key + band for key in _LINE_SUMS for band in "cv")), 0.0)
    weights = np.asarray(response.layout.t_weights, dtype=float)
    for line, weight in zip(response.lines, weights):
        for name in sums:
            value = float(line.md.get(name, 0.0))
            sums[name] = (
                max(sums[name], value) if name.startswith("fd_") else sums[name] + float(weight) * value
            )
    return sums


def induced_summary(statistics: Sequence[Mapping[str, float]], field_max: float) -> dict[str, Any]:
    """The run's other-band validity, step check and other-band shares, over the valleys'
    ``induced_statistics``."""

    def ratio(part: str, whole: str) -> float:
        total = sum(valley[whole] for valley in statistics)
        return sum(valley[part] for valley in statistics) / total if total > 0 else 0.0

    scale = max((valley["fd_scale"] for valley in statistics), default=0.0)
    change = max((valley["fd_diff"] for valley in statistics), default=0.0)
    return {
        "other_band_validity": {
            band: float(eE(field_max)) * ratio("wdressed_" + band, "wtotal_" + band) for band in ("c", "v")
        },
        "fd_change": change / scale if scale > 0 else 0.0,
        "other_band_share": {band: ratio("wsum_other_" + band, "wsum_" + band) for band in ("c", "v")},
    }


def warn_metric_dipole(record, summary, shares, field_max: float, critical: float) -> None:
    """The two ways a converged metric-dipole readout is not a quantitative response."""
    pair, others = summary["validity"], summary["other_band_validity"]
    if max(pair, *others.values()) > VALIDITY_LIMIT:
        record.warn(
            WARN_LZ_INDUCED,
            "the metric-dipole readout dresses the bands to first order in the field, and this run uses "
            f"it beyond its small parameter at the strongest drive, {field_max:.4g} V/m: (pi/2) E / E_c is "
            f"{pair:.3g} across the pair gap (smallest E_c {critical:.4g} V/m), and the same number for the "
            f"other bands is {others['c']:.3g} (band c) and {others['v']:.3g} (band v). This is a limit of "
            "the method, not of the run's convergence: the readout is quantitative only at the drives where "
            "these numbers are well below 1",
        )
    left = max(shares.values())
    if left < CANCELLED_SHARE:
        record.warn(
            WARN_LZ_CANCELS,
            f"the metric-dipole contributions of the field lines cancel: at most {100 * left:.2g}% of their "
            "size is left in the stored readouts. A symmetry that forbids the readout along this field "
            "direction does this, and the remainder then measures how far the model is from that symmetry, "
            "not a response: compare another field direction before reading it as one",
        )


def _native(context, plane, pair, degeneracy):
    native = NativePlaneModel(context.model, plane=plane, band_pair=pair)
    native.spin_degeneracy = degeneracy
    return native


def native_for(context, valley, direction, transverse, pair, degeneracy):
    x, y, z = (float(value) for value in valley["origin_frac"])
    plane = FieldPlane(
        origin=(x, y, z),
        direction=tuple(direction),
        transverse=tuple(transverse),
    )
    return _native(context, plane, pair, degeneracy)


def _options(params, preset: str, field_max: float) -> dict[str, Any]:
    from ...finite_field.config import resolve_options

    # T2 = 0 is no pure dephasing: an infinite T2. Read as given, since the
    # driver's "or default" would turn a 0 into its fallback.
    t2 = float(params.get("relaxation_T2_ps", DEFAULT_PARAMS["relaxation_T2_ps"]))
    overrides = {
        "preset": PRESETS[preset],
        "drive.E_max": field_max,
        "relaxation.T1": float(params.driver_value("relaxation_T1_ps", 2.0)) * 1e-12,
        "relaxation.T2": math.inf if t2 == 0 else t2 * 1e-12,
        "quadrature.du": float(params.driver_value("quadrature_du", DEFAULT_PARAMS["quadrature_du"])),
    }
    if params.get("hall_metric_dipole", False):
        # Only when asked for: a run without it keeps the options it always had.
        overrides["conventions.metric_dipole"] = True
    resolved = resolve_options(overrides)
    return {
        "overrides": overrides,
        "p_cut": float(resolved.quadrature.p_cut),
        "conventions": resolved.conventions,
        "dk_induced": float(resolved.quadrature.dk_induced),
    }


# ------------------------------------------------------------------ valleys


def _pair_geometry(context, native, s, t):
    """eps_g and g^cv_ss at plane points, on the step's workers."""
    options = context.parallel("Landau-Zener valley scan", 24, len(s))
    chunks = np.array_split(np.arange(len(s)), max(1, min(len(s), 4 * options.workers)))
    if options.workers > 1:
        from joblib import delayed

        view = native.light_worker_view()
        with execution_session(options) as session:
            parts = list(session.parallel()(delayed(_scan_chunk)(view, s[c], t[c]) for c in chunks))
    else:
        parts = [_scan_chunk(native, s[c], t[c]) for c in chunks]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def scan_critical_field(context, native, reciprocal, direction, transverse) -> dict[str, Any]:
    """E_c(k) of the pair on the zone grid, and its refined smallest value."""
    n = int(context.params.driver_value("lz_scan_mesh", 96))
    a, b = context.periodic
    grid = np.arange(n) / n
    fractional = np.zeros((n * n, 3))
    fractional[:, a] = np.repeat(grid, n)
    fractional[:, b] = np.tile(grid, n)
    s, t = plane_coordinates(fractional, reciprocal, direction, transverse)
    gap, metric = _pair_geometry(context, native, s, t)
    field = local_critical_field(gap, metric)
    step = float(np.max(np.linalg.norm(reciprocal[[a, b]], axis=1))) / n

    def values(points):
        geometry = native.geometry(points[:, 0], points[:, 1])
        return local_critical_field(geometry.eps_c - geometry.eps_v, np.asarray(geometry.g_cv)[..., 0])

    order = np.argsort(field)
    minima: list[dict[str, Any]] = []
    for index in order:
        if len(minima) >= MINIMA_REFINED or not np.isfinite(field[index]):
            break
        here = fractional[index]
        if any(np.max(np.abs((here - m["frac"]) - np.round(here - m["frac"]))) < 2.0 / n for m in minima):
            continue
        value, point, _ = refine_minimum(
            values, (s[index], t[index], 0.0), (0, 1), step, step_min=1e-7 * step * n
        )
        cart = point[0] * direction + point[1] * transverse
        found = np.linalg.solve(reciprocal.T, cart)
        if any(np.max(np.abs((found - m["k"]) - np.round(found - m["k"]))) < 1e-6 for m in minima):
            continue
        minima.append(
            {
                "frac": here,
                "k": found,
                "Ec_V_m": float(value),
                "k_frac": found.tolist(),
                "grid_index": int(index),
            }
        )
    finite = [m["Ec_V_m"] for m in minima if math.isfinite(m["Ec_V_m"])]
    return {
        "n": n,
        "fractional": fractional,
        "gap_eV": gap,
        "metric_A2": metric,
        "Ec_V_m": field,
        "step_invA": step,
        "minima": minima,
        "Ec_min_V_m": min(finite) if finite else math.inf,
    }


def window_cap(reciprocal, periodic: Sequence[int]) -> float:
    """The largest valley window (1/A) whose square holds no point together with a
    periodic image of it: 2 sqrt(2) W below the shortest reciprocal vector."""
    a, b = periodic
    candidates = (reciprocal[a], reciprocal[b], reciprocal[a] + reciprocal[b], reciprocal[a] - reciprocal[b])
    return min(float(np.linalg.norm(g)) for g in candidates) / (2.0 * math.sqrt(2.0))


def valleys_at(scan, reciprocal, threshold: float, cap: float) -> tuple[list[dict[str, Any]], str | None]:
    """The valleys of the regions where E_c(k) < ``threshold``, or why there are none.

    None of them may hold more than ``LOCAL_SHARE`` of the zone or need a window
    beyond ``cap``; overlapping windows merge first.
    """
    n = scan["n"]
    active = scan["Ec_V_m"] < threshold
    for minimum in scan["minima"]:
        if minimum["Ec_V_m"] < threshold:
            active[minimum["grid_index"]] = True
    if not active.any():
        return [], NOTHING_TUNNELS
    share = float(active.mean())
    if share > LOCAL_SHARE:
        return [], f"{100 * share:.0f}% of the zone tunnels within the drive range"
    fractional = scan["fractional"]
    valleys = []
    for region in periodic_components(active.reshape(n, n)):
        valley = region_valley(fractional[region], reciprocal, scan["step_invA"])
        members = set(region.tolist())
        valley["minima"] = [
            {k: v for k, v in m.items() if k not in ("frac", "k")}
            for m in scan["minima"]
            if m["grid_index"] in members
        ]
        valleys.append(valley)
    valleys = merge_overlapping(valleys, reciprocal, scan["step_invA"])
    widest = max(v["window_invA"] for v in valleys)
    if widest > cap:
        return [], (
            f"a valley needs a {widest:.3g} 1/A window, more than the {cap:.3g} 1/A one zone "
            "holds without periodic images"
        )
    return valleys, None


def centre_valley(context, native, valley, scan, threshold, reciprocal, direction, transverse, cap):
    """The valley from a grid of its own: centre, extent and window of the region
    where E_c(k) < ``threshold``, resolved to ``RESOLVED_STEPS`` local steps.

    The line layout clusters its lines about the valley's origin and its edges,
    so an origin off the region's centre costs accuracy. The local grid grows
    while the region touches its border, moves to the lowest point while it
    holds none, and shrinks onto the region until that is resolved.
    """
    origin = np.asarray(valley["origin_frac"], dtype=float) @ reciprocal
    centre = np.array([origin @ direction, origin @ transverse])
    seeds = []
    for minimum in scan["minima"]:
        if minimum["Ec_V_m"] < threshold and any(
            minimum["grid_index"] == m.get("grid_index") for m in valley.get("minima", [])
        ):
            offset = minimum["k"] - np.asarray(valley["origin_frac"], dtype=float)
            cart = (np.asarray(valley["origin_frac"], dtype=float) + offset - np.round(offset)) @ reciprocal
            seeds.append((minimum["Ec_V_m"], np.array([cart @ direction, cart @ transverse])))
    if seeds:
        centre = min(seeds, key=lambda seed: seed[0])[1]
    half = float(valley["extent_invA"]) + float(scan["step_invA"])
    axis = np.linspace(-1.0, 1.0, LOCAL_POINTS)
    grid_s, grid_t = (g.ravel() for g in np.meshgrid(axis, axis, indexing="ij"))
    border = (np.abs(grid_s) == 1.0) | (np.abs(grid_t) == 1.0)
    found = None
    for _ in range(LOCAL_ROUNDS):
        s, t = centre[0] + half * grid_s, centre[1] + half * grid_t
        gap, metric = _pair_geometry(context, native, s, t)
        field = local_critical_field(gap, metric)
        active = field < threshold
        local_step = 2.0 * half / (LOCAL_POINTS - 1)
        if not active.any():
            lowest = int(np.argmin(field))
            if not np.isfinite(field[lowest]):
                break
            centre = np.array([s[lowest], t[lowest]])
            half /= 4.0
            continue
        if (active & border).any() and half < cap:
            half *= 2.0
            continue
        low = np.array([s[active].min(), t[active].min()])
        high = np.array([s[active].max(), t[active].max()])
        middle = 0.5 * (low + high)
        radius = float(np.max(np.hypot(s[active] - middle[0], t[active] - middle[1])))
        found = (middle, radius, local_step, np.stack([s[active], t[active]], axis=1))
        if radius >= RESOLVED_STEPS * local_step and np.max(np.abs(middle - centre)) <= local_step:
            break
        centre, half = middle, max(1.5 * radius, 2.0 * local_step)
    if found is None:
        return valley
    middle, radius, local_step, points = found
    to_fractional = np.linalg.inv(reciprocal)
    centre_frac = (middle[0] * direction + middle[1] * transverse) @ to_fractional
    cart = points[:, :1] * direction + points[:, 1:] * transverse
    return {
        **valley,
        "origin_frac": np.mod(centre_frac + 0.5, 1.0) - 0.5,
        "extent_invA": radius,
        "window_invA": WINDOW_FACTOR * radius + WINDOW_STEPS * local_step,
        "points": cart @ to_fractional,
        "step_invA": local_step,
    }


def centre_valleys(context, native, valleys, scan, threshold, reciprocal, direction, transverse):
    """Every valley from its own grid; those whose windows then overlap are one."""
    cap = window_cap(reciprocal, context.periodic)
    centred = [
        centre_valley(context, native, valley, scan, threshold, reciprocal, direction, transverse, cap)
        for valley in valleys
    ]
    step = max(float(valley.get("step_invA", scan["step_invA"])) for valley in centred)
    return merge_overlapping(centred, reciprocal, step)


def relax_windows(valleys, reciprocal, periodic, direction, transverse, length: float, cap: float):
    """Each valley's window grown along the field to where the injected population,
    decaying over ``length`` = e E_max T1 / hbar, is down to ``TAIL_WEIGHT``.

    The Berry curvature the carriers cross after tunnelling is part of Eqs. 10-11,
    so a window that ends at the valley's edge cuts the integral short at a strong
    drive. A window stops at ``cap`` and before the next valley on its own lines;
    the weight left outside is recorded.
    """
    reach = math.log(1.0 / TAIL_WEIGHT) * length
    centres = [np.asarray(v["origin_frac"], dtype=float) for v in valleys]
    images = [np.array([i, j]) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    relaxed = []
    for i, valley in enumerate(valleys):
        extent, floor = float(valley["extent_invA"]), float(valley["window_invA"])
        window, limit = extent + reach, "relaxation"
        if not window <= cap:
            window, limit = cap, "zone"
        for j, other in enumerate(valleys):
            for image in images:
                if i == j and not image.any():
                    continue
                shift = np.zeros(3)
                shift[list(periodic)] = image
                apart = (centres[j] + shift - centres[i]) @ reciprocal
                if abs(apart @ transverse) < extent + float(other["extent_invA"]):
                    room = abs(apart @ direction) - float(other["extent_invA"])
                    if room < window:
                        window, limit = room, "next_valley"
        if window <= floor:
            window, limit = floor, "valley" if limit == "relaxation" else limit
        tail = math.exp(-(window - extent) / length) if math.isfinite(length) and length > 0 else 1.0
        relaxed.append(
            {
                **valley,
                "window_invA": window,
                "relaxation_length_invA": length if math.isfinite(length) else None,
                "window_tail_weight": tail,
                "window_limit": limit,
            }
        )
    return relaxed


def field_in_windows(valleys, field: float, t1: float) -> float:
    """The largest drive up to ``field`` at which every valley's window still holds the
    population down to ``TAIL_WEIGHT`` (the relaxation length grows with the drive)."""
    per_field = float(kappa(1.0, t1)) * math.log(1.0 / TAIL_WEIGHT)
    if not math.isfinite(per_field) or per_field <= 0:
        return field
    room = min(float(v["window_invA"]) - float(v["extent_invA"]) for v in valleys)
    held = room / per_field * (1.0 - 1e-9) if room > 0 else field
    return min(field, held)


def choose_valleys(context, scan, reciprocal, cut: float) -> tuple[float, str, list[dict[str, Any]]]:
    """The drive range and its valleys.

    A range asked for (``hall_field_max_V_m``) must give separate local valleys,
    else the step refuses with ``lz_hall_not_local``; one in which no k-point
    tunnels has no valleys, and its response is zero. Otherwise the range is
    twice the smallest E_c, or the largest range below it at which the valleys
    stay separate and local (bisection over the scan: a wide-gap model tunnels
    across the zone long before its smallest E_c). ``lz_origin_frac`` and
    ``lz_window_invA`` set one valley by hand.
    """
    params = context.params
    cap = window_cap(reciprocal, context.periodic)
    requested = params.get("hall_field_max_V_m")
    origin = params.get("lz_origin_frac")
    if origin is not None:
        window = params.get("lz_window_invA")
        if not window or float(window) > cap:
            raise RunnerError(ERR_BAD_PARAMS, f"lz_origin_frac needs lz_window_invA, at most {cap:.4g} 1/A")
        field = float(requested) if requested else 2.0 * scan["Ec_min_V_m"]
        valley = {
            "origin_frac": np.asarray(origin, dtype=float),
            "window_invA": float(window),
            "extent_invA": float(window) / WINDOW_FACTOR,
            "minima": [],
            "points": np.asarray([origin], dtype=float),
        }
        return field, "hall_field_max_V_m" if requested else "twice_min_Ec", [valley]
    if requested:
        valleys, problem = valleys_at(scan, reciprocal, cut * float(requested), cap)
        if problem and problem != NOTHING_TUNNELS:
            raise RunnerError(
                ERR_BAD_PARAMS,
                f"{NOT_LOCAL}: at {float(requested):.4g} V/m {problem}; the Landau-Zener response needs "
                "separate local avoided crossings (lower hall_field_max_V_m)",
            )
        return float(requested), "hall_field_max_V_m", valleys
    high = 2.0 * scan["Ec_min_V_m"]
    valleys, problem = valleys_at(scan, reciprocal, cut * high, cap)
    if problem is None:
        return high, "twice_min_Ec", valleys
    low = scan["Ec_min_V_m"] / cut * (1.0 + 1e-9)
    valleys, problem = valleys_at(scan, reciprocal, cut * low, cap)
    if problem:
        raise RunnerError(ERR_BAD_PARAMS, f"{NOT_LOCAL}: even at the onset of tunnelling {problem}")
    for _ in range(40):
        middle = math.sqrt(low * high)
        if valleys_at(scan, reciprocal, cut * middle, cap)[1] is None:
            low = middle
        else:
            high = middle
    return low, "locality", valleys_at(scan, reciprocal, cut * low, cap)[0]


def record_scan(context, scan, threshold: float) -> None:
    write_json_atomic(
        context.workspace / OUT_DIR / "lz_scan.json",
        {
            "k_frac": scan["fractional"],
            "gap_eV": scan["gap_eV"],
            "g_cv_ss_A2": scan["metric_A2"],
            "Ec_V_m": np.where(np.isfinite(scan["Ec_V_m"]), scan["Ec_V_m"], None),
            "threshold_V_m": threshold,
            "minima": [{k: v for k, v in m.items() if k not in ("frac", "k")} for m in scan["minima"]],
        },
    )
    context.record.add_output(f"{OUT_DIR}/lz_scan.json", "Local critical field over the zone (data)", "data")
    plot_scan(context, scan, threshold)


# ------------------------------------------------------------------ one valley


class _OverBudget(Exception):
    pass


def _prepare_valley(
    context, valley, direction, transverse, pair, degeneracy, options, started, budget, index
):
    native = native_for(context, valley, direction, transverse, pair, degeneracy)
    overrides = dict(options["overrides"], **{"crossings.window": float(valley["window_invA"])})
    execution = context.parallel(f"Landau-Zener lines, valley {index + 1}", 24, 10**6)

    def unsupported(error):
        # A model or setting the response has no formulation for is a refused request,
        # not a numerical failure.
        hint = (
            " (hall_metric_dipole is on: without it the step stores the Berry readouts alone)"
            if overrides.get("conventions.metric_dipole", False)
            else ""
        )
        return RunnerError(
            ERR_BAD_PARAMS,
            f"the Landau-Zener response of valley {index + 1} is not available for this model with "
            f"these settings: {error}{hint}",
        )

    try:
        response = PreparedHallResponse(
            native,
            overrides,
            execution=ExecutionOptions(workers=execution.workers, memory_mb=execution.memory_mb),
            cache_dir=str(context.workspace / CACHE_DIR),
        )
    except CapabilityError as error:
        raise unsupported(error) from error

    def checkpoint(line_index, offset, line):
        if budget and time.time() - started > budget:
            raise _OverBudget

    try:
        response.prepare(save_line=checkpoint)
    except _OverBudget:
        raise RunnerError(
            ERR_TIME_BUDGET,
            f"the Landau-Zener lines of valley {index + 1} did not finish within the step's time "
            f"budget ({budget:.0f} s); the lines solved so far are kept in {CACHE_DIR}, and a rerun "
            "resumes from them",
        ) from None
    except CapabilityError as error:
        raise unsupported(error) from error
    except ValueError as error:
        raise RunnerError(
            ERR_NUMERICAL, f"the Landau-Zener lines of valley {index + 1} failed: {error}"
        ) from error
    key = response.calculator._ec_key
    metric = response.options.conventions.metric
    lines = []
    for line in response.lines:
        crossings = line.crossings.crossings
        lines.append(
            {
                "t_invA": float(line.t),
                "s_invA": [float(c.s) for c in crossings],
                "gap_eV": [float(c.eps_g) for c in crossings],
                "Ec_V_m": crossing_fields(line.crossings, metric, key),
                "g_cv_ss_A2": [float(c.g_ss["cv"]) for c in crossings],
                "flags": sorted(str(flag) for flag in line.flags | line.crossings.flags),
            }
        )
    return response, lines


def along_field(native, window: float) -> dict[str, Any]:
    """Omega_c, Omega_v, g^cv and the gap along the field line through the origin,
    across the valley's window."""
    try:
        s = np.linspace(-window, window, LINE_SAMPLES)
        geometry = native.geometry(s, np.zeros_like(s))
    except ValueError:
        return {}
    return {
        "s_invA": s.tolist(),
        "gap_eV": np.asarray(geometry.eps_c - geometry.eps_v).tolist(),
        "omega_c_A2": np.asarray(geometry.omega_c).tolist(),
        "omega_v_A2": np.asarray(geometry.omega_v).tolist(),
        "g_cv_ss_A2": np.asarray(geometry.g_cv)[..., 0].tolist(),
    }


# ------------------------------------------------------------------ figures


def plot_scan(context, scan, threshold) -> None:
    figure = new_figure((6, 5))
    if figure is None:
        return
    try:
        axes = figure.subplots()
        n = scan["n"]
        field = np.log10(np.clip(scan["Ec_V_m"], 1e-30, None)).reshape(n, n)
        image = axes.imshow(field.T, origin="lower", extent=(0, 1, 0, 1), cmap="viridis_r")
        axes.contour(
            np.linspace(0, 1, n), np.linspace(0, 1, n), field.T, levels=[math.log10(threshold)], colors="w"
        )
        figure.colorbar(image, ax=axes, label="log10 E_c (V/m)")
        axes.set_xlabel("k1 (fractional)")
        axes.set_ylabel("k2 (fractional)")
        axes.set_title("Local critical field; white: the active region")
        save_figure(context.record, figure, "lz_scan.png", "Local critical field over the zone")
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"lz_scan.png skipped: {error}")


def plot_response(context, fields, current, b) -> None:
    figure = new_figure((10, 4))
    if figure is None:
        return
    try:
        left, right = figure.subplots(1, 2)
        left.plot(fields, current, color="#0072b2")
        left.set_xlabel("E (V/m)")
        left.set_ylabel("J_H (A/m)")
        left.set_title("Sheet Hall current")
        for column in range(1, min(b.shape[1], 8)):
            right.plot(fields, b[:, column], label=f"b{column}")
        right.set_xlabel("E0 (V/m)")
        right.set_ylabel("b_N (A/m)")
        right.set_title("Sine harmonics")
        right.legend(fontsize=7)
        save_figure(context.record, figure, "lz_hall.png", "Landau-Zener Hall current and harmonics")
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"lz_hall.png skipped: {error}")


def plot_lines(context, valleys) -> None:
    figure = new_figure((6, 4))
    if figure is None:
        return
    try:
        axes = figure.subplots()
        for index, valley in enumerate(valleys):
            t = [line["t_invA"] for line in valley["lines"] if line["Ec_V_m"]]
            ec = [min(line["Ec_V_m"]) for line in valley["lines"] if line["Ec_V_m"]]
            axes.semilogy(t, ec, ".", ms=3, label=f"valley {index + 1}")
        axes.set_xlabel("t (1/A, transverse to the field)")
        axes.set_ylabel("E_c (V/m)")
        axes.set_title("Critical field of each field line")
        axes.legend(fontsize=7)
        save_figure(context.record, figure, "lz_lines.png", "Critical field of each field line")
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"lz_lines.png skipped: {error}")
