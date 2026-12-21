"""Per-line geometry stage of Eqs. 10-11: crossings, segments, phase integrals and lambda-tables.

On the line k = s e + t (z x e) the electron moves toward +s for direction +1 (paper: E > 0) and
toward -s for direction -1. With crossings s_1 < ... < s_n met in traversal order, segment j runs from
crossing j to the next crossing (or to the window edge) and carries the c-band population
rho_cc^{(j)} injected up to crossing j, decaying as exp(-|s - s_j|/lambda):

    F_line(E) = sum_j rho_cc^{(j)}(E) * Int_seg_j exp(-|s - s_j|/lambda) Omega(s) ds.

This reduces to Eq. 10 (n = 1) and Eq. 11 (n = 2, rho^{(1)} = P_LZ, rho^{(2)} = P_int). Everything
here is independent of E, T1 and T2.

PHYSICAL extras: gamma_R between consecutive crossings (geometry/wilson.py) and, for twisted LZ, the
nonreciprocity exponent of every crossing, tau = (pi/2) R_s Im k_c (R_s: shift vector for motion along
+s; Im k_c: the DDP branch point, or the hyperbolic 1/(2 sqrt g_ss) without one; 0 at touching points).
Houston TDSE on single-crossing lines gives ln(P_+/P_-) -> -2 tau at low field within 2-11%
(VL/VLc = 0.5-1); the hyperbolic Im k_c is 4-30% worse. Lines with |tau| > 1 are flagged
'twisted_lz_strong': there only the suppressed direction and the low-field limit are reliable
(transport/hall.py).

Metric-dipole readout (conventions.metric_dipole): the same segments and weights also tabulate the
induced-curvature kernels W = d_s K_ts - d_t K_ss of bands c and v (ModelGeometry.induced_kernels),
as the table bands "wc", "wv" (K = polarizability) and "qc", "qv" (K = band metric over the pair gap).
LineSolution.md holds the difference step, its h against 2h check and, per carrier band, the kernel
weight on nodes where a band other than the pair partner is the nearest in energy, and how strongly a
field admixes those other bands where the kernel has its weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...capabilities import CapabilityError
from ..lz.crossings import LineCrossings, find_crossings
from .quadrature import composite_nodes, merge_breaks
from .tables import LambdaGrid, build_table


@dataclass
class Segment:
    start: float  # crossing where the population is injected
    end: float
    r: np.ndarray  # |s - start| at the nodes
    w: np.ndarray  # quadrature weights
    omega_c: np.ndarray
    omega_v: np.ndarray
    extra: dict = field(default_factory=dict)  # table band -> kernel values at the nodes (INDUCED_BANDS)


@dataclass
class LineSolution:
    t: float
    crossings: LineCrossings
    s_cross: np.ndarray  # ascending
    gap_integrals: np.ndarray  # Int eps_g ds between consecutive (ascending) crossings, eV/A
    segments: dict  # direction (+1/-1) -> list[Segment] in traversal order
    tables: dict  # (band, direction) -> (n, K, 3)
    F_inf: dict  # (band, direction) -> (n,)
    M1: dict  # (band, direction) -> (n,)
    flags: set = field(default_factory=set)
    geo_phase: dict = field(default_factory=dict)  # direction -> (n-1,) gamma_R in traversal order (PHYSICAL)
    shift: np.ndarray | None = None  # (n,) shift vector R_s at the (ascending) crossings, A (PHYSICAL)
    g_cross: np.ndarray | None = None  # (n,) g^{cv}_ss at the (ascending) crossings, A^2
    twist: np.ndarray | None = None  # (n,) twisted-LZ exponent tau at the (ascending) crossings (PHYSICAL)
    phase_refinement: dict = field(default_factory=dict)
    md: dict = field(default_factory=dict)  # metric-dipole statistics of the line (floats), _induced_stage

    @property
    def n(self) -> int:
        return self.s_cross.size


# extra table bands of the metric-dipole readout: kernel K = G for c, v, then K = Q for c, v
INDUCED_BANDS = ("wc", "wv", "qc", "qv")
# largest h * sqrt(g_ss) of a carrier band: beyond it the stencil is not small against the width on which
# the band's state turns, at a crossing of the pair or at a narrow splitting to another band
_INDUCED_STEP_LIMIT = 0.02


def _other_band_distance(eps: np.ndarray, band: int, partner: int) -> np.ndarray:
    """Distance in energy from `band` to the nearest band but `partner` (inf for two bands); eps is (nodes, n)."""
    distance = np.abs(eps - eps[:, [band]])
    distance[:, [band, partner]] = np.inf
    return distance.min(axis=1)


def _other_band_nearer(eps: np.ndarray, band: int, partner: int) -> np.ndarray:
    """Nodes where a band other than `partner` is nearer in energy to `band`; eps is (nodes, n)."""
    return _other_band_distance(eps, band, partner) < np.abs(eps[:, band] - eps[:, partner])


def _induced_stage(provider, s, t_full, w, geo, lc, h: float):
    """Induced-curvature kernels at the nodes and the line's metric-dipole statistics.

    Returns (kernels, md): kernels maps INDUCED_BANDS to node arrays; md holds fd_step, wsum_c,
    wsum_other_c, wsum_v, wsum_other_v (sums of w |W[Q]| over the table nodes, all and with another
    band nearer than the partner) and, for K = G on a subsample, fd_diff = max |W_h - W_2h|,
    fd_scale = max |W_h| and fd_change = fd_diff / fd_scale. On a line where W vanishes by symmetry
    fd_change is rounding over rounding; max fd_diff / max fd_scale over the lines is the robust ratio.

    wtotal_c, wtotal_v are the sums of w |W[G]|, and wdressed_c, wdressed_v the same sums times
    x = 2 sqrt(g_ss - g^cv_ss) / (distance to the nearest band but the partner), in A/eV. eE x bounds
    for the other bands what 2 eE sqrt(g^cv_ss) / eps_g = (pi/2) E / E_c is for the partner: twice the
    first-order amplitude the field admixes.
    """
    md = {"fd_step": float(h), "fd_change": 0.0, "fd_diff": 0.0, "fd_scale": 0.0}
    for name in ("c", "v"):
        for key in ("wsum_", "wsum_other_", "wtotal_", "wdressed_"):
            md[key + name] = 0.0
    if lc.n == 0 or s.size == 0:
        # no crossing, no segment: nothing of this line enters a table
        return {band: np.zeros(s.size) for band in INDUCED_BANDS}, md
    # the kernels first: a model without the polarizability then says so, before the energies are missed
    kernels = provider.induced_kernels(s, t_full, h=h, centre=geo)
    model = getattr(provider, "model", None)
    if geo.eps is None or model is None:
        raise CapabilityError("The metric-dipole readout needs all-band energies on the integration nodes")
    # every 8th node, at least 8 nodes, all nodes of a short line
    if s.size <= 8:
        pick = np.arange(s.size)
    else:
        pick = np.arange(0, s.size, 8)
        if pick.size < 8:
            pick = np.unique(np.round(np.linspace(0, s.size - 1, 8)).astype(int))
    coarse = provider.induced_kernels(s[pick], t_full[pick], h=2.0 * h)
    scale = max(float(np.max(np.abs(kernels[band][pick]))) for band in ("wc", "wv"))
    change = max(float(np.max(np.abs(kernels[band][pick] - coarse[band]))) for band in ("wc", "wv"))
    md["fd_diff"], md["fd_scale"] = change, scale
    md["fd_change"] = change / scale if scale > 0 else 0.0
    v, c = model.band_pair()
    eps = np.asarray(geo.eps, dtype=float).reshape(s.size, -1)
    # with a crossing the segments of the two directions cover every node of the line
    for name, band, partner, metric in (("c", c, v, geo.g_c_total), ("v", v, c, geo.g_v_total)):
        weight = w * np.abs(kernels["q" + name])
        md["wsum_" + name] = float(np.sum(weight))
        md["wsum_other_" + name] = float(np.sum(weight[_other_band_nearer(eps, band, partner)]))
        others = np.maximum(metric[..., 0] - geo.g_cv[..., 0], 0.0).reshape(s.size)
        admixed = 2.0 * np.sqrt(others) / _other_band_distance(eps, band, partner)
        weight = w * np.abs(kernels["w" + name])
        md["wtotal_" + name] = float(np.sum(weight))
        md["wdressed_" + name] = float(np.sum(weight * admixed))
    return kernels, md


def _segments(s, w, oc, ov, s_cross, window, direction, extra=None):
    order = s_cross if direction > 0 else s_cross[::-1]
    segs = []
    for j, start in enumerate(order):
        if direction > 0:
            end = order[j + 1] if j + 1 < len(order) else window
            m = (s > start) & (s < end)
            r = s[m] - start
        else:
            end = order[j + 1] if j + 1 < len(order) else -window
            m = (s < start) & (s > end)
            r = start - s[m]
        nodes = {band: values[m] for band, values in extra.items()} if extra else {}
        segs.append(Segment(float(start), float(end), r, w[m], oc[m], ov[m], nodes))
    return segs


def solve_line(provider, t: float, cfg, grid: LambdaGrid, keep_nodes: bool = False) -> LineSolution:
    """Geometry stage for one line (config: cfg.crossings, cfg.quadrature)."""
    pol, quad = cfg.crossings, cfg.quadrature
    W = pol.window
    lc = find_crossings(
        provider, t, pol, want_ddp=cfg.conventions.ec_method == "ddp", e_cut=quad.p_cut * cfg.drive.E_max
    )
    for crossing in lc.crossings:
        selected_metric = crossing.g_ss[cfg.conventions.metric]
        if not crossing.touching and (not np.isfinite(selected_metric) or selected_metric <= 0):
            raise ValueError(
                "Requested quantum metric is undefined or non-positive at a non-touching crossing; "
                "refine the grid or provide the missing physical operators"
            )
    lc.crossings.sort(key=lambda c: c.s)
    s_cross = np.sort(lc.s) if lc.n else np.empty(0)
    flags = set(lc.flags)
    pts = [-W, W, *s_cross]
    if not np.any(np.abs(s_cross) < 10 * quad.dmin):
        pts.append(0.0)  # closest approach to Gamma (peak of |Omega| for small t)
    breaks = merge_breaks(pts, 10 * quad.dmin)
    s, w, _ = composite_nodes(breaks, quad.du, quad.dmin, d_outer=1e-3 * W)
    induced = bool(cfg.conventions.metric_dipole)
    if induced:
        if not hasattr(provider, "induced_kernels"):
            raise CapabilityError(
                "The metric-dipole readout needs the polarizability kernel of a band model; this provider "
                "supplies only precomputed fields"
            )
        # all-band energies tell where another band is nearer to a carrier band than its pair partner
        geo = provider.geometry(s, np.full_like(s, t), keep_eps=True)
    else:
        geo = provider.geometry(s, np.full_like(s, t))
    oc, ov, eg = geo.omega_c, geo.omega_v, geo.eps_g
    if not np.isfinite(geo.omega(cfg.conventions.berry)).all() or not np.isfinite(eg).all():
        raise ValueError(
            "Selected geometry is unresolved on integration nodes; refine the band manifold or grid"
        )
    if np.any(geo.deg_flag):
        flags.add("near_degenerate")
    if np.any(geo.extras.get("outside_grid", False)):
        flags.add("outside_grid")  # gridded provider clamped (or extrapolated) values on this line
    gaps = np.array([np.sum((w * eg)[(s > a) & (s < b)]) for a, b in zip(s_cross[:-1], s_cross[1:])])
    kernels, md = None, {}
    if induced:
        kernels, md = _induced_stage(provider, s, np.full_like(s, t), w, geo, lc, quad.dk_induced)
        if lc.n:
            metrics = [float(np.max(total[..., 0])) for total in (geo.g_c_total, geo.g_v_total)]
            metrics += [float(c.g_ss["cv"]) for c in lc.crossings if not c.touching]
            if quad.dk_induced * np.sqrt(max(metrics)) > _INDUCED_STEP_LIMIT:
                flags.add("induced_step_coarse")
    segments, tables, F_inf, M1 = {}, {}, {}, {}
    for d in (+1, -1):
        segs = _segments(s, w, oc, ov, s_cross, W, d, kernels)
        segments[d] = segs
        for band in ("c", "v"):
            tabs, finf, m1 = [], [], []
            for sg in segs:
                tab, fi, mm = build_table(sg.r, sg.w * (sg.omega_c if band == "c" else sg.omega_v), grid)
                tabs.append(tab)
                finf.append(fi)
                m1.append(mm)
            tables[(band, d)] = np.array(tabs).reshape((len(segs), grid.K, 3))
            F_inf[(band, d)] = np.array(finf)
            M1[(band, d)] = np.array(m1)
    if induced:
        # the same node weights and distances as for Omega, after the c and v tables of both directions
        for d in (+1, -1):
            for band in INDUCED_BANDS:
                tabs, finf, m1 = [], [], []
                for sg in segments[d]:
                    tab, fi, mm = build_table(sg.r, sg.w * sg.extra[band], grid)
                    tabs.append(tab)
                    finf.append(fi)
                    m1.append(mm)
                tables[(band, d)] = np.array(tabs).reshape((len(segments[d]), grid.K, 3))
                F_inf[(band, d)] = np.array(finf)
                M1[(band, d)] = np.array(m1)
    if not keep_nodes:
        for d in segments:
            segments[d] = [
                Segment(sg.start, sg.end, np.empty(0), np.empty(0), np.empty(0), np.empty(0))
                for sg in segments[d]
            ]
    if lc.n == 0:
        flags.add("no_crossing")
    sol = LineSolution(float(t), lc, s_cross, gaps, segments, tables, F_inf, M1, flags)
    sol.md = md
    sol.g_cross = np.array([c.g_ss["cv"] for c in lc.crossings])
    model = getattr(provider, "model", None)
    if (cfg.phase.geometric or cfg.phase.twisted_lz) and model is None:
        raise CapabilityError(
            "geometric/twisted-LZ phases need wavefunctions; this provider supplies only "
            "precomputed fields (use a model-based provider or switch the phases off)"
        )
    if cfg.phase.geometric and lc.n >= 2:
        from ..geometry.wilson import geometric_phase_refined

        sol.phase_refinement["geometric"] = {}
        for d in (+1, -1):
            order = s_cross if d > 0 else s_cross[::-1]
            refined = [
                geometric_phase_refined(
                    model,
                    a,
                    b,
                    t,
                    provider.angle,
                    n=cfg.phase.phase_nodes,
                    n_max=cfg.phase.phase_max_nodes,
                    tolerance=cfg.phase.phase_tolerance,
                )
                for a, b in zip(order[:-1], order[1:])
            ]
            sol.geo_phase[d] = np.asarray([value for value, _ in refined])
            sol.phase_refinement["geometric"][str(d)] = [info for _, info in refined]
            if any(not info["converged"] for _, info in refined):
                sol.flags.add("phase_under_resolved")
    if cfg.phase.twisted_lz and lc.n:
        from ..geometry.wilson import shift_vector_refined

        refined = [
            shift_vector_refined(
                model,
                x,
                t,
                provider.angle,
                h=1e-3 * max(abs(x), abs(t), 1e-8),
                tolerance=cfg.phase.phase_tolerance,
            )
            for x in s_cross
        ]
        sol.shift = np.asarray([value for value, _ in refined])
        sol.phase_refinement["shift"] = [info for _, info in refined]
        if any(not info["converged"] for _, info in refined):
            sol.flags.add("shift_under_resolved")
        im_kc = np.array(
            [
                0.0
                if c.touching
                else (
                    c.branch_point.imag
                    if (c.branch_point is not None and c.branch_point.imag > 0)
                    else 0.5 / np.sqrt(c.g_ss["cv"])
                )
                for c in lc.crossings
            ]
        )
        sol.twist = 0.5 * np.pi * sol.shift * im_kc
        if np.max(np.abs(sol.twist)) > 1.0:
            sol.flags.add("twisted_lz_strong")
    return sol
