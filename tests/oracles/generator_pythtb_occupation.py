"""Which Wannier bands are filled, and how large the gaps around them are.

Part of the PythTB driver (``engines/pythtb_core.py``): imported in-cluster as
``engines.pythtb_occupation`` and staged next to the driver as
``_pythtb_occupation.py``. Numpy only.

Two rules, both from the run's own data:

* **The filling.** The electrons of the DFT run that made the model (NELECT)
  fill the bands below the model's window first, then the model's own bands.
  ``neutral_filling`` counts the bands below from the ``.eig`` wannier90 read
  and the ``.win``'s ``exclude_bands`` and ``dis_win_min``. The count is used
  only when the model's bands at that filling reproduce the DFT band edges at
  the DFT k-points.
* **The gaps.** Sampled band edges only bound a gap from above.
  ``refine_minimum`` follows each candidate down to the model's own precision,
  so a gap of any size is told from a touching by ``GAP_FLOOR_EV`` alone.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Two bands closer than this are touching: well below any Wannier model's
# accuracy, well above the eigensolver's.
GAP_FLOOR_EV = 1e-6
# Below this a gap is real but small: the invariants then rest on the
# Wilson loop's own convergence check.
SMALL_GAP_EV = 5e-3
# Sampled points kept per band edge and per direct gap, as starts for the
# refinement.
CANDIDATES_KEPT = 16
# Distinct starts refined per quantity (VBM, CBM, direct gap).
REFINE_STARTS = 4
# Refinement stops once the stencil step (fractional coordinates) is this small.
REFINE_STEP_MIN = 1e-7
REFINE_MAX_ITERATIONS = 200


class BandEdges:
    """Running per-band extrema, Fermi-level counts and direct gaps over k-chunks.

    Besides the extrema it keeps the ``CANDIDATES_KEPT`` best sampled points of
    every band edge and every direct gap: the starts ``refine_minimum`` follows.
    """

    def __init__(self, n_bands: int, kept: int = CANDIDATES_KEPT):
        self.minimum = np.full(n_bands, np.inf)
        self.maximum = np.full(n_bands, -np.inf)
        self.argmin = np.zeros((n_bands, 3))
        self.argmax = np.zeros((n_bands, 3))
        self.direct = np.full(max(n_bands - 1, 0), np.inf)
        self.direct_at = np.zeros((max(n_bands - 1, 0), 3))
        self.count_min = n_bands
        self.count_max = 0
        self.n_k = 0
        self.kept = int(kept)
        # (value, point) per column, best first: low band minima, high band
        # maxima (stored negated) and small direct gaps.
        self._low = _Best(n_bands, self.kept)
        self._high = _Best(n_bands, self.kept)
        self._gap = _Best(max(n_bands - 1, 0), self.kept)

    def add(self, kpts: np.ndarray, energies: np.ndarray) -> None:
        energies = np.asarray(energies, float).reshape(len(kpts), -1)
        if not len(kpts):
            return
        kpts = np.asarray(kpts, float).reshape(len(kpts), 3)
        lo = energies.argmin(axis=0)
        hi = energies.argmax(axis=0)
        cand_min = energies[lo, np.arange(energies.shape[1])]
        cand_max = energies[hi, np.arange(energies.shape[1])]
        better = cand_min < self.minimum
        self.minimum[better] = cand_min[better]
        self.argmin[better] = kpts[lo[better]]
        better = cand_max > self.maximum
        self.maximum[better] = cand_max[better]
        self.argmax[better] = kpts[hi[better]]
        self._low.add(energies, kpts)
        self._high.add(-energies, kpts)
        if energies.shape[1] > 1:
            gaps = np.diff(energies, axis=1)
            at = gaps.argmin(axis=0)
            cand = gaps[at, np.arange(gaps.shape[1])]
            better = cand < self.direct
            self.direct[better] = cand[better]
            self.direct_at[better] = kpts[at[better]]
            self._gap.add(gaps, kpts)
        counts = (energies < 0.0).sum(axis=1)
        self.count_min = min(self.count_min, int(counts.min()))
        self.count_max = max(self.count_max, int(counts.max()))
        self.n_k += len(kpts)

    def merge(self, other: "BandEdges") -> None:
        better = other.minimum < self.minimum
        self.minimum[better] = other.minimum[better]
        self.argmin[better] = other.argmin[better]
        better = other.maximum > self.maximum
        self.maximum[better] = other.maximum[better]
        self.argmax[better] = other.argmax[better]
        better = other.direct < self.direct
        self.direct[better] = other.direct[better]
        self.direct_at[better] = other.direct_at[better]
        self.count_min = min(self.count_min, other.count_min)
        self.count_max = max(self.count_max, other.count_max)
        self.n_k += other.n_k
        self._low.merge(other._low)
        self._high.merge(other._high)
        self._gap.merge(other._gap)

    def starts(self, kind: str, column: int, separation: float) -> List[np.ndarray]:
        """Distinct sampled points to refine from: ``kind`` is "cbm" (band
        ``column``'s minimum), "vbm" (its maximum) or "direct" (the gap above it).

        Points closer than ``separation`` (fractional, periodic) to a better one
        sit in its basin and are dropped.
        """
        best = {"cbm": self._low, "vbm": self._high, "direct": self._gap}[kind]
        return distinct_points(best.points(column), separation, REFINE_STARTS)


class _Best:
    """The ``kept`` smallest values seen per column, with their k-points."""

    def __init__(self, n_columns: int, kept: int):
        self.values = np.full((n_columns, kept), np.inf)
        self.where = np.zeros((n_columns, kept, 3))

    def add(self, values: np.ndarray, kpts: np.ndarray) -> None:
        kept = self.values.shape[1]
        if not self.values.size:
            return
        values = np.asarray(values, float).T  # (column, k)
        pool = np.concatenate([self.values, values], axis=1)
        order = np.argsort(pool, axis=1, kind="stable")[:, :kept]
        points = np.concatenate(
            [self.where, np.broadcast_to(kpts, (len(values),) + kpts.shape)], axis=1
        )
        rows = np.arange(len(values))[:, None]
        self.values = pool[rows, order]
        self.where = points[rows, order]

    def merge(self, other: "_Best") -> None:
        if not self.values.size:
            return
        kept = self.values.shape[1]
        pool = np.concatenate([self.values, other.values], axis=1)
        points = np.concatenate([self.where, other.where], axis=1)
        order = np.argsort(pool, axis=1, kind="stable")[:, :kept]
        rows = np.arange(len(pool))[:, None]
        self.values = pool[rows, order]
        self.where = points[rows, order]

    def points(self, column: int) -> np.ndarray:
        finite = np.isfinite(self.values[column])
        return self.where[column][finite]


def distinct_points(
    points: np.ndarray, separation: float, limit: int
) -> List[np.ndarray]:
    """Up to ``limit`` of ``points`` (best first), none within ``separation`` of
    an earlier one on the periodic torus."""
    chosen: List[np.ndarray] = []
    for point in np.asarray(points, float).reshape(-1, 3):
        if all(
            np.max(np.abs(point - other - np.round(point - other))) >= separation
            for other in chosen
        ):
            chosen.append(point)
        if len(chosen) >= limit:
            break
    return chosen


# ---------------------------------------------------------------------------
# Refinement
# ---------------------------------------------------------------------------


def stencil(axes: Sequence[int]) -> np.ndarray:
    """The 3^d offsets of a cubic stencil along the given axes, centre first."""
    axes = list(axes)
    grids = np.meshgrid(*([np.array([0.0, -1.0, 1.0])] * len(axes)), indexing="ij")
    offsets = np.zeros((3 ** len(axes), 3))
    for column, grid in zip(axes, grids):
        offsets[:, column] = grid.ravel()
    return offsets


def refine_minimum(
    values: Callable[[np.ndarray], np.ndarray],
    start: Sequence[float],
    axes: Sequence[int],
    step: float,
    step_min: float = REFINE_STEP_MIN,
) -> Tuple[float, np.ndarray, int]:
    """A local minimum of ``values`` near ``start`` by compass search.

    ``values`` maps (n, 3) fractional k-points to n numbers. Each iteration
    evaluates the 3^d stencil around the best point so far: it moves to a
    better neighbour, or halves the step when the centre is best. Stops below
    ``step_min``. Returns ``(value, point, evaluations)``.
    """
    offsets = stencil(axes)
    centre = np.asarray(start, float).copy()
    best = float(values(centre[None, :])[0])
    count = 1
    for _ in range(REFINE_MAX_ITERATIONS):
        if step < step_min:
            break
        trial = centre + step * offsets[1:]
        got = np.asarray(values(trial), float)
        count += len(trial)
        j = int(np.argmin(got))
        if got[j] < best:
            best = float(got[j])
            centre = trial[j]
        else:
            step *= 0.5
    return best, centre, count


def refine_edges(
    energies: Callable[[np.ndarray], np.ndarray],
    edges: BandEdges,
    n_occ: int,
    axes: Sequence[int],
    spacing: float,
    run: Optional[Callable[[List[Tuple[Any, ...]]], List[Any]]] = None,
) -> Dict[str, Any]:
    """The VBM, CBM and smallest direct gap at filling ``n_occ``, refined.

    ``energies`` maps (n, 3) fractional k-points to (n, n_bands) energies;
    ``spacing`` is the sampled mesh step (fractional), the starting stencil
    step. ``run(tasks)`` may map ``search_task`` over the independent searches
    in parallel; by default they run here.
    """
    tasks = []
    for kind, column in (("vbm", n_occ - 1), ("cbm", n_occ), ("direct", n_occ - 1)):
        for point in edges.starts(kind, column, 1.5 * spacing):
            tasks.append((kind, n_occ, point, tuple(axes), spacing))
    found = run(tasks) if run is not None else [search_task(energies, t) for t in tasks]
    best: Dict[str, Tuple[float, np.ndarray]] = {}
    evaluations = 0
    for (kind, _, _, _, _), (value, point, count) in zip(tasks, found):
        evaluations += count
        if kind not in best or value < best[kind][0]:
            best[kind] = (value, point)
    out: Dict[str, Any] = {"evaluations": int(evaluations), "searches": len(tasks)}
    if "vbm" in best:
        out["vbm"] = (-best["vbm"][0], best["vbm"][1])
    if "cbm" in best:
        out["cbm"] = (best["cbm"][0], best["cbm"][1])
    if "direct" in best:
        out["direct"] = (best["direct"][0], best["direct"][1])
    return out


def search_task(
    energies: Callable[[np.ndarray], np.ndarray], task: Tuple[Any, ...]
) -> Tuple[float, np.ndarray, int]:
    """One refinement: ``task`` = (kind, n_occ, start, axes, step)."""
    return _search(energies, task)


def _search(energies, task) -> Tuple[float, np.ndarray, int]:
    kind, n_occ, start, axes, step = task

    def values(kpts: np.ndarray) -> np.ndarray:
        e = np.asarray(energies(kpts), float).reshape(len(kpts), -1)
        if kind == "vbm":
            return -e[:, n_occ - 1]
        if kind == "cbm":
            return e[:, n_occ]
        return e[:, n_occ] - e[:, n_occ - 1]

    return refine_minimum(values, start, axes, step)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def classify_gap(
    edges: BandEdges,
    fermi_tolerance: float,
    occupied_bands: Optional[int] = None,
    *,
    neutral: Optional[Dict[str, Any]] = None,
    refine: Optional[Callable[[int], Dict[str, Any]]] = None,
    gap_floor: float = GAP_FLOOR_EV,
) -> Dict[str, Any]:
    """Insulator or metal, the occupied Wannier band count, and the gap.

    The filling, first that applies: the user's ``occupied_bands``; the
    electron count (``neutral``, from ``neutral_filling``) when it is verified
    and its gap stays open; the gap that holds E_F (energy zero) within
    ``fermi_tolerance``, most squarely first. VASP often puts E_F at the
    valence top, and a smeared or doped run's E_F may sit in a band.

    ``refine(n_occ)`` returns ``refine_edges``' output for that filling; the
    gap is then the refined one, and two bands closer than ``gap_floor`` touch.
    Without it the sampled edges stand.
    """
    n = len(edges.minimum)
    result: Dict[str, Any] = {"n_bands": n, "k_points_sampled": int(edges.n_k)}
    cache: Dict[int, Dict[str, Any]] = {}

    def edge_set(nocc: int) -> Dict[str, Any]:
        if nocc not in cache:
            cache[nocc] = _edge_set(edges, nocc, refine)
        return cache[nocc]

    chosen = None
    if neutral is not None:
        result["electron_count"] = dict(neutral)
    if occupied_bands is not None:
        nocc = int(occupied_bands)
        if not 0 < nocc < n:
            raise ValueError(f"occupied_bands={nocc} must lie between 1 and {n - 1}")
        chosen, result["n_occ_source"] = nocc, "user"
    if chosen is None and neutral is not None:
        nocc = neutral.get("n_occ")
        if neutral.get("verified") and isinstance(nocc, int) and 0 < nocc < n:
            if edge_set(nocc)["gap"] > gap_floor:
                chosen, result["n_occ_source"] = nocc, "electron_count"
            else:
                result["electron_count"]["metallic"] = True
    if chosen is None:
        scored = []
        for nocc in range(1, n):
            lo, hi = edges.maximum[nocc - 1], edges.minimum[nocc]
            # Sampled edges bound the gap from above: no overlap left to refine.
            if hi - lo <= 0.0:
                continue
            if lo - fermi_tolerance <= 0.0 <= hi + fermi_tolerance:
                scored.append((min(0.0 - lo, hi - 0.0), nocc))
        for _, nocc in sorted(scored, key=lambda item: (-item[0], item[1])):
            if edge_set(nocc)["gap"] > gap_floor:
                chosen, result["n_occ_source"] = nocc, "auto"
                break
    if chosen is None:
        crossing = [
            int(b) for b in range(n) if edges.minimum[b] < 0.0 < edges.maximum[b]
        ]
        result.update(
            metal=True,
            n_occ=None,
            gap_eV=None,
            bands_crossing_fermi=crossing,
            fermi_level_outside_model=bool(
                edges.maximum.max() < 0.0 or edges.minimum.min() > 0.0
            ),
        )
        return result
    found = edge_set(chosen)
    vbm_k, cbm_k = found["vbm_k"], found["cbm_k"]
    result.update(
        metal=found["gap"] <= gap_floor,
        n_occ=int(chosen),
        gap_eV=found["gap"],
        gap_sampled_eV=float(edges.minimum[chosen] - edges.maximum[chosen - 1]),
        gap_refined=refine is not None,
        direct_gap_eV=found["direct"],
        direct_gap_k=found["direct_k"],
        is_direct=bool(np.allclose(vbm_k, cbm_k, atol=1e-4)),
        vbm_eV=found["vbm"],
        cbm_eV=found["cbm"],
        vbm_k=vbm_k,
        cbm_k=cbm_k,
    )
    if result["n_occ_source"] != "electron_count" and neutral is not None:
        nocc = neutral.get("n_occ")
        if neutral.get("verified") and nocc != chosen:
            result["electron_count_disagrees"] = True
    return result


def _edge_set(
    edges: BandEdges, nocc: int, refine: Optional[Callable[[int], Dict[str, Any]]]
) -> Dict[str, Any]:
    """The VBM, CBM and direct gap at one filling: refined when possible."""
    vbm, vbm_k = float(edges.maximum[nocc - 1]), edges.argmax[nocc - 1]
    cbm, cbm_k = float(edges.minimum[nocc]), edges.argmin[nocc]
    direct = float(edges.direct[nocc - 1]) if nocc - 1 < len(edges.direct) else None
    direct_k = edges.direct_at[nocc - 1] if direct is not None else None
    if refine is not None:
        found = refine(nocc)
        if "vbm" in found and found["vbm"][0] > vbm:
            vbm, vbm_k = found["vbm"]
        if "cbm" in found and found["cbm"][0] < cbm:
            cbm, cbm_k = found["cbm"]
        if "direct" in found and (direct is None or found["direct"][0] < direct):
            direct, direct_k = found["direct"]
    return {
        "vbm": float(vbm),
        "cbm": float(cbm),
        "gap": float(cbm - vbm),
        "vbm_k": np.asarray(vbm_k, float).tolist(),
        "cbm_k": np.asarray(cbm_k, float).tolist(),
        "direct": float(direct) if direct is not None else None,
        "direct_k": (
            np.asarray(direct_k, float).tolist() if direct is not None else None
        ),
    }


# ---------------------------------------------------------------------------
# The filling from the electron count
# ---------------------------------------------------------------------------


def parse_index_list(value: Optional[str]) -> List[int]:
    """wannier90's ``exclude_bands`` syntax ("1-40, 300-448") as sorted indices."""
    out = set()
    for token in (value or "").replace(",", " ").split():
        if "-" in token.strip("-"):
            a, b = token.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif token:
            out.add(int(token))
    return sorted(out)


def parse_eig(text: str) -> np.ndarray:
    """A ``.eig`` file (band, k, energy per row) as energies[k, band] in eV."""
    data = np.array(text.split(), dtype=float).reshape(-1, 3)
    if not len(data):
        raise ValueError("the .eig file is empty")
    band = data[:, 0].astype(int) - 1
    kpt = data[:, 1].astype(int) - 1
    n_k, n_b = int(kpt.max()) + 1, int(band.max()) + 1
    if band.min() < 0 or kpt.min() < 0 or n_k * n_b != len(data):
        raise ValueError(f"the .eig file has {len(data)} rows, not {n_k} x {n_b}")
    energies = np.full((n_k, n_b), np.nan)
    energies[kpt, band] = data[:, 2]
    if np.isnan(energies).any():
        raise ValueError("the .eig file lacks some (band, k) rows")
    return energies


def win_kpoints(text: str) -> np.ndarray:
    """The ``kpoints`` block of a ``.win`` (fractional), in the .eig's k order."""
    rows: List[List[float]] = []
    inside = False
    for raw in (text or "").splitlines():
        line = raw.split("!")[0].split("#")[0].strip()
        low = line.lower()
        if low.startswith("begin") and low.split()[1:2] == ["kpoints"]:
            inside = True
            continue
        if low.startswith("end") and low.split()[1:2] == ["kpoints"]:
            break
        if inside and line:
            parts = line.replace("d", "e").replace("D", "e").split()
            if len(parts) >= 3:
                rows.append([float(x) for x in parts[:3]])
    return np.asarray(rows, float).reshape(-1, 3)


def bands_below_model(
    energies: np.ndarray,
    exclude_bands: Optional[str],
    dis_win_min: Optional[float],
    num_bands: Optional[int] = None,
) -> Tuple[Optional[Dict[str, int]], Optional[str]]:
    """How many DFT bands lie below the model, from the .eig and the .win.

    The ``.eig`` starts at the first band wannier90 kept, renumbered from 1
    after ``exclude_bands``; it may run past the ``num_bands`` the .win keeps
    (the top ones a band cap dropped later). Below the model are the excluded
    bands under the first kept one, then the kept bands wholly under
    ``dis_win_min``. A window edge that cuts a band, or an excluded band
    between kept ones, leaves the count undefined.
    """
    excluded = parse_index_list(exclude_bands)
    first_kept = 1
    while first_kept in excluded:
        first_kept += 1
    under = sum(1 for b in excluded if b < first_kept)
    kept = int(num_bands) if num_bands else energies.shape[1]
    if kept > energies.shape[1]:
        return None, f"the .eig holds {energies.shape[1]} bands, the .win keeps {kept}"
    if any(first_kept < b < first_kept + kept for b in excluded):
        return None, "exclude_bands removes bands between the kept ones"
    energies = energies[:, :kept]
    below_window = 0
    if dis_win_min is not None:
        top = energies.max(axis=0)
        bottom = energies.min(axis=0)
        below_window = int(np.sum(top < dis_win_min))
        if below_window < energies.shape[1] and bottom[below_window] < dis_win_min:
            return None, (
                f"dis_win_min = {dis_win_min:g} eV cuts band {below_window + 1} of the "
                ".eig, so the bands below the model differ between k-points"
            )
    return {"excluded_below": under, "below_window": below_window}, None


def neutral_filling(
    nelect: Optional[float],
    spinors: bool,
    eig_text: Optional[str],
    win: Dict[str, Any],
    win_text: str,
    model_energies: Callable[[np.ndarray], np.ndarray],
    fermi: float,
    tolerance: float,
) -> Dict[str, Any]:
    """The model's occupied band count at charge neutrality, and whether the
    model bears it out.

    NELECT counts every electron of the DFT run; a spinor band holds one, a
    spin-unpolarized band two. Those in bands below the model are subtracted
    (``bands_below_model``). The count is ``verified`` when, at every DFT
    k-point whose DFT gap at that filling is wider than twice ``tolerance``
    (eV), the model holds exactly that many bands below the DFT mid-gap energy:
    a count off by one band fails at every such point, while the model's own
    inaccuracy near a small gap does not. ``model_energies`` maps fractional
    k-points to the model's energies relative to ``fermi``.
    """
    per_band = 1 if spinors else 2
    out: Dict[str, Any] = {
        "nelect": nelect,
        "electrons_per_band": per_band,
        "n_occ": None,
        "verified": False,
        "reason": None,
    }
    if nelect is None or not math.isfinite(float(nelect)):
        out["reason"] = "NELECT of the DFT run is unknown"
        return out
    count = float(nelect) / per_band
    if abs(count - round(count)) > 1e-6:
        out["reason"] = (
            f"NELECT = {float(nelect):g} fills {count:g} bands of {per_band} "
            "electrons: a doped or odd count has no closed-shell filling"
        )
        return out
    if not eig_text:
        out["reason"] = "the WANNIER run's .eig was not staged"
        return out
    try:
        dft = parse_eig(eig_text)
    except ValueError as exc:
        out["reason"] = f"the .eig cannot be read: {exc}"
        return out
    below, reason = bands_below_model(
        dft,
        win.get("keywords", {}).get("exclude_bands"),
        win.get("dis_win_min"),
        win.get("num_bands"),
    )
    if below is None:
        out["reason"] = reason
        return out
    out.update(below)
    n_below = below["excluded_below"] + below["below_window"]
    out["bands_below_model"] = n_below
    nocc = int(round(count)) - n_below
    n_model = int(win.get("num_wann") or 0)
    out["n_occ"] = nocc
    if not 0 < nocc < (n_model or nocc + 1):
        out["reason"] = f"{nocc} filled bands do not fit a {n_model}-band model"
        out["n_occ"] = None
        return out
    column = below["below_window"] + nocc
    if column >= dft.shape[1]:
        out["reason"] = "the .eig holds no band above the filling to check against"
        return out
    kpts = win_kpoints(win_text)
    if len(kpts) != dft.shape[0]:
        out["reason"] = (
            f"the .win lists {len(kpts)} k-points and the .eig {dft.shape[0]}: "
            "the count cannot be checked"
        )
        return out
    model = np.asarray(model_energies(kpts), float).reshape(len(kpts), -1) + fermi
    top, bottom = dft[:, column - 1], dft[:, column]
    out["max_edge_deviation_meV"] = 1e3 * max(
        float(np.max(np.abs(model[:, nocc - 1] - top))),
        float(np.max(np.abs(model[:, nocc] - bottom))),
    )
    clear = bottom - top > 2.0 * tolerance
    out["k_points_checked"] = int(clear.sum())
    if not clear.any():
        out["reason"] = (
            f"the DFT gap above band {column} is nowhere wider than "
            f"{2e3 * tolerance:g} meV, so the model cannot be checked against it"
        )
        return out
    below = (model[clear] < (0.5 * (top + bottom))[clear, None]).sum(axis=1)
    wrong = int(np.sum(below != nocc))
    out["verified"] = wrong == 0
    if wrong:
        out["reason"] = (
            f"at {wrong} of {int(clear.sum())} DFT k-points the model holds another "
            f"number of bands than {nocc} below the DFT gap: it does not hold the "
            "same states at that filling"
        )
    return out


# ---------------------------------------------------------------------------
# What a run says about its filling
# ---------------------------------------------------------------------------


# What a small gap puts at risk, by the step family that computes from the set.
SMALL_GAP_RISKS = {
    "BERRY": "its invariants rest on the Wilson loop's convergence and a Kubo "
    "integral needs a mesh fine enough for that gap",
    "TOPOLOGY": "its invariants rest on the Wilson loop's convergence",
}


def small_gap_warnings(n_occ: int, info: Dict[str, Any], step: str) -> List[str]:
    """The note on an isolated set whose gap is under ``SMALL_GAP_EV``."""
    gap_meV = float(info["isolation_meV"])
    if not info["isolated"] or gap_meV >= SMALL_GAP_EV * 1000.0:
        return []
    head = (
        f"bands {n_occ} and {n_occ + 1} come within {gap_meV:.3f} meV: the band set "
        "is isolated"
    )
    risk = SMALL_GAP_RISKS.get(str(step or "").upper().rpartition("_")[2])
    return [f"{head}, but {risk}" if risk else head]


def filling_warnings(info: Dict[str, Any], tolerance: float) -> List[str]:
    """Why the filling is not the one E_F alone would give, or why the electron
    count could not set it."""
    count = info.get("electron_count")
    if count is None:
        return []
    nocc = info.get("n_occ")
    if info.get("n_occ_source") == "electron_count":
        vbm, cbm = float(info["vbm_eV"]), float(info["cbm_eV"])
        if vbm - tolerance <= 0.0 <= cbm + tolerance:
            return []
        band, depth = ("conduction", -cbm) if cbm < 0.0 else ("valence", vbm)
        return [
            f"E_F lies {depth * 1e3:.1f} meV inside the {band} band at the "
            f"charge-neutral filling ({nocc} bands from NELECT = {count['nelect']:g}): "
            "the bands are filled by the electron count (a smeared or doped SCF puts "
            "E_F in a band)"
        ]
    if count.get("n_occ") is None or not count.get("verified"):
        return [f"the charge-neutral filling is not used: {count.get('reason')}"]
    if count.get("metallic"):
        return [
            f"the charge-neutral filling ({count['n_occ']} bands) has no gap in this "
            "model, so the filling follows E_F"
        ]
    if info.get("electron_count_disagrees"):
        return [
            f"the electron count fills {count['n_occ']} bands; this run uses {nocc} "
            f"({info.get('n_occ_source')})"
        ]
    return []


def not_isolated_reason(
    n_occ: int, info: Dict[str, Any], threshold: Optional[float]
) -> str:
    gap = float(info.get("isolation_meV") or 0.0)
    if threshold is not None and gap > GAP_FLOOR_EV * 1e3:
        return (
            f"The smallest direct gap above band {n_occ} is {gap:.3f} meV, below the "
            f"isolation threshold of {float(threshold):g} meV set on the step."
        )
    return (
        f"Bands {n_occ} and {n_occ + 1} touch somewhere in the Brillouin zone "
        f"(smallest direct gap {gap:.2g} meV after refinement): invariants of a "
        "non-isolated band set are undefined."
    )


# How far a Chern integral may sit from the Wilson-loop integer, or one mesh
# cell's share of a Fermi-sea integral (e^2/h) before it counts as unresolved.
CHERN_TOL = 0.05
CELL_SHARE_TOL = 0.02


def resolving_mesh(peak_A2: float, recip_lengths: Sequence[float]) -> int:
    """Divisions per axis that resolve a curvature peak of ``peak_A2``: a peak
    of height h is about 1/sqrt(2h) wide (a massive Dirac cone's), and three
    points across that width integrate it."""
    width = 1.0 / math.sqrt(2.0 * max(float(peak_A2), 1e-30))
    return int(math.ceil(3.0 * max(recip_lengths) / width))


def curvature_checks(
    mode: str,
    integral: float,
    omega_reduced: np.ndarray,
    peak_A2: float,
    recip_lengths: Sequence[float],
    wilson: Optional[Dict[str, Any]] = None,
    gapped: bool = False,
) -> Tuple[Dict[str, Any], List[str]]:
    """Whether a plane's curvature integral is converged, and the warnings.

    ``omega_reduced`` is the curvature on the n x n mesh in reduced units (its
    mean / 2 pi is ``integral``); ``wilson`` is ``_plane_wilson``'s record for
    the same plane and band set, when one was computed.
    """
    n = int(round(math.sqrt(np.asarray(omega_reduced).size)))
    need = resolving_mesh(peak_A2, recip_lengths)
    share = float(np.abs(omega_reduced).max()) / (n * n * 2.0 * math.pi)
    out: Dict[str, Any] = {"largest_cell_share_e2_h": share, "resolving_mesh": need}
    warnings: List[str] = []
    if mode == "bands":
        if wilson is not None:
            chern = float(wilson["chern"])
            out["chern_wilson"] = int(round(chern)) if wilson["converged"] else None
            out["chern_wilson_raw"] = chern
            out["chern_wilson_converged"] = bool(wilson["converged"])
            if wilson["converged"]:
                out["chern_kubo_converged"] = bool(
                    abs(integral - round(chern)) < CHERN_TOL
                )
        else:
            out["chern_kubo_converged"] = bool(
                abs(integral - round(integral)) < CHERN_TOL
            )
        if wilson is not None and not wilson["converged"]:
            warnings.append(
                f"neither Chern number converged: the Wilson-loop winding ({chern:+.3f}) "
                f"and the Kubo integral ({integral:+.3f}) on the {n}x{n} mesh"
            )
        elif not out.get("chern_kubo_converged"):
            target = (
                f"the Wilson-loop Chern number {out['chern_wilson']:+d}"
                if out.get("chern_wilson") is not None
                else "an integer"
            )
            warnings.append(
                f"the Kubo integral {integral:+.3f} has not converged to {target} on the "
                f"{n}x{n} mesh: the curvature peak ({peak_A2:.3g} Å²) is narrower than "
                f"the mesh step; about {need}x{need} would resolve it"
            )
    else:
        if share > CELL_SHARE_TOL:
            warnings.append(
                f"the Fermi-sea integral {integral:+.3f} is under-resolved: one mesh cell "
                f"carries {share:.2f} e²/h (curvature peak {peak_A2:.3g} Å²); about "
                f"{need}x{need} would resolve it"
            )
        if gapped:
            warnings.append(
                "the filling is gapped and isolated: occupation 'bands' gives its Chern "
                "number (Wilson loop and Kubo) and the quantum metric"
            )
    return out, warnings


# ---------------------------------------------------------------------------
# Wilson loops of the filled set
# ---------------------------------------------------------------------------


def wilson_loop(
    occ_vectors: Sequence[np.ndarray], boundary_phase: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Berry phase and Wannier charge centres of one closed k-loop.

    ``occ_vectors[j]`` are the occupied states at loop point j, as rows
    (n_occ, n_orb) in PythTB's cell-periodic convention; the loop closes on the
    first point times ``boundary_phase`` = exp(-i G.tau). Every link is made
    unitary by SVD, as PythTB's WFArray.berry_phase does.

    Returns ``(phi, wcc)``: phi = -Im ln det W in (-pi, pi], and the sorted
    centres -arg(lambda)/2pi folded into [0, 1).
    """
    n_occ = occ_vectors[0].shape[0]
    W = np.eye(n_occ, dtype=complex)
    count = len(occ_vectors)
    for j in range(count):
        a = occ_vectors[j]
        b = (
            occ_vectors[j + 1]
            if j + 1 < count
            else occ_vectors[0] * boundary_phase[None, :]
        )
        u, _, vh = np.linalg.svd(a.conj() @ b.T)
        W = W @ (u @ vh)
    phi = float(-np.angle(np.linalg.det(W)))
    wcc = np.sort(np.mod(-np.angle(np.linalg.eigvals(W)) / (2.0 * np.pi), 1.0))
    return phi, wcc


def wrap_phase(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, float) + np.pi) % (2.0 * np.pi) - np.pi


def chern_from_phases(phases: Sequence[float]) -> Tuple[float, float]:
    """Chern number of a plane from the loop Berry phases along its closed transverse axis.

    C = -(1/2 pi) sum_j wrap(phi_{j+1} - phi_j). The minus sign matches PythTB's
    own WFArray.chern_number / TBModel.chern_number for the same plane
    orientation. Returns ``(chern, max_step)``; the winding is trustworthy only
    while every step stays well below pi.
    """
    phi = np.asarray(phases, float)
    steps = wrap_phase(np.diff(np.append(phi, phi[0])))
    return float(-steps.sum() / (2.0 * np.pi)), (
        float(np.abs(steps).max()) if len(steps) else 0.0
    )


def steep_midpoints(
    ts: np.ndarray, phases: np.ndarray, everywhere: bool = False
) -> np.ndarray:
    """Midpoints of the transverse intervals (periodic, the last one closing on
    t = 1) whose Berry phase steps by pi/4 or more: where the next loops go.
    ``everywhere`` takes every interval (an ambiguous Z2 wants a denser half
    plane). Intervals already narrower than 1e-7 are left alone."""
    t = np.asarray(ts, float)
    upper = np.append(t[1:], 1.0 + t[0])
    steps = wrap_phase(np.diff(np.append(phases, phases[0])))
    pick = (upper - t > 1e-7) & (everywhere | (np.abs(steps) >= math.pi / 4))
    return np.mod(0.5 * (t + upper)[pick], 1.0)
