"""Figures of the Generator Wannier steps, drawn as the PythTB driver draws them.

Each figure is a :class:`matplotlib.figure.Figure` (no pyplot state), saved to
``Out/<name>`` at 130 dpi with a tight bounding box and listed in the run's
outputs with the driver's title. Without Matplotlib a figure is skipped
silently; a figure that fails to draw or save only adds a ``plot_skipped``
warning, so a plot never fails a run.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .results import OUT_DIR, RunRecord

# Colour cycles of the driver: species markers on the band plot, lines elsewhere.
SPECIES_PALETTE = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#f0e442", "#000000")
LINE_PALETTE = SPECIES_PALETTE[:6]
DPI = 130
GAMMA_LABELS = ("G", "GAMMA", "\\GAMMA")
_LABEL_PUNCTUATION = re.compile(r"[^A-Za-z0-9_]")


def new_figure(figsize: tuple[float, float]) -> Any | None:
    """A Matplotlib figure of ``figsize`` inches, or None when Matplotlib is not installed."""
    try:
        from matplotlib.figure import Figure
    except ImportError:
        return None
    return Figure(figsize=figsize)


def save_figure(record: RunRecord, figure: Any, name: str, title: str) -> None:
    """Write ``figure`` to ``Out/name`` in the run's workspace and list it as a plot output."""
    target = record.workspace / OUT_DIR / name
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=DPI, bbox_inches="tight")
    record.add_output(f"{OUT_DIR}/{name}", title, "plot")


def energy_window(params: Any) -> tuple[float, float]:
    """The plotted energy range relative to E_F: ``energy_window_eV``, else (-3, 3) eV."""
    window = params.driver_value("energy_window_eV", (-3.0, 3.0))
    return float(window[0]), float(window[1])


def display_labels_for(shown: Any, raw: Any) -> list[str] | None:
    """``raw`` (the reference band run's own labels) laid out like ``shown`` (the
    path's, through wannier90's alphanumeric filter: ``K'/2`` reads ``K2``), or
    None.

    Each raw label must filter to the one shown, or to nothing (a label the .win
    writer replaced by a placeholder); a composite ``X|M`` is matched part by
    part. The Generator's ``utils/band_labels.py`` and its PythTB driver core
    keep the same rule.
    """
    if not isinstance(shown, (list, tuple)) or not isinstance(raw, (list, tuple)):
        return None

    def filtered(label: Any) -> str:
        return _LABEL_PUNCTUATION.sub("", str(label or "").strip()).upper()

    shown_parts = [str(label).split("|") for label in shown]
    raw_flat = [part for label in raw for part in str(label).split("|")]
    if not shown_parts or sum(len(parts) for parts in shown_parts) != len(raw_flat):
        return None
    out: list[str] = []
    index = 0
    for parts in shown_parts:
        mine = raw_flat[index : index + len(parts)]
        index += len(parts)
        if any(filtered(m) not in (filtered(p), "") for m, p in zip(mine, parts)):
            return None
        out.append("|".join(m.strip() for m in mine))
    return out


def tick_marks(path: Mapping[str, Any], distance: Sequence[float]) -> tuple[list[float], list[str]]:
    """Tick positions and labels along a band path.

    A tick index past the end sits on the last point; G, Gamma and \\Gamma read
    as the Greek letter; ticks at the same position merge as ``A|B`` (a path
    jump), except a label equal to the merged label before it. A path's
    ``display_labels`` (see :func:`display_labels_for`) are drawn instead of its
    ``tick_labels``, which the results record and parity compares.
    """
    positions: list[float] = []
    labels: list[str] = []
    shown = path.get("display_labels")
    names = (
        shown if isinstance(shown, list) and len(shown) == len(path["tick_labels"]) else path["tick_labels"]
    )
    for tick, label in zip(path["tick_indices"], names):
        x = float(distance[min(int(tick), len(distance) - 1)])
        name = "Γ" if str(label).upper() in GAMMA_LABELS else str(label)
        if positions and abs(positions[-1] - x) < 1e-9:
            if labels[-1] != name:
                labels[-1] = f"{labels[-1]}|{name}"
            continue
        positions.append(x)
        labels.append(name)
    return positions, labels
