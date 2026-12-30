"""Parameters of the Generator's PythTB steps, resolved for QUEER's Wannier runners.

The Generator writes one parameter file per step: its catalog defaults, overlaid
by the preset, the step's own fields and the context its submitter resolved
from the source WANNIER job. :func:`translate_pythtb` reads such a file for the
QUEER counterpart of the step. It keeps the shared model fields, the step's own
fields and the submitter context with the driver's defaults; holds catalog
fields to the Generator's kinds and bounds; and refuses every other key with
``queer_bad_params``, so a misspelt or foreign setting fails before any
calculation. A ``None`` value keeps the driver default ("auto").

QUEER step names are ``QUEER_BANDS``, ``QUEER_TOPOLOGY``, ``QUEER_BERRY``,
``QUEER_SLAB`` and ``QUEER_QGEOM``. The ``PYTHTB_*`` names of the counterparts are
accepted as aliases, so a saved PythTB parameter file replays unchanged.

QUEER's own steps, ``QUEER_LZ_HALL``, ``QUEER_WEYL``, ``QUEER_WANNIER_AHC`` and
``QUEER_WANNIER_PHOTOCURRENT``, have no PythTB counterpart; their run controls are :data:`QUEER_PARAM_KEYS`. ``hall_metric_dipole``
(default false) adds the metric-dipole readouts to ``QUEER_LZ_HALL``.

``QUEER_QGEOM`` also accepts the driver's API-only quantum-geometry keys
(:data:`API_PARAM_KEYS`) and two QUEER-only replay controls
(:data:`QUEER_PARAM_KEYS`): ``qgeom_time_stop`` (default true) false turns the time
budget off, and ``qgeom_replay_vertices`` stops the integration as a time budget
would once the mesh holds that many vertices, with no clock, so a run reproduces a
reference that stopped on its time budget.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .results import ERR_BAD_PARAMS, RunnerError

STEP_BANDS = "QUEER_BANDS"
STEP_TOPOLOGY = "QUEER_TOPOLOGY"
STEP_BERRY = "QUEER_BERRY"
STEP_SLAB = "QUEER_SLAB"
STEP_QGEOM = "QUEER_QGEOM"
STEP_TYPES: tuple[str, ...] = (STEP_BANDS, STEP_TOPOLOGY, STEP_BERRY, STEP_SLAB, STEP_QGEOM)
COUNTERPARTS: Mapping[str, str] = MappingProxyType(
    {step: step.replace("QUEER_", "PYTHTB_", 1) for step in STEP_TYPES}
)
# QUEER's own steps on the same model files, with no PythTB counterpart.
STEP_LZ_HALL = "QUEER_LZ_HALL"
STEP_WEYL = "QUEER_WEYL"
STEP_WANNIER_AHC = "QUEER_WANNIER_AHC"
STEP_WANNIER_PHOTOCURRENT = "QUEER_WANNIER_PHOTOCURRENT"
QUEER_ONLY_STEPS: tuple[str, ...] = (STEP_LZ_HALL, STEP_WEYL, STEP_WANNIER_AHC, STEP_WANNIER_PHOTOCURRENT)
ALL_STEPS: tuple[str, ...] = STEP_TYPES + QUEER_ONLY_STEPS
ALIASES: Mapping[str, str] = MappingProxyType({value: key for key, value in COUNTERPARTS.items()})

# Every parameter the runners read, with the Generator driver's default.
DEFAULT_PARAMS: Mapping[str, Any] = MappingProxyType(
    {
        # Context the submitter resolves from the source WANNIER job.
        "fermi_energy": None,
        "fermi_source": None,
        "ws_hint": None,
        "spinors": None,
        "structure": None,
        "kpath": None,
        # The reference band run's own k-path labels (the model's went through
        # wannier90's filter): drawn in the plots when they line up with the path.
        "display_labels": None,
        "source_wannier_job_id": None,
        "reference_band_job_id": None,
        "wannier_omega_I_A2": None,
        "time_budget_s": None,
        # Electrons of the WANNIER job's own DFT run: the charge-neutral filling.
        "nelect": None,
        # Model build and validation.
        "ws_correction": "auto",
        "min_hopping_norm": None,
        "max_distance": None,
        "periodic_dirs": None,
        "validation_warn_meV": 5.0,
        "validation_fail_meV": 100.0,
        "fermi_tolerance_eV": 0.02,
        "occupied_bands": None,
        # None: any gap above the touching floor (gap_floor_meV) isolates.
        "isolation_threshold_meV": None,
        "gap_floor_meV": None,
        # Execution.
        "workers": None,
        "chunk_size": None,
        # Plots.
        "energy_window_eV": (-3.0, 3.0),
        # Bands.
        "kpath_points": 400,
        "dos_mesh": None,
        "dos_sigma_eV": 0.03,
        "dos_step_eV": 0.005,
        "pdos": True,
        "fermi_surface": True,
        "fermi_surface_mesh": None,
        # Topology.
        "planes": None,
        "loop_points": 81,
        "transverse_points": 61,
        "max_refinements": 12,
        "z2": "auto",
        "kramers_tol_meV": 1.0,
        "z2_pos_tol": 0.01,
        # Berry curvature.
        "berry_plane": None,
        "berry_mesh": 150,
        "occupation": "auto",
        "quantum_metric": True,
        "path_curvature": True,
        # Slab.
        "slab_axis": None,
        "slab_cells": None,
        "slab_kpoints": 200,
        "slab_window_eV": 0.5,
        "edge_cells": 2,
        # Quantum geometry.
        "position_operator": "auto",
        "mu_range_meV": (-100.0, 100.0),
        "mu_step_meV": 0.1,
        "temperatures_K": (2.0, 10.0, 30.0),
        "qgeom_tolerance": 1e-3,
        "qgeom_base_mesh": 64,
        "qgeom_max_points": 1_000_000,
        "qgeom_gap_ratio": 0.1,
        "insulator_min_gap_meV": 0.1,
        "degeneracy_tol_meV": 0.001,
        "qgeom_band_window": 1,
        # Quantum geometry, API-only.
        "occupation_mesh": 241,
        "edge_resolution_meV": 0.2,
        "qgeom_gap_floor_meV": 0.05,
        "path_log_points": 40,
        "path_kpoints_frac": None,
        "path_mu_meV": None,
        # Quantum geometry, QUEER-only replay controls.
        "qgeom_time_stop": True,
        "qgeom_replay_vertices": None,
        # The Landau-Zener Hall response (QUEER_LZ_HALL only).
        "field_angle_deg": 0.0,
        "hall_field_max_V_m": None,
        # HHH's published maps: T2 infinite (0), their 1/(4 pi) scale, a transverse step
        # converged for lines with two crossings, and a drive grid that resolves the fringes.
        "hall_field_points": 301,
        "hall_harmonics_max": 31,
        "relaxation_T1_ps": 2.0,
        "relaxation_T2_ps": 0.0,
        "hall_preset": "paper_figures",
        "quadrature_du": 0.15,
        "lz_scan_mesh": 96,
        "lz_origin_frac": None,
        "lz_window_invA": None,
        # Off: the Berry readouts alone. On, the line preparation takes about twice as long.
        "hall_metric_dipole": False,
        # The node search (QUEER_WEYL only).
        "weyl_mesh_spacing_invA": 0.03,
        "weyl_gap_tol_meV": 0.001,
        "weyl_symmetry": True,
        "weyl_sym_tol_meV": 10.0,
        "weyl_offset_pass": True,
        "weyl_mesh_refinements": 2,
        "weyl_fermi_range_eV": 0.5,
        "weyl_max_pairs": 32,
        "weyl_refine_factor": 4,
        "weyl_max_seeds": 4000,
        "weyl_chirality_radius_invA": 0.02,
        "weyl_energy_window_eV": None,
        # Off: the model as the Wannier run wrote it. On, it keeps its run's symmetries exactly.
        "symmetrize_model": False,
        # The Fermi-arc map after the search: none unless a plane's Miller indices are given.
        "weyl_arc_surface": None,
        "weyl_arc_energy_eV": 0.0,
        "weyl_arc_mesh": 151,
        "weyl_arc_eta_meV": 2.0,
        # The anomalous Hall conductivity (QUEER_WANNIER_AHC only).
        "ahc_energy_range_eV": (-0.5, 0.5),
        "ahc_energy_step_meV": 10.0,
        "ahc_mesh_spacing_invA": 0.1,
        "ahc_max_refinements": 4,
        "ahc_local_refinement": True,
        "ahc_tolerance_S_cm": 1.0,
        "ahc_tolerance_e2_h": 0.01,
        "ahc_tolerance_rel": 0.01,
        "ahc_temperature_K": 0.0,
        # The shift and injection currents (QUEER_WANNIER_PHOTOCURRENT only).
        "photocurrent_energy_range_eV": (0.0, 2.0),
        "photocurrent_energy_step_meV": 2.0,
        "photocurrent_broadening_meV": 10.0,
        # None: half the broadening. Levels it cannot resolve are one block.
        "photocurrent_degeneracy_tol_meV": None,
        "photocurrent_mesh_spacing_invA": 0.06,
        "photocurrent_max_refinements": 4,
        "photocurrent_tolerance_rel": 0.02,
        # None: no k-resolved maps.
        "photocurrent_map_energies_eV": None,
        "photocurrent_map_transitions": "all",
        # Off: every point of every mesh. On: one point per orbit of the model's own magnetic group.
        "photocurrent_use_symmetry": False,
        # None: no spin on a constant-energy contour.
        "photocurrent_spin_energy_eV": None,
        # The alternative to a DFT run in a field: 0 adds none to the model, None sweeps none.
        "photocurrent_film_field_mV_A": 0.0,
        "photocurrent_field_range_mV_A": None,
        "photocurrent_field_step_mV_A": 1.0,
        # None: at every field of the sweep the layer keeps its electrons.
        "photocurrent_field_level_meV": None,
        # The field of the model's own DFT run along a layer's normal; None: not told.
        "dft_field_eV_A": None,
    }
)

# Keys the submitter resolves from the source WANNIER job; never wizard fields.
CONTEXT_PARAM_KEYS: tuple[str, ...] = (
    "fermi_source",
    "nelect",
    "ws_hint",
    "spinors",
    "structure",
    "kpath",
    "display_labels",
    "source_wannier_job_id",
    "reference_band_job_id",
    "wannier_omega_I_A2",
    "time_budget_s",
)
SHARED_PARAM_KEYS: tuple[str, ...] = (
    "fermi_energy",
    "ws_correction",
    "min_hopping_norm",
    "max_distance",
    "periodic_dirs",
    "validation_warn_meV",
    "validation_fail_meV",
    "workers",
    "chunk_size",
    "energy_window_eV",
)
_OCCUPATION_KEYS = (
    "occupied_bands",
    "fermi_tolerance_eV",
    "isolation_threshold_meV",
    "gap_floor_meV",
)
STEP_PARAM_KEYS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        STEP_BANDS: (
            "kpath_points",
            "dos_mesh",
            "dos_sigma_eV",
            "dos_step_eV",
            "pdos",
            "fermi_tolerance_eV",
            "gap_floor_meV",
            "fermi_surface",
            "fermi_surface_mesh",
        ),
        STEP_TOPOLOGY: (
            *_OCCUPATION_KEYS,
            "planes",
            "loop_points",
            "transverse_points",
            "max_refinements",
            "z2",
            "kramers_tol_meV",
            "z2_pos_tol",
        ),
        STEP_BERRY: (
            *_OCCUPATION_KEYS,
            "berry_plane",
            "berry_mesh",
            "occupation",
            "quantum_metric",
            "path_curvature",
            "kpath_points",
        ),
        STEP_SLAB: ("slab_axis", "slab_cells", "slab_kpoints", "slab_window_eV", "edge_cells"),
        STEP_LZ_HALL: _OCCUPATION_KEYS,
        STEP_WEYL: ("occupied_bands",),
        STEP_WANNIER_AHC: ("position_operator",),
        STEP_WANNIER_PHOTOCURRENT: (*_OCCUPATION_KEYS, "occupation", "position_operator"),
        STEP_QGEOM: (
            "position_operator",
            "occupied_bands",
            "mu_range_meV",
            "mu_step_meV",
            "temperatures_K",
            "qgeom_tolerance",
            "qgeom_base_mesh",
            "qgeom_max_points",
            "qgeom_gap_ratio",
            "insulator_min_gap_meV",
            "degeneracy_tol_meV",
            "qgeom_band_window",
            "kpath_points",
        ),
    }
)
# Driver keys outside the wizard catalog that a step reads.
API_PARAM_KEYS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        STEP_LZ_HALL: ("lz_origin_frac", "lz_window_invA"),
        STEP_WANNIER_PHOTOCURRENT: ("dft_field_eV_A",),
        STEP_QGEOM: (
            "occupation_mesh",
            "edge_resolution_meV",
            "qgeom_gap_floor_meV",
            "path_log_points",
            "path_kpoints_frac",
            "path_mu_meV",
        ),
    }
)
# QUEER's own run controls of a step; the driver has none of them.
LZ_HALL_KEYS = (
    "field_angle_deg",
    "hall_field_max_V_m",
    "hall_field_points",
    "hall_harmonics_max",
    "relaxation_T1_ps",
    "relaxation_T2_ps",
    "hall_preset",
    "quadrature_du",
    "lz_scan_mesh",
    "hall_metric_dipole",
)
WEYL_KEYS = (
    "weyl_mesh_spacing_invA",
    "weyl_gap_tol_meV",
    "weyl_symmetry",
    "weyl_sym_tol_meV",
    "weyl_offset_pass",
    "weyl_mesh_refinements",
    "weyl_fermi_range_eV",
    "weyl_max_pairs",
    "weyl_refine_factor",
    "weyl_max_seeds",
    "weyl_chirality_radius_invA",
    "weyl_energy_window_eV",
    "symmetrize_model",
    "weyl_arc_surface",
    "weyl_arc_energy_eV",
    "weyl_arc_mesh",
    "weyl_arc_eta_meV",
)
AHC_KEYS = (
    "ahc_energy_range_eV",
    "ahc_energy_step_meV",
    "ahc_mesh_spacing_invA",
    "ahc_max_refinements",
    "ahc_local_refinement",
    "ahc_tolerance_S_cm",
    "ahc_tolerance_e2_h",
    "ahc_tolerance_rel",
    "ahc_temperature_K",
)
PHOTOCURRENT_KEYS = (
    "photocurrent_energy_range_eV",
    "photocurrent_energy_step_meV",
    "photocurrent_broadening_meV",
    "photocurrent_degeneracy_tol_meV",
    "photocurrent_mesh_spacing_invA",
    "photocurrent_max_refinements",
    "photocurrent_tolerance_rel",
    "photocurrent_map_energies_eV",
    "photocurrent_map_transitions",
    "photocurrent_use_symmetry",
    "photocurrent_spin_energy_eV",
    "photocurrent_film_field_mV_A",
    "photocurrent_field_range_mV_A",
    "photocurrent_field_step_mV_A",
    "photocurrent_field_level_meV",
)
QUEER_PARAM_KEYS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        STEP_QGEOM: ("qgeom_time_stop", "qgeom_replay_vertices"),
        STEP_LZ_HALL: LZ_HALL_KEYS,
        STEP_WEYL: WEYL_KEYS,
        STEP_WANNIER_AHC: AHC_KEYS,
        STEP_WANNIER_PHOTOCURRENT: PHOTOCURRENT_KEYS,
    }
)

# The Generator catalog's kinds and bounds. ``ws_correction`` also accepts
# ``file``, which the driver honours from a hand-written parameter file (the
# wsvec file's own images when one is staged), and ``atoms``, which places the
# images by the atoms and is what ``auto`` means wherever the atoms are known.
MODEL_FIELDS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "fermi_energy": {"kind": "number", "unit": "eV"},
        "ws_correction": {"kind": "select", "options": ("auto", "recompute", "atoms", "off", "file")},
        "min_hopping_norm": {"kind": "number", "min": 0, "unit": "eV"},
        "max_distance": {"kind": "number", "min_exclusive": 0, "unit": "Angstrom"},
        "validation_warn_meV": {"kind": "number", "min": 0, "unit": "meV"},
        "validation_fail_meV": {"kind": "number", "min": 0, "unit": "meV"},
        "energy_window_eV": {"kind": "float_vector", "shape": 2, "ordered": True, "unit": "eV"},
        "workers": {"kind": "integer", "min": 1},
    }
)
_OCCUPATION_FIELDS: dict[str, Mapping[str, Any]] = {
    "occupied_bands": {"kind": "integer", "min": 1},
    "fermi_tolerance_eV": {"kind": "number", "min": 0, "unit": "eV"},
    "isolation_threshold_meV": {"kind": "number", "min": 0, "unit": "meV"},
    "gap_floor_meV": {"kind": "number", "min": 0, "unit": "meV"},
}
STEP_FIELDS: Mapping[str, Mapping[str, Mapping[str, Any]]] = MappingProxyType(
    {
        STEP_BANDS: {
            "kpath_points": {"kind": "integer", "min": 2},
            "dos_mesh": {"kind": "integer", "min": 2},
            "dos_sigma_eV": {"kind": "number", "min_exclusive": 0, "unit": "eV"},
            "dos_step_eV": {"kind": "number", "min_exclusive": 0, "unit": "eV"},
            "pdos": {"kind": "boolean"},
            "fermi_tolerance_eV": {"kind": "number", "min": 0, "unit": "eV"},
            "gap_floor_meV": {"kind": "number", "min": 0, "unit": "meV"},
            "fermi_surface": {"kind": "boolean"},
            "fermi_surface_mesh": {"kind": "integer", "min": 2},
        },
        STEP_TOPOLOGY: {
            **_OCCUPATION_FIELDS,
            "loop_points": {"kind": "integer", "min": 3},
            "transverse_points": {"kind": "integer", "min": 2},
            "max_refinements": {"kind": "integer", "min": 0},
            "z2": {"kind": "select", "options": ("auto", "on", "off")},
            "kramers_tol_meV": {"kind": "number", "min": 0, "unit": "meV"},
            "z2_pos_tol": {"kind": "number", "min": 0},
        },
        STEP_BERRY: {
            **_OCCUPATION_FIELDS,
            "berry_mesh": {"kind": "integer", "min": 2},
            "occupation": {"kind": "select", "options": ("auto", "bands", "fermi")},
            "quantum_metric": {"kind": "boolean"},
            "path_curvature": {"kind": "boolean"},
            "kpath_points": {"kind": "integer", "min": 2},
        },
        STEP_SLAB: {
            "slab_axis": {"kind": "select", "options": (None, 0, 1, 2)},
            "slab_cells": {"kind": "integer", "min": 2},
            "slab_kpoints": {"kind": "integer", "min": 2},
            "slab_window_eV": {"kind": "number", "min_exclusive": 0, "unit": "eV"},
            "edge_cells": {"kind": "integer", "min": 1},
        },
        STEP_LZ_HALL: {
            **_OCCUPATION_FIELDS,
            "field_angle_deg": {"kind": "number", "unit": "degree"},
            "hall_field_max_V_m": {"kind": "number", "min_exclusive": 0, "unit": "V/m"},
            "hall_field_points": {"kind": "integer", "min": 2, "max": 2001},
            "hall_harmonics_max": {"kind": "integer", "min": 1, "max": 201},
            "relaxation_T1_ps": {"kind": "number", "min_exclusive": 0, "unit": "ps"},
            # 0: no pure dephasing (T2 infinite), the published figures' setting.
            "relaxation_T2_ps": {"kind": "number", "min": 0, "unit": "ps"},
            "hall_preset": {
                "kind": "select",
                "options": ("paper", "paper_figures", "physical", "physical_eq8"),
            },
            "quadrature_du": {"kind": "number", "min_exclusive": 0},
            "lz_scan_mesh": {"kind": "integer", "min": 16, "max": 1024},
            "hall_metric_dipole": {"kind": "boolean"},
        },
        STEP_WEYL: {
            "occupied_bands": {"kind": "integer", "min": 1},
            "weyl_mesh_spacing_invA": {"kind": "number", "min": 0.005, "max": 2.0, "unit": "1/Angstrom"},
            "weyl_gap_tol_meV": {"kind": "number", "min_exclusive": 0, "max": 10, "unit": "meV"},
            "weyl_symmetry": {"kind": "boolean"},
            "weyl_sym_tol_meV": {"kind": "number", "min_exclusive": 0, "max": 1000, "unit": "meV"},
            "weyl_offset_pass": {"kind": "boolean"},
            "weyl_mesh_refinements": {"kind": "integer", "min": 0, "max": 4},
            "weyl_fermi_range_eV": {"kind": "number", "min": 0, "max": 5, "unit": "eV"},
            "weyl_max_pairs": {"kind": "integer", "min": 1, "max": 64},
            "weyl_refine_factor": {"kind": "integer", "min": 2, "max": 8},
            "weyl_max_seeds": {"kind": "integer", "min": 1, "max": 100000},
            "weyl_chirality_radius_invA": {
                "kind": "number",
                "min_exclusive": 0,
                "max": 0.2,
                "unit": "1/Angstrom",
            },
            "weyl_energy_window_eV": {"kind": "float_vector", "shape": 2, "ordered": True, "unit": "eV"},
            "symmetrize_model": {"kind": "boolean"},
            "weyl_arc_surface": {"kind": "float_vector", "shape": 3, "min": -12, "max": 12},
            "weyl_arc_energy_eV": {"kind": "number", "min": -5, "max": 5, "unit": "eV"},
            "weyl_arc_mesh": {"kind": "integer", "min": 11, "max": 601},
            "weyl_arc_eta_meV": {"kind": "number", "min_exclusive": 0, "max": 100, "unit": "meV"},
        },
        STEP_WANNIER_AHC: {
            "position_operator": {"kind": "select", "options": ("auto", "full", "diagonal")},
            "ahc_energy_range_eV": {"kind": "float_vector", "shape": 2, "ordered": True, "unit": "eV"},
            "ahc_energy_step_meV": {"kind": "number", "min_exclusive": 0, "unit": "meV"},
            "ahc_mesh_spacing_invA": {"kind": "number", "min": 0.001, "max": 1.0, "unit": "1/Angstrom"},
            "ahc_max_refinements": {"kind": "integer", "min": 1, "max": 8},
            "ahc_local_refinement": {"kind": "boolean"},
            "ahc_tolerance_S_cm": {"kind": "number", "min_exclusive": 0, "unit": "S/cm"},
            "ahc_tolerance_e2_h": {"kind": "number", "min_exclusive": 0, "unit": "e^2/h"},
            "ahc_tolerance_rel": {"kind": "number", "min": 0, "max": 1},
            "ahc_temperature_K": {"kind": "number", "min": 0, "unit": "K"},
        },
        STEP_WANNIER_PHOTOCURRENT: {
            **_OCCUPATION_FIELDS,
            "occupation": {"kind": "select", "options": ("auto", "bands", "fermi")},
            "position_operator": {"kind": "select", "options": ("auto", "full", "diagonal")},
            "photocurrent_energy_range_eV": {
                "kind": "float_vector",
                "shape": 2,
                "ordered": True,
                "min": 0,
                "unit": "eV",
            },
            "photocurrent_energy_step_meV": {"kind": "number", "min_exclusive": 0, "unit": "meV"},
            "photocurrent_broadening_meV": {"kind": "number", "min": 0.1, "max": 500, "unit": "meV"},
            "photocurrent_degeneracy_tol_meV": {"kind": "number", "min_exclusive": 0, "unit": "meV"},
            "photocurrent_mesh_spacing_invA": {
                "kind": "number",
                "min": 0.001,
                "max": 1.0,
                "unit": "1/Angstrom",
            },
            "photocurrent_max_refinements": {"kind": "integer", "min": 1, "max": 8},
            "photocurrent_tolerance_rel": {"kind": "number", "min": 0, "max": 1},
            "photocurrent_map_energies_eV": {
                "kind": "float_vector",
                "shape": 2,
                "ordered": True,
                "min": 0,
                "unit": "eV",
            },
            "photocurrent_map_transitions": {"kind": "select", "options": ("all", "edges")},
            "photocurrent_use_symmetry": {"kind": "boolean"},
            "photocurrent_spin_energy_eV": {"kind": "number", "unit": "eV"},
            "photocurrent_film_field_mV_A": {
                "kind": "number",
                "min": -200,
                "max": 200,
                "unit": "mV/Angstrom",
            },
            "photocurrent_field_range_mV_A": {
                "kind": "float_vector",
                "shape": 2,
                "ordered": True,
                "min": -200,
                "max": 200,
                "unit": "mV/Angstrom",
            },
            "photocurrent_field_step_mV_A": {"kind": "number", "min_exclusive": 0, "unit": "mV/Angstrom"},
            "photocurrent_field_level_meV": {"kind": "number", "unit": "meV"},
        },
        STEP_QGEOM: {
            "position_operator": {"kind": "select", "options": ("auto", "full", "diagonal")},
            "occupied_bands": {"kind": "integer", "min": 1},
            "mu_range_meV": {"kind": "float_vector", "shape": 2, "ordered": True, "unit": "meV"},
            "mu_step_meV": {"kind": "number", "min_exclusive": 0, "unit": "meV"},
            "temperatures_K": {"kind": "float_vector", "shape": 3, "ordered": True, "min": 0.5, "unit": "K"},
            "qgeom_tolerance": {"kind": "number", "min_exclusive": 0},
            "qgeom_base_mesh": {"kind": "integer", "min": 16, "max": 512},
            "qgeom_max_points": {"kind": "integer", "min": 10000, "max": 5000000},
            "qgeom_gap_ratio": {"kind": "number", "min_exclusive": 0},
            "insulator_min_gap_meV": {"kind": "number", "min": 0, "unit": "meV"},
            "degeneracy_tol_meV": {"kind": "number", "min_exclusive": 0, "unit": "meV"},
            "qgeom_band_window": {"kind": "integer", "min": 1},
            "kpath_points": {"kind": "integer", "min": 2},
        },
    }
)


@dataclass(frozen=True)
class WannierStepParameters:
    """Resolved settings of one QUEER Wannier step.

    ``values`` holds every driver default overlaid with the validated non-null
    settings of the file, including the submitter context; ``step`` is the QUEER
    step and ``counterpart`` the Generator PythTB step it reproduces.
    """

    step: str
    counterpart: str | None
    values: Mapping[str, Any]

    def get(self, key: str, default: Any = None) -> Any:
        """The setting, or ``default`` when it is None."""
        value = self.values.get(key)
        return default if value is None else value

    def driver_value(self, key: str, default: Any) -> Any:
        """The setting as the driver reads ``params.get(key) or default``: zero and empty fall back too."""
        return self.values.get(key) or default

    def __getitem__(self, key: str) -> Any:
        return self.values[key]


def canonical_step(name: Any) -> str:
    """The QUEER step for a QUEER or PythTB step name; ``queer_bad_params`` for any other."""
    token = str(name or "").strip().upper()
    step = ALIASES.get(token, token)
    if step not in ALL_STEPS:
        allowed = ", ".join(ALL_STEPS)
        raise RunnerError(
            ERR_BAD_PARAMS, f"unknown step_type {name!r}: this build runs {allowed} (or their PYTHTB_ names)"
        )
    return step


def step_keys(step: str) -> tuple[str, ...]:
    """The parameter keys a step accepts: shared, its own, its API-only keys, the submitter context and
    QUEER's own run controls."""
    resolved = canonical_step(step)
    return (
        SHARED_PARAM_KEYS
        + STEP_PARAM_KEYS[resolved]
        + API_PARAM_KEYS.get(resolved, ())
        + CONTEXT_PARAM_KEYS
        + QUEER_PARAM_KEYS.get(resolved, ())
    )


def _number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("a boolean is not a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("not a finite number")
    return number


def _coerce(field: Mapping[str, Any], value: Any) -> Any:
    """``value`` as its catalog field's kind, within its bounds; ValueError says why not."""
    kind = field.get("kind")
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        token = str(value).strip().lower()
        if token in ("true", "1", "yes", "on"):
            return True
        if token in ("false", "0", "no", "off"):
            return False
        raise ValueError("expected true or false")
    if kind == "select":
        token = str(value).strip().lower()
        for option in field.get("options") or ():
            if option is not None and str(option).lower() == token:
                return option
        allowed = [str(option) for option in field.get("options") or () if option is not None]
        raise ValueError(f"expected one of {', '.join(allowed)}")
    if kind == "float_vector":
        shape = int(field.get("shape") or 2)
        parts = value.replace(",", " ").split() if isinstance(value, str) else value
        if not isinstance(parts, (list, tuple)) or len(parts) != shape:
            raise ValueError(f"expected {shape} numbers")
        vector = [_number(part) for part in parts]
        if field.get("ordered") and any(b <= a for a, b in zip(vector, vector[1:])):
            raise ValueError("expected increasing numbers")
        if "min" in field and any(x < field["min"] for x in vector):
            raise ValueError(f"expected every value at least {field['min']}")
        if "max" in field and any(x > field["max"] for x in vector):
            raise ValueError(f"expected every value at most {field['max']}")
        return vector
    number = _number(value)
    if kind == "integer":
        if number != int(number):
            raise ValueError("expected a whole number")
        number = int(number)
    if "min" in field and number < field["min"]:
        raise ValueError(f"expected at least {field['min']}")
    if "min_exclusive" in field and number <= field["min_exclusive"]:
        raise ValueError(f"expected more than {field['min_exclusive']}")
    if "max" in field and number > field["max"]:
        raise ValueError(f"expected at most {field['max']}")
    return number


def _axis(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in (0, 1, 2):
        raise ValueError("expected a lattice axis 0, 1 or 2")
    return int(value)


def _plane(entry: Any) -> dict[str, Any]:
    if isinstance(entry, Mapping):
        unknown = set(entry) - {"fixed_axis", "value"}
        if unknown:
            raise ValueError(f"unknown plane keys {sorted(unknown)}")
        axis, value = entry.get("fixed_axis", 2), entry.get("value", 0.0)
    elif isinstance(entry, (list, tuple)) and len(entry) == 2:
        axis, value = entry
    else:
        raise ValueError("expected {fixed_axis, value} or [fixed_axis, value]")
    return {"fixed_axis": _axis(axis), "value": _number(value)}


def _segments(kpath: Any) -> Any:
    if not isinstance(kpath, Mapping):
        raise ValueError("expected an object with 'segments'")
    segments = kpath.get("segments")
    if segments is None:
        return dict(kpath)
    if not isinstance(segments, (list, tuple)):
        raise ValueError("segments must be a list")
    checked = []
    for row in segments:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError("each segment is [label, k_start, label, k_end]")
        start, end = row[1], row[3]
        for point in (start, end):
            if not isinstance(point, (list, tuple)) or len(point) != 3:
                raise ValueError("segment k-points need three fractional coordinates")
        checked.append([str(row[0]), [_number(x) for x in start], str(row[2]), [_number(x) for x in end]])
    return {**dict(kpath), "segments": checked}


def _special(key: str, value: Any) -> Any:
    """API-only and context values: shapes the runners rely on."""
    if key in ("fermi_source", "source_wannier_job_id", "reference_band_job_id"):
        if not isinstance(value, str):
            raise ValueError("expected a string")
        return value
    if key in ("ws_hint", "spinors"):
        return _coerce({"kind": "boolean"}, value)
    if key in ("wannier_omega_I_A2", "time_budget_s", "nelect"):
        return _number(value)
    if key == "lz_window_invA":
        number = _number(value)
        if number <= 0:
            raise ValueError("expected a positive window")
        return number
    if key == "lz_origin_frac":
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError("expected three fractional coordinates")
        return [_number(x) for x in value]
    if key == "structure":
        if not isinstance(value, Mapping):
            raise ValueError("expected an object with species and Cartesian positions")
        return dict(value)
    if key == "kpath":
        return _segments(value)
    if key == "display_labels":
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
            raise ValueError("expected a list of labels")
        return list(value)
    if key == "periodic_dirs":
        if not isinstance(value, (list, tuple)):
            raise ValueError("expected a list of lattice axes")
        if not value:
            # The driver reads an empty list as unset: periodicity from the table.
            return None
        axes = sorted({_axis(axis) for axis in value})
        if len(axes) != len(value):
            raise ValueError("axes must be distinct")
        return axes
    if key == "chunk_size":
        return _coerce({"kind": "integer", "min": 1}, value)
    if key == "planes":
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError("expected a nonempty list of planes")
        return [_plane(entry) for entry in value]
    if key == "berry_plane":
        if not isinstance(value, Mapping):
            raise ValueError("expected {fixed_axis, value}")
        return _plane(value)
    if key in ("occupation_mesh", "path_log_points"):
        return _coerce({"kind": "integer", "min": 0}, value)
    if key == "qgeom_replay_vertices":
        return _coerce({"kind": "integer", "min": 1}, value)
    if key in ("edge_resolution_meV", "qgeom_gap_floor_meV"):
        return _coerce({"kind": "number", "min": 0}, value)
    if key in ("path_mu_meV", "dft_field_eV_A"):
        return _number(value)
    if key == "qgeom_time_stop":
        return _coerce({"kind": "boolean"}, value)
    if key == "path_kpoints_frac":
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError("expected a nonempty list of fractional k-points")
        points = []
        for point in value:
            if not isinstance(point, (list, tuple)) or len(point) != 3:
                raise ValueError("each k-point needs three fractional coordinates")
            points.append([_number(x) for x in point])
        return points
    raise ValueError("unsupported parameter")


def translate_pythtb(params: Mapping[str, Any], step: str | None = None) -> WannierStepParameters:
    """Resolve a Generator PythTB parameter file for the QUEER counterpart step.

    ``step`` (a QUEER or PythTB step name) and the file's ``step_type`` must name
    the same step when both are given. The result holds every driver default
    overlaid with the file's validated non-null values. Raises
    :class:`~queer.compat.generator.results.RunnerError` with code
    ``queer_bad_params`` naming every unknown key and every value outside the
    Generator catalog's kind and bounds; parity references and other bookkeeping
    are not runner parameters.
    """
    if not isinstance(params, Mapping):
        raise RunnerError(ERR_BAD_PARAMS, "the parameter file must hold a JSON object")
    declared = params.get("step_type")
    if step is None and declared is None:
        raise RunnerError(ERR_BAD_PARAMS, "no step: pass --step or set step_type in the parameter file")
    resolved = canonical_step(step if step is not None else declared)
    if step is not None and declared is not None and canonical_step(declared) != resolved:
        raise RunnerError(
            ERR_BAD_PARAMS,
            f"step_type {declared!r} in the parameter file differs from the requested {step!r}",
        )
    allowed = set(step_keys(resolved)) | {"step_type"}
    unknown = sorted(str(key) for key in params if key not in allowed)
    problems: list[str] = []
    if unknown:
        problems.append(f"unknown parameters for {resolved}: {', '.join(unknown)}")
    fields = {**MODEL_FIELDS, **STEP_FIELDS[resolved]}
    values: dict[str, Any] = {
        key: (list(value) if isinstance(value, tuple) else value) for key, value in DEFAULT_PARAMS.items()
    }
    for key, value in params.items():
        if key not in allowed or key == "step_type" or value is None:
            continue
        try:
            coerced = _coerce(fields[key], value) if key in fields else _special(key, value)
        except (TypeError, ValueError, OverflowError) as error:
            problems.append(f"{key} = {value!r}: {error}")
            continue
        if coerced is not None:
            values[key] = coerced
    if problems:
        raise RunnerError(ERR_BAD_PARAMS, "Invalid QUEER parameters: " + "; ".join(problems))
    values["step_type"] = resolved
    return WannierStepParameters(resolved, COUNTERPARTS.get(resolved), MappingProxyType(values))
