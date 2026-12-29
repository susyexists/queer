"""QUEER Wannier step parameters keep the Generator PythTB driver's defaults, keys and refusals."""

from types import MappingProxyType

import pytest

from queer.compat.generator.pythtb_params import (
    ALL_STEPS,
    API_PARAM_KEYS,
    CONTEXT_PARAM_KEYS,
    COUNTERPARTS,
    DEFAULT_PARAMS,
    QUEER_PARAM_KEYS,
    SHARED_PARAM_KEYS,
    STEP_PARAM_KEYS,
    STEP_TYPES,
    canonical_step,
    step_keys,
    translate_pythtb,
)
from queer.compat.generator.results import ERR_BAD_PARAMS, RunnerError

# The settings of a Generator PYTHTB_BANDS parameter file (job-e228d1af), structure shortened.
GENERATOR_BANDS = {
    "chunk_size": None,
    "dos_mesh": None,
    "dos_sigma_eV": 0.03,
    "dos_step_eV": 0.005,
    "energy_window_eV": [-3.0, 3.0],
    "fermi_energy": 4.70845361,
    "fermi_source": "reference_band",
    "fermi_surface": True,
    "fermi_surface_mesh": None,
    "fermi_tolerance_eV": 0.02,
    "kpath_points": 400,
    "max_distance": None,
    "min_hopping_norm": None,
    "pdos": True,
    "periodic_dirs": None,
    "reference_band_job_id": "job-9a4971ae",
    "source_wannier_job_id": "job-48ec1fe7",
    "spinors": True,
    "step_type": "PYTHTB_BANDS",
    "structure": {"cart": [[2.1545, 1.243901, 13.5595]], "species": ["Mn"]},
    "validation_fail_meV": 100.0,
    "validation_warn_meV": 5.0,
    "workers": None,
    "ws_correction": "auto",
    "ws_hint": True,
}


def bad_params(params, step=None):
    with pytest.raises(RunnerError) as caught:
        translate_pythtb(params, step)
    assert caught.value.code == ERR_BAD_PARAMS
    return str(caught.value)


def test_defaults_and_key_sets_are_the_drivers(generator_core):
    core = generator_core
    queer_only = {key for keys in QUEER_PARAM_KEYS.values() for key in keys}
    queer_only |= set(API_PARAM_KEYS["QUEER_LZ_HALL"]) | set(API_PARAM_KEYS["QUEER_WANNIER_PHOTOCURRENT"])
    for key, value in DEFAULT_PARAMS.items():
        if key in queer_only:
            continue
        assert (list(value) if isinstance(value, tuple) else value) == core.DEFAULT_PARAMS[key], key
    assert DEFAULT_PARAMS["qgeom_time_stop"] is True and DEFAULT_PARAMS["qgeom_replay_vertices"] is None
    assert SHARED_PARAM_KEYS == core.SHARED_PARAM_KEYS
    assert CONTEXT_PARAM_KEYS == core.CONTEXT_PARAM_KEYS
    for step, counterpart in COUNTERPARTS.items():
        assert STEP_PARAM_KEYS[step] == core.STEP_PARAM_KEYS[counterpart]
        assert step_keys(step) == (
            core.SHARED_PARAM_KEYS
            + core.STEP_PARAM_KEYS[counterpart]
            + API_PARAM_KEYS.get(step, ())
            + CONTEXT_PARAM_KEYS
            + QUEER_PARAM_KEYS.get(step, ())
        )
    # Every driver default is QUEER's; QUEER adds only its own replay controls and
    # the keys of its own steps.
    assert set(DEFAULT_PARAMS) == set(core.DEFAULT_PARAMS) | queer_only
    assert set(API_PARAM_KEYS["QUEER_QGEOM"]) == set(core.DEFAULT_PARAMS) - {
        key
        for keys in (core.SHARED_PARAM_KEYS, core.CONTEXT_PARAM_KEYS, *core.STEP_PARAM_KEYS.values())
        for key in keys
    }
    assert set(COUNTERPARTS.values()) == set(core.STEP_TYPES)


def test_a_generator_bands_file_resolves_with_the_driver_defaults():
    resolved = translate_pythtb(GENERATOR_BANDS)
    assert (resolved.step, resolved.counterpart) == ("QUEER_BANDS", "PYTHTB_BANDS")
    assert isinstance(resolved.values, MappingProxyType)
    assert resolved["step_type"] == "QUEER_BANDS"
    assert resolved["fermi_energy"] == 4.70845361 and resolved["spinors"] is True
    assert resolved["ws_hint"] is True and resolved["ws_correction"] == "auto"
    assert resolved["structure"] == GENERATOR_BANDS["structure"]
    # A null keeps the driver default, here "automatic".
    assert resolved["dos_mesh"] is None and resolved["workers"] is None and resolved["periodic_dirs"] is None
    # Keys of other steps keep their defaults without being accepted from the file.
    assert resolved["loop_points"] == 81 and resolved["slab_kpoints"] == 200
    assert resolved["energy_window_eV"] == [-3.0, 3.0]
    assert resolved.get("kpath", {"segments": []}) == {"segments": []}


@pytest.mark.parametrize(
    ("name", "step"),
    [
        ("PYTHTB_BANDS", "QUEER_BANDS"),
        ("pythtb_topology", "QUEER_TOPOLOGY"),
        (" Queer_Berry ", "QUEER_BERRY"),
        ("QUEER_SLAB", "QUEER_SLAB"),
    ],
)
def test_step_names_and_their_pythtb_aliases(name, step):
    assert canonical_step(name) == step
    assert translate_pythtb({"step_type": name}).step == step
    assert translate_pythtb({}, name).step == step
    assert step in STEP_TYPES


@pytest.mark.parametrize("name", ["PYTHTB_WANNIER", "QUEER_OPTICS", "WANNIER", "", None])
def test_other_steps_are_refused(name):
    with pytest.raises(RunnerError) as caught:
        canonical_step(name)
    assert caught.value.code == ERR_BAD_PARAMS
    message = bad_params({"step_type": name}) if name is not None else bad_params({})
    assert "step" in message


def test_a_requested_step_must_agree_with_the_file():
    assert "differs from the requested" in bad_params({"step_type": "PYTHTB_BANDS"}, "QUEER_SLAB")
    assert translate_pythtb({"step_type": "PYTHTB_SLAB"}, "queer_slab").step == "QUEER_SLAB"


def test_unknown_and_foreign_keys_are_refused_together():
    params = {
        "step_type": "PYTHTB_SLAB",
        "spin_mode": "noncollinear",
        "qgeom_tolerance": 1e-3,
        "kpath_points": 400,
        "validation_warn_meV": 5.0,
    }
    message = bad_params(params)
    assert "unknown parameters for QUEER_SLAB: kpath_points, qgeom_tolerance, spin_mode" in message
    assert "validation_warn_meV" not in message


def test_values_outside_the_catalog_kinds_and_bounds_are_named():
    params = {
        "step_type": "PYTHTB_BANDS",
        "kpath_points": 1,
        "ws_correction": "maybe",
        "energy_window_eV": [1.0, -1.0],
        "workers": 0,
        "pdos": "perhaps",
        "periodic_dirs": [0, 0],
        "max_distance": 0.0,
        "fermi_energy": float("nan"),
        "dos_mesh": 2.5,
        "chunk_size": True,
    }
    message = bad_params(params)
    for key in params:
        if key != "step_type":
            assert f"{key} = " in message, key


def test_catalog_values_are_coerced_to_their_kinds():
    resolved = translate_pythtb(
        {
            "step_type": "PYTHTB_BERRY",
            "fermi_energy": "4.25",
            "berry_mesh": 120.0,
            "quantum_metric": "false",
            "occupation": "Bands",
            "energy_window_eV": "-1, 2",
            "ws_correction": "FILE",
            "periodic_dirs": [1, 0],
            "berry_plane": {"fixed_axis": 2, "value": 0.5},
            "occupied_bands": 4,
            "chunk_size": 16,
        }
    )
    assert resolved["fermi_energy"] == 4.25 and resolved["berry_mesh"] == 120
    assert isinstance(resolved["berry_mesh"], int)
    assert resolved["quantum_metric"] is False and resolved["occupation"] == "bands"
    assert resolved["energy_window_eV"] == [-1.0, 2.0] and resolved["ws_correction"] == "file"
    assert resolved["periodic_dirs"] == [0, 1]
    assert resolved["berry_plane"] == {"fixed_axis": 2, "value": 0.5}
    assert resolved["occupied_bands"] == 4 and resolved["chunk_size"] == 16
    slab = translate_pythtb({"step_type": "PYTHTB_SLAB", "slab_axis": "1"})
    assert slab["slab_axis"] == 1


def test_an_empty_periodic_list_means_automatic_like_the_driver():
    assert translate_pythtb({"step_type": "PYTHTB_BANDS", "periodic_dirs": []})["periodic_dirs"] is None


def test_driver_value_falls_back_on_zero_like_the_driver():
    resolved = translate_pythtb(
        {"step_type": "PYTHTB_TOPOLOGY", "kramers_tol_meV": 0, "max_refinements": 0, "fermi_tolerance_eV": 0}
    )
    assert resolved.get("kramers_tol_meV", 1.0) == 0
    assert resolved.driver_value("kramers_tol_meV", 1.0) == 1.0
    assert resolved.driver_value("max_refinements", 0) == 0
    assert resolved.driver_value("fermi_tolerance_eV", 0.02) == 0.02


def test_planes_and_paths_keep_the_shapes_the_steps_read():
    resolved = translate_pythtb(
        {
            "step_type": "PYTHTB_TOPOLOGY",
            "planes": [{"fixed_axis": 2, "value": 0.5}, [0, 0]],
            "kpath": {"segments": [["G", [0, 0, 0], "M", [0.5, 0, 0]]], "source": "seekpath"},
        }
    )
    assert resolved["planes"] == [{"fixed_axis": 2, "value": 0.5}, {"fixed_axis": 0, "value": 0.0}]
    assert resolved["kpath"] == {
        "segments": [["G", [0.0, 0.0, 0.0], "M", [0.5, 0.0, 0.0]]],
        "source": "seekpath",
    }
    message = bad_params({"step_type": "PYTHTB_TOPOLOGY", "planes": [{"fixed_axis": 3}], "kpath": [1]})
    assert "planes = " in message and "kpath = " in message


def test_every_step_can_place_the_images_by_the_atoms():
    assert DEFAULT_PARAMS["ws_correction"] == "auto"
    for step in ALL_STEPS:
        assert translate_pythtb({"step_type": step, "ws_correction": " Atoms "})["ws_correction"] == "atoms"
    message = bad_params({"step_type": "QUEER_LZ_HALL", "ws_correction": "sites"})
    assert "ws_correction = 'sites': expected one of auto, recompute, atoms, off, file" in message


def test_the_landau_zener_readout_switch_and_presets():
    step = {"step_type": "QUEER_LZ_HALL"}
    assert DEFAULT_PARAMS["hall_metric_dipole"] is False
    assert "hall_metric_dipole" in QUEER_PARAM_KEYS["QUEER_LZ_HALL"]
    assert "hall_metric_dipole" in step_keys("QUEER_LZ_HALL")
    assert translate_pythtb(step)["hall_metric_dipole"] is False
    # A null keeps the default.
    assert translate_pythtb({**step, "hall_metric_dipole": None})["hall_metric_dipole"] is False
    for given, expected in (
        (True, True),
        ("true", True),
        (1, True),
        (False, False),
        ("off", False),
        (0, False),
    ):
        assert translate_pythtb({**step, "hall_metric_dipole": given})["hall_metric_dipole"] is expected, (
            given
        )
    for preset in ("paper", "paper_figures", "physical", "physical_eq8"):
        assert translate_pythtb({**step, "hall_preset": preset})["hall_preset"] == preset
    assert translate_pythtb({**step, "hall_preset": " Physical_EQ8 "})["hall_preset"] == "physical_eq8"
    message = bad_params({**step, "hall_preset": "fig4d", "hall_metric_dipole": "perhaps"})
    assert "hall_preset = 'fig4d': expected one of paper, paper_figures, physical, physical_eq8" in message
    assert "hall_metric_dipole = 'perhaps': expected true or false" in message
    # The switch is this step's alone.
    foreign = bad_params({"step_type": "QUEER_BERRY", "hall_metric_dipole": True})
    assert "unknown parameters for QUEER_BERRY: hall_metric_dipole" in foreign


def test_a_parameter_file_must_be_an_object():
    with pytest.raises(RunnerError) as caught:
        translate_pythtb(["PYTHTB_BANDS"])  # type: ignore[arg-type]
    assert caught.value.code == ERR_BAD_PARAMS
