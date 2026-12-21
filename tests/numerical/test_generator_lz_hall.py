"""QUEER_LZ_HALL: the Landau-Zener Hall response of a Generator Wannier model.

Analytic layers pin what the step decides from the model alone: the valleys
(Gamma for QWZ near its transition, one honeycomb valley for Haldane), the local
critical field against Eq. 8 of a massive Dirac cone, the drive range, the spin
multiplicity, a valley the zone grid misses, the window that follows the relaxation
length, the zero response of a drive at which nothing tunnels, and its refusals (a 3D
model, no isolated set, a drive too strong for separate local crossings, a spent time
budget). Three more runs of the same
layer pin the readouts stored per band, the metric-dipole readout of a two-band
model (its interband remainder vanishes, and along a mirror line it cancels), the
conventions record, the valley flags and the ``physical_eq8`` preset.
"""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from tight_binding_models import haldane, kane_mele, qwz
from wannier90_files import Wannier90Job
from wannier90_tb import write_tb

from queer.capabilities import CapabilityError
from queer.compat.generator.lz_hall import (
    READOUT_ARRAYS,
    TAIL_WEIGHT,
    _merged,
    _options,
    conventions_record,
    crossing_fields,
    induced_summary,
    relax_windows,
    surviving_shares,
    valley_flags,
    valley_readouts,
    window_cap,
)
from queer.compat.generator.pythtb_params import translate_pythtb
from queer.compat.generator.results import EXIT_FAILED, EXIT_OK, RESULTS_FILENAME
from queer.compat.generator.runner import capabilities, run
from queer.compat.generator.wannier_steps import WannierStepContext
from queer.finite_field import FourBandModel, FourBandParams
from queer.finite_field.api import PreparedHallResponse
from queer.finite_field.config import PHYSICAL, preset
from queer.finite_field.geometry.provider import ModelGeometry
from queer.finite_field.lz.crossings import Crossing, LineCrossings, find_crossings
from queer.finite_field.units import EV_PER_A_TO_V_PER_M, kappa

FAST = {
    "step_type": "QUEER_LZ_HALL",
    "fermi_energy": 0.0,
    "workers": 1,
    "ws_correction": "off",
    "lz_scan_mesh": 32,
    "hall_field_points": 5,
    "hall_harmonics_max": 5,
}


def layer(mass):
    """QWZ near its Gamma transition: a massive Dirac cone of mass ``mass`` + 2, v = 1 eV A."""
    return qwz(mass, centres=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]]))


def run_step(directory, model, win=None, **settings):
    Wannier90Job(
        model.translations, model.hopping_matrices, model.lattice, model.centres, win=win or {}
    ).write(directory)
    params = {**FAST, **settings}
    path = directory / "pythtb_params.json"
    path.write_text(json.dumps(params))
    code = run(None, path, directory, log=lambda line: None)
    return code, json.loads((directory / RESULTS_FILENAME).read_text())


def test_the_step_is_offered():
    assert "QUEER_LZ_HALL" in capabilities()["steps"]


def test_a_dirac_cone_at_gamma_is_one_valley_with_the_eq8_field(tmp_path):
    code, document = run_step(tmp_path, layer(-1.8))
    assert code == EXIT_OK and document["status"] == "ok"
    block = document["lz_hall"]
    assert block["applicable"] is True and block["band_pair"] == [1, 2] and block["n_valleys"] == 1
    # Eq. 8 at the cone's tip: pi M / (4 sqrt(v^2 / 4 M^2)) = pi M^2 / v.
    assert block["Ec_min_V_m"] == pytest.approx(math.pi * 0.2**2 * EV_PER_A_TO_V_PER_M, rel=1e-6)
    # Twice the smallest E_c, unless the coarse test scan's margin makes the window too wide.
    assert block["field_max_source"] in ("twice_min_Ec", "locality")
    assert block["field_max_V_m"] <= 2 * block["Ec_min_V_m"] * (1 + 1e-12)
    assert block["spin_degeneracy"] == 2  # spin-unpolarized: each band twice
    data = json.loads((tmp_path / "Out" / "lz_hall.json").read_text())
    (valley,) = data["valleys"]
    assert np.allclose(valley["origin_frac"], 0.0, atol=1e-9)
    assert valley["window_invA"] <= window_cap(2 * np.pi * np.linalg.inv(np.diag([1.0, 1.0, 10.0])).T, (0, 1))
    assert valley["n_lines"] > 10 and all(np.isfinite(valley["current_A_per_m"]))
    # The response is odd in the field.
    assert np.allclose(data["current_minus_field_A_per_m"], -np.asarray(data["current_A_per_m"]), atol=1e-12)
    along = valley["along_field"]
    centre = len(along["s_invA"]) // 2
    assert along["gap_eV"][centre] == pytest.approx(0.4, abs=1e-9)
    assert {path for path, *_ in [(o["path"],) for o in document["outputs"]]} >= {
        "Out/lz_hall.json",
        "Out/lz_scan.json",
    }


def test_a_spinor_model_counts_each_band_once(tmp_path):
    unpolarized = run_step(tmp_path / "a", layer(-1.8))[1]
    spinor = run_step(tmp_path / "b", layer(-1.8), win={"spinors": ".true."})[1]
    assert spinor["lz_hall"]["spin_degeneracy"] == 1
    a = json.loads((tmp_path / "a" / "Out" / "lz_hall.json").read_text())["current_A_per_m"]
    b = json.loads((tmp_path / "b" / "Out" / "lz_hall.json").read_text())["current_A_per_m"]
    assert np.allclose(np.asarray(a), 2 * np.asarray(b), rtol=1e-9, atol=1e-15)
    assert unpolarized["lz_hall"]["Ec_min_V_m"] == spinor["lz_hall"]["Ec_min_V_m"]


def test_a_wide_gap_honeycomb_runs_at_the_drive_its_valleys_stay_local(tmp_path):
    code, document = run_step(tmp_path, haldane(staggered=1.2))
    assert code == EXIT_OK
    block = document["lz_hall"]
    assert block["field_max_source"] == "locality" and block["field_max_V_m"] < 2 * block["Ec_min_V_m"]
    data = json.loads((tmp_path / "Out" / "lz_hall.json").read_text())
    lattice = np.array([[1.0, 0, 0], [0.5, np.sqrt(3) / 2, 0], [0, 0, 10.0]])
    cap = window_cap(2 * np.pi * np.linalg.inv(lattice).T, (0, 1))
    for valley in data["valleys"]:
        assert valley["window_invA"] <= cap
        # Each valley sits at a corner of the zone (K or K').
        corner = np.mod(np.asarray(valley["origin_frac"][:2]) * 3, 1.0)
        assert np.min(np.abs(np.stack([corner, 1 - corner])), axis=0).max() < 0.25


def test_two_valleys_add_up_in_every_stored_readout(tmp_path):
    # Without the second-neighbour hop the layer has time reversal: K and K' have equal gaps and
    # opposite curvatures, and the odd part of the Hall current cancels between them.
    code, document = run_step(tmp_path, haldane(staggered=1.2, t2=0.0))
    assert code == EXIT_OK, document.get("error")
    data, readouts = stored(tmp_path, "lz_hall.json"), stored(tmp_path, "lz_hall_readouts.json")
    assert document["lz_hall"]["n_valleys"] == len(data["valleys"]) == 2
    berry = readouts["readouts"]["berry"]
    for key in READOUT_ARRAYS:
        assert berry["c"][key] == data[key], key
    parts = [np.asarray(valley["current_A_per_m"]) for valley in data["valleys"]]
    size = min(float(np.max(np.abs(part))) for part in parts)
    assert size > 0
    assert np.allclose(sum(parts), data["current_A_per_m"], rtol=0, atol=1e-12 * size)
    odd = 0.5 * np.max(np.abs(np.subtract(data["current_A_per_m"], data["current_minus_field_A_per_m"])))
    share = readouts["surviving_share"]["berry"]["c"]
    print(f"odd part {odd / size:.3e} of one valley, {share:.3e} of the uncancelled size left")
    assert odd < 1e-2 * size, f"the valleys leave an odd part of {odd / size:.3e} of one of them"
    assert 0 <= share < 1


def stage_tb(directory, exact):
    """A ``_tb.dat`` of ``exact`` in ``directory``."""
    directory.mkdir()
    ones, r = [1] * len(exact.translations), np.zeros((*np.shape(exact.hopping_matrices), 3))
    H = np.asarray(exact.hopping_matrices, complex)
    write_tb(directory / "wannier90_tb.dat", exact.lattice, exact.translations, ones, H, r)
    return directory


def test_the_hops_keep_the_digits_of_a_tb_file_of_the_same_run(tmp_path):
    # The mass differs in the seventh decimal, which a six-decimal _hr.dat drops.
    listed, exact = layer(-1.8), layer(-1.8 + 4e-7)
    code, document = run_step(stage_tb(tmp_path / "tb", exact), listed)
    assert code == EXIT_OK and document["model"]["hopping_file"] == "wannier90_tb.dat"
    assert document["provenance"]["inputs"]["wannier90_tb.dat"]["sha256"]
    field = document["lz_hall"]["Ec_min_V_m"]
    assert field == pytest.approx(run_step(tmp_path / "exact", exact)[1]["lz_hall"]["Ec_min_V_m"], rel=1e-7)
    assert field != pytest.approx(run_step(tmp_path / "hr", listed)[1]["lz_hall"]["Ec_min_V_m"], rel=1e-6)


def test_a_tb_file_of_another_run_is_left_aside(tmp_path):
    listed = layer(-1.8)
    code, document = run_step(stage_tb(tmp_path / "other", layer(-1.7)), listed)
    assert code == EXIT_OK and "tb_dat_not_used" in document["warning_codes"]
    assert "hopping_file" not in document["model"]
    assert "wannier90_tb.dat" not in document["provenance"]["inputs"]
    reference = run_step(tmp_path / "hr", listed)[1]
    assert document["lz_hall"]["Ec_min_V_m"] == reference["lz_hall"]["Ec_min_V_m"]


def test_a_step_with_a_pythtb_counterpart_keeps_the_hr_file(tmp_path):
    directory, listed = stage_tb(tmp_path / "bands", layer(-1.8 + 4e-7)), layer(-1.8)
    Wannier90Job(listed.translations, listed.hopping_matrices, listed.lattice, listed.centres).write(
        directory
    )
    settings = {"step_type": "QUEER_BANDS", "fermi_energy": 0.0, "ws_correction": "off"}
    context = WannierStepContext(translate_pythtb(settings), directory, log=lambda line: None)
    context.build_model()
    assert "hopping_file" not in context.results["model"]
    assert "wannier90_hr.dat" in context.record.inputs and "wannier90_tb.dat" not in context.record.inputs


def test_a_drive_beyond_separate_local_crossings_is_refused(tmp_path):
    code, document = run_step(tmp_path, haldane(staggered=1.2), hall_field_max_V_m=1e12)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params"
    assert document["error"]["message"].startswith("lz_hall_not_local: at 1e+12 V/m")


@pytest.mark.parametrize("metric_dipole", [False, True])
def test_a_drive_at_which_nothing_tunnels_gives_zeros(tmp_path, default_run, metric_dipole):
    code, document = run_step(
        tmp_path, layer(-1.8), hall_field_max_V_m=1e-3 * EC_LAYER, hall_metric_dipole=metric_dipole
    )
    assert code == EXIT_OK and document["status"] == "ok", document.get("error")
    block = document["lz_hall"]
    assert block["applicable"] is True and block["n_valleys"] == 0 and block["n_lines"] == 0
    assert block["Ec_min_V_m"] == pytest.approx(EC_LAYER, rel=1e-6)
    assert block["b1_at_max_A_per_m"] == 0.0
    codes = set(document["warning_codes"])
    assert "lz_no_tunnelling" in codes and not {NOT_PERTURBATIVE, CANCELS} & codes
    # The same files and shapes as a run that tunnels, all zero.
    data, readouts = stored(tmp_path, "lz_hall.json"), stored(tmp_path, "lz_hall_readouts.json")
    other = stored(default_run[0], "lz_hall.json"), stored(default_run[0], "lz_hall_readouts.json")
    assert set(data) == set(other[0]) and set(other[1]) <= set(readouts)
    assert data["valleys"] == [] and data["orders"] == other[0]["orders"]
    assert data["fields_V_m"][-1] == 1e-3 * EC_LAYER
    for key in READOUT_ARRAYS:
        assert np.shape(data[key]) == np.shape(other[0][key]) and not np.any(data[key]), key
    kinds = [readouts["readouts"]["berry"]]
    if metric_dipole:
        kinds += readouts["readouts"]["metric_dipole"].values()
    for bands in kinds:
        assert set(bands) == READOUT_BANDS
        assert all(peak(arrays) == 0.0 for arrays in bands.values())
    assert set(readouts["surviving_share"]["berry"].values()) == {0.0}


def test_a_valley_set_by_hand_reproduces_the_found_one(tmp_path):
    found = run_step(tmp_path / "auto", layer(-1.8))[1]
    window = json.loads((tmp_path / "auto" / "Out" / "lz_hall.json").read_text())["valleys"][0]["window_invA"]
    by_hand = run_step(
        tmp_path / "hand",
        layer(-1.8),
        lz_origin_frac=[0.0, 0.0, 0.0],
        lz_window_invA=window,
        hall_field_max_V_m=found["lz_hall"]["field_max_V_m"],
    )[1]
    assert by_hand["lz_hall"]["b3_at_max_A_per_m"] == pytest.approx(
        found["lz_hall"]["b3_at_max_A_per_m"], rel=1e-9
    )


def off_grid(mass, k0):
    """``layer`` with its cone moved to ``k0`` (fractional), between the scan's points."""
    model = layer(mass)
    phase = np.exp(-2j * np.pi * (np.asarray(model.translations, dtype=float) @ np.asarray(k0)))
    model.hopping_matrices = np.asarray(model.hopping_matrices) * phase[:, None, None]
    return model


def test_a_valley_between_grid_points_is_centred_on_itself(tmp_path):
    k0 = [0.4 / 32, 0.3 / 32, 0.0]
    code, document = run_step(tmp_path, off_grid(-1.95, k0))
    assert code == EXIT_OK
    (valley,) = json.loads((tmp_path / "Out" / "lz_hall.json").read_text())["valleys"]
    # A cone narrower than a grid step is still found where it is, not at a grid point.
    assert np.allclose(valley["origin_frac"], k0, atol=0.02 / 32)
    # Its lines then reach equally far to both sides of the origin.
    below, above = valley["t_max_invA"]
    assert abs(above - below) < 0.05 * max(above, below)


def test_the_window_follows_the_relaxation_length(tmp_path):
    k0 = [0.4 / 32, 0.3 / 32, 0.0]
    found = run_step(tmp_path / "auto", off_grid(-1.95, k0), relaxation_T1_ps=2e-3)[1]["lz_hall"]
    (valley,) = json.loads((tmp_path / "auto" / "Out" / "lz_hall.json").read_text())["valleys"]
    length = float(kappa(found["field_max_V_m"], 2e-15))
    assert valley["window_limit"] == "relaxation"
    assert valley["relaxation_length_invA"] == pytest.approx(length, rel=1e-12)
    assert valley["window_tail_weight"] == pytest.approx(TAIL_WEIGHT, rel=1e-9)
    assert valley["window_invA"] == pytest.approx(valley["extent_invA"] + math.log(100) * length, rel=1e-9)
    # The widest window the zone holds changes the response by about the weight left out.
    cap = window_cap(2 * np.pi * np.linalg.inv(np.diag([1.0, 1.0, 10.0])).T, (0, 1))
    widest = run_step(
        tmp_path / "wide",
        off_grid(-1.95, k0),
        relaxation_T1_ps=2e-3,
        lz_origin_frac=valley["origin_frac"],
        lz_window_invA=cap,
        hall_field_max_V_m=found["field_max_V_m"],
    )[1]["lz_hall"]
    assert found["b1_at_max_A_per_m"] == pytest.approx(widest["b1_at_max_A_per_m"], rel=TAIL_WEIGHT)
    # A slow relaxation carries the population across the zone: the window stops at the cap.
    slow = run_step(tmp_path / "slow", off_grid(-1.95, k0))[1]["lz_hall"]
    (valley,) = json.loads((tmp_path / "slow" / "Out" / "lz_hall.json").read_text())["valleys"]
    assert slow["applicable"] and valley["window_limit"] == "zone"
    assert valley["window_invA"] == pytest.approx(cap) and valley["window_tail_weight"] > TAIL_WEIGHT


def test_a_default_drive_stays_where_the_windows_hold_the_population(tmp_path):
    k0 = [0.4 / 32, 0.3 / 32, 0.0]
    note = "the Landau-Zener windows leave"
    # Twice the smallest E_c would carry the population about three windows far.
    code, document = run_step(tmp_path / "auto", off_grid(-1.95, k0), relaxation_T1_ps=0.06)
    block = document["lz_hall"]
    assert code == EXIT_OK and block["field_max_source"] == "relaxation_window"
    assert block["Ec_min_V_m"] / 13 < block["field_max_V_m"] < 2 * block["Ec_min_V_m"]
    (valley,) = json.loads((tmp_path / "auto" / "Out" / "lz_hall.json").read_text())["valleys"]
    assert valley["window_tail_weight"] <= TAIL_WEIGHT * (1 + 1e-6)
    assert not any(note in message for message in document["warnings"])
    # A drive asked for is kept, and the run says what its windows leave out.
    asked = run_step(
        tmp_path / "asked",
        off_grid(-1.95, k0),
        relaxation_T1_ps=0.06,
        hall_field_max_V_m=2 * block["Ec_min_V_m"],
    )[1]
    assert asked["lz_hall"]["field_max_source"] == "hall_field_max_V_m"
    assert any(note in message for message in asked["warnings"])
    # No drive that tunnels at all fits the windows: the default stays, with the warning.
    slow = run_step(tmp_path / "slow", off_grid(-1.95, k0))[1]
    assert slow["lz_hall"]["field_max_source"] in ("twice_min_Ec", "locality")
    assert any(note in message for message in slow["warnings"])


def test_a_window_stops_before_the_next_valley_on_its_lines():
    reciprocal = 2 * np.pi * np.eye(3)
    e, t = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])

    def valley(x, y):
        return {"origin_frac": np.array([x, y, 0.0]), "extent_invA": 0.05, "window_invA": 0.1}

    cap = window_cap(reciprocal, (0, 1))
    # Along the field: each window ends at the other valley's edge.
    ahead = relax_windows([valley(0, 0), valley(0.25, 0)], reciprocal, (0, 1), e, t, 10.0, cap)
    assert [v["window_limit"] for v in ahead] == ["next_valley"] * 2
    assert ahead[0]["window_invA"] == pytest.approx(0.25 * 2 * np.pi - 0.05)
    # Beside it: their lines never meet, so the relaxation length alone decides.
    beside = relax_windows([valley(0, 0), valley(0, 0.25)], reciprocal, (0, 1), e, t, 0.1, cap)
    assert [v["window_limit"] for v in beside] == ["relaxation"] * 2
    assert beside[0]["window_invA"] == pytest.approx(0.05 + math.log(100) * 0.1)
    # No relaxation at all: the cap, with all the weight still outside.
    (free,) = relax_windows([valley(0, 0)], reciprocal, (0, 1), e, t, math.inf, cap)
    assert free["window_invA"] == pytest.approx(cap) and free["window_tail_weight"] == 1.0
    # A window never shrinks below the valley's own.
    (short,) = relax_windows([valley(0, 0)], reciprocal, (0, 1), e, t, 1e-6, cap)
    assert short["window_invA"] == pytest.approx(0.1)


def test_a_three_dimensional_model_is_refused(tmp_path):
    code, document = run_step(tmp_path, kane_mele(1.0, interlayer=0.2))
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params"
    assert "must be 2D" in document["error"]["message"]


def test_a_metal_has_no_response(tmp_path):
    code, document = run_step(tmp_path, layer(-1.8), fermi_energy=1.0)
    assert code == EXIT_OK
    assert document["lz_hall"]["applicable"] is False
    assert not (tmp_path / "Out" / "lz_hall.json").exists()


def test_a_spent_time_budget_keeps_the_lines_for_a_rerun(tmp_path):
    code, document = run_step(tmp_path, layer(-1.8), time_budget_s=1e-9)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_time_budget"
    assert (tmp_path / ".lz_hall_cache").is_dir()


@pytest.mark.parametrize(
    ("given", "seconds"), [(0, math.inf), (0.0, math.inf), (3.0, 3e-12), (None, math.inf)]
)
def test_a_zero_dephasing_time_is_an_infinite_t2(given, seconds):
    # The wizard's T2 = 0 (the published figures' setting) must not fall back to 2 ps.
    values = {"step_type": "QUEER_LZ_HALL", "relaxation_T1_ps": 2.0}
    if given is not None:
        values["relaxation_T2_ps"] = given
    overrides = _options(translate_pythtb(values), "paper_figures", 35000.0)["overrides"]
    assert overrides["relaxation.T2"] == pytest.approx(seconds, rel=1e-12)
    assert overrides["relaxation.T1"] == pytest.approx(2e-12, rel=1e-12)


# ------------------------------------------------------------------ readouts per band

# Eq. 8 at the tip of ``layer(-1.8)``'s cone, pi M^2 / v (V/m).
EC_LAYER = math.pi * 0.2**2 * EV_PER_A_TO_V_PER_M
READOUT_BANDS = {"c", "v", "c_minus_v"}
NOT_PERTURBATIVE = "lz_metric_dipole_not_perturbative"
CANCELS = "lz_metric_dipole_cancels"
# The run's metric-dipole numbers, in the readouts file and, prefixed, in the result block.
RECORDED = ("validity", "other_band_validity", "fd_change", "other_band_share")
CONVENTION_KEYS = {
    "current",
    "harmonics",
    "Ec",
    "charge_sign",
    "prefactor",
    "figure_scale",
    "spin_degeneracy",
    "kubo_factor",
    "berry_band",
    "metric",
    "ec_method",
    "drift",
    "transverse_axis",
    "berry_curvature",
    "dc",
    "electron_relation",
    "readouts",
}


def stored(directory, name):
    return json.loads((directory / "Out" / name).read_text())


def peak(readout):
    """Largest magnitude over a readout's four arrays."""
    return max(float(np.max(np.abs(readout[key]))) for key in READOUT_ARRAYS)


def apart(first, second):
    """Largest difference between two readouts over their four arrays."""
    return max(
        float(np.max(np.abs(np.asarray(first[key]) - np.asarray(second[key])))) for key in READOUT_ARRAYS
    )


def combined(first, second, sign):
    return {key: np.asarray(first[key]) + sign * np.asarray(second[key]) for key in READOUT_ARRAYS}


@pytest.fixture(scope="module")
def default_run(tmp_path_factory):
    directory = tmp_path_factory.mktemp("lz_default")
    return (directory, *run_step(directory, layer(-1.8)))


@pytest.fixture(scope="module")
def dipole_run(tmp_path_factory):
    # Off the lattice's mirror lines, where the readout is no null result, at a drive inside
    # the first-order range: (pi/2) E_max / E_c = pi/4.
    directory = tmp_path_factory.mktemp("lz_dipole")
    return (
        directory,
        *run_step(
            directory,
            layer(-1.8),
            hall_metric_dipole=True,
            field_angle_deg=20.0,
            hall_field_max_V_m=0.5 * EC_LAYER,
        ),
    )


@pytest.fixture(scope="module")
def narrow_run(tmp_path_factory):
    # A window the tunnelling region overfills (every line up to its edge is active), the
    # electron's conventions, the default drive of twice E_c, and the field along a mirror line.
    directory = tmp_path_factory.mktemp("lz_narrow")
    return (
        directory,
        *run_step(
            directory,
            layer(-1.8),
            hall_preset="physical_eq8",
            hall_metric_dipole=True,
            lz_origin_frac=[0.0, 0.0, 0.0],
            lz_window_invA=0.05,
        ),
    )


def test_the_default_run_stores_the_berry_readout_of_each_band(default_run):
    directory, code, document = default_run
    assert code == EXIT_OK and document["status"] == "ok", document.get("error")
    block = document["lz_hall"]
    assert block["readouts_file"] == "Out/lz_hall_readouts.json" and block["metric_dipole"] is False
    assert not [key for key in block if key.startswith("metric_dipole_")]
    assert not {NOT_PERTURBATIVE, CANCELS} & set(document["warning_codes"])
    # The earlier outputs keep their order; the readouts file follows them.
    paths = [entry["path"] for entry in document["outputs"]]
    assert paths[-1] == "Out/lz_hall_readouts.json", paths
    assert paths.index("Out/lz_scan.json") < paths.index("Out/lz_hall.json") < len(paths) - 1, paths
    data, readouts = stored(directory, "lz_hall.json"), stored(directory, "lz_hall_readouts.json")
    assert set(readouts) == {
        "schema",
        "fields_V_m",
        "orders",
        "top_level",
        "conventions",
        "readouts",
        "harmonics_converged",
        "surviving_share",
    }
    assert readouts["schema"] == "queer.lz_hall.readouts.v1"
    assert readouts["top_level"] == {"readout": "berry", "band": "c"}
    assert readouts["fields_V_m"] == data["fields_V_m"] and readouts["orders"] == data["orders"]
    assert readouts["conventions"] == data["conventions"]
    assert set(readouts["readouts"]) == {"berry"}
    berry = readouts["readouts"]["berry"]
    assert set(berry) == READOUT_BANDS
    for band in READOUT_BANDS:
        assert set(berry[band]) == set(READOUT_ARRAYS), band
        for key in READOUT_ARRAYS:
            assert np.shape(berry[band][key]) == np.shape(data[key]), (band, key)
    # The preset reads band c: its stored readout is the top-level arrays themselves.
    for key in READOUT_ARRAYS:
        assert berry["c"][key] == data[key], key
    scale = peak(berry["c"])
    assert scale > 0
    defect = apart(berry["c_minus_v"], combined(berry["c"], berry["v"], -1.0))
    assert defect <= 1e-12 * scale, f"c_minus_v differs from c - v by {defect / scale:.3e} of the peak"
    # Two bands: Omega_v = -Omega_c at every k, so the hole's readout mirrors the electron's.
    mirror = apart(berry["v"], combined(berry["c"], berry["c"], -2.0))
    assert mirror <= 1e-6 * scale, f"berry v differs from -(berry c) by {mirror / scale:.3e} of the peak"
    (valley,) = data["valleys"]
    reached = readouts["harmonics_converged"]
    assert set(reached) == {"berry"} and set(reached["berry"]) == {"c", "v"}
    assert reached["berry"]["c"] is valley["harmonics_converged"] and isinstance(reached["berry"]["v"], bool)
    shares = readouts["surviving_share"]
    assert set(shares) == {"berry"} and set(shares["berry"]) == READOUT_BANDS
    # One sign of curvature over the cone: its lines add up.
    assert all(0.5 < share <= 1.0 + 1e-12 for share in shares["berry"].values()), shares
    assert isinstance(valley["flags"], list) and all(isinstance(flag, str) for flag in valley["flags"])


def test_the_conventions_of_the_stored_arrays_are_recorded(default_run):
    directory, code, document = default_run
    assert code == EXIT_OK, document.get("error")
    conventions = stored(directory, "lz_hall.json")["conventions"]
    assert set(conventions) == CONVENTION_KEYS
    # The earlier texts stay as they were.
    assert conventions["current"] == "sheet Hall current along the transverse axis (A/m), Eqs. 10-11"
    assert conventions["harmonics"] == "J(E0 sin theta) = sum_N a_N cos(N theta) + b_N sin(N theta)"
    assert conventions["Ec"] == "Eq. 8, pi eps_g / (4 |e| sqrt(g^cv_ss)) at the avoided crossing (V/m)"
    # paper_figures: the paper's charge direction and e^2/h, its figures' 1/(4 pi), Omega_c.
    assert conventions["charge_sign"] == 1 and conventions["prefactor"] == "e2_h"
    assert conventions["figure_scale"] == pytest.approx(1 / (4 * math.pi), rel=1e-14)
    assert conventions["spin_degeneracy"] == document["lz_hall"]["spin_degeneracy"] == 2
    assert conventions["berry_band"] == "c"
    assert conventions["metric"] == "cv" and conventions["ec_method"] == "eq8"
    for key in ("drift", "transverse_axis", "berry_curvature", "dc", "electron_relation"):
        assert isinstance(conventions[key], str) and conventions[key], key
    assert "charge_sign * sign(E)" in conventions["drift"]
    assert "d_s A_t - d_t A_s" in conventions["berry_curvature"]
    assert "twice the DC current" in conventions["dc"]
    assert "-J[charge_sign +1](-E)" in conventions["electron_relation"]
    assert set(conventions["readouts"]) == {"berry", "bands", "surviving_share"}


def test_the_kubo_factor_and_the_critical_field_follow_the_preset():
    # e^2/(2 pi h) at figure_scale 1 over each preset's own prefactor and scale.
    expected = {"paper": 1 / (2 * math.pi), "paper_figures": 2.0, "physical": 1.0, "physical_eq8": 1.0}
    for name, factor in expected.items():
        conventions = preset(name).conventions
        record = conventions_record(conventions, 1, False)
        assert record["kubo_factor"] == pytest.approx(factor, rel=1e-14), name
        branch_point = record["Ec"].startswith("Ec_V_m of a line is the Dykhne-Davis-Pechukas exponent")
        assert branch_point is (conventions.ec_method == "ddp") is (name == "physical"), name
        assert "pi eps_g / (4 |e| sqrt(g^cv_ss))" in record["Ec"], name


def test_the_metric_dipole_readouts_of_a_two_band_layer(dipole_run):
    directory, code, document = dipole_run
    assert code == EXIT_OK and document["status"] == "ok", document.get("error")
    block = document["lz_hall"]
    assert block["metric_dipole"] is True and block["field_max_source"] == "hall_field_max_V_m"
    data, readouts = stored(directory, "lz_hall.json"), stored(directory, "lz_hall_readouts.json")
    assert set(readouts["readouts"]) == {"berry", "metric_dipole"}
    berry, parts = readouts["readouts"]["berry"], readouts["readouts"]["metric_dipole"]
    for key in READOUT_ARRAYS:
        assert berry["c"][key] == data[key], key
    assert set(parts) == {"total", "qmd", "aic"}
    for name in parts:
        assert set(parts[name]) == READOUT_BANDS, name
        for band in READOUT_BANDS:
            assert set(parts[name][band]) == set(READOUT_ARRAYS), (name, band)
            for key in READOUT_ARRAYS:
                assert np.shape(parts[name][band][key]) == np.shape(data[key]), (name, band, key)
    scale = peak(parts["total"]["c"])
    assert scale > 0 and np.isfinite(scale)
    for band in READOUT_BANDS:
        defect = apart(parts["total"][band], combined(parts["qmd"][band], parts["aic"][band], 1.0))
        assert defect <= 1e-12 * scale, f"total - (qmd + aic) of {band}: {defect / scale:.3e} of the peak"
    for name in parts:
        defect = apart(parts[name]["c_minus_v"], combined(parts[name]["c"], parts[name]["v"], -1.0))
        assert defect <= 1e-12 * scale, f"{name}: c_minus_v - (c - v) is {defect / scale:.3e} of the peak"
    # With one partner band the polarizability is the metric over the pair gap: nothing is left.
    mirror = apart(parts["total"]["v"], combined(parts["total"]["c"], parts["total"]["c"], -2.0))
    assert mirror <= 1e-5 * scale, f"total of band v is off -(band c) by {mirror / scale:.3e} of the peak"
    remainder = max(peak(parts["aic"][band]) for band in READOUT_BANDS)
    assert remainder <= 1e-5 * scale, (
        f"aic is {remainder / scale:.3e} of the total's peak in a two-band model"
    )
    assert readouts["harmonics_converged"]["metric_dipole"].keys() == {"total", "qmd"}
    assert all(
        set(readouts["harmonics_converged"]["metric_dipole"][name]) == {"c", "v"} for name in ("total", "qmd")
    )
    record = readouts["metric_dipole"]
    assert set(record) == {"definitions", "fd_step_invA", *RECORDED}
    assert record["fd_step_invA"] == pytest.approx(2e-6, rel=1e-12)
    assert 0 <= record["fd_change"] < 1e-3, f"h against 2h changes the kernel by {record['fd_change']:.3e}"
    # No band other than the partner exists.
    assert record["other_band_share"] == record["other_band_validity"] == {"c": 0.0, "v": 0.0}
    assert record["validity"] == pytest.approx(math.pi / 4, rel=1e-5)
    assert set(record["definitions"]) >= {"current", "kernel", "total", "qmd", "aic", *RECORDED}
    for name in RECORDED:
        assert block[f"metric_dipole_{name}"] == record[name], name
    # Inside the first-order range: no warning about it.
    assert NOT_PERTURBATIVE not in document["warning_codes"]
    shares = readouts["surviving_share"]
    assert set(shares["metric_dipole"]) == set(parts) and set(shares["berry"]) == READOUT_BANDS
    for name in ("total", "qmd"):
        assert all(0 < share <= 1.0 + 1e-12 for share in shares["metric_dipole"][name].values()), shares
    assert block["metric_dipole_surviving_share"] == shares["metric_dipole"]["total"]
    print(f"left of the lines' metric-dipole contributions at 20 degrees: {shares['metric_dipole']['total']}")
    assert set(readouts["conventions"]["readouts"]) == {
        "berry",
        "bands",
        "surviving_share",
        "metric_dipole_total",
        "metric_dipole_qmd",
        "metric_dipole_aic",
    }


def test_physical_eq8_runs_and_reports_its_flags_and_validity(narrow_run):
    directory, code, document = narrow_run
    assert code == EXIT_OK and document["status"] == "ok", document.get("error")
    block = document["lz_hall"]
    assert block["preset"] == "physical_eq8" and block["field_max_source"] == "twice_min_Ec"
    data, readouts = stored(directory, "lz_hall.json"), stored(directory, "lz_hall_readouts.json")
    conventions = data["conventions"]
    assert set(conventions) == CONVENTION_KEYS
    # The electron: its charge sign, the Kubo normalization, and Omega_c - Omega_v.
    assert conventions["charge_sign"] == -1 and conventions["prefactor"] == "e2_2pi_h"
    assert conventions["figure_scale"] == 1.0 and conventions["berry_band"] == "c_minus_v"
    assert readouts["top_level"] == {"readout": "berry", "band": "c_minus_v"}
    top = {key: data[key] for key in READOUT_ARRAYS}
    scale = peak(top)
    assert scale > 0
    # The top-level arrays read the table difference, the stored readout the difference of two passes.
    defect = apart(top, readouts["readouts"]["berry"]["c_minus_v"])
    assert defect <= 1e-6 * scale, f"top level against berry c_minus_v: {defect / scale:.3e} of the peak"
    assert readouts["harmonics_converged"]["berry"].keys() == {"c", "v"}
    # Every line up to the window's edge tunnels: the layout says the window limits it.
    (valley,) = data["valleys"]
    assert "t_window_limited" in valley["flags"], valley["flags"]
    assert valley["flags"] == sorted(set(valley["flags"]))
    # Twice the smallest E_c is beyond the first-order range, and the run says so.
    assert block["metric_dipole_validity"] == pytest.approx(math.pi, rel=1e-9)
    assert readouts["metric_dipole"]["validity"] == block["metric_dipole_validity"]
    assert NOT_PERTURBATIVE in document["warning_codes"]
    message = document["warnings"][document["warning_codes"].index(NOT_PERTURBATIVE)]
    assert "beyond its small parameter" in message and "limit of the method" in message
    # Along the mirror line the lines at +t and -t cancel: a null result, converged and said to be one.
    shares = readouts["surviving_share"]["metric_dipole"]["total"]
    assert block["metric_dipole_surviving_share"] == shares
    assert max(shares.values()) < 1e-3, shares
    assert CANCELS in document["warning_codes"]
    message = document["warnings"][document["warning_codes"].index(CANCELS)]
    assert "cancel" in message and "not a response" in message
    reached = readouts["harmonics_converged"]["metric_dipole"]
    assert all(reached[name][band] for name in ("total", "qmd") for band in ("c", "v")), reached


def test_the_metric_dipole_readout_is_refused_with_the_physical_preset(tmp_path):
    code, document = run_step(tmp_path, layer(-1.8), hall_preset="physical", hall_metric_dipole=True)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params"
    message = document["error"]["message"]
    assert "hall_metric_dipole is not available with hall_preset physical" in message
    assert "physical_eq8" in message
    # Refused before any calculation.
    assert not (tmp_path / "Out" / "lz_scan.json").exists()


def test_each_readout_is_stored_under_its_own_name_and_band():
    """A response that answers every (readout, band) with its own number: nothing can be swapped unseen."""
    value = {
        ("berry", "c"): 1.0,
        ("berry", "v"): 20.0,
        ("metric_dipole", "c"): 300.0,
        ("metric_dipole", "v"): 4000.0,
        ("metric_dipole_qmd", "c"): 5e4,
        ("metric_dipole_qmd", "v"): 6e5,
    }

    class Response:
        options = SimpleNamespace(conventions=SimpleNamespace(berry="c"))

        def hall(self, fields, *, readout, band):
            return {"current": np.full(len(fields), value[readout, band]) * np.sign(fields)}

        def harmonics(self, fields, n_max, *, readout, band):
            arrays = {name: np.full((len(fields), n_max + 1), value[readout, band]) for name in ("a", "b")}
            return Harmonics(arrays, metadata={"converged": readout != "metric_dipole_qmd"})

    class Harmonics(dict):
        def __init__(self, arrays, metadata):
            super().__init__(arrays)
            self.metadata = metadata

    fields, shape = np.array([1.0, 2.0]), (2, 4)
    own = ({key: np.ones(2 if key.startswith("current") else shape) for key in READOUT_ARRAYS}, True)
    context = SimpleNamespace(log=lambda line: None)
    found, reached = valley_readouts(context, Response(), fields, 3, own, True, 0)
    expected = {
        "berry": {"c": 1.0, "v": 20.0, "c_minus_v": -19.0},
        "total": {"c": 300.0, "v": 4000.0, "c_minus_v": -3700.0},
        "qmd": {"c": 5e4, "v": 6e5, "c_minus_v": -5.5e5},
        "aic": {"c": 300.0 - 5e4, "v": 4000.0 - 6e5, "c_minus_v": -3700.0 + 5.5e5},
    }
    assert found["berry"]["c"] is own[0]
    for name, bands in expected.items():
        part = found["berry"] if name == "berry" else found["metric_dipole"][name]
        assert set(part) == set(bands), name
        for band, number in bands.items():
            assert set(part[band]) == set(READOUT_ARRAYS), (name, band)
            assert np.all(part[band]["b_A_per_m"] == number), (name, band)
            assert part[band]["b_A_per_m"].shape == shape, (name, band)
            if (name, band) != ("berry", "c") and name != "berry":
                assert np.all(part[band]["current_A_per_m"] == number), (name, band)
                assert np.all(part[band]["current_minus_field_A_per_m"] == -number), (name, band)
    assert reached == {
        "berry": {"c": True, "v": True},
        "metric_dipole": {"total": {"c": True, "v": True}, "qmd": {"c": False, "v": False}},
    }


def test_valleys_add_up_and_their_shares_follow_the_sum():
    def part(value):
        return {"c": {key: np.array([value, 2 * value]) for key in READOUT_ARRAYS}}

    first, second = {"berry": part(1.0)}, {"berry": part(-0.5)}
    total = _merged(_merged(None, first, np.add), second, np.add)
    assert all(total["berry"]["c"][key].tolist() == [0.5, 1.0] for key in READOUT_ARRAYS)
    # The valleys' own arrays are not touched.
    assert first["berry"]["c"]["b_A_per_m"].tolist() == [1.0, 2.0]
    converged = _merged(
        _merged(None, {"berry": {"c": True}}, np.logical_and), {"berry": {"c": False}}, np.logical_and
    )
    assert bool(converged["berry"]["c"]) is False
    # Largest |J| of the sum, 1, against the sum of the sizes, 2 + 2.
    sizes = {"berry": {"c": np.array([1.0, 2.0]) + np.array([2.0, 2.0])}}
    assert surviving_shares(total, sizes) == {"berry": {"c": 0.25}}
    assert surviving_shares(total, {"berry": {"c": np.zeros(2)}}) == {"berry": {"c": 0.0}}


def test_a_model_the_readout_cannot_serve_is_a_refused_request(tmp_path, monkeypatch):
    def prepare(self, *args, **kwargs):
        raise CapabilityError("a carrier band is degenerate with another band")

    monkeypatch.setattr(PreparedHallResponse, "prepare", prepare)
    code, document = run_step(tmp_path, layer(-1.8), hall_metric_dipole=True)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params"
    message = document["error"]["message"]
    assert "not available for this model" in message and "degenerate with another band" in message
    assert "without it the step stores the Berry readouts alone" in message


def test_valley_flags_are_the_flags_of_the_diagnostics():
    diagnostics = {
        "line_flags": {"near_degenerate": 3, "no_crossing": 1},
        "layout_flags": ["t_window_limited"],
        "response_flags": ["interference_under_resolved"],
        "flags": ["not a key the calculator writes"],
    }
    assert valley_flags(diagnostics) == [
        "interference_under_resolved",
        "near_degenerate",
        "no_crossing",
        "t_window_limited",
    ]
    assert valley_flags({"line_flags": {}, "layout_flags": None, "response_flags": []}) == []


def test_the_critical_field_of_a_line_follows_the_calculators_key():
    metrics = {"cv": 1.0, "v_total": 2.0, "c_total": 3.0}
    line = LineCrossings(
        t=0.0,
        crossings=[
            Crossing(
                s=-0.1, eps_g=0.2, g_ss=metrics, Ec={"cv": 10.0, "v_total": 20.0, "c_total": 30.0}, Ec_ddp=7.0
            ),
            # A crossing without a branch point has no such exponent.
            Crossing(s=0.1, eps_g=0.2, g_ss=metrics, Ec={"cv": 11.0, "v_total": 21.0, "c_total": 31.0}),
        ],
    )
    assert crossing_fields(line, "cv", "cv") == [10.0, 11.0]
    assert crossing_fields(line, "v_total", "v_total") == [20.0, 21.0]
    exponents = crossing_fields(line, "cv", "ddp")
    assert exponents[0] == 7.0 and math.isnan(exponents[1])
    # The physical preset's own lines: the key is "ddp", and every crossing gives its exponent.
    solved = find_crossings(
        ModelGeometry(FourBandModel(FourBandParams().at(0.9))), 0.0, PHYSICAL.crossings, want_ddp=True
    )
    assert solved.n >= 1, solved.flags
    found = crossing_fields(solved, PHYSICAL.conventions.metric, "ddp")
    assert len(found) == solved.n
    for value, crossing in zip(found, solved.crossings):
        assert crossing.Ec_ddp is not None and value == crossing.Ec_ddp, (value, crossing)
        assert math.isfinite(value) and value >= 0, value


def test_the_run_summary_of_the_induced_kernels():
    names = ("fd_diff", "fd_scale", "wsum_c", "wsum_other_c", "wtotal_c", "wdressed_c")
    empty = dict.fromkeys((*names, *(name[:-1] + "v" for name in names[2:])), 0.0)
    parts = [
        {**empty, **dict(zip(names, (2e-9, 4.0, 3.0, 0.5, 2.0, 5e5)))},
        # A valley whose kernel vanishes: rounding over rounding, a ratio of order one on its own.
        {**empty, **dict(zip(names, (1e-12, 1e-12, 1.0, 0.5, 2.0, 3e5)))},
    ]
    summary = induced_summary(parts, 3e4)
    assert set(summary) == set(RECORDED) - {"validity"}
    assert summary["fd_change"] == pytest.approx(2e-9 / 4.0, rel=1e-12)
    assert summary["other_band_share"] == {"c": pytest.approx(0.25, rel=1e-12), "v": 0.0}
    # e E = 3e-6 eV/Angstrom times the mean of x, 2e5 Angstrom/eV.
    assert summary["other_band_validity"] == {"c": pytest.approx(0.6, rel=1e-12), "v": 0.0}
    none = {"c": 0.0, "v": 0.0}
    assert induced_summary([empty], 3e4) == {
        "other_band_validity": none,
        "fd_change": 0.0,
        "other_band_share": none,
    }


def test_the_metric_dipole_switch_reaches_the_options_only_when_set():
    step = {"step_type": "QUEER_LZ_HALL"}
    off = _options(translate_pythtb(step), "paper_figures", 35000.0)
    on = _options(translate_pythtb({**step, "hall_metric_dipole": "true"}), "physical_eq8", 35000.0)
    # Without the switch the options are the ones a run always had.
    assert set(off["overrides"]) == {
        "preset",
        "drive.E_max",
        "relaxation.T1",
        "relaxation.T2",
        "quadrature.du",
    }
    assert off["conventions"].metric_dipole is False and off["conventions"].berry == "c"
    assert (
        on["overrides"]["conventions.metric_dipole"] is True and on["overrides"]["preset"] == "physical_eq8"
    )
    assert on["conventions"].metric_dipole is True
    assert on["conventions"].charge_sign == -1 and on["conventions"].berry == "c_minus_v"
    assert on["dk_induced"] == pytest.approx(2e-6, rel=1e-12)
