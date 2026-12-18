"""QUEER_LZ_HALL: the Landau-Zener Hall response of a Generator Wannier model.

Analytic layers pin what the step decides from the model alone: the valleys
(Gamma for QWZ near its transition, one honeycomb valley for Haldane), the local
critical field against Eq. 8 of a massive Dirac cone, the drive range, the spin
multiplicity, a valley the zone grid misses, the window that follows the relaxation
length, and its refusals (a 3D model, no isolated set, a drive too strong
for separate local crossings, a spent time budget).
"""

import json
import math

import numpy as np
import pytest
from tight_binding_models import haldane, kane_mele, qwz
from wannier90_files import Wannier90Job

from queer.compat.generator.lz_hall import TAIL_WEIGHT, _options, relax_windows, window_cap
from queer.compat.generator.pythtb_params import translate_pythtb
from queer.compat.generator.results import EXIT_FAILED, EXIT_OK, RESULTS_FILENAME
from queer.compat.generator.runner import capabilities, run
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


def test_a_drive_beyond_separate_local_crossings_is_refused(tmp_path):
    code, document = run_step(tmp_path, haldane(staggered=1.2), hall_field_max_V_m=1e12)
    assert code == EXIT_FAILED and document["error"]["code"] == "queer_bad_params"
    assert document["error"]["message"].startswith("lz_hall_not_local: at 1e+12 V/m")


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
