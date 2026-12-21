"""Reusable preparation identity, integrity and immutable checkpoint acceptance."""

import numpy as np
import pytest

from queer.finite_field import FourBandModel, FourBandParams, PreparedHallResponse, resolve_options


def settings():
    return resolve_options(
        {
            "preset": "physical_eq8",
            "drive": {"E_min": 1e3, "E_max": 3e4},
            "crossings": {"window": 0.002, "scan_points": 65},
            "quadrature": {"t_max": 0.0002, "du": 2.0, "dmin": 1e-7, "lam_per_decade": 4},
        }
    )


def test_reusable_cache_survives_fourier_changes_and_rejects_corruption(tmp_path, monkeypatch):
    model = FourBandModel(FourBandParams().at(0.5))
    prepared = PreparedHallResponse(model, settings(), cache_dir=tmp_path).prepare()
    expected = prepared.J([-1e4, 0, 2e4])
    paths = sorted(tmp_path.rglob("*.npz"))
    saved = {path: path.read_bytes() for path in paths}
    different_fourier = settings().with_(**{"fourier.n_max": 9})
    restored = PreparedHallResponse(model, different_fourier, cache_dir=tmp_path)
    assert restored.signature() == prepared.signature()
    monkeypatch.setattr(
        "queer.finite_field.transport.hall.solve_line",
        lambda *args, **kwargs: pytest.fail("Cached line recomputed"),
    )
    monkeypatch.setattr(
        "queer.finite_field.transport.hall.HallCalculator.transverse_layout",
        lambda *args, **kwargs: pytest.fail("Cached layout recomputed"),
    )
    assert np.array_equal(restored.J([-1e4, 0, 2e4]), expected)
    assert saved == {path: path.read_bytes() for path in paths}
    changed_relaxation = PreparedHallResponse(model, settings().with_(**{"relaxation.T1": 3e-12}))
    assert changed_relaxation.signature() != prepared.signature()
    paths[0].write_bytes(paths[0].read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum|integrity|corrupt"):
        PreparedHallResponse(model, settings(), cache_dir=tmp_path).prepare()


def test_metric_dipole_option_has_its_own_cache_entry(tmp_path, monkeypatch):
    from queer.finite_field.transport import hall
    from queer.finite_field.transport.lines import INDUCED_BANDS

    model = FourBandModel(FourBandParams().at(0.5))
    with_tables = settings().with_(**{"conventions.metric_dipole": True})
    fields = [-1e4, 0, 2e4]
    plain = PreparedHallResponse(model, settings(), cache_dir=tmp_path).prepare()
    expected_plain = plain.J(fields)
    first = PreparedHallResponse(model, with_tables, cache_dir=tmp_path)
    assert first.signature() != plain.signature()
    other_step = PreparedHallResponse(model, with_tables.with_(**{"quadrature.dk_induced": 1e-6}))
    assert other_step.signature() != first.signature()

    solved = []
    solve = hall.solve_line

    def counting(provider, t, *args, **kwargs):
        solved.append(t)
        return solve(provider, t, *args, **kwargs)

    monkeypatch.setattr(hall, "solve_line", counting)
    first.prepare()
    # the lines cached without the option are not read: every line is solved again, now with the tables
    assert len(solved) == len(first.lines) > 0
    all_tables = {(band, d) for band in ("c", "v", *INDUCED_BANDS) for d in (1, -1)}
    assert all(set(line.tables) == all_tables and line.md for line in first.lines)
    requests = [{"readout": r, "band": b} for r in hall.READOUTS for b in hall.READOUT_BANDS]
    expected = [first.J(fields, **request) for request in requests]

    monkeypatch.setattr(hall, "solve_line", lambda *args, **kwargs: pytest.fail("Cached line recomputed"))
    monkeypatch.setattr(
        hall.HallCalculator,
        "transverse_layout",
        lambda *args, **kwargs: pytest.fail("Cached layout recomputed"),
    )
    restored = PreparedHallResponse(model, with_tables, cache_dir=tmp_path)
    for request, value in zip(requests, expected, strict=True):
        assert np.array_equal(restored.J(fields, **request), value), request
    for line, original in zip(restored.lines, first.lines, strict=True):
        assert set(line.tables) == all_tables and line.md == original.md
    # the entry written without the option still serves a run without it
    again = PreparedHallResponse(model, settings(), cache_dir=tmp_path)
    assert np.array_equal(again.J(fields), expected_plain)
    assert all(line.md == {} and len(line.tables) == 4 for line in again.lines)


def test_supplied_lines_without_induced_tables_do_not_enter_the_cache(tmp_path):
    model = FourBandModel(FourBandParams().at(0.5))
    with_tables = settings().with_(**{"conventions.metric_dipole": True})
    plain = PreparedHallResponse(model, settings()).prepare()
    refused = PreparedHallResponse(model, with_tables, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="no induced-curvature tables"):
        refused.prepare(load_line=lambda i, t: plain.lines[i])
    assert not list(tmp_path.rglob("line_*.npz"))
    # the same cache then holds a complete preparation
    prepared = PreparedHallResponse(model, with_tables, cache_dir=tmp_path).prepare()
    assert len(list(tmp_path.rglob("line_*.npz"))) == len(prepared.lines) > 0
    assert all(line.md for line in prepared.lines)
