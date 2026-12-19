"""The packed table and its pool against plain dense sums over the same model."""

import os

import numpy as np
import pytest

from queer.execution import ExecutionOptions
from queer.models.wannier import WannierModel
from queer.observables import _node_table
from queer.observables._node_table import NodeTable
from queer.physics import nodes as kernels
from queer.physics import packed
from queer.physics.validation import NumericalError

LATTICE = np.array([[3.1, 0.2, 0.0], [-0.4, 2.7, 0.1], [0.3, 0.0, 7.9]])


def random_model(n_bands, seed=11, reach=2):
    """A Hermitian table with decaying random hopping on a triclinic lattice."""
    rng = np.random.default_rng(seed)
    table = {}
    for key in np.ndindex(2 * reach + 1, 2 * reach + 1, 3):
        r = tuple(int(k) - m for k, m in zip(key, (reach, reach, 1), strict=True))
        if rng.random() < 0.7 or r == (0, 0, 0):
            block = rng.normal(size=(n_bands, n_bands)) + 1j * rng.normal(size=(n_bands, n_bands))
            table[r] = block * np.exp(-np.linalg.norm(r))
    full = {}
    for r, block in table.items():
        back = tuple(-x for x in r)
        full[r] = full.get(r, 0) + block / 2
        full[back] = full.get(back, 0) + block.conj().T / 2
    keys = list(full)
    return WannierModel(np.array(keys), np.array([full[k] for k in keys]), lattice=LATTICE)


def dense(model, points):
    """H(k) and its Cartesian derivatives, summed term by term."""
    phase = np.exp(2j * np.pi * points @ model.translations.T)
    vectors = model.translations @ LATTICE
    h = np.einsum("kr,rij->kij", phase, model.hopping_matrices)
    return h, np.einsum("kr,ra,rij->kaij", phase, 1j * vectors, model.hopping_matrices)


POINTS = np.random.default_rng(2).uniform(-1.5, 1.5, (7, 3))


@pytest.fixture(params=["inline", "by points", "by elements"])
def execution(request, monkeypatch):
    if request.param == "inline":
        return ExecutionOptions()
    monkeypatch.setattr(_node_table, "INLINE_WORK", 0.0)
    monkeypatch.setattr(_node_table, "TASK_WORK", 1.0)
    if request.param == "by elements":
        monkeypatch.setattr(_node_table, "CACHED_TABLE_BYTES", 0)
    return ExecutionOptions(workers=2)


@pytest.mark.parametrize("axes", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_the_packed_sums_are_the_lower_triangles_of_h_and_its_derivatives(axes):
    model = random_model(5)
    table = packed.pack(model.translations, model.hopping_matrices, LATTICE, axes)
    weights = packed.operator_weights(table, POINTS, True)
    out = np.empty((len(weights), table.rows.shape[1]), complex)
    for start, stop in ((0, 4), (4, 15)):
        packed.assemble(table, weights, start, stop, out)
    h, dh = dense(model, POINTS)
    want = np.concatenate([h[:, None], dh], axis=1).reshape(-1, 5, 5)
    np.testing.assert_allclose(packed.unpack(out, 5), np.tril(want), atol=1e-13)


def test_packing_averages_a_table_with_its_adjoint():
    model = random_model(3)
    rng = np.random.default_rng(1)
    noise = 1e-3 * (rng.normal(size=model.hopping_matrices.shape) + 0j)
    # A translation without its partner stays in the average too.
    translations = np.vstack([model.translations, [[7, 0, 0]]])
    hopping = np.concatenate([model.hopping_matrices + noise, noise[:1]])
    table = packed.pack(translations, hopping, LATTICE)
    rows = packed.phases(table.translations, POINTS) @ table.rows
    plain = np.einsum("kr,rij->kij", np.exp(2j * np.pi * POINTS @ translations.T), hopping)
    want = 0.5 * (plain + plain.conj().swapaxes(1, 2))
    np.testing.assert_allclose(packed.unpack(rows, 3), np.tril(want), atol=1e-13)


@pytest.mark.parametrize("n_bands", [5, packed.PARTIAL_SOLVE_BANDS + 2])
@pytest.mark.parametrize("lower", [0, 2, "top"])
def test_the_pair_model_matches_the_dense_one(execution, n_bands, lower):
    model = random_model(n_bands)
    lower = n_bands - 2 if lower == "top" else lower
    h, dh = dense(model, POINTS)
    values, vectors = np.linalg.eigh(h)
    pair = vectors[:, :, lower : lower + 2]
    velocity = np.einsum("kia,kxij,kjb->kxab", pair.conj(), dh, pair)
    with NodeTable(model, execution) as table:
        got = table.linearize(POINTS, lower)
    np.testing.assert_allclose(got.gap, values[:, lower + 1] - values[:, lower], atol=1e-11)
    np.testing.assert_allclose(got.mid, values[:, lower : lower + 2].mean(axis=1), atol=1e-11)
    below = values[:, lower] - values[:, lower - 1] if lower else np.full(len(h), np.inf)
    np.testing.assert_allclose(got.below, below, atol=1e-11)
    above = values[:, lower + 2] - values[:, lower + 1] if lower + 2 < n_bands else np.full(len(h), np.inf)
    np.testing.assert_allclose(got.above, above, atol=1e-11)
    # What does not depend on the states' phases: the tilt, det J and J^T J.
    trace = 0.5 * np.trace(velocity, axis1=2, axis2=3).real
    np.testing.assert_allclose(got.tilt, trace, atol=1e-9)
    want = kernels.linearize(np.zeros((len(h), 4)), velocity).jacobian
    np.testing.assert_allclose(np.linalg.det(got.jacobian), np.linalg.det(want), rtol=1e-7, atol=1e-9)
    gram = np.einsum("kia,kib->kab", want, want)
    np.testing.assert_allclose(np.einsum("kia,kib->kab", got.jacobian, got.jacobian), gram, atol=1e-8)


def test_scattered_points_mesh_and_submesh_give_the_dense_bands(execution):
    model = random_model(6)
    divisions, offset = (5, 4, 3), np.full(3, 0.5)
    with NodeTable(model, execution) as table:
        mesh = table.mesh(divisions, offset, 2)
        values = np.linalg.eigvalsh(dense(model, mesh["points"])[0])
        np.testing.assert_allclose(mesh["gap"].ravel(), values[:, 3] - values[:, 2], atol=1e-11)
        np.testing.assert_allclose(mesh["bands"], values[:, 1:5], atol=1e-11)
        assert mesh["below"] == pytest.approx(values[:, 0].max())
        assert mesh["above"] == pytest.approx(values[:, 5].min())
        gap, mid, bands, below, above = table.scan(mesh["points"], 2)
        np.testing.assert_allclose(gap, mesh["gap"].ravel(), atol=1e-11)
        np.testing.assert_allclose(bands, mesh["bands"], atol=1e-11)
        np.testing.assert_allclose(mid, mesh["mid"], atol=1e-11)
        assert (below, above) == (pytest.approx(mesh["below"]), pytest.approx(mesh["above"]))
        offsets = [np.linspace(-0.1, 0.1, n) for n in (3, 4, 5)]
        centres = POINTS[:3]
        gaps = table.submesh_gaps(centres, offsets, 1)
    grid = np.stack(np.meshgrid(*offsets, indexing="ij"), axis=-1).reshape(-1, 3)
    for centre, block in zip(centres, gaps, strict=True):
        values = np.linalg.eigvalsh(dense(model, centre + grid)[0])
        np.testing.assert_allclose(block.ravel(), values[:, 2] - values[:, 1], atol=1e-11)


def test_a_mesh_keeps_the_bands_of_every_covered_pair(execution):
    model = random_model(12)
    offset = np.full(3, 0.5)
    with NodeTable(model, execution) as table:
        table.cover(4, 8)
        # Whichever pair comes first computes the mesh, and each gets its own bands.
        for lower in (6, 4, 8, 6):
            mesh = table.mesh((4, 4, 2), offset, lower)
            values = np.linalg.eigvalsh(dense(model, mesh["points"])[0])
            np.testing.assert_allclose(
                mesh["gap"].ravel(), values[:, lower + 1] - values[:, lower], atol=1e-11
            )
            np.testing.assert_allclose(mesh["bands"], values[:, lower - 1 : lower + 3], atol=1e-11)
            assert mesh["below"] == pytest.approx(values[:, lower - 2].max())
        assert table.spent["meshes"][0] == 1
        # A pair outside the cover is computed for itself.
        mesh = table.mesh((4, 4, 2), offset, 0)
        np.testing.assert_allclose(mesh["gap"].ravel(), values[:, 1] - values[:, 0], atol=1e-11)
        assert table.spent["meshes"][0] == 2


def test_a_surface_summed_in_tiles_carries_the_whole_flux(execution, monkeypatch):
    model = random_model(6)
    vertices, plaquettes = kernels.cube_surface(8)
    with NodeTable(model, execution) as table:
        points = np.array([0.11, 0.23, 0.31]) + 0.02 * vertices
        whole, gap = table.surface_flux(points, plaquettes, 3, 0.0)
        assert whole is not None and whole[0] == pytest.approx(round(whole[0]), abs=1e-10)
        monkeypatch.setattr(_node_table, "STATE_BYTES", 40 * 16 * 6 * 3)
        assert len(table._tiles(plaquettes, 16 * 6 * 3)) > 4
        tiled, tiled_gap = table.surface_flux(points, plaquettes, 3, 0.0)
        assert tiled == pytest.approx(whole, abs=1e-9) and tiled_gap == pytest.approx(gap)
        closed, _ = table.surface_flux(points, plaquettes, 3, 2 * gap)
        assert closed is None


def test_a_round_of_points_is_cut_to_the_shared_array(execution, monkeypatch):
    model = random_model(6)
    values = np.linalg.eigvalsh(dense(model, POINTS)[0])
    monkeypatch.setattr(_node_table, "MATRIX_BYTES", 3 * 16 * 21)
    with NodeTable(model, execution) as table:
        np.testing.assert_allclose(table.scan(POINTS, 2)[0], values[:, 3] - values[:, 2], atol=1e-11)


def test_leaving_the_table_removes_its_shared_files(monkeypatch):
    monkeypatch.setattr(_node_table, "INLINE_WORK", 0.0)
    with NodeTable(random_model(4), ExecutionOptions(workers=2)) as table:
        table.scan(POINTS, 1)
        folder = table._folder
        assert folder is not None and os.path.isdir(folder)
    assert not os.path.exists(folder)


def test_a_table_that_is_not_hermitian_is_refused():
    model = random_model(4)
    hopping = np.array(model.hopping_matrices)
    hopping[0, 0, 1] += 0.1
    broken = WannierModel(model.translations, hopping, lattice=LATTICE)
    with pytest.raises(NumericalError, match="Non-Hermitian"):
        NodeTable(broken)
