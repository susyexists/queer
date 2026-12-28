"""Independent-particle second-order optical and photocurrent tensors.

SHG and electro-optic susceptibilities use the length-gauge density-matrix
recursion (Ventura et al., PRB 96, 035431). Shift and injection currents use
the resonant Sipe--Shkrebtii and de Juan et al. expressions; ``photocurrent``
adds their time-odd magnetic parts from the same transitions. All Cartesian
dipoles include the nonorthogonal basis connection; no engine sign flip is
applied. Electric fields are complex Fourier amplitudes in V/m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.constants import epsilon_0

from ..execution import ExecutionOptions
from ..models.evaluation import (
    band_geometry,
    basis_curvature,
    cell,
    derivatives,
    point_execution,
    reciprocal,
    spin_degeneracy,
    volume,
)
from ..physics.broadening import gaussian, lorentzian
from ..physics.constants import E_CHARGE, HBAR
from ..physics.geometry import differentiated_geometry, energy_blocks
from ..physics.response import linear_density_and_derivative as _linear_density_and_derivative
from ..physics.statistics import occupation_derivatives as _occupation_derivatives
from ._response_common import (
    _frequency_batch,
    _linear_response,
    _occupied_manifold,
    _scissor_geometry,
    _settings,
)
from ._sampling import TASKS_PER_WORKER, _iterate_tasks, _weighted_sum, map_points
from .result import ObservableResult


def _differentiated_geometry(model, k, data, first=None):
    # The connection gradients never read the second position moments, so a model may skip them.
    first = derivatives(model, k) if first is None else first
    return differentiated_geometry(data, first, derivatives(model, k, order=2, position_moments=False))


def _second_order_response(
    model, omega1, omega2, eta, mu, temperature, points, weight, scissors, execution, degeneracy_tol=None
):
    z1 = omega1 + 1j * eta
    z2 = omega2 + 1j * eta
    zout = z1 + z2
    options = (execution or getattr(model, "execution", None) or ExecutionOptions()).resolved()
    frequency_batch = _frequency_batch(model, len(z1), options, 128, 60, 8)

    def point_response(k):
        raw = band_geometry(model, k, degeneracy_tol)
        gradient, energy_gradient, hessian = _differentiated_geometry(model, k, raw)
        curvature = basis_curvature(model, k, raw)
        data = _scissor_geometry(raw, mu, scissors)
        delta = data["energies"][:, None] - data["energies"][None, :]
        answer = np.empty((len(z1), 3, 3, 3), complex)
        for start in range(0, len(z1), frequency_batch):
            stop = start + frequency_batch
            rho1, first = _linear_density_and_derivative(
                data, gradient, energy_gradient, hessian, z1[start:stop], mu, temperature, eta
            )
            if np.array_equal(z1, z2):
                rho_other, second = rho1, first
            else:
                rho_other, second = _linear_density_and_derivative(
                    data, gradient, energy_gradient, hessian, z2[start:stop], mu, temperature, eta
                )
            # Intrinsic permutation exchanges the two input frequencies. The
            # tensor convention P=epsilon0*chi2:E:E has no extra factorial.
            rho2 = 0.5 * (second + first.swapaxes(1, 2)) / (zout[start:stop, None, None, None, None] - delta)
            answer[start:stop] = np.einsum("anm,wbcmn->wabc", data["velocities"], rho2)
            # Projecting coordinates into a finite basis can give [R_a,R_b]
            # = i F_ab. The electric-field part of the Heisenberg current must
            # therefore be retained alongside the zero-field velocity.
            answer[start:stop] += 0.5 * (
                np.einsum("abnm,wcmn->wabc", curvature, rho_other)
                + np.einsum("acnm,wbmn->wabc", curvature, rho1)
            )
        return answer

    bytes_per_point = 16 * (model.nbnd**2 * (128 + 60 * frequency_batch) + 27 * len(z1))
    current = _weighted_sum(
        model, points, weight, point_response, (len(z1), 3, 3, 3), options, bytes_per_point
    )
    chi = -1j * spin_degeneracy(model) * E_CHARGE / (epsilon_0 * volume(model))
    return chi * current / zout[:, None, None, None] * 1e12


def _result(omega, tensor, name, units, metadata, **extra):
    arrays = {"omega": omega, name: tensor, **extra}
    dims = {"omega": ("omega",), name: ("omega", "cartesian_a", "cartesian_b", "cartesian_c")}
    for key, value in extra.items():
        dims[key] = ("omega", "cartesian_a", "cartesian_b") if value.ndim == 3 else dims[name]
    return ObservableResult(
        arrays, dims, {"omega": "eV", name: units, **{k: "dimensionless" for k in extra}}, metadata
    )


def shg(
    model,
    omega,
    *,
    eta=0.05,
    chemical_potential=None,
    temperature_kelvin=0.0,
    grid=(8, 8, 8),
    kpoints=None,
    weights=None,
    scissors=0.0,
    degeneracy_tol=None,
    execution=None,
):
    """Second-harmonic susceptibility chi2(-2w;w,w), complex pm/V.

    P_a(2w)=epsilon0*chi2_abc*E_b(w)*E_c(w). The output linewidth is 2*eta,
    the sum of the two incoming retarded linewidths.
    """
    omega, mu, points, weight, metadata = _settings(
        model,
        omega,
        eta,
        chemical_potential,
        temperature_kelvin,
        grid,
        kpoints,
        weights,
        scissors,
        degeneracy_tol,
    )
    tensor = _second_order_response(
        model, omega, omega, eta, mu, temperature_kelvin, points, weight, scissors, execution, degeneracy_tol
    )
    return _result(
        omega,
        tensor,
        "shg",
        "pm/V",
        {
            **metadata,
            "formula": "covariant length-gauge density-matrix recursion",
            "incoming_frequencies": "(omega,omega)",
            "output_linewidth_eV": 2 * eta,
            "polarization_convention": "P_a=epsilon0*chi2_abc*E_b*E_c; no factorial",
        },
    )


def pockels_from_tensors(chi2, dielectric):
    """Convert equally normalized Cartesian susceptibilities to pm/V.

    ``chi2`` has shape (Nomega,3,3,3), ``dielectric`` (Nomega,3,3).
    This contraction follows BZ integration and is not itself a linear sum.
    """
    chi2 = np.asarray(chi2)
    dielectric = np.asarray(dielectric)
    if chi2.ndim != 4 or chi2.shape[1:] != (3, 3, 3) or dielectric.shape != (len(chi2), 3, 3):
        raise ValueError("chi2/dielectric must have matching (Nomega,3,3,3)/(Nomega,3,3) shapes")
    if not np.isfinite(chi2).all() or not np.isfinite(dielectric).all():
        raise ValueError("chi2/dielectric must be finite")
    inverse = np.linalg.inv(dielectric)
    return -2 * np.einsum("wai,wijc,wjb->wabc", inverse, chi2, inverse)


def pockels(
    model,
    omega,
    *,
    eta=0.05,
    chemical_potential=None,
    temperature_kelvin=0.0,
    grid=(8, 8, 8),
    kpoints=None,
    weights=None,
    scissors=0.0,
    degeneracy_tol=None,
    execution=None,
):
    """Electro-optic impermeability tensor r_abc, complex pm/V.

    Delta(epsilon^-1)_ab=r_abc*E_dc,c. The full Cartesian contraction
    r=-2*epsilon^-1*chi2(-w;w,0)*epsilon^-1 is used, including anisotropic
    or nondiagonal dielectric tensors. The accompanying ``chi2`` is pm/V.
    """
    omega, mu, points, weight, metadata = _settings(
        model,
        omega,
        eta,
        chemical_potential,
        temperature_kelvin,
        grid,
        kpoints,
        weights,
        scissors,
        degeneracy_tol,
    )
    chi = _second_order_response(
        model,
        omega,
        np.zeros_like(omega),
        eta,
        mu,
        temperature_kelvin,
        points,
        weight,
        scissors,
        execution,
        degeneracy_tol,
    )
    _, dielectric = _linear_response(
        model, omega, eta, mu, temperature_kelvin, points, weight, scissors, execution, degeneracy_tol
    )
    electrooptic = pockels_from_tensors(chi, dielectric)
    result = _result(
        omega,
        electrooptic,
        "pockels",
        "pm/V",
        {
            **metadata,
            "formula": "covariant length-gauge electro-optic susceptibility",
            "incoming_frequencies": "(omega,0)",
            "impermeability_convention": "delta epsilon^-1=r:E_dc",
        },
        chi2=chi,
        dielectric=dielectric,
    )
    return ObservableResult(result.arrays, result.dims, {**result.units, "chi2": "pm/V"}, result.metadata)


def second_order_static(
    model,
    *,
    eta=1e-4,
    chemical_potential=None,
    temperature_kelvin=0.0,
    grid=(8, 8, 8),
    kpoints=None,
    weights=None,
    scissors=0.0,
    degeneracy_tol=None,
    execution=None,
):
    """Static electric susceptibility chi2(0;0,0), real pm/V.

    ``eta`` is an adiabatic imaginary-frequency regulator; reduce it below
    the insulating gap and verify convergence. This electric susceptibility
    requires an insulating occupied manifold, with the chemical potential at
    least ten regulator widths from every sampled band.
    """
    omega, mu, points, weight, metadata = _settings(
        model,
        [0.0],
        eta,
        chemical_potential,
        temperature_kelvin,
        grid,
        kpoints,
        weights,
        scissors,
        degeneracy_tol,
    )
    occupied_counts = None
    for k in points:
        data = _scissor_geometry(band_geometry(model, k, degeneracy_tol), mu, scissors)
        energy = data["energies"]
        if np.min(np.abs(energy - mu), initial=np.inf) <= 10 * eta:
            raise ValueError(
                "second_order_static requires an insulating chemical potential separated from bands"
            )
        counts = {
            str(int(channel)): int(np.sum((energy < mu) & (data["band_channels"] == channel)))
            for channel in np.unique(data["band_channels"])
        }
        if occupied_counts is not None and counts != occupied_counts:
            raise ValueError(
                "second_order_static requires constant occupied rank throughout the sampled mesh"
            )
        occupied_counts = counts
        f, _, _ = _occupation_derivatives(energy, mu, temperature_kelvin, eta)
        if np.max(np.minimum(f, 1 - f), initial=0) > 1e-10:
            raise ValueError("second_order_static requires insulating occupations; reduce temperature_kelvin")
    tensor = _second_order_response(
        model, omega, omega, eta, mu, temperature_kelvin, points, weight, scissors, execution, degeneracy_tol
    )[0].real
    return ObservableResult(
        {"second_order_static": tensor},
        {"second_order_static": ("cartesian_a", "cartesian_b", "cartesian_c")},
        {"second_order_static": "pm/V"},
        {
            **metadata,
            "formula": "adiabatic covariant length-gauge static susceptibility",
            "occupied_rank_by_channel": occupied_counts,
        },
    )


def _delta(energy, eta, smearing):
    if smearing == "lorentzian":
        return lorentzian(energy, eta)
    if smearing == "gaussian":
        return gaussian(energy, eta)
    raise ValueError("smearing must be 'lorentzian' or 'gaussian'")


def _sternheimer_geometry(model, k, data):
    """Solve constrained generalized perturbation equations in orbital space."""
    coeff, metric = data["coefficients"], data["overlap"]
    energy = data["energies"]
    hamiltonian = model.hamiltonian(k)
    first = derivatives(model, k)
    derivative = np.empty_like(data["coefficient_derivatives"])
    for band, eigenvalue in enumerate(energy):
        # Constrain the entire nullspace, including equal opposite-spin states.
        block = np.flatnonzero(np.abs(energy - eigenvalue) <= data["degeneracy_tol"])
        basis = coeff[:, block]
        constraint = metric @ basis
        system = np.block(
            [
                [hamiltonian - eigenvalue * metric, constraint],
                [constraint.conj().T, np.zeros((len(block), len(block)), complex)],
            ]
        )
        for axis in range(3):
            rhs = -(first["H"][axis] - eigenvalue * first["S"][axis]) @ coeff[:, band]
            normalization = -0.5 * basis.conj().T @ first["S"][axis] @ coeff[:, band]
            try:
                solution = np.linalg.solve(system, np.concatenate((rhs, normalization)))
            except np.linalg.LinAlgError as error:
                raise ValueError("singular constrained Sternheimer system") from error
            residual = system @ solution - np.concatenate((rhs, normalization))
            if np.linalg.norm(residual) > 1e-9 * (1 + np.linalg.norm(rhs)):
                raise ValueError("Sternheimer derivative failed its residual check")
            derivative[axis, :, band] = coeff.conj().T @ metric @ solution[: len(energy)]
    same = data["band_channels"][:, None] == data["band_channels"][None, :]
    derivative[:, ~same] = 0
    connection = 1j * derivative + data["projected_derivatives"]["r"].conj().transpose(0, 2, 1)
    return {
        **data,
        "coefficient_derivatives": derivative,
        "connections": (connection + connection.conj().transpose(0, 2, 1)) / 2,
    }


def _transition_selection(data, pairs, occupied):
    n = len(data["energies"])
    mask = np.ones((n, n), bool)
    if pairs is None:
        return mask
    pairs = np.asarray(pairs)
    if pairs.shape == (2,):
        pairs = pairs[None]
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or pairs.dtype.kind not in "iu"
        or (np.any(pairs < 0) or np.any(pairs >= n))
        or len(np.unique(pairs, axis=0)) != len(pairs)
    ):
        raise ValueError("band_pairs must be distinct zero-based occupied/unoccupied index pairs")
    mask[:] = False
    for source, target in pairs:
        if data["band_channels"][source] != data["band_channels"][target]:
            raise ValueError("band_pairs cannot connect different spin channels")
        if not occupied[source] or occupied[target]:
            raise ValueError("band_pairs must connect occupied to unoccupied states")
        mask[source, target] = True
    blocks = energy_blocks(data)
    for left in blocks:
        for right in blocks:
            selected = mask[np.ix_(left, right)]
            if selected.any() and not selected.all():
                raise ValueError("band_pairs cut a degenerate transition manifold")
    return mask


@dataclass(frozen=True)
class ShiftCurrentSettings:
    """The validated per-k settings of :func:`shift_current` (see :func:`shift_current_settings`)."""

    omega: np.ndarray
    mu: float
    temperature_kelvin: float
    eta: float
    scissors: float
    degeneracy_tol: float | None
    smearing: str
    occupied_bands: Any
    band_pairs: Any
    method: str
    scissors_occupied_bands: Any
    bin_width: float | None
    spacing: np.ndarray | None
    adaptive_scale: float
    adaptive_min: float
    adaptive_max: float
    # The rows of a ``none`` smearing: ``centred`` (row i holds w_i - bin_width/2 < E <= w_i + bin_width/2) or
    # ``above`` (w_i < E <= w_i + bin_width, the weights the Generator's binned table holds).
    bin_rows: str = "centred"


# Photon energies within this many units of the working precision (relative to the largest of them, or 1 eV) of
# omega_0 + i bin_width tile the axis: each transition's row then comes from one integer index.
_TILING_ROUNDING = 1024


def histogram_rows(gap, settings):
    """Each transition's row of a ``none`` smearing that tiles its photon energies, from one integer index:
    ``ceil(x - 1/2)`` for ``centred`` rows and ``ceil(x) - 1`` for rows ``above`` each photon energy, ``x = (E -
    omega_0) / bin_width``, so that every transition lands in exactly one row (or none of the table). None when the
    photon energies are not ``omega_0 + i bin_width`` to rounding (the bins then neither tile nor follow an index).
    """
    omega, width = np.asarray(settings.omega, float), settings.bin_width
    if settings.bin_rows not in {"centred", "above"}:
        raise ValueError("bin_rows must be centred or above")
    if not len(omega):
        return None
    grid = omega[0] + np.arange(len(omega)) * width
    bound = _TILING_ROUNDING * np.finfo(float).eps * max(1.0, float(np.max(np.abs(omega))))
    if float(np.max(np.abs(omega - grid))) > bound:
        return None
    position = (np.asarray(gap, float) - omega[0]) / width
    return np.ceil(position) - 1 if settings.bin_rows == "above" else np.ceil(position - 0.5)


def shift_current_settings(
    model,
    omega,
    mu,
    *,
    eta,
    temperature_kelvin=0.0,
    grid=(8, 8, 8),
    kpoints=None,
    scissors=0.0,
    degeneracy_tol=None,
    smearing="lorentzian",
    occupied_bands=None,
    band_pairs=None,
    method="analytic",
    scissors_occupied_bands=None,
    bin_width=None,
    adaptive_scale=1.0,
    adaptive_min=1e-4,
    adaptive_max=1.0,
    adaptive_spacing=None,
):
    """Validate the shift-current options for the resolved ``omega`` and ``mu``; ``ValueError`` names the problem.

    ``omega`` and ``mu`` are the photon energies and chemical potential that
    :func:`shift_current` resolves; ``degeneracy_tol`` stays as given (None: the
    model's tolerance at every k-point). A ``none`` smearing without
    ``bin_width`` takes the uniform step of ``omega``; an ``adaptive`` smearing
    gets the Cartesian reciprocal cell steps of ``grid`` (zero along an axis of
    one point when any axis has more).
    """
    omega = np.asarray(omega, dtype=float)
    if method not in {"analytic", "sum_over_states", "sternheimer"}:
        raise ValueError("shift-current method must be analytic, sum_over_states, or sternheimer")
    if occupied_bands is not None and temperature_kelvin:
        raise ValueError("explicit occupied_bands requires zero temperature")
    if smearing not in {"lorentzian", "gaussian", "none", "adaptive"}:
        raise ValueError("smearing must be lorentzian, gaussian, none, or adaptive")
    if smearing == "none":
        if bin_width is None:
            if len(omega) < 2 or not np.allclose(np.diff(omega), np.diff(omega)[0]) or np.diff(omega)[0] <= 0:
                raise ValueError(
                    "binned no-smearing requires uniform ascending omega or an explicit bin_width"
                )
            bin_width = float(np.diff(omega)[0])
        if not np.isfinite(bin_width) or bin_width <= 0:
            raise ValueError("bin_width must be finite and positive in eV")
    spacing = None
    if smearing == "adaptive":
        if not np.isfinite([adaptive_scale, adaptive_min, adaptive_max]).all() or (
            adaptive_scale <= 0 or adaptive_min <= 0 or adaptive_max < adaptive_min
        ):
            raise ValueError("adaptive Gaussian scale and width bounds must be positive and ordered")
        if kpoints is not None and adaptive_spacing is None:
            raise ValueError("adaptive smearing on explicit kpoints requires adaptive_spacing")
        spacing = (
            reciprocal(model) / np.asarray(grid)[:, None]
            if adaptive_spacing is None
            else np.asarray(adaptive_spacing, float)
        )
        if spacing.shape != (3, 3) or not np.isfinite(spacing).all():
            raise ValueError("adaptive_spacing must contain three finite Cartesian reciprocal cell steps")
        if adaptive_spacing is None and np.any(np.asarray(grid) > 1):
            spacing[np.asarray(grid) == 1] = 0
    return ShiftCurrentSettings(
        omega=omega,
        mu=float(mu),
        temperature_kelvin=float(temperature_kelvin),
        eta=eta,
        scissors=scissors,
        degeneracy_tol=degeneracy_tol,
        smearing=smearing,
        occupied_bands=occupied_bands,
        band_pairs=band_pairs,
        method=method,
        scissors_occupied_bands=scissors_occupied_bands,
        bin_width=bin_width,
        spacing=spacing,
        adaptive_scale=adaptive_scale,
        adaptive_min=adaptive_min,
        adaptive_max=adaptive_max,
    )


def shift_current_point(model, k, settings):
    """The resonant transitions of one k-point: what :func:`shift_current` sums there.

    Returns ``energies`` (the scissored levels, eV), ``gap[n, m] = E_m - E_n``,
    ``factor[n, m]`` (``f_n - f_m`` on the selected occupied-to-empty pairs above
    the degeneracy tolerance, else zero), ``integrand[a, b, c, n, m]``
    (``Im r^b_mn r^c_nm;a`` symmetrized in b, c; Angstrom^3), ``magnitude`` (the same
    with each product replaced by ``|r^b_mn| |r^c_nm;a|``, which bounds the integrand
    and sets the scale of its rounding where it cancels) and the unscissored geometry
    ``raw``. The conductivity at k is ``sum_nm factor * integrand * delta(omega - gap)``
    times the conversion of :func:`shift_current`.
    """
    first = derivatives(model, k)
    raw = band_geometry(model, k, settings.degeneracy_tol, first=first)
    if settings.method == "sternheimer":
        raw = _sternheimer_geometry(model, k, raw)
    gradient, _, _ = _differentiated_geometry(model, k, raw, first)
    mu = settings.mu
    occupied = _occupied_manifold(raw, settings.occupied_bands, mu)
    pair_mask = _transition_selection(raw, settings.band_pairs, occupied)
    count = (
        settings.occupied_bands
        if settings.scissors_occupied_bands is None
        else settings.scissors_occupied_bands
    )
    data = _scissor_geometry(raw, mu, settings.scissors, count)
    energy = data["energies"]
    connection = data["connections"]
    f, _, _ = _occupation_derivatives(energy, mu, settings.temperature_kelvin, settings.eta)
    if settings.occupied_bands is not None:
        f = occupied.astype(float)
    gap = energy[None, :] - energy[:, None]
    block = (np.abs(gap) <= raw["degeneracy_tol"]) & (
        raw["band_channels"][:, None] == raw["band_channels"][None, :]
    )
    block_connection = connection * block[None]
    generalized = gradient - 1j * (
        np.einsum("anl,blm->abnm", block_connection, connection, optimize=True)
        - np.einsum("bnl,alm->abnm", connection, block_connection, optimize=True)
    )
    factor = (f[:, None] - f[None, :]) * (gap > raw["degeneracy_tol"]) * pair_mask
    integrand = np.einsum("bmn,acnm->abcnm", connection, generalized)
    integrand = 0.5 * (integrand + integrand.swapaxes(1, 2)).imag
    magnitude = np.einsum("bmn,acnm->abcnm", np.abs(connection), np.abs(generalized))
    magnitude = 0.5 * (magnitude + magnitude.swapaxes(1, 2))
    return {
        "energies": energy,
        "gap": gap,
        "factor": factor,
        "integrand": integrand,
        "magnitude": magnitude,
        "raw": raw,
    }


def shift_current_widths(point, settings):
    """The adaptive Gaussian widths (eV) of a :func:`shift_current_point`'s pairs."""
    velocities = np.diagonal(point["raw"]["velocities"], axis1=1, axis2=2).real.T
    cell_changes = (velocities[:, None] - velocities[None, :]) @ settings.spacing.T
    return np.clip(
        settings.adaptive_scale * np.linalg.norm(cell_changes, axis=-1) / np.sqrt(12),
        settings.adaptive_min,
        settings.adaptive_max,
    )


def shift_current_spectrum(point, settings, frequency_batch):
    """The unconverted conductivity of one :func:`shift_current_point` at every ``settings.omega``.

    Shape ``(len(omega), 3, 3, 3)``; :func:`shift_current` multiplies the k-sum
    by its conversion to microA/V^2. ``frequency_batch`` bounds the frequencies
    held at once.
    """
    omega, smearing = settings.omega, settings.smearing
    gap, factor, integrand = point["gap"], point["factor"], point["integrand"]
    width = shift_current_widths(point, settings) if smearing == "adaptive" else None
    bin_width = settings.bin_width
    # Without smearing each transition's row comes from one integer index (histogram_rows), so a transition on a bin
    # edge lands in exactly one row; a test of each row's bounds in floating point could drop it or count it twice.
    rows = histogram_rows(gap, settings) if smearing == "none" else None
    answer = np.empty((len(omega), 3, 3, 3))
    for start in range(0, len(omega), frequency_batch):
        stop = start + frequency_batch
        if rows is not None:
            lines = (np.arange(start, min(stop, len(omega)))[:, None, None] == rows) / bin_width
        else:
            difference = omega[start:stop, None, None] - gap
            if smearing == "none" and settings.bin_rows == "above":
                lines = ((difference >= -bin_width) & (difference < 0)) / bin_width
            elif smearing == "none":
                lines = ((difference >= -bin_width / 2) & (difference < bin_width / 2)) / bin_width
            elif smearing == "adaptive":
                lines = _delta(difference, width, "gaussian")
            else:
                lines = _delta(difference, settings.eta, smearing)
        lines = lines * factor
        answer[start:stop] = np.einsum("wnm,abcnm->wabc", lines, integrand)
    return answer


def shift_current(
    model,
    omega,
    *,
    eta=0.05,
    chemical_potential=None,
    temperature_kelvin=0.0,
    grid=(8, 8, 8),
    kpoints=None,
    weights=None,
    scissors=0.0,
    degeneracy_tol=None,
    smearing="lorentzian",
    occupied_bands=None,
    band_pairs=None,
    method="analytic",
    scissors_occupied_bands=None,
    bin_width=None,
    adaptive_scale=1.0,
    adaptive_min=1e-4,
    adaptive_max=1.0,
    adaptive_spacing=None,
    integration=None,
    execution=None,
    checkpoint=None,
):
    """Resonant dc shift conductivity sigma_abc(0;w,-w), microA/V^2.

    The optical input indices b,c are symmetric. The shift-vector convention
    is R_nm= -partial(arg r_nm)+A_nn-A_mm; electron charge is -e.
    """
    from .integration import integrate_unit_box, nested_observable, validate_integration

    controls = validate_integration(integration)
    if controls.get("threshold_quantity") == "curvature":
        raise ValueError("shift-current thresholds use response units microA/V^2, not curvature")
    if controls.get("method") == "adaptive":
        if kpoints is not None or weights is not None:
            raise ValueError("adaptive shift-current integration requires a grid")
        import inspect

        values = locals().copy()
        arguments = {
            key: values[key]
            for key in inspect.signature(shift_current).parameters
            if key not in {"model", "omega", "grid", "integration"}
        }
        return nested_observable(
            lambda refined: shift_current(model, omega, grid=refined, **arguments),
            grid,
            controls,
            "shift_current",
            checkpoint=checkpoint,
        )
    omega, mu, points, weight, metadata = _settings(
        model,
        omega,
        eta,
        chemical_potential,
        temperature_kelvin,
        grid,
        kpoints,
        weights,
        scissors,
        degeneracy_tol,
    )
    settings = shift_current_settings(
        model,
        omega,
        mu,
        eta=eta,
        temperature_kelvin=temperature_kelvin,
        grid=grid,
        kpoints=kpoints,
        scissors=scissors,
        degeneracy_tol=degeneracy_tol,
        smearing=smearing,
        occupied_bands=occupied_bands,
        band_pairs=band_pairs,
        method=method,
        scissors_occupied_bands=scissors_occupied_bands,
        bin_width=bin_width,
        adaptive_scale=adaptive_scale,
        adaptive_min=adaptive_min,
        adaptive_max=adaptive_max,
        adaptive_spacing=adaptive_spacing,
    )
    bin_width = settings.bin_width
    options = (execution or getattr(model, "execution", None) or ExecutionOptions()).resolved()
    frequency_batch = _frequency_batch(model, len(omega), options, 200, 2, 64)

    def point_response(k):
        return shift_current_spectrum(shift_current_point(model, k, settings), settings, frequency_batch)

    bytes_per_point = 16 * (model.nbnd**2 * (200 + 2 * frequency_batch) + 27 * len(omega))
    conversion = -np.pi * E_CHARGE**2 / HBAR * 1e6 * spin_degeneracy(model) / volume(model)
    if controls.get("method") in {"threshold", "cubature"}:
        if kpoints is not None or weights is not None:
            raise ValueError(
                "local shift-current integration requires a grid without explicit kpoints/weights"
            )
        integral = integrate_unit_box(
            lambda points: conversion * np.asarray(map_points(model, points, point_response, options)),
            grid,
            controls,
            namespace="shift_current",
            checkpoint=checkpoint,
        )
        tensor = integral.value.real
        metadata["integration"] = integral.metadata
    else:
        tensor = (
            _weighted_sum(
                model, points, weight, point_response, (len(omega), 3, 3, 3), options, bytes_per_point
            ).real
            * conversion
        )
    return _result(
        omega,
        tensor,
        "shift_current",
        "microA/V^2",
        {
            **metadata,
            "formula": "Sipe-Shkrebtii resonant generalized-dipole expression",
            "smearing": smearing,
            "method": method,
            "occupied_bands": occupied_bands,
            "band_pairs": None if band_pairs is None else np.asarray(band_pairs).tolist(),
            "scissors_occupied_bands": scissors_occupied_bands,
            "bin_width_eV": bin_width,
            "adaptive_width_definition": "Gaussian stddev from RMS transition change across reciprocal cell"
            if smearing == "adaptive"
            else None,
            "electron_charge": "-e",
            "incoming_frequencies": "(omega,-omega)",
        },
    )


def cpge(
    model,
    omega,
    *,
    eta=0.05,
    chemical_potential=None,
    temperature_kelvin=0.0,
    grid=(8, 8, 8),
    kpoints=None,
    weights=None,
    scissors=0.0,
    degeneracy_tol=None,
    smearing="lorentzian",
    relaxation_time_seconds=None,
    execution=None,
):
    """Circular injection-current rate, complex A/(V^2 s).

    dj_a/dt=cpge_abc*E_b*conj(E_c). The tensor is purely imaginary and
    antisymmetric in b,c. ``helicity_rate`` is the equivalent real tensor for
    dj_a/dt=helicity_rate_ab*[i E cross conj(E)]_b. A supplied positive
    relaxation time also yields the steady coefficient in microA/V^2.
    """
    omega, mu, points, weight, metadata = _settings(
        model,
        omega,
        eta,
        chemical_potential,
        temperature_kelvin,
        grid,
        kpoints,
        weights,
        scissors,
        degeneracy_tol,
    )
    _delta(np.array([0.0]), eta, smearing)
    options = (execution or getattr(model, "execution", None) or ExecutionOptions()).resolved()
    frequency_batch = _frequency_batch(model, len(omega), options, 90, 2, 64)
    if relaxation_time_seconds is not None and (
        not np.isfinite(relaxation_time_seconds) or relaxation_time_seconds <= 0
    ):
        raise ValueError("relaxation_time_seconds must be positive and finite")

    def point_response(k):
        raw = band_geometry(model, k, degeneracy_tol)
        data = _scissor_geometry(raw, mu, scissors)
        energy = data["energies"]
        connection = data["connections"]
        f, _, _ = _occupation_derivatives(energy, mu, temperature_kelvin, eta)
        gap = energy[None, :] - energy[:, None]
        block = (np.abs(gap) <= raw["degeneracy_tol"]) & (
            raw["band_channels"][:, None] == raw["band_channels"][None, :]
        )
        block_velocity = data["velocities"] * block[None]
        factor = (f[:, None] - f[None, :]) * (gap > raw["degeneracy_tol"])
        velocity_commutator = np.einsum("cnl,alm->acnm", connection, block_velocity, optimize=True)
        velocity_commutator -= np.einsum("anl,clm->acnm", block_velocity, connection, optimize=True)
        circular = 1j * np.einsum("bmn,acnm->abcnm", connection, velocity_commutator).imag
        circular = 0.5 * (circular - circular.swapaxes(1, 2))
        answer = np.empty((len(omega), 3, 3, 3), complex)
        for start in range(0, len(omega), frequency_batch):
            stop = start + frequency_batch
            lines = _delta(omega[start:stop, None, None] - gap, eta, smearing) * factor
            answer[start:stop] = np.einsum("wnm,abcnm->wabc", lines, circular)
        return answer

    bytes_per_point = 16 * (model.nbnd**2 * (90 + 2 * frequency_batch) + 27 * len(omega))
    tensor = _weighted_sum(
        model, points, weight, point_response, (len(omega), 3, 3, 3), options, bytes_per_point
    )
    tensor *= -2 * np.pi * E_CHARGE**3 / HBAR**2 * spin_degeneracy(model) / volume(model)
    helicity = np.stack((tensor[:, :, 1, 2].imag, tensor[:, :, 2, 0].imag, tensor[:, :, 0, 1].imag), axis=-1)
    arrays = {"omega": omega, "cpge": tensor, "helicity_rate": helicity}
    dims = {
        "omega": ("omega",),
        "cpge": ("omega", "cartesian_a", "cartesian_b", "cartesian_c"),
        "helicity_rate": ("omega", "cartesian_a", "cartesian_b"),
    }
    units = {"omega": "eV", "cpge": "A/(V^2 s)", "helicity_rate": "A/(V^2 s)"}
    if relaxation_time_seconds is not None:
        arrays["steady_cpge"] = tensor * relaxation_time_seconds * 1e6
        dims["steady_cpge"] = dims["cpge"]
        units["steady_cpge"] = "microA/V^2"
    return ObservableResult(
        arrays,
        dims,
        units,
        {
            **metadata,
            "formula": "circular part of Fermi-golden-rule injection current",
            "smearing": smearing,
            "relaxation_time_seconds": relaxation_time_seconds,
            "field_convention": "dj/dt=cpge:E:conj(E); helicity=i E cross conj(E)",
        },
    )


# The four tensors of one photocurrent pass: the two linear-light ones, even in the photon energy, take
# the antiresonant line delta(omega + E) with a plus sign; the two circular ones, odd, with a minus.
_STACK = ("shift_current", "magnetic_injection_current", "magnetic_shift_current", "cpge")
_NEGLIGIBLE_FACTOR = 1e-14
PHOTOCURRENT_TENSORS = ("shift_current", "magnetic_shift_current", "cpge", "magnetic_injection_current")
_PHOTOCURRENT_UNITS = {
    "shift_current": "microA/V^2",
    "magnetic_shift_current": "microA/V^2",
    "cpge": "A/(V^2 s)",
    "magnetic_injection_current": "A/(V^2 s)",
}
_PHOTOCURRENT_CONVENTIONS = {
    "shift_current": "sigma^abc, symmetric in b,c: J^a = 2 sigma^abc Re(E^b E^c*); Wang-Qian sigma_NSC",
    "magnetic_shift_current": (
        "mu^abc, antisymmetric in b,c: J^a = 2 mu^abc Im(E^b E^c*); Wang-Qian sigma_MSC = -i mu; "
        "also called the gyration current"
    ),
    "cpge": "dJ^a/dt = cpge^abc E^b E^c* (imaginary, antisymmetric in b,c); Wang-Qian eta_NIC = cpge/2",
    "magnetic_injection_current": (
        "L^abc, symmetric in b,c: dJ^a/dt = L^abc Re(E^b E^c*); Wang-Qian eta_MIC = L/2; "
        "also called the linear injection current"
    ),
}
_CARTESIAN = "xyz"


@dataclass(frozen=True)
class PhotocurrentSettings:
    """The validated per-k settings of :func:`photocurrent` (see :func:`photocurrent_settings`)."""

    omega: np.ndarray
    mu: float
    temperature_kelvin: float
    eta: float
    smearing: str
    scissors: float
    degeneracy_tol: float | None
    occupied_bands: Any
    band_pairs: Any
    method: str
    scissors_occupied_bands: Any
    include_antiresonant: bool
    accumulation: str
    bin_width: float | None
    transition_cutoff: float | None
    kmap_omegas: np.ndarray | None
    # The zero-based (occupied, empty) pairs the k-maps keep, None for every line.
    kmap_band_pairs: Any = None
    # (stack index, flattened abc index, tensor, component) of each recorded k-map column.
    kmap_columns: tuple = ()

    @property
    def bin_count(self):
        """The transition-energy bins of a binned pass: every selected line falls between two of them."""
        if self.accumulation != "binned" or self.transition_cutoff is None or self.bin_width is None:
            return None
        return int(np.floor(self.transition_cutoff / self.bin_width)) + 2


def _kmap_columns(components):
    columns = []
    for name, labels in dict(components).items():
        if name not in _STACK:
            raise ValueError(f"kmap_components names an unknown photocurrent tensor: {name}")
        for label in labels:
            label = str(label)
            if len(label) != 3 or set(label) - set(_CARTESIAN):
                raise ValueError("kmap components are three Cartesian letters, such as 'xxy'")
            a, b, c = (_CARTESIAN.index(letter) for letter in label)
            columns.append((_STACK.index(name), 9 * a + 3 * b + c, name, label))
    if not columns:
        raise ValueError("kmap_components must name at least one component")
    order = {name: index for index, name in enumerate(PHOTOCURRENT_TENSORS)}
    return tuple(sorted(columns, key=lambda column: order[column[2]]))


def photocurrent_settings(
    model,
    omega,
    mu,
    *,
    eta,
    smearing="lorentzian",
    temperature_kelvin=0.0,
    scissors=0.0,
    degeneracy_tol=None,
    occupied_bands=None,
    band_pairs=None,
    method="analytic",
    scissors_occupied_bands=None,
    include_antiresonant=True,
    accumulation="direct",
    bin_width=None,
    transition_cutoff=None,
    kmap_omegas=None,
    kmap_components=None,
    kmap_band_pairs=None,
):
    """Validate the photocurrent options for the resolved ``omega`` and ``mu``; errors name the problem.

    A binned pass without ``bin_width`` takes eta/10, which moves a Lorentzian peak by at most
    (bin_width/eta)^2/4 of its height, and without ``transition_cutoff`` keeps the lines up to the
    largest photon energy of the spectrum and the k-maps plus 100 eta (Lorentzian) or 8 eta
    (Gaussian). A direct pass keeps every line unless ``transition_cutoff`` is given; lines above
    it are left out of the spectrum and the k-maps alike.
    """
    omega = np.asarray(omega, dtype=float)
    if method not in {"analytic", "sum_over_states", "sternheimer"}:
        raise ValueError("photocurrent method must be analytic, sum_over_states, or sternheimer")
    if occupied_bands is not None and temperature_kelvin:
        raise ValueError("explicit occupied_bands requires zero temperature")
    if smearing not in {"lorentzian", "gaussian"}:
        raise ValueError("photocurrent smearing must be lorentzian or gaussian")
    if accumulation not in {"direct", "binned"}:
        raise ValueError("accumulation must be direct or binned")
    if transition_cutoff is not None and (not np.isfinite(transition_cutoff) or transition_cutoff <= 0):
        raise ValueError("transition_cutoff must be a finite positive energy in eV")
    columns: tuple = ()
    if (kmap_omegas is None) != (kmap_components is None):
        raise ValueError("k-maps need both kmap_omegas and kmap_components")
    if kmap_omegas is not None:
        kmap_omegas = np.atleast_1d(np.asarray(kmap_omegas, dtype=float))
        if kmap_omegas.ndim != 1 or not len(kmap_omegas) or not np.isfinite(kmap_omegas).all():
            raise ValueError("kmap_omegas must be a nonempty finite photon-energy sequence in eV")
        if np.any(kmap_omegas < 0):
            raise ValueError("kmap_omegas must be nonnegative photon energies in eV")
        columns = _kmap_columns(kmap_components)
    elif kmap_band_pairs is not None:
        raise ValueError("kmap_band_pairs applies to k-maps: give kmap_omegas and kmap_components")
    if kmap_band_pairs is not None:
        kmap_band_pairs = np.asarray(kmap_band_pairs)
        if (
            kmap_band_pairs.dtype.kind not in "iu"
            or kmap_band_pairs.size == 0
            or kmap_band_pairs.shape[1:] != (2,)
        ):
            raise ValueError("kmap_band_pairs must be zero-based (occupied, empty) index pairs")
        if np.any(kmap_band_pairs < 0):
            raise ValueError("kmap_band_pairs must be zero-based (occupied, empty) index pairs")
    if accumulation == "binned":
        bin_width = eta / 10 if bin_width is None else bin_width
        if not np.isfinite(bin_width) or bin_width <= 0:
            raise ValueError("bin_width must be finite and positive in eV")
        if transition_cutoff is None:
            # The highest photon energy asked for, spectrum or map, plus the line shape's reach.
            top = np.max(omega) if kmap_omegas is None else max(np.max(omega), np.max(kmap_omegas))
            transition_cutoff = float(top) + (100 if smearing == "lorentzian" else 8) * eta
    elif bin_width is not None:
        raise ValueError("bin_width applies to binned accumulation only")
    return PhotocurrentSettings(
        omega=omega,
        mu=float(mu),
        temperature_kelvin=float(temperature_kelvin),
        eta=float(eta),
        smearing=smearing,
        scissors=scissors,
        degeneracy_tol=degeneracy_tol,
        occupied_bands=occupied_bands,
        band_pairs=band_pairs,
        method=method,
        scissors_occupied_bands=scissors_occupied_bands,
        include_antiresonant=bool(include_antiresonant),
        accumulation=accumulation,
        bin_width=None if bin_width is None else float(bin_width),
        transition_cutoff=None if transition_cutoff is None else float(transition_cutoff),
        kmap_omegas=kmap_omegas,
        kmap_band_pairs=kmap_band_pairs,
        kmap_columns=columns,
    )


def _mapped_lines(data, settings, n, m):
    """Which of the lines n -> m the k-maps keep: ``kmap_band_pairs``, with the whole blocks they touch."""
    label = np.empty(len(data["energies"]), dtype=int)
    for number, block in enumerate(energy_blocks(data)):
        label[block] = number
    if settings.kmap_band_pairs.max() >= len(label):
        raise ValueError("kmap_band_pairs exceed the model's bands")
    chosen = label[settings.kmap_band_pairs]
    size = len(label)
    return np.isin(label[n] * size + label[m], chosen[:, 0] * size + chosen[:, 1])


def _block_levels(energy, channels, tolerance):
    """Each band's level on the transition lines, and the widest spread of a block's own levels (eV).

    A block of levels within the degeneracy tolerance sits at its mean: a splitting the tolerance
    does not resolve then moves no line, and the block's trace stays gauge invariant.
    """
    levels = np.array(energy, dtype=float)
    widest = 0.0
    blocks = energy_blocks({"energies": levels, "band_channels": channels, "degeneracy_tol": tolerance})
    for block in blocks:
        if len(block) > 1:
            spread = float(np.ptp(levels[block]))
            if spread > 0:
                levels[block] = np.mean(levels[block])
                widest = max(widest, spread)
    return levels, widest


def photocurrent_point(model, k, settings):
    """The resonant transitions of one k-point and the four photocurrent integrands on them.

    Returns ``energies`` (the scissored levels, eV), ``levels`` (their values on the transition lines:
    a degenerate block at its mean), ``pairs`` (occupied ``n``, empty ``m``), ``gap`` (``E_m - E_n``),
    ``factor`` (``f_n - f_m``), ``integrands[t, abc, pair]`` in the order ``shift_current``,
    ``magnetic_injection_current``, ``magnetic_shift_current``, ``cpge`` (Angstrom^3, then eV
    Angstrom^3 for the two injection currents), ``splitting`` (the widest spread of a block's own
    levels, eV), ``mapped`` (the lines ``kmap_band_pairs`` keeps, None for all) and the unscissored
    geometry ``raw``.

    With ``P = r^b_mn r^c_nm;a`` and ``X = r^b_mn [r^c, v^a]_nm`` (``v`` the band velocity matrix
    within degenerate blocks) the integrands are ``Im P`` symmetrized and ``Re X`` symmetrized in
    b, c, then ``Re P`` and ``Im X`` antisymmetrized: traces over degenerate blocks, so invariant
    under rotations within each block.
    """
    first = derivatives(model, k)
    raw = band_geometry(model, k, settings.degeneracy_tol, first=first)
    if settings.method == "sternheimer":
        raw = _sternheimer_geometry(model, k, raw)
    gradient, _, _ = _differentiated_geometry(model, k, raw, first)
    mu = settings.mu
    occupied: Any = None
    pair_mask: Any = True
    if settings.occupied_bands is not None or settings.band_pairs is not None:
        occupied = _occupied_manifold(raw, settings.occupied_bands, mu)
        pair_mask = _transition_selection(raw, settings.band_pairs, occupied)
    count = (
        settings.occupied_bands
        if settings.scissors_occupied_bands is None
        else settings.scissors_occupied_bands
    )
    tolerance, channels = raw["degeneracy_tol"], raw["band_channels"]
    conduction: Any = None
    if count is None and settings.scissors:
        # A block the chemical potential would split moves by its mean level, so it stays one block.
        conduction = _block_levels(raw["energies"], channels, tolerance)[0] >= mu
    data = _scissor_geometry(raw, mu, settings.scissors, count, conduction)
    energy, connection = data["energies"], data["connections"]
    same_level = np.abs(energy[None, :] - energy[:, None]) <= tolerance
    block = same_level & (channels[:, None] == channels[None, :])
    block_connection = connection * block[None]
    generalized = gradient - 1j * (
        np.einsum("anl,blm->abnm", block_connection, connection, optimize=True)
        - np.einsum("bnl,alm->abnm", connection, block_connection, optimize=True)
    )
    block_velocity = data["velocities"] * block[None]
    commutator = np.einsum("cnl,alm->acnm", connection, block_velocity, optimize=True)
    commutator -= np.einsum("anl,clm->acnm", block_velocity, connection, optimize=True)
    levels, splitting = _block_levels(energy, channels, tolerance)
    if settings.occupied_bands is not None:
        f = occupied.astype(float)
    else:
        # From the block levels: a block the chemical potential would split, at any tolerance,
        # fills or empties as one, so no transition runs inside it.
        f, _, _ = _occupation_derivatives(levels, mu, settings.temperature_kelvin, settings.eta)
    line_gap = levels[None, :] - levels[:, None]
    factor = (f[:, None] - f[None, :]) * (line_gap > tolerance) * pair_mask
    # Thermal tails far from mu leave factors at round-off; a block pair shares its factor.
    selected = np.abs(factor) > _NEGLIGIBLE_FACTOR
    if settings.transition_cutoff is not None:
        selected &= line_gap <= settings.transition_cutoff
    n, m = np.nonzero(selected)
    dipole = connection[:, m, n]
    shift = np.einsum("bp,acp->abcp", dipole, generalized[:, :, n, m])
    injection = np.einsum("bp,acp->abcp", dipole, commutator[:, :, n, m])
    integrands = np.stack(
        (
            0.5 * (shift + shift.swapaxes(1, 2)).imag,
            0.5 * (injection + injection.swapaxes(1, 2)).real,
            0.5 * (shift - shift.swapaxes(1, 2)).real,
            0.5 * (injection - injection.swapaxes(1, 2)).imag,
        )
    ).reshape(4, 27, len(n))
    return {
        "energies": energy,
        "levels": levels,
        "mapped": None if settings.kmap_band_pairs is None else _mapped_lines(raw, settings, n, m),
        "pairs": np.stack((n, m), axis=1),
        "gap": line_gap[n, m],
        "factor": factor[n, m],
        "integrands": integrands,
        "splitting": splitting,
        "raw": raw,
    }


def _line_sums(omega, energies, weighted, settings, frequency_batch):
    """Sum ``weighted[t, abc, line]`` over lines at ``energies``, each tensor with its own kernel.

    Shape ``(omega, 4, 27)``.
    """
    answer = np.empty((len(omega), 4, 27))
    even = weighted[:2].reshape(54, -1).T
    odd = weighted[2:].reshape(54, -1).T
    for start in range(0, len(omega), frequency_batch):
        stop = start + frequency_batch
        resonant = _delta(omega[start:stop, None] - energies[None, :], settings.eta, settings.smearing)
        if settings.include_antiresonant:
            mirrored = _delta(omega[start:stop, None] + energies[None, :], settings.eta, settings.smearing)
            answer[start:stop, :2] = ((resonant + mirrored) @ even).reshape(-1, 2, 27)
            answer[start:stop, 2:] = ((resonant - mirrored) @ odd).reshape(-1, 2, 27)
        else:
            answer[start:stop] = (resonant @ np.concatenate((even, odd), axis=1)).reshape(-1, 4, 27)
    return answer


def _bin_deposit(gap, weighted, settings):
    """Share each line between the two transition-energy bins around it, keeping its weight and mean."""
    from scipy.sparse import csr_matrix

    count = settings.bin_count
    position = gap / settings.bin_width
    lower = np.floor(position).astype(int)
    upper_share = position - lower
    deposit = csr_matrix(
        (
            np.concatenate((1 - upper_share, upper_share)),
            (np.concatenate((lower, lower + 1)), np.tile(np.arange(len(gap)), 2)),
        ),
        shape=(count, len(gap)),
    )
    return np.asarray(deposit @ weighted.reshape(108, -1).T).reshape(count, 4, 27)


def photocurrent_values(point, settings, frequency_batch):
    """The unconverted contributions of one :func:`photocurrent_point`, shape ``(rows, 4, 27)``.

    Rows are ``settings.omega`` for a direct pass and the transition-energy bins of a binned one,
    which :func:`photocurrent` broadens once after the k-sum.
    """
    weighted = point["integrands"] * point["factor"]
    if settings.accumulation == "binned":
        return _bin_deposit(point["gap"], weighted, settings)
    return _line_sums(settings.omega, point["gap"], weighted, settings, frequency_batch)


def _kmap_row(point, settings):
    weighted = point["integrands"] * point["factor"]
    if point["mapped"] is not None:
        weighted = weighted * point["mapped"]
    sums = _line_sums(settings.kmap_omegas, point["gap"], weighted, settings, len(settings.kmap_omegas))
    return np.stack([sums[:, column[0], column[1]] for column in settings.kmap_columns], axis=-1)


def _photocurrent_task(model, points, weights, half, settings, frequency_batch, execution):
    rows = settings.bin_count if settings.accumulation == "binned" else len(settings.omega)
    total = np.zeros((rows, 4, 27))
    coarse = None if half is None else np.zeros((rows, 4, 27))
    maps: list[Any] | None = [] if settings.kmap_columns else None
    splitting = np.empty(len(points))
    with point_execution(execution):
        for index, k in enumerate(points):
            point = photocurrent_point(model, k, settings)
            values = photocurrent_values(point, settings, frequency_batch)
            total += weights[index] * values
            if coarse is not None and half[index]:
                coarse += half[index] * weights[index] * values
            if maps is not None:
                maps.append(_kmap_row(point, settings))
            splitting[index] = point["splitting"]
    return total, coarse, None if maps is None else np.asarray(maps), splitting


def _photocurrent_sum(model, points, weight, half, settings, options, frequency_batch):
    """The k-sums of a photocurrent pass, reduced task by task in order."""
    largest = options.bounded_batch_size(1024 * model.nbnd**2)
    inner = ExecutionOptions(
        workers=1,
        batch_size=options.batch_size,
        native_threads=options.native_threads,
        memory_mb=None if options.memory_mb is None else options.memory_mb / options.workers,
    )
    size = min(largest, max(1, math.ceil(len(points) / (TASKS_PER_WORKER * options.workers))))
    tasks = [
        (
            model,
            points[start : start + size],
            weight[start : start + size],
            None if half is None else half[start : start + size],
            settings,
            frequency_batch,
            inner,
        )
        for start in range(0, len(points), size)
    ]
    total: Any = None
    coarse: Any = None
    maps: list[Any] = []
    splitting: list[Any] = []
    results = _iterate_tasks(_photocurrent_task, tasks, options)
    for task_total, task_coarse, task_maps, task_splitting in results:
        total = task_total if total is None else total + task_total
        if task_coarse is not None:
            coarse = task_coarse if coarse is None else coarse + task_coarse
        if task_maps is not None:
            maps.append(task_maps)
        splitting.append(task_splitting)
    return total, coarse, (np.concatenate(maps) if maps else None), np.concatenate(splitting)


def _half_mesh(points, weight, grid, convergence_grid):
    """Each point's weight factor on the half mesh (2^d on it, 0 off it) and the half grid, or (None, None).

    The half mesh keeps the even indices of a Gamma-origin grid with even counts. Summed in the same
    pass, it gives each tensor's coarse estimate: its distance from the full sum measures convergence.
    ``grid`` is the sampled grid of a run without explicit kpoints.
    """
    explicit = convergence_grid is not None
    if explicit and grid is not None:
        raise ValueError("convergence_grid is for explicit kpoints; a grid run halves its own grid")
    source = convergence_grid if explicit else grid
    if source is None:
        return None, None
    counts = np.asarray(source)
    if counts.shape != (3,) or not np.equal(counts, np.round(counts)).all() or np.any(counts < 1):
        raise ValueError("convergence_grid must contain three positive integers")
    counts = counts.astype(int)
    active = counts > 1
    if not active.any() or np.any(counts[active] % 2):
        if explicit:
            raise ValueError("convergence_grid needs even point counts along its sampled axes")
        return None, None
    if np.ptp(weight) > 1e-12 * np.max(weight):
        if explicit:
            raise ValueError("the half-mesh estimate needs uniform k-point weights")
        return None, None
    index = np.asarray(points, float) * counts
    nearest = np.round(index)
    if np.max(np.abs(index - nearest)) > 1e-6:
        raise ValueError("kpoints must lie on convergence_grid")
    on = np.all(np.mod(nearest[:, active].astype(int), 2) == 0, axis=1)
    return np.where(on, 2.0 ** int(active.sum()), 0.0), np.where(active, counts // 2, 1).tolist()


def _film_axis(sheet_axis):
    if sheet_axis is None:
        return None
    if isinstance(sheet_axis, bool) or sheet_axis not in (0, 1, 2):
        raise ValueError("sheet_axis must be 0, 1 or 2")
    return int(sheet_axis)


def photocurrent(
    model,
    omega,
    *,
    eta=0.05,
    smearing="lorentzian",
    chemical_potential=None,
    temperature_kelvin=0.0,
    grid=(8, 8, 8),
    kpoints=None,
    weights=None,
    scissors=0.0,
    degeneracy_tol=None,
    occupied_bands=None,
    band_pairs=None,
    method="analytic",
    scissors_occupied_bands=None,
    include_antiresonant=True,
    accumulation="direct",
    bin_width=None,
    transition_cutoff=None,
    kmap_omegas=None,
    kmap_components=None,
    kmap_band_pairs=None,
    convergence_grid=None,
    sheet_axis=None,
    execution=None,
):
    """Normal and magnetic shift and injection currents from one pass over the k-points.

    Returns, for E(t) = E e^{-i omega t} + c.c. and electron charge -e:

    - ``shift_current`` sigma (microA/V^2, symmetric in b, c): J^a = 2 sigma^abc Re(E^b E^c*);
    - ``magnetic_shift_current`` mu (microA/V^2, antisymmetric): J^a = 2 mu^abc Im(E^b E^c*);
    - ``cpge`` (A/(V^2 s), imaginary and antisymmetric) and ``helicity_rate`` as :func:`cpge`;
    - ``magnetic_injection_current`` L (A/(V^2 s), symmetric): dJ^a/dt = L^abc Re(E^b E^c*).

    The magnetic pair needs broken time reversal and vanishes for a time-reversal-symmetric model;
    under PT only the magnetic pair survives. In Wang and Qian's convention (npj Comput. Mater. 6,
    199) sigma_NSC = sigma, sigma_MSC = -i mu, eta_NIC = cpge/2 and eta_MIC = L/2.

    ``include_antiresonant`` adds each line's delta(omega + E), even in omega for the linear-light
    tensors and odd for the circular ones; without it ``shift_current`` and ``cpge`` are those of
    :func:`shift_current` and :func:`cpge`. ``degeneracy_tol="auto"`` takes eta/2: levels the
    broadening cannot resolve form one block, on its mean level. ``accumulation="binned"`` shares
    each line between transition-energy bins of ``bin_width`` and broadens once after the k-sum.

    On an even Gamma-origin grid (or kpoints that are ``convergence_grid`` or a tile of it, with
    uniform weights) the half mesh is summed in the same pass into ``<tensor>_coarse``. For a film,
    ``sheet_axis`` (the lattice axis across the vacuum) adds ``sheet_<tensor>``: the value times
    the cell volume over the in-plane area, in nm times the tensor's unit. ``kmap_omegas`` with
    ``kmap_components`` (a mapping from tensor names to components such as ``"xxx"``) records
    each k-point's contribution at those photon energies (the imaginary part for ``cpge``), so
    its weighted mean is the tensor. ``kmap_band_pairs``, zero-based (occupied, empty) pairs, limits
    the maps to those lines and the ones degenerate with them; the spectra stay whole.
    """
    if isinstance(degeneracy_tol, str):
        if degeneracy_tol != "auto":
            raise ValueError("degeneracy_tol must be a positive energy in eV, None or 'auto'")
        degeneracy_rule, degeneracy_tol = "auto: eta/2", 0.5 * eta
    else:
        degeneracy_rule = "model" if degeneracy_tol is None else "given"
    omega, mu, points, weight, metadata = _settings(
        model,
        omega,
        eta,
        chemical_potential,
        temperature_kelvin,
        grid,
        kpoints,
        weights,
        scissors,
        degeneracy_tol,
    )
    settings = photocurrent_settings(
        model,
        omega,
        mu,
        eta=eta,
        smearing=smearing,
        temperature_kelvin=temperature_kelvin,
        scissors=scissors,
        degeneracy_tol=degeneracy_tol,
        occupied_bands=occupied_bands,
        band_pairs=band_pairs,
        method=method,
        scissors_occupied_bands=scissors_occupied_bands,
        include_antiresonant=include_antiresonant,
        accumulation=accumulation,
        bin_width=bin_width,
        transition_cutoff=transition_cutoff,
        kmap_omegas=kmap_omegas,
        kmap_components=kmap_components,
        kmap_band_pairs=kmap_band_pairs,
    )
    sampled_grid = grid if kpoints is None else None
    half, half_grid = _half_mesh(points, weight, sampled_grid, convergence_grid)
    film = _film_axis(sheet_axis)
    options = (execution or getattr(model, "execution", None) or ExecutionOptions()).resolved()
    frequency_batch = _frequency_batch(model, len(omega), options, 200, 2, 64)
    total, coarse, maps, splitting = _photocurrent_sum(
        model, points, weight, half, settings, options, frequency_batch
    )
    if settings.accumulation == "binned":
        centres = np.arange(settings.bin_count) * settings.bin_width

        def broadened(histogram):
            return _line_sums(omega, centres, histogram.transpose(1, 2, 0), settings, frequency_batch)

        total = broadened(total)
        coarse = None if coarse is None else broadened(coarse)
    g, cell_volume = spin_degeneracy(model), volume(model)
    conversions = {
        "shift_current": -np.pi * E_CHARGE**2 / HBAR * 1e6 * g / cell_volume,
        "magnetic_shift_current": -np.pi * E_CHARGE**2 / HBAR * 1e6 * g / cell_volume,
        "magnetic_injection_current": -2 * np.pi * E_CHARGE**3 / HBAR**2 * g / cell_volume,
        "cpge": -2 * np.pi * E_CHARGE**3 / HBAR**2 * g / cell_volume,
    }

    def tensors(stacked):
        shaped = stacked.reshape(len(stacked), 4, 3, 3, 3)
        values = {name: shaped[:, index] * conversions[name] for index, name in enumerate(_STACK)}
        values["cpge"] = 1j * values["cpge"]
        return {name: values[name] for name in PHOTOCURRENT_TENSORS}

    tensor_dims = ("omega", "cartesian_a", "cartesian_b", "cartesian_c")
    main = tensors(total)
    arrays: dict[str, np.ndarray] = {"omega": omega, **main}
    arrays["helicity_rate"] = np.stack(
        (main["cpge"][:, :, 1, 2].imag, main["cpge"][:, :, 2, 0].imag, main["cpge"][:, :, 0, 1].imag), axis=-1
    )
    dims = {"omega": ("omega",), **dict.fromkeys(PHOTOCURRENT_TENSORS, tensor_dims)}
    dims["helicity_rate"] = ("omega", "cartesian_a", "cartesian_b")
    units = {"omega": "eV", **_PHOTOCURRENT_UNITS, "helicity_rate": "A/(V^2 s)"}
    extra: dict[str, Any] = {}
    if coarse is not None:
        for name, value in tensors(coarse).items():
            arrays[f"{name}_coarse"], dims[f"{name}_coarse"] = value, tensor_dims
            units[f"{name}_coarse"] = _PHOTOCURRENT_UNITS[name]
        extra["coarse_grid"] = half_grid
    if film is not None:
        lattice = cell(model)
        plane = [axis for axis in range(3) if axis != film]
        thickness = cell_volume / float(np.linalg.norm(np.cross(lattice[plane[0]], lattice[plane[1]])))
        for name in PHOTOCURRENT_TENSORS:
            arrays[f"sheet_{name}"] = main[name] * thickness * 0.1
            dims[f"sheet_{name}"], units[f"sheet_{name}"] = tensor_dims, "nm*" + _PHOTOCURRENT_UNITS[name]
        extra["film_normal_axis"] = film
        extra["sheet_thickness_nm"] = thickness * 0.1
        extra["film_note"] = (
            "currents along the film normal carry no physical meaning; light components along it use "
            "the model's position matrices in a cell with vacuum, an approximation"
        )
    if maps is not None:
        arrays["kmap_omega"], dims["kmap_omega"] = settings.kmap_omegas, ("kmap_omega",)
        units["kmap_omega"] = "eV"
        arrays["kmap_kpoints"], dims["kmap_kpoints"] = np.asarray(points, float), ("k", "reduced_axis")
        units["kmap_kpoints"] = "reduced"
        components: dict[str, list[str]] = {}
        for name in PHOTOCURRENT_TENSORS:
            selected = [i for i, column in enumerate(settings.kmap_columns) if column[2] == name]
            if not selected:
                continue
            arrays[f"kmap_{name}"] = maps[:, :, selected] * conversions[name]
            dims[f"kmap_{name}"] = ("k", "kmap_omega", f"{name}_component")
            units[f"kmap_{name}"] = _PHOTOCURRENT_UNITS[name]
            components[name] = [settings.kmap_columns[i][3] for i in selected]
        extra["kmap_components"] = components
    arrays["max_block_splitting"], dims["max_block_splitting"] = splitting, ("k",)
    units["max_block_splitting"] = "eV"
    return ObservableResult(
        arrays,
        dims,
        units,
        {
            **metadata,
            **extra,
            "formula": "resonant shift and injection currents with their time-odd magnetic parts",
            "conventions": _PHOTOCURRENT_CONVENTIONS,
            "field_convention": "E(t) = E exp(-i omega t) + c.c.; electron charge -e",
            "smearing": smearing,
            "method": method,
            "occupied_bands": occupied_bands,
            "band_pairs": None if band_pairs is None else np.asarray(band_pairs).tolist(),
            "scissors_occupied_bands": scissors_occupied_bands,
            "include_antiresonant": settings.include_antiresonant,
            "accumulation": settings.accumulation,
            "bin_width_eV": settings.bin_width,
            "transition_cutoff_eV": settings.transition_cutoff,
            "degeneracy_rule": degeneracy_rule,
            "degenerate_levels": "a block within the degeneracy tolerance sits at its mean level",
            "electron_charge": "-e",
            "incoming_frequencies": "(omega,-omega)",
        },
    )
