"""Tests del modelo de difusión estacionaria 1D (Actividad 1)."""

import numpy as np
import pytest

from minipde.boundary_conditions import Dirichlet, Robin
from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import (
    assemble_diffusion,
    face_conductivity,
    half_cell_sources,
    layered_conductivity,
    solve_diffusion,
)


def observed_order(h, err):
    h, err = np.asarray(h), np.asarray(err)
    return np.log(err[:-1] / err[1:]) / np.log(h[:-1] / h[1:])


# --- Solución manufacturada (caso B) -------------------------------------
H_MMS = 5.0


def k_mms(x):
    return 2.0 + np.tanh(10.0 * (x - 0.5))


def u_mms(x):
    return 1.0 + 2.0 * np.sin(3.0 * np.pi * x / 4.0)


def du_mms(x):
    return 1.5 * np.pi * np.cos(3.0 * np.pi * x / 4.0)


def q_mms(x):
    sech2 = 1.0 / np.cosh(10.0 * (x - 0.5)) ** 2
    return -15.0 * np.pi * sech2 * np.cos(3.0 * np.pi * x / 4.0) + (
        9.0 * np.pi**2 / 8.0
    ) * k_mms(x) * np.sin(3.0 * np.pi * x / 4.0)


def uinf_mms():
    return u_mms(1.0) + k_mms(1.0) * du_mms(1.0) / H_MMS


def zero(x):
    return np.zeros_like(x)


# --- 1. Ensamblaje ---------------------------------------------------------
def test_assembly_coefficients_constant_k():
    x = uniform_grid(0.0, 1.0, 5)  # dx = 0.25
    sys, kf, _, _ = assemble_diffusion(
        x,
        lambda s: 2.0 * np.ones_like(s),
        lambda s: 3.0 * np.ones_like(s),
        Dirichlet(1.0),
        Robin(h=4.0, u_inf=0.5),
    )
    dx = 0.25
    np.testing.assert_allclose(kf, 2.0)
    # Fila Dirichlet escalada por k
    assert sys.diag[0] == pytest.approx(2.0)
    assert sys.upper[0] == 0.0
    assert sys.rhs[0] == pytest.approx(2.0 * 1.0)
    # Filas interiores: [-k, 2k, -k] y dx^2 q
    np.testing.assert_allclose(sys.lower[:3], -2.0)
    np.testing.assert_allclose(sys.diag[1:4], 4.0)
    np.testing.assert_allclose(sys.upper[1:4], -2.0)
    np.testing.assert_allclose(sys.rhs[1:4], dx**2 * 3.0)


def test_assembly_symmetric_and_diagonally_dominant():
    x = uniform_grid(0.0, 1.0, 41)
    sys, _, _, _ = assemble_diffusion(x, k_mms, q_mms, Dirichlet(1.0), Robin(5.0, 0.0))
    # Simetría de las filas interiores: A[i, i+1] = A[i+1, i]
    np.testing.assert_allclose(sys.upper[1:], sys.lower[1:])
    # Dominancia diagonal (débil en el interior, estricta en Robin)
    off = np.zeros_like(sys.diag)
    off[1:] += np.abs(sys.lower)
    off[:-1] += np.abs(sys.upper)
    assert np.all(sys.diag >= off - 1e-12)
    assert sys.diag[-1] > off[-1]


def test_harmonic_halfcell_is_exact_series_resistance():
    # Interfaz en la cara entre los nodos 1 y 2 (x = 0.375 con dx = 0.25):
    # media celda de k=5 en serie con media celda de k=200.
    x = uniform_grid(0.0, 1.0, 5)
    k = layered_conductivity([0.0, 0.375, 1.0], [5.0, 200.0])
    kf = face_conductivity(x, k, "harmonic_halfcell")
    assert kf[1] == pytest.approx(2 * 5 * 200 / 205)
    # Interfaz en el nodo 1 (x = 0.25): la cara 1/2 es toda k=5 y la 3/2 toda k=200
    k2 = layered_conductivity([0.0, 0.25, 1.0], [5.0, 200.0])
    kf2 = face_conductivity(x, k2, "harmonic_halfcell")
    assert kf2[0] == pytest.approx(5.0)
    assert kf2[1] == pytest.approx(200.0)


def test_half_cell_source_does_not_leak_across_interface():
    # Fuente solo para x >= 0.5, interfaz en el nodo central.
    x = uniform_grid(0.0, 1.0, 5)
    q_minus, q_plus = half_cell_sources(x, lambda s: np.where(s >= 0.5, 10.0, 0.0))
    assert q_minus[2] == pytest.approx(0.0)
    assert q_plus[2] == pytest.approx(10.0)


# --- 2. Condiciones de contorno -------------------------------------------
def test_dirichlet_value_is_imposed():
    x = uniform_grid(0.0, 1.0, 21)
    res = solve_diffusion(x, k_mms, q_mms, Dirichlet(1.234), Robin(H_MMS, uinf_mms()))
    assert res.u[0] == pytest.approx(1.234, abs=1e-12)


def test_robin_row_coefficients():
    x = uniform_grid(0.0, 1.0, 5)
    sys, _, _, _ = assemble_diffusion(
        x,
        lambda s: 3.0 * np.ones_like(s),
        lambda s: 2.0 * np.ones_like(s),
        Dirichlet(0.0),
        Robin(h=7.0, u_inf=1.5),
    )
    dx = 0.25
    assert sys.lower[-1] == pytest.approx(-3.0)
    assert sys.diag[-1] == pytest.approx(3.0 + 7.0 * dx)
    assert sys.rhs[-1] == pytest.approx(7.0 * dx * 1.5 + 0.5 * dx**2 * 2.0)


def test_robin_constant_coefficients_parabola_is_exact():
    # k, q constantes con Dirichlet + Robin: la solución exacta es una parábola
    # y el esquema la reproduce hasta el redondeo.
    k0, q0, u0, h, uinf, L = 2.0, 5.0, 1.0, 3.0, 0.2, 1.0
    # u = u0 + B x - q0 x^2/(2 k0); B de la condición Robin
    b = (h * (uinf - u0) + q0 * L + h * q0 * L**2 / (2 * k0)) / (k0 + h * L)
    x = uniform_grid(0.0, L, 11)
    res = solve_diffusion(
        x,
        lambda s: k0 * np.ones_like(s),
        lambda s: q0 * np.ones_like(s),
        Dirichlet(u0),
        Robin(h, uinf),
    )
    exact = u0 + b * x - q0 * x**2 / (2 * k0)
    np.testing.assert_allclose(res.u, exact, atol=1e-12)


# --- 3. Casos de referencia -----------------------------------------------
def test_two_layers_without_source_is_exact():
    # Pared de dos capas (resistencias en serie), interfaz en un nodo.
    L, xi, k1, k2, u0, h, uinf = 1.0, 0.3, 5.0, 200.0, 40.0, 10.0, 70.0
    r_total = xi / k1 + (L - xi) / k2 + 1.0 / h
    flux = (u0 - uinf) / r_total  # calor que va de x=0 hacia x=L
    k = layered_conductivity([0.0, xi, L], [k1, k2])
    for n in (11, 21, 41):
        x = uniform_grid(0.0, L, n)
        res = solve_diffusion(x, k, zero, Dirichlet(u0), Robin(h, uinf))
        exact = np.where(
            x <= xi, u0 - flux * x / k1, u0 - flux * xi / k1 - flux * (x - xi) / k2
        )
        np.testing.assert_allclose(res.u, exact, atol=1e-10)


def test_manufactured_solution_second_order():
    hs, einf, e2 = [], [], []
    for n in (21, 41, 81, 161):
        x = uniform_grid(0.0, 1.0, n)
        res = solve_diffusion(x, k_mms, q_mms, Dirichlet(1.0), Robin(H_MMS, uinf_mms()))
        err = res.u - u_mms(x)
        hs.append(x[1] - x[0])
        einf.append(np.max(np.abs(err)))
        e2.append(np.sqrt(np.mean(err**2)))
    np.testing.assert_allclose(observed_order(hs, einf), 2.0, atol=0.1)
    np.testing.assert_allclose(observed_order(hs, e2), 2.0, atol=0.1)


# --- 4. Solvers, residuo y balance ----------------------------------------
@pytest.mark.parametrize("solver", ["numpy", "scipy"])
def test_thomas_matches_reference_solvers(solver):
    x = uniform_grid(0.0, 1.0, 81)
    bc = (Dirichlet(1.0), Robin(H_MMS, uinf_mms()))
    ut = solve_diffusion(x, k_mms, q_mms, *bc, solver="thomas").u
    ur = solve_diffusion(x, k_mms, q_mms, *bc, solver=solver).u
    np.testing.assert_allclose(ut, ur, rtol=1e-12, atol=1e-12)


def test_residual_and_global_balance():
    x = uniform_grid(0.0, 1.0, 81)
    res = solve_diffusion(x, k_mms, q_mms, Dirichlet(1.0), Robin(H_MMS, uinf_mms()))
    assert res.residual < 1e-12
    assert abs(res.relative_balance_defect) < 1e-10


def test_power_equals_integral_of_layered_source():
    # Fuente por capas: la potencia discreta debe ser la integral exacta.
    x = uniform_grid(0.0, 2.0, 81)
    res = solve_diffusion(
        x,
        lambda s: np.ones_like(s),
        lambda s: np.where(s >= 1.9, 4.0, 0.0),
        Dirichlet(0.0),
        Robin(1.0, 0.0),
    )
    assert res.power == pytest.approx(4.0 * 0.1, rel=1e-12)


# --- 5. Errores de entrada -------------------------------------------------
def test_invalid_inputs():
    x = uniform_grid(0.0, 1.0, 11)
    with pytest.raises(ValueError):
        face_conductivity(np.array([0.0, 0.1, 0.5, 1.0]), k_mms)
    with pytest.raises(ValueError):
        face_conductivity(x, lambda s: -np.ones_like(s))
    with pytest.raises(ValueError):
        face_conductivity(x, k_mms, method="geometric")
    with pytest.raises(ValueError):
        Robin(h=-1.0, u_inf=0.0)
    with pytest.raises(ValueError):
        solve_diffusion(x, k_mms, q_mms, Dirichlet(0.0), Robin(1.0, 0.0), solver="lu")