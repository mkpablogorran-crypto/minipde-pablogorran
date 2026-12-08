import numpy as np
import pytest

from minipde.nonlinear_poisson import (
    jacobian,
    laplacian_1d,
    manufactured_source,
    residual,
    solve_nonlinear_poisson,
)


def exact(x):
    return np.sin(np.pi * x)


def test_converges_and_matches_manufactured_solution():
    res = solve_nonlinear_poisson(manufactured_source(10.0), n=101, beta=10.0)
    assert res.converged
    assert res.history[-1] < 1e-10
    assert res.iterations <= 10
    assert np.max(np.abs(res.u - exact(res.x))) < 1e-3
    assert res.u[0] == 0.0
    assert res.u[-1] == 0.0


def test_beta_zero_is_linear_poisson_one_step():
    res = solve_nonlinear_poisson(manufactured_source(0.0), n=51, beta=0.0)
    assert res.converged
    assert res.iterations == 1


def test_jacobian_matches_finite_differences():
    n, beta = 12, 7.0
    matrix = laplacian_1d(n, 1.0 / (n - 1))
    rng = np.random.default_rng(0)
    u = rng.normal(size=n - 2)
    f = rng.normal(size=n - 2)
    v = rng.normal(size=n - 2)
    eps = 1e-6
    fd = (
        residual(matrix, u + eps * v, beta, f) - residual(matrix, u - eps * v, beta, f)
    ) / (2 * eps)
    assert np.allclose(jacobian(matrix, u, beta) @ v, fd, rtol=1e-6, atol=1e-6)


def test_quadratic_convergence():
    res = solve_nonlinear_poisson(manufactured_source(10.0), n=101, beta=10.0)
    r = res.history
    # Ratio log(r_k / r_{k-1}) / log(r_{k-1} / r_{k-2}) cerca de 2 en la fase final
    p = np.log(r[-2] / r[-3]) / np.log(r[-3] / r[-4])
    assert p > 1.6


def test_second_order_in_mesh():
    errs = []
    for n in (41, 81, 161):
        res = solve_nonlinear_poisson(manufactured_source(10.0), n=n, beta=10.0)
        errs.append(np.max(np.abs(res.u - exact(res.x))))
    orders = np.log(np.array(errs[:-1]) / np.array(errs[1:])) / np.log(2)
    assert np.all(orders > 1.9)


def test_damping_needed_for_strong_nonlinearity():
    beta = 1e4
    damped = solve_nonlinear_poisson(manufactured_source(beta), n=101, beta=beta)
    assert damped.converged
    assert damped.alphas.min() < 1.0


def test_invalid_n():
    with pytest.raises(ValueError):
        solve_nonlinear_poisson(manufactured_source(1.0), n=3)