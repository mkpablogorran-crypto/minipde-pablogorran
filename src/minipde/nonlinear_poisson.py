"""Problema de contorno no lineal 1D resuelto con Newton amortiguado.

Ecuación:  -u'' + beta * u**3 = f  en (0, 1),  u(0) = u(1) = 0.

Discretización por diferencias finitas centradas de segundo orden sobre los
n - 2 nodos interiores (los extremos son Dirichlet y no se resuelven).
El sistema no lineal es

    R(u) = A u + beta u**3 - f = 0,

con jacobiano J(u) = A + diag(3 beta u**2). Cada paso de Newton se amortigua
con búsqueda lineal de Armijo (alpha = 1, 1/2, 1/4, ...).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve


@dataclass
class NewtonResult:
    """Resultado de la iteración de Newton."""

    x: np.ndarray  # malla completa (n puntos)
    u: np.ndarray  # solución completa, con los extremos incluidos
    history: np.ndarray  # norma RMS del residuo en cada iteración
    alphas: np.ndarray  # amortiguamiento aceptado en cada paso
    converged: bool

    @property
    def iterations(self) -> int:
        """Número de pasos de Newton realizados."""
        return len(self.history) - 1


def laplacian_1d(n: int, h: float) -> csr_matrix:
    """Matriz tridiagonal de -u'' en los n - 2 nodos interiores (formato CSR)."""
    m = n - 2
    off = -np.ones(m - 1)
    return diags([off, 2.0 * np.ones(m), off], [-1, 0, 1], format="csr") / h**2


def residual(
    matrix: csr_matrix, u: np.ndarray, beta: float, f: np.ndarray
) -> np.ndarray:
    """R(u) = A u + beta u^3 - f."""
    return matrix @ u + beta * u**3 - f


def jacobian(matrix: csr_matrix, u: np.ndarray, beta: float) -> csr_matrix:
    """J(u) = A + diag(3 beta u^2): parte lineal más la linealización de u^3."""
    return (matrix + diags(3.0 * beta * u**2, 0, format="csr")).tocsr()


def solve_nonlinear_poisson(
    f: Callable[[np.ndarray], np.ndarray],
    n: int = 101,
    beta: float = 10.0,
    tol: float = 1e-10,
    maxiter: int = 30,
    damping: bool = True,
    c_armijo: float = 1e-4,
    alpha_min: float = 2.0**-12,
    u0: np.ndarray | None = None,
) -> NewtonResult:
    """Resuelve -u'' + beta u^3 = f con Dirichlet homogéneo por Newton.

    Parameters
    ----------
    f : función del término fuente, evaluada en los nodos interiores.
    n : número total de nodos (extremos incluidos).
    beta : coeficiente de la no linealidad.
    tol : tolerancia sobre la norma RMS del residuo, ||R||_2 / sqrt(n - 2).
    maxiter : número máximo de pasos de Newton.
    damping : si es False se usa Newton puro (alpha = 1 siempre).
    c_armijo : constante de la condición ||R(u + a du)|| < (1 - c a) ||R(u)||.
    alpha_min : valor mínimo de alpha en la búsqueda lineal.
    u0 : iterante inicial en los nodos interiores (por defecto, ceros).
    """
    if n < 4:
        raise ValueError("n debe ser al menos 4")

    x = np.linspace(0.0, 1.0, n)
    h = x[1] - x[0]
    xi = x[1:-1]
    rhs = f(xi)
    matrix = laplacian_1d(n, h)

    u = np.zeros(n - 2) if u0 is None else np.asarray(u0, dtype=float).copy()
    history: list[float] = []
    alphas: list[float] = []
    converged = False

    for _ in range(maxiter + 1):
        res = residual(matrix, u, beta, rhs)
        res_norm = np.linalg.norm(res)
        history.append(res_norm / np.sqrt(n - 2))
        if history[-1] < tol:
            converged = True
            break
        if len(alphas) == maxiter:
            break

        du = spsolve(jacobian(matrix, u, beta), -res)

        alpha = 1.0
        trial = u + du
        if damping:
            while alpha > alpha_min:
                trial = u + alpha * du
                res_trial = residual(matrix, trial, beta, rhs)
                if np.linalg.norm(res_trial) < (1.0 - c_armijo * alpha) * res_norm:
                    break
                alpha *= 0.5
        u = trial
        alphas.append(alpha)

    u_full = np.zeros(n)
    u_full[1:-1] = u
    return NewtonResult(
        x=x,
        u=u_full,
        history=np.array(history),
        alphas=np.array(alphas),
        converged=converged,
    )


def manufactured_source(beta: float) -> Callable[[np.ndarray], np.ndarray]:
    """Fuente para la solución manufacturada u(x) = sin(pi x)."""

    def f(x: np.ndarray) -> np.ndarray:
        return np.pi**2 * np.sin(np.pi * x) + beta * np.sin(np.pi * x) ** 3

    return f