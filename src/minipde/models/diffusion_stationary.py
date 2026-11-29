"""Difusión estacionaria 1D con conductividad variable (volúmenes finitos).

Resuelve
    -d/dx [ k(x) du/dx ] = q(x),   0 < x < L,
    u(0) = u0                       (Dirichlet),
    -k(L) u'(L) = h [u(L) - u_inf]  (Robin),
en una malla uniforme de nodos x_0 = 0, ..., x_(N-1) = L.

Discretización conservativa (balance de energía en cada celda):
- nodo interior i: celda [x_(i-1/2), x_(i+1/2)] de anchura dx;
- nodo x = L: media celda [x_(N-3/2), L] de anchura dx/2;
- flujo en una cara: F_(i+1/2) = -k_(i+1/2) (u_(i+1) - u_i) / dx;
- k en las caras: media armónica de las dos medias celdas (resistencias en
  serie), leyendo el material en el centro de cada media celda;
- fuente: media de q en cada media celda (Gauss de 2 puntos).

El resultado es un sistema tridiagonal, simétrico en el interior y
diagonalmente dominante, que se resuelve con el algoritmo de Thomas.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minipde.boundary_conditions import Dirichlet, Robin
from minipde.linear_solvers import thomas

Field = Callable[[np.ndarray], np.ndarray]

K_METHODS = ("harmonic_halfcell", "harmonic_nodes", "arithmetic")
SOLVERS = ("thomas", "numpy", "scipy")

_GAUSS = 0.5 / np.sqrt(3.0)  # posición de los puntos de Gauss (fracción)


@dataclass
class TridiagonalSystem:
    """Sistema A u = d con A tridiagonal (diagonales inferior, principal, superior)."""

    lower: np.ndarray  # longitud N-1: A[i, i-1] para i = 1..N-1
    diag: np.ndarray  # longitud N
    upper: np.ndarray  # longitud N-1: A[i, i+1] para i = 0..N-2
    rhs: np.ndarray  # longitud N

    def matvec(self, u: np.ndarray) -> np.ndarray:
        """Producto A u sin construir la matriz llena."""
        out = self.diag * u
        out[1:] += self.lower * u[:-1]
        out[:-1] += self.upper * u[1:]
        return out

    def to_dense(self) -> np.ndarray:
        n = self.diag.size
        a = np.zeros((n, n))
        a[np.arange(n), np.arange(n)] = self.diag
        a[np.arange(1, n), np.arange(n - 1)] = self.lower
        a[np.arange(n - 1), np.arange(1, n)] = self.upper
        return a

    def relative_residual(self, u: np.ndarray) -> float:
        """||A u - d||_inf / ||d||_inf."""
        r = self.matvec(u) - self.rhs
        return float(np.max(np.abs(r)) / np.max(np.abs(self.rhs)))


@dataclass
class DiffusionResult:
    """Solución discreta y diagnósticos."""

    x: np.ndarray
    u: np.ndarray
    system: TridiagonalSystem
    k_face: np.ndarray
    q_minus: np.ndarray  # media de q en la media celda izquierda de cada nodo
    q_plus: np.ndarray  # media de q en la media celda derecha de cada nodo
    residual: float  # residuo relativo ||Au - d||_inf / ||d||_inf
    power: float  # potencia generada en el dominio [W/m^2]
    flux_left: float  # calor que sale por x = 0 [W/m^2]
    flux_right: float  # calor que sale por x = L [W/m^2]

    @property
    def dx(self) -> float:
        return float(self.x[1] - self.x[0])

    @property
    def balance_defect(self) -> float:
        """Potencia generada - calor que sale (debe ser ~0)."""
        return self.power - self.flux_left - self.flux_right

    @property
    def relative_balance_defect(self) -> float:
        scale = max(abs(self.power), abs(self.flux_left), abs(self.flux_right))
        return self.balance_defect / scale if scale > 0 else self.balance_defect


def _check_grid(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 3:
        raise ValueError("Se necesita una malla 1D con al menos 3 nodos.")
    dx = x[1] - x[0]
    if dx <= 0 or not np.allclose(np.diff(x), dx, rtol=1e-10, atol=0.0):
        raise ValueError("La malla debe ser uniforme y creciente.")
    return float(dx)


def _evaluate(f: Field, points: np.ndarray) -> np.ndarray:
    """Evalúa un campo y devuelve siempre un array del tamaño de points."""
    return np.broadcast_to(np.asarray(f(points), dtype=float), points.shape).copy()


def face_conductivity(
    x: np.ndarray, k: Field, method: str = "harmonic_halfcell"
) -> np.ndarray:
    """Conductividad en las N-1 caras x_(i+1/2).

    - "harmonic_halfcell": media armónica de k leída en el centro de cada media
      celda (x_i + dx/4 y x_(i+1) - dx/4). Es la suma exacta de dos resistencias
      en serie cuando cada media celda es de un solo material.
    - "harmonic_nodes": media armónica de k en los nodos x_i y x_(i+1).
    - "arithmetic": media aritmética de k en los nodos.
    """
    dx = _check_grid(x)
    x = np.asarray(x, dtype=float)
    if method == "harmonic_halfcell":
        kl = _evaluate(k, x[:-1] + dx / 4)
        kr = _evaluate(k, x[1:] - dx / 4)
    elif method in ("harmonic_nodes", "arithmetic"):
        kn = _evaluate(k, x)
        kl, kr = kn[:-1], kn[1:]
    else:
        raise ValueError(f"Método de k desconocido: {method!r}. Opciones: {K_METHODS}")
    if np.any(kl <= 0) or np.any(kr <= 0):
        raise ValueError("La conductividad debe ser estrictamente positiva.")
    if method == "arithmetic":
        return 0.5 * (kl + kr)
    return 2.0 * kl * kr / (kl + kr)


def half_cell_sources(x: np.ndarray, q: Field) -> tuple[np.ndarray, np.ndarray]:
    """Media de q en la media celda izquierda (q_minus) y derecha (q_plus) de cada nodo.

    Se usa Gauss de 2 puntos en cada media celda: los puntos quedan dentro de
    ella, así que una interfaz situada en un nodo o en una cara no se "ve" desde
    la media celda equivocada. Es exacto para q constante por capas y de orden 4
    para q suave.
    """
    dx = _check_grid(x)
    x = np.asarray(x, dtype=float)
    half = dx / 2

    def mean(a: np.ndarray) -> np.ndarray:
        mid = a + half / 2
        r = _GAUSS * half
        return 0.5 * (_evaluate(q, mid - r) + _evaluate(q, mid + r))

    q_minus = np.zeros_like(x)
    q_plus = np.zeros_like(x)
    q_minus[1:] = mean(x[1:] - half)
    q_plus[:-1] = mean(x[:-1])
    return q_minus, q_plus


def assemble_diffusion(
    x: np.ndarray,
    k: Field,
    q: Field,
    left: Dirichlet,
    right: Robin,
    k_method: str = "harmonic_halfcell",
) -> tuple[TridiagonalSystem, np.ndarray, np.ndarray, np.ndarray]:
    """Monta el sistema tridiagonal. Devuelve (sistema, k_face, q_minus, q_plus).

    Filas (todas multiplicadas para que sean del orden de k):
      i = 0      : k_(1/2) u_0 = k_(1/2) u0
      0 < i < N-1: -k_(i-1/2) u_(i-1) + (k_(i-1/2) + k_(i+1/2)) u_i - k_(i+1/2) u_(i+1)
                   = dx^2 (q_minus_i + q_plus_i) / 2
      i = N-1    : -k_(N-3/2) u_(N-2) + (k_(N-3/2) + h dx) u_(N-1)
                   = h dx u_inf + dx^2 q_minus_(N-1) / 2
    """
    if not isinstance(left, Dirichlet) or not isinstance(right, Robin):
        raise TypeError("Este modelo usa Dirichlet en x = 0 y Robin en x = L.")
    dx = _check_grid(x)
    x = np.asarray(x, dtype=float)
    n = x.size
    kf = face_conductivity(x, k, k_method)
    q_minus, q_plus = half_cell_sources(x, q)

    lower = np.zeros(n - 1)
    diag = np.zeros(n)
    upper = np.zeros(n - 1)
    rhs = np.zeros(n)

    diag[0], rhs[0] = left.row(kf[0])

    i = np.arange(1, n - 1)
    lower[i - 1] = -kf[i - 1]
    diag[i] = kf[i - 1] + kf[i]
    upper[i] = -kf[i]
    rhs[i] = dx**2 * 0.5 * (q_minus[i] + q_plus[i])

    lower[-1], diag[-1], rhs[-1] = right.row(kf[-1], dx, q_minus[-1])
    return TridiagonalSystem(lower, diag, upper, rhs), kf, q_minus, q_plus


def _solve(system: TridiagonalSystem, solver: str) -> np.ndarray:
    if solver == "thomas":
        return thomas(system.lower, system.diag, system.upper, system.rhs)
    if solver == "numpy":
        return np.linalg.solve(system.to_dense(), system.rhs)
    if solver == "scipy":
        from scipy.linalg import solve_banded

        ab = np.zeros((3, system.diag.size))
        ab[0, 1:] = system.upper
        ab[1] = system.diag
        ab[2, :-1] = system.lower
        return solve_banded((1, 1), ab, system.rhs)
    raise ValueError(f"Solver desconocido: {solver!r}. Opciones: {SOLVERS}")


def solve_diffusion(
    x: np.ndarray,
    k: Field,
    q: Field,
    left: Dirichlet,
    right: Robin,
    k_method: str = "harmonic_halfcell",
    solver: str = "thomas",
) -> DiffusionResult:
    """Ensambla, resuelve y calcula residuo y balance global de energía."""
    system, kf, q_minus, q_plus = assemble_diffusion(x, k, q, left, right, k_method)
    u = _solve(system, solver)
    x = np.asarray(x, dtype=float)
    dx = float(x[1] - x[0])

    # Potencia generada: suma de q por la anchura de cada media celda.
    power = dx / 2 * float(np.sum(q_minus) + np.sum(q_plus))
    # Calor que sale por x = 0: balance de la media celda del nodo 0.
    flux_left = kf[0] * (u[1] - u[0]) / dx + dx / 2 * q_plus[0]
    flux_right = right.outward_flux(u[-1])

    return DiffusionResult(
        x=x,
        u=u,
        system=system,
        k_face=kf,
        q_minus=q_minus,
        q_plus=q_plus,
        residual=system.relative_residual(u),
        power=power,
        flux_left=float(flux_left),
        flux_right=float(flux_right),
    )


def layered_conductivity(edges: np.ndarray, values: np.ndarray) -> Field:
    """k(x) constante por capas: values[j] en [edges[j], edges[j+1])."""
    edges = np.asarray(edges, dtype=float)
    values = np.asarray(values, dtype=float)
    if edges.size != values.size + 1 or np.any(np.diff(edges) <= 0):
        raise ValueError("edges debe ser creciente y tener una entrada más que values.")

    def k(x: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(edges, x, side="right") - 1
        return values[np.clip(idx, 0, values.size - 1)]

    return k