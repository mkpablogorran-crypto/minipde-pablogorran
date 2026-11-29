"""Condiciones de contorno para problemas de difusión 1D.

Cada condición sabe escribir su fila del sistema tridiagonal del modelo de
difusión estacionaria (ver ``minipde.models.diffusion_stationary``). Las filas
están escaladas para que todos los coeficientes sean del orden de k.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Dirichlet:
    """Temperatura impuesta: u = value."""

    value: float

    def row(self, k_face: float) -> tuple[float, float]:
        """Coeficiente diagonal y término independiente de la fila.

        La ecuación u = value se multiplica por la conductividad de la cara
        vecina para que la fila tenga el mismo tamaño que las interiores.
        """
        return k_face, k_face * self.value


@dataclass(frozen=True)
class Robin:
    """Convección en x = L:  -k u'(L) = h [u(L) - u_inf].

    Se impone con un balance de energía en la media celda del último nodo:
        h (u_N - u_inf) - F_(N-1/2) = q_media * dx / 2
    """

    h: float
    u_inf: float

    def __post_init__(self) -> None:
        if self.h < 0:
            raise ValueError("El coeficiente h debe ser >= 0.")

    def row(
        self, k_face: float, dx: float, q_half: float
    ) -> tuple[float, float, float]:
        """Coeficientes (inferior, diagonal) y término independiente.

        Ecuación multiplicada por dx:
            -k_f u_(N-1) + (k_f + h dx) u_N = h dx u_inf + dx^2/2 q_half
        """
        lower = -k_face
        diag = k_face + self.h * dx
        rhs = self.h * dx * self.u_inf + 0.5 * dx**2 * q_half
        return lower, diag, rhs

    def outward_flux(self, u_boundary: float) -> float:
        """Flujo de calor que sale del dominio por x = L [W/m^2]."""
        return self.h * (u_boundary - self.u_inf)