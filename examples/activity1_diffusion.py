"""Actividad 1 · Difusión estacionaria con conductividad variable.

Caso físico: columna térmica bajo el amplificador GaN de un módulo T/R de radar
AESA (placa fría -> TIM -> portador CuMo -> soldadura AuSn -> chip SiC/GaN).

El script genera, sin pasos manuales, todas las tablas y figuras del informe en
la carpeta figures/ del repositorio:
  1. Verificación con solución manufacturada: errores L-inf y L2, orden
     observado, residuo y balance (tabla + gráfica log-log).
  2. Caso físico: perfil de temperatura, saltos por capa, balance de energía,
     resistencia térmica y comparación Thomas / NumPy / SciPy.
  3. Conductividad en las interfaces: Tj frente a N para tres medias de k.
  4. Sensibilidad a la conductividad del TIM.

Uso:
    python examples/activity1_diffusion.py
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from minipde.boundary_conditions import Dirichlet, Robin
from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import (
    K_METHODS,
    layered_conductivity,
    solve_diffusion,
)

OUT = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------------------
# Datos del caso físico (SI). Los espesores hacen que todas las interfaces
# caigan en nodos para N = 81, 161, 321, 641.
# ---------------------------------------------------------------------------
MM = 1e-3
LAYERS = [  # (nombre, espesor [m], k [W/(m K)])
    ("TIM", 0.100 * MM, 5.0),
    ("Portador CuMo", 1.775 * MM, 200.0),
    ("Soldadura AuSn", 0.025 * MM, 57.0),
    ("Chip SiC/GaN", 0.100 * MM, 370.0),
]
HEAT_FLUX = 3.75e6  # potencia disipada por el chip [W/m^2] (375 W/cm^2)
U0 = 40.0  # placa fría [°C]
H_TOP = 10.0  # convección en la cara superior [W/(m^2 K)]
U_INF = 70.0  # gel / aire interior del módulo [°C]

EDGES = np.concatenate([[0.0], np.cumsum([t for _, t, _ in LAYERS])])
L_TOTAL = EDGES[-1]
CHIP_START = EDGES[-2]
Q_CHIP = HEAT_FLUX / (L_TOTAL - CHIP_START)  # [W/m^3]


def k_radar(x):
    return layered_conductivity(EDGES, [k for _, _, k in LAYERS])(x)


def q_radar(x):
    return np.where(x >= CHIP_START, Q_CHIP, 0.0)


def solve_radar(n, k_method="harmonic_halfcell", solver="thomas", k_field=k_radar):
    x = uniform_grid(0.0, L_TOTAL, n)
    return solve_diffusion(
        x, k_field, q_radar, Dirichlet(U0), Robin(H_TOP, U_INF), k_method, solver
    )


# ---------------------------------------------------------------------------
# Solución manufacturada (adimensional)
# ---------------------------------------------------------------------------
H_MMS = 5.0


def k_mms(x):
    return 2.0 + np.tanh(10.0 * (x - 0.5))


def u_mms(x):
    return 1.0 + 2.0 * np.sin(3.0 * np.pi * x / 4.0)


def du_mms(x):
    return 1.5 * np.pi * np.cos(3.0 * np.pi * x / 4.0)


def q_mms(x):
    sech2 = 1.0 / np.cosh(10.0 * (x - 0.5)) ** 2
    return -15.0 * np.pi * sech2 * np.cos(3.0 * np.pi * x / 4.0) + (9.0 * np.pi**2 / 8.0) * k_mms(
        x
    ) * np.sin(3.0 * np.pi * x / 4.0)


UINF_MMS = u_mms(1.0) + k_mms(1.0) * du_mms(1.0) / H_MMS


# ---------------------------------------------------------------------------
# Utilidades de salida
# ---------------------------------------------------------------------------
def observed_order(h, err):
    h, err = np.asarray(h), np.asarray(err)
    return np.log(err[:-1] / err[1:]) / np.log(h[:-1] / h[1:])


def save_table(name, header, rows, fmt):
    """Guarda la tabla en CSV y en Markdown, y la imprime."""
    OUT.mkdir(exist_ok=True)
    lines_csv = [",".join(header)]
    lines_md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        cells = [f(v) if v is not None else "-" for f, v in zip(fmt, r, strict=True)]
        lines_csv.append(",".join(cells))
        lines_md.append("| " + " | ".join(cells) + " |")
    (OUT / f"{name}.csv").write_text("\n".join(lines_csv) + "\n", encoding="utf-8")
    (OUT / f"{name}.md").write_text("\n".join(lines_md) + "\n", encoding="utf-8")
    print("\n".join(lines_md), "\n")


def e(v):
    return f"{v:.3e}"


def f3(v):
    return f"{v:.3f}"


def f2(v):
    return f"{v:.2f}"


def d(v):
    return f"{v:d}"


# ---------------------------------------------------------------------------
# 1. Verificación con solución manufacturada
# ---------------------------------------------------------------------------
def verification():
    print("=== 1. Verificación (solución manufacturada) ===")
    ns = [21, 41, 81, 161, 321]
    hs, einf, e2, res, bal = [], [], [], [], []
    for n in ns:
        x = uniform_grid(0.0, 1.0, n)
        r = solve_diffusion(x, k_mms, q_mms, Dirichlet(1.0), Robin(H_MMS, UINF_MMS))
        err = r.u - u_mms(x)
        hs.append(r.dx)
        einf.append(np.max(np.abs(err)))
        e2.append(np.sqrt(np.mean(err**2)))
        res.append(r.residual)
        bal.append(abs(r.relative_balance_defect))
    pinf = [None, *observed_order(hs, einf)]
    p2 = [None, *observed_order(hs, e2)]
    rows = list(zip(ns, hs, einf, e2, pinf, p2, res, bal, strict=True))
    save_table(
        "tabla_verificacion",
        ["N", "h", "Linf", "L2", "p_Linf", "p_L2", "residuo", "balance"],
        rows,
        [d, "{:.5f}".format, e, e, f3, f3, e, e],
    )

    # Figura principal: solución numérica frente a la manufacturada y error

    x_fine = np.linspace(0.0, 1.0, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    ax1.plot(x_fine, u_mms(x_fine), "k-", lw=1.5, label="manufacturada")
    x = uniform_grid(0.0, 1.0, 11)
    r = solve_diffusion(x, k_mms, q_mms, Dirichlet(1.0), Robin(H_MMS, UINF_MMS))
    ax1.plot(x, r.u, "o", ms=6, mfc="none", color="#d62728", label="numérica, N = 11")
    ax1.set_xlabel("x (adimensional)")
    ax1.set_ylabel("u (adimensional)")
    ax1.set_title("Solución")
    ax1.grid(alpha=0.3)
    ax1.legend()
    for n in (21, 41, 81):
        x = uniform_grid(0.0, 1.0, n)
        r = solve_diffusion(x, k_mms, q_mms, Dirichlet(1.0), Robin(H_MMS, UINF_MMS))
        # el nodo 0 (Dirichlet) tiene error nulo y no cabe en escala log
        ax2.plot(x[1:], np.abs(r.u - u_mms(x))[1:], ".-", label=f"N = {n}")
    ax2.set_yscale("log")
    ax2.set_xlabel("x (adimensional)")
    ax2.set_ylabel(r"$|u_h - u|$")
    ax2.set_title("Error puntual (÷4 al duplicar N)")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(OUT / "solucion_mms.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    hs_a = np.array(hs)
    ax.loglog(hs_a, einf, "o-", label=r"error $L^\infty$")
    ax.loglog(hs_a, e2, "s-", label=r"error $L^2$ discreto")
    ax.loglog(hs_a, einf[0] * (hs_a / hs_a[0]) ** 2, "k--", label=r"referencia $h^2$")
    ax.set_xticks(hs_a)
    ax.set_xticklabels([f"1/{round(1 / h)}" for h in hs_a])
    ax.minorticks_off()
    ax.set_xlabel("h")
    ax.set_ylabel("error")
    ax.set_title("Convergencia con solución manufacturada")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "convergencia_mms.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Caso físico
# ---------------------------------------------------------------------------
def physical_case(n=161):
    print("=== 2. Caso físico: módulo T/R de radar ===")
    r = solve_radar(n)
    x_mm = r.x / MM
    tj = r.u[-1]

    # Temperatura en cada interfaz (todas caen en nodos para n = 161)
    t_edges = np.interp(EDGES, r.x, r.u)
    rows = []
    for j, (name, t, k) in enumerate(LAYERS):
        rows.append((name, t / MM, k, t_edges[j], t_edges[j + 1], t_edges[j + 1] - t_edges[j]))
    save_table(
        "tabla_capas",
        ["capa", "espesor_mm", "k", "T_inicio_C", "T_fin_C", "salto_K"],
        rows,
        [str, f3, "{:g}".format, f2, f2, f2],
    )

    # Balance de energía y resistencia térmica
    r_th = (tj - U0) / HEAT_FLUX  # K m^2 / W
    a_dense = r.system.to_dense()
    scale = np.max(np.abs(a_dense), axis=1)
    cond = np.linalg.cond(a_dense / scale[:, None])
    balance_rows = [
        ("Potencia generada [W/m2]", r.power),
        ("Calor a la placa fria [W/m2]", r.flux_left),
        ("Calor por la cara superior [W/m2]", r.flux_right),
        ("Defecto de balance relativo", r.relative_balance_defect),
        ("Residuo relativo", r.residual),
        ("Temperatura de union Tj [C]", tj),
        ("Resistencia termica placa-union [K mm2/W]", r_th * 1e6),
        ("Numero de condicion (filas escaladas)", cond),
    ]
    save_table("tabla_balance", ["magnitud", "valor"], balance_rows, [str, e])

    # Thomas frente a NumPy y SciPy
    solver_rows = []
    u_ref = solve_radar(n, solver="numpy").u
    for s in ("thomas", "numpy", "scipy"):
        t0 = time.perf_counter()
        for _ in range(20):
            rs = solve_radar(n, solver=s)
        dt = (time.perf_counter() - t0) / 20
        solver_rows.append((s, rs.u[-1], np.max(np.abs(rs.u - u_ref)), rs.residual, dt))
    save_table(
        "tabla_solvers",
        ["solver", "Tj_C", "max_dif_vs_numpy", "residuo", "tiempo_s"],
        solver_rows,
        [str, "{:.6f}".format, e, e, e],
    )

    # Figura del perfil con las capas sombreadas
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    colors = ["#a7adb0", "#b8693a", "#d9a520", "#5b5f78"]
    for j, (name, _, _) in enumerate(LAYERS):
        ax.axvspan(EDGES[j] / MM, EDGES[j + 1] / MM, color=colors[j], alpha=0.25, lw=0)
        if j < 2:  # capas gruesas: etiqueta centrada
            ax.text(
                0.5 * (EDGES[j] + EDGES[j + 1]) / MM,
                U0 + 4,
                name,
                fontsize=8,
                ha="center",
            )
        else:  # capas finas: etiqueta a la izquierda del borde derecho
            ax.text(L_TOTAL / MM - 0.03, U0 + 4 + 10 * (j - 2), name, fontsize=8, ha="right")
    ax.plot(x_mm, r.u, color="#06222e", lw=2)
    ax.plot(x_mm[-1], tj, "o", color="#ff2e7e")
    ax.annotate(
        f"Tj = {tj:.1f} °C",
        (x_mm[-1], tj),
        xytext=(-100, -28),
        textcoords="offset points",
        color="#ff2e7e",
    )
    ax.set_xlabel("x [mm]  (0 = placa fría, L = cara superior del chip)")
    ax.set_ylabel("temperatura [°C]")
    ax.set_title(f"Perfil de temperatura en el módulo T/R (N = {n})")
    ax.set_xlim(0, L_TOTAL / MM)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "perfil_temperatura_radar.png", dpi=200)
    plt.close(fig)
    return tj


# ---------------------------------------------------------------------------
# 3. Conductividad en las interfaces
# ---------------------------------------------------------------------------
def interface_study():
    print("=== 3. Conductividad en las interfaces ===")
    ns = [21, 41, 81, 161, 321, 641]
    tj = {m: [solve_radar(n, k_method=m).u[-1] for n in ns] for m in K_METHODS}
    rows = [(n, L_TOTAL / (n - 1) / MM, *(tj[m][i] for m in K_METHODS)) for i, n in enumerate(ns)]
    save_table(
        "tabla_medias_k",
        ["N", "dx_mm", *(f"Tj_{m}" for m in K_METHODS)],
        rows,
        [d, "{:.4f}".format, f2, f2, f2],
    )
    labels = {
        "harmonic_halfcell": "armónica de medias celdas",
        "harmonic_nodes": "armónica de nodos",
        "arithmetic": "aritmética",
    }
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for m in K_METHODS:
        ax.semilogx(ns, tj[m], "o-", label=labels[m])
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("N")
    ax.set_ylabel("Tj [°C]")
    ax.set_title("Temperatura de unión según la media de k en las caras")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "medias_k_interfaz.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Sensibilidad al TIM (limitación: incertidumbre de materiales)
# ---------------------------------------------------------------------------
def tim_sensitivity(n=161):
    print("=== 4. Sensibilidad a la conductividad del TIM ===")
    rows = []
    for k_tim in (1.0, 3.0, 5.0, 10.0, 20.0):
        ks = [k_tim] + [k for _, _, k in LAYERS[1:]]
        k_field = layered_conductivity(EDGES, ks)
        r = solve_radar(n, k_field=k_field)
        drop_tim = np.interp(EDGES[1], r.x, r.u) - U0
        rows.append((k_tim, r.u[-1], drop_tim, 100 * drop_tim / (r.u[-1] - U0)))
    save_table(
        "tabla_sensibilidad_tim",
        ["k_TIM", "Tj_C", "salto_TIM_K", "peso_TIM_pct"],
        rows,
        ["{:g}".format, f2, f2, "{:.1f}".format],
    )


def main():
    OUT.mkdir(exist_ok=True)
    verification()
    physical_case()
    interface_study()
    tim_sensitivity()
    print(f"Tablas y figuras guardadas en {OUT}")


if __name__ == "__main__":
    main()
