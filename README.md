# MiniPDE

Proyecto transversal de la asignatura **Métodos Numéricos en Ecuaciones
en Derivadas Parciales**.

## Objetivo

Desarrollar progresivamente un pequeño solver modular para ecuaciones
en derivadas parciales, aplicando:

- discretización espacial;
- condiciones de contorno;
- resolución de sistemas lineales y no lineales;
- integración temporal;
- análisis de estabilidad;
- verificación numérica;
- pruebas automatizadas;
- control de versiones con Git.

## Evolución prevista

| Versión | Contenido |
|---|---|
| v0.1 | Entorno, estructura, punto flotante y pruebas |
| v0.2 | Operadores de diferencias finitas |
| v0.3 | Ecuación de Poisson y condiciones de contorno |
| v0.4 | Solvers lineales y no lineales |
| v0.5 | Integradores temporales |
| v0.6 | Ecuación del calor |
| v0.7 | Ecuación de advección |
| v1.0 | Verificación, documentación y proyecto final |

## Instalación

### Crear el entorno virtual

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q

## Ejemplos
```powershell
python examples/cancellation_demo.py
python examples/derivative_convergence.py

### v0.2
Operadores de diferencias finitas de segundo orden. Ejecute `python examples/derivative_convergence.py`.

### v0.3
Poisson 1D con Dirichlet y solución manufacturada. Ejecute `python examples/poisson_1d_dirichlet.py`.

### v0.4
Interfaz común `solve_linear_system`


## Actividad 1 · Difusión estacionaria con conductividad variable

> **EN summary.** 1D steady heat conduction through the thermal stack of a GaN-on-SiC
> power amplifier in an AESA radar T/R module. Conservative finite-volume discretization
> with harmonic (series-resistance) interface conductivities, Dirichlet/Robin boundary
> conditions, tridiagonal Thomas solver, verification by the method of manufactured
> solutions (observed order 2.00), residual and global energy-balance checks.

### Problema

$$
-\frac{d}{dx}\left[k(x)\,\frac{du}{dx}\right] = q(x),\quad 0<x<L,\qquad
u(0)=u_0,\qquad -k(L)\,u'(L) = h\,[u(L)-u_\infty]
$$

**Caso físico:** columna de material bajo el chip amplificador GaN de un módulo T/R de
radar AESA. El calor se genera en el chip y baja hasta una placa fría refrigerada por
líquido (Dirichlet); la cara superior cede un poco de calor al gel o al aire del módulo
(Robin).

| Capa (de x = 0 a x = L) | Espesor | k [W/(m·K)] |
|---|---|---|
| TIM (material de interfaz) | 0,100 mm | 5 |
| Portador CuMo | 1,775 mm | 200 |
| Soldadura AuSn | 0,025 mm | 57 |
| Chip SiC + GaN (fuente q) | 0,100 mm | 370 |

Potencia disipada 375 W/cm² (q = 3,75·10¹⁰ W/m³ en el chip), u₀ = 40 °C,
h = 10 W/(m²·K), u∞ = 70 °C.

**Verificación:** solución manufacturada adimensional con L = 1,
k(x) = 2 + tanh(10(x − ½)), u(x) = 1 + 2 sin(3πx/4) y h = 5.

### Discretización

- Volúmenes finitos sobre la malla uniforme de nodos: balance de flujos en cada celda
  (forma conservativa) y media celda en el nodo de Robin.
- k en las caras: media armónica de las dos medias celdas (resistencias en serie).
- Fuente: media de q en cada media celda (Gauss de 2 puntos).
- Sistema tridiagonal, simétrico y diagonalmente dominante, resuelto con `thomas`
  de MiniPDE y comparado con `numpy.linalg.solve` y `scipy.linalg.solve_banded`.

### Dónde está cada cosa

| Fichero | Contenido |
|---|---|
| `src/minipde/models/diffusion_stationary.py` | k en las caras, fuente por medias celdas, ensamblaje, resolución, residuo y balance |
| `src/minipde/boundary_conditions.py` | filas de Dirichlet y Robin |
| `src/minipde/linear_solvers.py` | algoritmo de Thomas (MiniPDE v0.4) |
| `tests/test_diffusion_stationary.py` | 14 tests: ensamblaje, fronteras, casos de referencia exactos, orden 2, solvers y balance |
| `examples/activity1_diffusion.py` | genera todas las tablas y figuras del informe |

### Instalación y ejecución

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/activity1_diffusion.py
```

El script guarda en `figures/` (carpeta ignorada por Git: se regenera con el script)
4 figuras PNG y 6 tablas en CSV y Markdown:

- `solucion_mms.png` y `convergencia_mms.png`, con `tabla_verificacion`.
- `perfil_temperatura_radar.png`, con `tabla_capas`, `tabla_balance` y `tabla_solvers`.
- `medias_k_interfaz.png`, con `tabla_medias_k`.
- `tabla_sensibilidad_tim`.

### Resultados principales

**Verificación (solución manufacturada)**

| N | h | error L∞ | error L2 | p (L∞) | p (L2) | residuo | balance |
|---|---|---|---|---|---|---|---|
| 21 | 1/20 | 5,94e-4 | 3,56e-4 | – | – | 2,9e-15 | 1,4e-15 |
| 41 | 1/40 | 1,48e-4 | 8,96e-5 | 2,002 | 1,990 | 3,8e-15 | 1,4e-14 |
| 81 | 1/80 | 3,71e-5 | 2,25e-5 | 2,001 | 1,993 | 2,8e-15 | 3,3e-14 |
| 161 | 1/160 | 9,26e-6 | 5,64e-6 | 2,000 | 1,996 | 3,7e-15 | 6,0e-14 |
| 321 | 1/320 | 2,32e-6 | 1,41e-6 | 2,000 | 1,998 | 4,6e-15 | 1,9e-13 |

**Caso físico (N = 161)**

- Temperatura de unión **Tj = 150,41 °C**; resistencia térmica placa–unión 29,4 K·mm²/W.
- Saltos de temperatura: TIM 74,98 K · CuMo 33,27 K · AuSn 1,64 K · chip 0,51 K.
  El TIM es el cuello de botella (68 % del salto).
- Balance: 3,750 MW/m² generados = 3,749 MW/m² a la placa fría + 804 W/m² por arriba;
  defecto relativo 1,4e-12; residuo relativo 3,6e-14.
- Thomas, NumPy y SciPy coinciden en Tj = 150,408956 °C (diferencias ~1e-10 °C).
- Con media aritmética de k en las caras, Tj = 77 °C con N = 21 (error de −73 K);
  la media armónica de medias celdas es exacta desde N = 41.

### Calidad del código

El código nuevo de la actividad pasa `ruff check`:

```powershell
ruff check src/minipde/models src/minipde/boundary_conditions.py tests/test_diffusion_stationary.py examples/activity1_diffusion.py
```

Los avisos restantes de `ruff check .` pertenecen a ficheros de la base del curso
(MiniPDE v0.4) y no se han modificado para no generar conflictos con versiones futuras.

### Versión evaluada

Etiqueta `actividad1-v1.0`. Informe: `reports/actividad1.pdf`.