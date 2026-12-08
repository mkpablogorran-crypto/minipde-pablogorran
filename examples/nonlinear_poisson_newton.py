"""Ejemplo: -u'' + beta u^3 = f en [0, 1], u(0) = u(1) = 0, con Newton amortiguado.

Solución manufacturada u(x) = sin(pi x). Genera en figures/:
  - newton_no_lineal.png      solución, error y convergencia de Newton
  - newton_no_lineal_beta.png nº de iteraciones y alpha frente a beta
  - newton_no_lineal_malla.png error frente a h (orden 2)

Uso:  python examples/nonlinear_poisson_newton.py --n 101 --beta 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from minipde.nonlinear_poisson import (
    manufactured_source,
    solve_nonlinear_poisson,
)

FIG_DIR = Path("figures")


def exact(x: np.ndarray) -> np.ndarray:
    return np.sin(np.pi * x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=101)
    parser.add_argument("--beta", type=float, default=10.0)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--maxiter", type=int, default=30)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    FIG_DIR.mkdir(exist_ok=True)

    # 1) Caso base: el ejemplo de la clase
    res = solve_nonlinear_poisson(
        manufactured_source(args.beta),
        n=args.n,
        beta=args.beta,
        tol=args.tol,
        maxiter=args.maxiter,
    )
    err = np.max(np.abs(res.u - exact(res.x)))
    print(f"Caso base: n = {args.n}, beta = {args.beta}")
    print(f"  Convergido: {res.converged}; iteraciones: {res.iterations}")
    print(f"  Residuo final: {res.history[-1]:.3e}; error infinito: {err:.3e}")
    print("  it   ||R||_rms      ratio log   alpha")
    for k, r in enumerate(res.history):
        ratio = ""
        if k >= 2 and res.history[k - 1] > 0 and res.history[k - 2] > 0:
            p = np.log(r / res.history[k - 1]) / np.log(
                res.history[k - 1] / res.history[k - 2]
            )
            ratio = f"{p:6.2f}"
        alpha = f"{res.alphas[k]:.4f}" if k < len(res.alphas) else ""
        print(f"  {k:2d}   {r:.3e}   {ratio:>8}   {alpha}")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(res.x, exact(res.x), "k--", label="Exacta")
    ax[0].plot(res.x, res.u, label="Numérica", alpha=0.8)
    ax[0].set(xlabel="x", ylabel="u", title=f"-u'' + {args.beta:g} u³ = f")
    ax[0].legend()
    ax[1].plot(res.x, np.abs(res.u - exact(res.x)))
    ax[1].set(xlabel="x", ylabel="|u - u_ex|", title=f"Error (máx {err:.2e})")
    ax[2].semilogy(res.history, marker="o")
    ax[2].axhline(args.tol, color="gray", ls=":", label="tol")
    ax[2].set(xlabel="Iteración", ylabel="||R||_rms", title="Convergencia de Newton")
    ax[2].legend()
    for a in ax:
        a.grid(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "newton_no_lineal.png", dpi=150)

    # 2) Efecto de beta: Newton puro frente a amortiguado
    betas = [0.0, 1.0, 10.0, 100.0, 1000.0, 1e4]
    print("\n  beta      it(amort.)  alpha_min   it(puro)  conv(puro)")
    its_d, its_p, amin = [], [], []
    for b in betas:
        rd = solve_nonlinear_poisson(manufactured_source(b), n=args.n, beta=b)
        rp = solve_nonlinear_poisson(
            manufactured_source(b), n=args.n, beta=b, damping=False
        )
        its_d.append(rd.iterations)
        its_p.append(rp.iterations if rp.converged else np.nan)
        amin.append(rd.alphas.min() if rd.alphas.size else 1.0)
        print(
            f"  {b:8.0f}  {rd.iterations:10d}  {amin[-1]:9.4f}"
            f"  {rp.iterations:9d}  {rp.converged!s:>10}"
        )

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    xb = np.arange(len(betas))
    ax[0].bar(xb - 0.2, its_d, 0.4, label="Amortiguado (Armijo)")
    ax[0].bar(xb + 0.2, its_p, 0.4, label="Newton puro")
    ax[0].set(xticks=xb, xticklabels=[f"{b:g}" for b in betas])
    ax[0].set(xlabel="beta", ylabel="Iteraciones", title="Iteraciones hasta tol")
    ax[0].legend()
    ax[1].semilogx(np.array(betas[1:]), amin[1:], marker="o")
    ax[1].set(xlabel="beta", ylabel="alpha mínimo", title="Amortiguamiento usado")
    for a in ax:
        a.grid(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "newton_no_lineal_beta.png", dpi=150)

    # 3) Convergencia en malla: error O(h^2)
    ns = [11, 21, 41, 81, 161, 321]
    hs, errs = [], []
    print("\n  n      h          error_inf    orden")
    for n in ns:
        r = solve_nonlinear_poisson(manufactured_source(args.beta), n=n, beta=args.beta)
        hs.append(1.0 / (n - 1))
        errs.append(np.max(np.abs(r.u - exact(r.x))))
        p = "" if len(errs) == 1 else f"{np.log(errs[-2] / errs[-1]) / np.log(2):.2f}"
        print(f"  {n:4d}  {hs[-1]:.4e}  {errs[-1]:.4e}  {p}")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.loglog(hs, errs, "o-", label="Error L∞")
    ax.loglog(hs, errs[0] * (np.array(hs) / hs[0]) ** 2, "k--", label="O(h²)")
    ax.set(xlabel="h", ylabel="Error", title="Convergencia en malla")
    ax.grid(True, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "newton_no_lineal_malla.png", dpi=150)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()