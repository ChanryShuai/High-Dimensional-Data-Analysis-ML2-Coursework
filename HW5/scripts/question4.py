import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from question2 import ADMM
from question3 import coordinate_descent, objective_function, soft_thresholding, test_errors


def ista(A, b, lam, t, max_iter, x0=None):
    """Proximal gradient: x^{k+1} = S_{t*lam}(x^k - t*A^T(Ax^k - b))."""
    x = np.zeros(A.shape[1]) if x0 is None else x0.copy()
    obj_vals = []
    for k in range(1, max_iter + 1):
        grad = A.T @ (A @ x - b)
        x = soft_thresholding(x - t * grad, t * lam)
        obj_vals.append(objective_function(A, b, x, lam))
    return x, np.array(obj_vals)


def fista(A, b, lam, t, max_iter, x0=None):
    """Accelerated proximal gradient:
        v   = x^{k-1} + (k-2)/(k+1) * (x^{k-1} - x^{k-2})
        x^k = S_{t*lam}(v - t*A^T(Av - b))
    """
    x = np.zeros(A.shape[1]) if x0 is None else x0.copy()   # x^{k-1}
    x_prev = x.copy()                                        # x^{k-2}
    obj_vals = []
    for k in range(1, max_iter + 1):
        v = x + (k - 2) / (k + 1) * (x - x_prev)
        grad = A.T @ (A @ v - b)
        x_prev = x
        x = soft_thresholding(v - t * grad, t * lam)
        obj_vals.append(objective_function(A, b, x, lam))
    return x, np.array(obj_vals)


def iterations_to_reach(gaps, eps):
    """First iteration k (1-indexed) with F(x^k) - F* < eps, or None if never reached."""
    idx = np.flatnonzero(gaps < eps)
    return int(idx[0]) + 1 if idx.size else None


def time_per_iteration(fn, n_iter):
    start = time.perf_counter()
    fn()
    return (time.perf_counter() - start) / n_iter


def main():

    test_data = pd.read_csv("../data/TurbineTest.csv")
    train_data = pd.read_csv("../data/TurbineTrain.csv")

    A_train = train_data.drop(columns="decay").to_numpy()
    b_train = train_data["decay"].to_numpy()

    A_test = test_data.drop(columns="decay").to_numpy()
    b_test = test_data["decay"].to_numpy()

    feature_names = train_data.drop(columns="decay").columns
    lam = 10

    # ---------- Part (a): step size ----------
    L = np.linalg.norm(A_train, 2)**2          # sigma_max(A)^2 = lambda_max(A^T A)
    t = 1 / L
    print(f"sigma_max(A) = {np.sqrt(L):.4f}, L = {L:.4f}, t = 1/L = {t:.4e}, t*lam = {t*lam:.6f}")

    # ---------- F*: reference optimum ----------
    # A long FISTA run and a tight coordinate-descent run; take the smaller objective.
    _, obj_ref_fista = fista(A_train, b_train, lam, t, 20000)
    _, _, obj_ref_cd = coordinate_descent(A_train, b_train, 100000, 1e-14, lam)
    F_star = min(obj_ref_fista.min(), obj_ref_cd[-1])
    print(f"F* = {F_star:.10f}  (FISTA 20000 its: {obj_ref_fista.min():.10f}, CD: {obj_ref_cd[-1]:.10f})")

    # ---------- Part (b): run ISTA and FISTA from x = 0 ----------
    max_iter = 5000
    x_ista, obj_ista = ista(A_train, b_train, lam, t, max_iter)
    x_fista, obj_fista = fista(A_train, b_train, lam, t, max_iter)

    gap_ista = obj_ista - F_star
    gap_fista = obj_fista - F_star

    # Log-log plot of F(x^k) - F* with slope -1 and -2 reference lines
    k = np.arange(1, max_iter + 1)
    floor = 1e-13                               # gaps below this are round-off
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(k, np.where(gap_ista > floor, gap_ista, np.nan), label="ISTA")
    ax.loglog(k, np.where(gap_fista > floor, gap_fista, np.nan), label="FISTA")
    c = gap_ista[0]
    ax.loglog(k, c / k, "k--", lw=1, label=r"slope $-1$ ($\propto 1/k$)")
    ax.loglog(k, c / k**2, "k:", lw=1, label=r"slope $-2$ ($\propto 1/k^2$)")
    for eps in [1e-2, 1e-4, 1e-6]:
        ax.axhline(eps, c="gray", lw=0.5)
    ax.set_ylim(1e-13, 10 * max(gap_ista[0], gap_fista[0]))
    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel(r"$F(x^k) - F^\star$")
    ax.set_title(r"ISTA vs FISTA on LASSO ($\lambda = 10$, $t = 1/L$)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("../outputs/Q4_ista_fista_convergence.png", dpi=200)

    # Iterations to reach each accuracy level
    cd_long_gaps = np.array(obj_ref_cd) - F_star
    iter_table = pd.DataFrame(
        {f"{eps:.0e}": [iterations_to_reach(gap_ista, eps),
                        iterations_to_reach(gap_fista, eps),
                        iterations_to_reach(cd_long_gaps, eps)]
         for eps in [1e-2, 1e-4, 1e-6]},
        index=["ISTA", "FISTA", "CD (sweeps)"],
    )
    print("\nIterations to reach F(x^k) - F* < eps:")
    print(iter_table.to_string())

    # Final coefficients and test MSE
    coef_table = pd.DataFrame({"ISTA": x_ista, "FISTA": x_fista}, index=feature_names)
    print("\nFinal coefficients:")
    print(coef_table.round(4).to_string())
    print(f"Nonzero: ISTA {np.sum(x_ista != 0)}/{len(x_ista)}, FISTA {np.sum(x_fista != 0)}/{len(x_fista)}")

    results = pd.DataFrame(
        {"Final objective": [obj_ista[-1], obj_fista[-1]],
         "Train MSE": [test_errors(x_ista, A_train, b_train)[1], test_errors(x_fista, A_train, b_train)[1]],
         "Test MSE": [test_errors(x_ista, A_test, b_test)[1], test_errors(x_fista, A_test, b_test)[1]]},
        index=["ISTA", "FISTA"],
    )
    print(results.round(6).to_string())

    # Optimality check (same subgradient conditions as Question 3)
    g = A_train.T @ (A_train @ x_fista - b_train)
    active = x_fista != 0
    active_err = np.max(np.abs(g[active] + lam * np.sign(x_fista[active])))
    inactive_max = np.max(np.abs(g[~active]))
    print(f"\nActive: max|g_j + lam*sign(x_j)| = {active_err:.4e}")
    print(f"Inactive: max|g_j| = {inactive_max:.4e} (should be <= {lam})")

    # ---------- Comparison of the three solvers ----------
    x_cd, sweeps_cd, _ = coordinate_descent(A_train, b_train, 1000, 1e-6, lam)
    _, z_admm, obj_admm, _, _ = ADMM(A_train, b_train, 1000, 1e-6, 10)
    coef_admm = z_admm

    print("\nSame minimizer?")
    print(f"max|ISTA  - CD|   = {np.max(np.abs(x_ista - x_cd)):.2e}")
    print(f"max|FISTA - CD|   = {np.max(np.abs(x_fista - x_cd)):.2e}")
    print(f"max|FISTA - ADMM| = {np.max(np.abs(x_fista - coef_admm)):.2e}  "
          "(ADMM solves the elastic net with lambda_2 = 5, so this should NOT be ~0)")
    print(f"Test MSE: CD {test_errors(x_cd, A_test, b_test)[1]:.6f}, "
          f"ADMM (elastic net) {test_errors(coef_admm, A_test, b_test)[1]:.6f}")

    # Cost per iteration (wall clock, averaged over many iterations)
    n_time = 2000
    t_ista = time_per_iteration(lambda: ista(A_train, b_train, lam, t, n_time), n_time)
    t_fista = time_per_iteration(lambda: fista(A_train, b_train, lam, t, n_time), n_time)
    t_cd = time_per_iteration(
        lambda: coordinate_descent(A_train, b_train, n_time, -1.0, lam), n_time)
    t_admm = time_per_iteration(lambda: ADMM(A_train, b_train, n_time, -1.0, 10), n_time + 1)

    n, p = A_train.shape
    comparison = pd.DataFrame(
        {"Objective": ["LASSO", "LASSO", "LASSO", "Elastic net"],
         "Flops / iteration": ["O(np): 2 mat-vecs", "O(np): 2 mat-vecs", "O(np): p column updates",
                               "O(p^2) solve (+ O(p^3) Cholesky once)"],
         "Iterations to its tol": [iterations_to_reach(gap_ista, 1e-6),
                                   iterations_to_reach(gap_fista, 1e-6),
                                   sweeps_cd, len(obj_admm)],
         "Time / iteration (us)": [1e6 * t_ista, 1e6 * t_fista, 1e6 * t_cd, 1e6 * t_admm]},
        index=["ISTA", "FISTA", "CD (Q3)", "ADMM (Q2)"],
    )
    print(f"\nSolver comparison (n = {n}, p = {p}):")
    print("ISTA/FISTA: iterations to F - F* < 1e-6;  CD: sweeps until max|dx| < 1e-6;  "
          "ADMM: iterations until both residuals < 1e-6")
    print(comparison.round(2).to_string())


if __name__ == '__main__':
    main()
