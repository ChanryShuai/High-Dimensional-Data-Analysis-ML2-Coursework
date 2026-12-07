from scipy.linalg import cho_factor, cho_solve
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ADMM(A ,b ,max_iter, tol, rho):

    x0, z0, u0 = np.zeros(A.shape[1]), np.zeros(A.shape[1]), np.zeros(A.shape[1])
    lambda_1 , lambda_2 = 10, 5

    ATA = A.T@A
    ATb = A.T@b
    L = cho_factor(ATA + (lambda_2+rho)*np.eye(A.shape[1]))

    def _soft_thresholding(x,u):
        threshold = lambda_1/rho
        return np.sign(x+u)*np.maximum(np.abs(x+u)-threshold,0)
    
    def _objective_function(x,z,u):
        return 0.5 * np.linalg.norm(A @ x- b)**2 + lambda_1 * np.linalg.norm(x, ord=1) + 0.5 * lambda_2 * np.linalg.norm(x)**2
    

    x_opt, z_opt, u_opt = x0.copy(), z0.copy(), u0.copy()
    primal_residuals = []
    dual_residuals = []
    obj_vals = []
    
    for k in range(max_iter + 1):  
        x_opt = cho_solve(L, ATb + rho*(z_opt-u_opt)) 
        z_prev = z_opt.copy()
        z_opt = _soft_thresholding(x_opt, u_opt)
        u_opt = u_opt + x_opt - z_opt

        primal_residual = np.linalg.norm(x_opt - z_opt)
        primal_residuals.append(primal_residual)
        dual_residual = np.linalg.norm(rho * (z_opt - z_prev))
        dual_residuals.append(dual_residual)

        obj_fxn = _objective_function(x_opt, z_opt, u_opt)
        obj_vals.append(obj_fxn)

        if primal_residual <= tol and dual_residual <= tol: break

    return x_opt, z_opt, obj_vals, primal_residuals, dual_residuals
    
def test_errors(coef, A, b):
    residual = b - A @ coef
    sum_abs_error = np.sum(np.abs(residual))
    mean_sq_error = np.mean(residual**2)
    return sum_abs_error, mean_sq_error


def main():

    test_data = pd.read_csv("../data/TurbineTest.csv")
    train_data = pd.read_csv("../data/TurbineTrain.csv")

    A_train = train_data.drop(columns="decay").to_numpy()
    b_train = train_data["decay"].to_numpy()

    A_test = test_data.drop(columns="decay").to_numpy()
    b_test = test_data["decay"].to_numpy()
    
    x, z, obj_vals, primal_residuals, dual_residuals = ADMM(A_train, b_train, 1000, 1e-6, 10)

    k = np.arange(1, len(obj_vals)+1) 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(k, obj_vals)
    ax1.set_xlabel("Iteration $k$")
    ax1.set_ylabel("Objective Function")
    ax1.set_title(r"Objective vs. Iterations ($\rho=10$)")

    ax2.semilogy(k, primal_residuals, label=r"Primal $\|x^k - z^k\|_2$")
    ax2.semilogy(k, dual_residuals, label=r"Dual $\|\rho (z^k-z^{k-1})\|_2$")
    ax2.axhline(1e-6, ls="--", c="gray", label="tolerance")
    ax2.set_xlabel("Iteration $k$")
    ax2.set_ylabel("Residuals")
    ax2.set_title(r"Residuals vs. Iterations ($\rho=10$)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig("../outputs/q2_admm_convergence.png", dpi=200)

    # Coefficients
    coef_admm = z
    n_dropped = np.sum(coef_admm == 0)
    feature_names = train_data.drop(columns="decay").columns
    print(f"Iterations: {len(obj_vals)}, final objective: {obj_vals[-1]:.4f}")
    print(pd.Series(coef_admm, index=feature_names).round(4).to_string())
    print(f"Sensors dropped: {n_dropped} of {len(coef_admm)}")

    # Test set 
    coef_ols = np.linalg.lstsq(A_train, b_train, rcond=None)[0]

    sae_admm_test, mse_admm_test = test_errors(coef_admm, A_test, b_test)
    sae_als_test, mse_als_test = test_errors(coef_ols, A_test, b_test)

    results = pd.DataFrame(
        {"SAE": [sae_admm_test, sae_als_test], "MSE": [mse_admm_test, mse_als_test],
         "Train MSE": [test_errors(coef_admm, A_train, b_train)[1], test_errors(coef_ols, A_train, b_train)[1]],
         "Nonzero coefs": [np.sum(coef_admm != 0), np.sum(coef_ols != 0)]},
        index=["Elastic net (ADMM)", "OLS"],
    )
    print(results.round(4)) 


    # Convergence 
    tol = 1e-6
    rho_results = {}
    for rho in [0.5, 2, 10, 50, 200]:
        _, z_r, obj_r, pr_r, dr_r = ADMM(A_train, b_train, 10000, tol, rho)
        rho_results[rho] = {
            "iterations": len(obj_r),
            "objective": obj_r[-1],
            "converged": pr_r[-1] <= tol and dr_r[-1] <= tol,
            "max |coef diff| vs rho=10": np.max(np.abs(z_r - z)),
    }
    print(pd.DataFrame(rho_results).T)



if __name__ == '__main__':
    main()