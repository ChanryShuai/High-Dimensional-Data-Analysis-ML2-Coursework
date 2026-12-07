import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import linear_model


def soft_thresholding(v, threshold):
    """ # v = a_j^T r_{-j}"""
    return np.sign(v)*np.maximum(np.abs(v)-threshold,0)


def objective_function(A, b, x, lam):
    return 0.5 * np.linalg.norm(A @ x- b)**2 + lam * np.linalg.norm(x, ord=1)


def coordinate_descent(A ,b, max_iter, tol, lam, x0 = None):

    _, p = A.shape
    col_sq = np.sum(A**2, axis=0) # ||a_j||_2^2 for each
    # warm start
    x = np.zeros(p) if x0 is None else x0.copy()
    r = b - A @ x

    obj_vals = []
    
    for k in range(1, max_iter + 1):  
        x_old = x.copy()
        for j in range(p):
            r_minus_j = r + A[:, j]*x[j]

            # S_lambda(a_j^T r_{-j}) / ||a_j||_2^2
            rho_j = A[:, j] @ r_minus_j 
            x_new = soft_thresholding(rho_j, lam) / col_sq[j]

            r = r_minus_j - A[:, j]*x_new
            x[j]=x_new

        obj_vals.append(objective_function(A, b, x, lam))
        if np.max(np.abs(x - x_old)) < tol:
            break
    
    return x, k, obj_vals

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

    lam = 10    
    
    x, k, obj_vals = coordinate_descent(A_train, b_train, 1000, 1e-6, lam)

    # Test set  
    coef_cd = x.copy() 
    feature_names = train_data.drop(columns="decay").columns
    print(f"Sweeps: {k}, Objective: {obj_vals[-1]:.4f}")
    print(pd.Series(coef_cd, index=feature_names).round(4).to_string())
    print(f"Nonzero: {np.sum(coef_cd != 0)}/{len(coef_cd)}")

    _, mse_cd_train = test_errors(coef_cd, A_train, b_train) 
    _, mse_cd_test = test_errors(coef_cd, A_test, b_test) 

    print(f"Train MSE: {mse_cd_train:.4f}")
    print(f"Test MSE: {mse_cd_test:.4f}")

    # Check Against built-in LASSO
    n = A_train.shape[0]
    lasso = linear_model.Lasso(alpha=lam/n, fit_intercept=False, copy_X=True, max_iter=100000, tol=1e-12).fit(A_train, b_train)
    coef_lasso = lasso.coef_
    print(pd.Series(coef_lasso, index=feature_names).round(4).to_string())

    print(f"Max |CD - sklearn| coefficient difference: {np.max(np.abs(coef_cd - coef_lasso)):.2e}")
    obj_sk = 0.5 * np.linalg.norm(A_train @ coef_lasso - b_train)**2 + lam * np.sum(np.abs(coef_lasso))
    print(f"Objective  CD: {obj_vals[-1]:.6f}   sklearn: {obj_sk:.6f}")

    # Check against optimality condition
    g = A_train.T @ (A_train @ coef_cd - b_train)
    active = coef_cd != 0
    active_err = np.max([abs(g[active] + lam*np.sign(coef_cd[active]))])
    inactive_max = np.max(np.abs(g[~active]))
    print(f"Active: max|g_j + lam*sign(x_j)| = {active_err:.4e}")
    print(f"Inactive: max|g_j| = {inactive_max:.4e} (should be <= {lam})")
    print (f"Optimality condition hold: {active_err < 1e-4 and inactive_max <= lam}")    
    
    # Regularization path plot
    lam_max = np.max(np.abs(A_train.T @ b_train))
    print(f"Lambda max: {lam_max}")
    lams = np.logspace(np.log10(lam_max), np.log10(lam_max*1e-3), 100) # decreating lambdas
    x_prev= np.zeros(A_train.shape[1])
    path, sweeps = [], []
    for l in lams:
        x_prev, k_l, _ = coordinate_descent(A_train, b_train, 1000, 1e-6, l, x0=x_prev)
        path.append(x_prev.copy())
        sweeps.append(k_l)
    path = np.array(path)
    
    fig, ax = plt.subplots(figsize=(8,5))
    ax.semilogx(lams, path)
    ax.axvline(lam, ls="--", c="gray", label=r"$\lambda=10$")
    ax.invert_xaxis()
    ax.set_xlabel(r"$\lambda$ (log scale)")
    ax.set_ylabel(r"Coefficient")
    ax.set_title("LASSO regularization path (coordinate descent, warm start)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("../outputs/Q3_regularization_path.png") 


if __name__ == '__main__':
    main()