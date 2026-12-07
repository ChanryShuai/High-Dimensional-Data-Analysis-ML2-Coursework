import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from scipy.interpolate import BSpline
from scipy.interpolate import make_smoothing_spline
import matplotlib.pyplot as plt

# Load Data (50 cells x 200 time points)
df = pd.read_csv("data/Question3-4.csv", header=None)
data = df.values

# 200 equally spaced points of discharge time [0,1]
t = np.linspace(0, 1, 200)

# Sample mean over the 50 cells at each time point
y_bar = np.mean(data, axis=0) # column wise: (200,)

print(f"Shape of y_bar: {y_bar.shape}")
print(f"Start voltage at t=0: {y_bar[0]:.4f}")
print(f"End voltage at t=1: {y_bar[-1]:.4f}\n")

# Shared 5-fold split for all models in Question 3 (for comparability)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
folds = list(kf.split(t))

def _MSE_CV_helper(H, y, folds):
    fold_mses = []
    for train_idx, val_idx in folds:
        H_train, H_val = H[train_idx], H[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # 1. Fit model on training fold: calculating least squares coefficients
        beta_train = np.linalg.lstsq(H_train, y_train, rcond=None)[0]
        # 2. Predict on validation fold: y_pred = H_val @ beta
        y_pred = H_val @ beta_train
            
        # 3. Compute validation MSE and append to fold_mses
        mse = np.mean((y_pred - y_val)**2)
        fold_mses.append(mse)
    
    return np.mean(fold_mses)
    
# a). Cubic splines with truncated power basis
def _cubic_spline_basis(t, knots):
    # Global polynomial of degree 3:
    cols = [np.ones_like(t), t, t**2, t**3]

    # Loop through the interior knots and add truncated power terms:
    for xi in knots:
        cols.append(np.maximum(0, t - xi)**3)

    # Full Design matrix:
    B = np.column_stack(cols)
    return B

def cubic_spline_result(t, y_bar, folds):
    # Tuning K via 5-Fold CV
    K_range = range(5, 31)   # vary interior knots from 5 to 30
    cv_mse_a = {}

    for K in K_range:
        knot_list = np.linspace(0, 1, K+2)[1:-1]
        H = _cubic_spline_basis(t, knot_list)     
        cv_mse_a[K] = _MSE_CV_helper(H, y_bar, folds)

    best_K_a = min(cv_mse_a, key=cv_mse_a.get)

    return best_K_a, cv_mse_a, cv_mse_a[best_K_a]

# b). Cubic B-splines
def cubic_BSpline_result(t, y_bar, folds):
    # Tuning K via 5-Fold CV
    K_range = range(5, 31)   # vary interior knots from 5 to 30
    cv_mse_cb = {}

    for K in K_range:
        # Repeating boundary knots 4 times at both ends ensures the B-spline basis starts and ends sharply at the domain boundaries [0,1]
        # while maintaining C^2 smoothness across the K interior knots.
        knot_BSpline = np.linspace(0, 1, K+2)[1:-1]
        full_knots = np.concatenate(([0]*4, knot_BSpline, [1]*4))
        H = BSpline.design_matrix(t, full_knots, k=3).toarray()

        cv_mse_cb[K] = _MSE_CV_helper(H, y_bar, folds)   

    best_K_cb = min(cv_mse_cb, key=cv_mse_cb.get)

    return best_K_cb, cv_mse_cb, cv_mse_cb[best_K_cb]
        
        
# c). Smoothing spline 
def smoothing_spline_result(t, y_bar, folds):
    """
    Because knots are placed at all 200 data points, the natural cubic spline basis matrix N is square and invertible.
    Therefore, the smoother matrix S_lambda = N(N^T N + lambdaOmega)^(-1)N^T algebraically simplifies to the exact Reinsch formulation:
    S_lambda = (I + lambdaK)^(-1) with K = Delta^T W^(-1) Delta
    """

    h = np.diff(t)
    Delta = np.zeros((len(t)-2, len(t)))
    for i in range(len(t) - 2):
        Delta[i, i] = 1/h[i]
        Delta[i, i+1] = -1/h[i] - 1/h[i+1]
        Delta[i, i+2] = 1/h[i+1]
    
    W = np.zeros((len(t)-2, len(t)-2))
    for i in range(len(t) - 2):
        W[i, i] = (h[i] + h[i+1]) / 3
        if i < len(t) -3:
            W[i, i+1] = h[i+1] / 6
            W[i+1, i] = h[i+1] / 6

    K = Delta.T @ np.linalg.inv(W) @ Delta

    lambdas = np.logspace(-8, -2, 200)

    GCV = {}
    for lam in lambdas:
        # Smoother Matrix
        S_lambda = np.linalg.inv(np.eye(200) + lam * K)
        y_hat = S_lambda @ y_bar
        df = np.trace(S_lambda)
        GCV[lam] = np.mean((y_bar - y_hat)**2) / (1 - df/200)**2

    best_lambda = min(GCV, key=GCV.get)
    S_best = np.linalg.inv(np.eye(200) + best_lambda * K)
    best_df = np.trace(S_best)

    fold_mses = []
    for train_idx, val_idx in folds:
        t_train, t_val = t[train_idx], t[val_idx]
        y_train, y_val = y_bar[train_idx], y_bar[val_idx]
        
        spl = make_smoothing_spline(t_train, y_train, lam=best_lambda)
        y_pred = spl(t_val)

        mse = np.mean((y_pred - y_val)**2)
        fold_mses.append(mse)
    
    cv_mse_sspl = np.mean(fold_mses)

    return best_lambda, best_df, cv_mse_sspl

# d). Kernel regression with a Gaussian Kernel

def _gaussian_kernel_predict(t_train, y_train, t_val, h):
    predictions = []
    for t_0 in t_val:
        # Distance from this t_0 to all t_train points
        d = t_0 - t_train
        # Bell curve weights
        w = np.exp(-0.5 *(d / h)**2)
        # Weighted average:
        y_hat = np.sum(w * y_train) / np.sum(w)
        predictions.append(y_hat)
    return np.array(predictions)

def kernel_regression_result(t, y_bar, folds):
    h_range = np.linspace(0.002, 0.05, 100)
    cv_mse_kr = {}

    for h in h_range:
        fold_mses = []
        for train_idx, val_idx in folds:
            t_train, t_val = t[train_idx], t[val_idx]
            y_train, y_val = y_bar[train_idx], y_bar[val_idx]

            # Predict using kernel regression:
            y_pred = _gaussian_kernel_predict(t_train, y_train, t_val, h)
            
            # Calculate validation MSE:
            mse = np.mean((y_pred - y_val) ** 2)
            fold_mses.append(mse)
        
        cv_mse_kr[h] = np.mean(fold_mses)

    best_h = min(cv_mse_kr, key=cv_mse_kr.get)
    return best_h, cv_mse_kr[best_h]

def plot_results(t, y_bar, best_K_a, best_K_cb, best_lambda, best_h):

    fig = plt.figure(figsize=(12, 8))

    # Cubic Spline (Truncated Power Basis)
    plt.subplot(2,2,1)
    plt.plot(t, y_bar, ".", label = "Observed Data", alpha = 0.5)
    H_best_a = _cubic_spline_basis(t, np.linspace(0,1, best_K_a+2)[1:-1])
    beta_best_a = np.linalg.lstsq(H_best_a, y_bar, rcond=None)[0]
    y_fit_a = H_best_a @ beta_best_a
    plt.plot(t, y_fit_a, "-", color = "red", linewidth=1.5, label="Fitted Model")
    plt.title(f"Cubic Spline (K={best_K_a})")

    # Cubic B-splines
    plt.subplot(2,2,2) 
    plt.plot(t, y_bar, ".", alpha = 0.5) 
    knot_BSpline = np.linspace(0,1, best_K_cb+2)[1:-1]
    full_knots = np.concatenate(([0]*4, knot_BSpline, [1]*4))
    H_best_b = BSpline.design_matrix(t, full_knots, k=3).toarray()
    beta_best_b = np.linalg.lstsq(H_best_b, y_bar, rcond=None)[0]
    y_fit_b = H_best_b @ beta_best_b
    plt.plot(t, y_fit_b, "-", color = "red", linewidth = 1.5)
    plt.title(f"Cubic B-spline (K={best_K_cb})")

    # Smoothing Spline
    plt.subplot(2,2,3)
    plt.plot(t, y_bar, ".", alpha = 0.5)
    spl = make_smoothing_spline(t, y_bar, lam=best_lambda)
    plt.plot(t, spl(t), "-", color = "red", linewidth = 1.5)
    plt.title(f"Smoothing Spline (lambda={best_lambda:.2e})")

    # Kernel Regression with a Gaussian Kernel
    plt.subplot(2,2,4)
    plt.plot(t, y_bar, ".", alpha = 0.5)
    y_fit_d = _gaussian_kernel_predict(t, y_bar, t, best_h)
    plt.plot(t, y_fit_d, "-", color = "red", linewidth = 1.5)
    plt.title(f"Kernel Regression (h={best_h:.4f})")
    
    fig.legend(loc='upper center', ncol=2, fontsize=11, bbox_to_anchor=(0.5,1.02))
    plt.tight_layout()
    plt.savefig("q3_regression.png", bbox_inches='tight') 
    plt.close()

if __name__ == "__main__":
    best_K_a, all_mse_a, best_mse_a = cubic_spline_result(t, y_bar, folds)
    print("--- Part (a) Cubic Spline (Truncated Power Basis) ---")
    print(f"Optimal Interior Knots (K): {best_K_a}")
    print(f"Optimal 5-Fold CV MSE:      {best_mse_a:.6e}")
    
    best_K_cb, all_mse_cb, best_mse_cb = cubic_BSpline_result(t, y_bar, folds)
    print("--- Part (b) Cubic B-splines ---")
    print(f"Optimal Interior Knots (K): {best_K_cb}")
    print(f"Optimal 5-Fold CV MSE:      {best_mse_cb:.6e}")

    best_lambda, best_df, cv_mse_sspl = smoothing_spline_result(t, y_bar, folds)
    print("--- Part (c) Smoothing Spline ---")
    print(f"Optimal Lambda: {best_lambda:.6e}")
    print(f"Effective DF: {best_df}")
    print(f"Optimal 5-Fold CV MSE: {cv_mse_sspl:.6e}")

    best_h, best_mse_kr = kernel_regression_result(t, y_bar, folds)
    print("--- Part (d) Kernel Regression with a Gaussian Kernel ---")
    print(f"Optimal Bandwidth (h): {best_h:.4f}")
    print(f"Optimal 5-Fold CV MSE: {best_mse_kr:.6e}")
    
    plot_results(t, y_bar, best_K_a, best_K_cb, best_lambda, best_h)