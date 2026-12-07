from scipy.io import loadmat, whosmat
from scipy.interpolate import BSpline
import numpy as np
import matplotlib.pyplot as plt


def build_reduced_features(X, B, dt): 
    Z = []
    for j in range(X.shape[2]):
        Z_j = X[:, :, j] @ B * dt
        Z.append(Z_j)

    return np.hstack(Z)

def lambda_max(Z, y, groups):
    """Smallest lambda at which every group is zero (1/2 scaling, centered Z and y).
    Optimal iff ||Z_j^T y||_2 <= lambda for every group j.
    """
    return max(np.linalg.norm(Z[:, g].T @ y) for g in groups)

def block_soft_thresholding(v, kappa):
    norm_v = np.linalg.norm(v)
    if norm_v <= kappa:
        return np.zeros_like(v)
    else:
        return (1 - kappa / norm_v) * v

def group_lasso(Z, y, lam, groups, theta_init, tol=1e-8, max_iter=10000):

    theta = theta_init.copy()
    res = y - Z @ theta

    step_sizes = []

    # Step size
    for g in groups:
        Z_j = Z[:, g]
        L_j = np.linalg.eigvalsh(Z_j.T @ Z_j).max()
        t_j = 1 / L_j
        step_sizes.append(t_j)

    for it in range(max_iter):
        theta_old = theta.copy()

        for g, t_j in zip(groups, step_sizes):
            Z_j = Z[:, g]
            v = theta[g] + t_j * (Z_j.T @ res)
            theta_new_j = block_soft_thresholding(v, t_j * lam)
            res = res - Z_j @ (theta_new_j - theta[g])
            theta[g] = theta_new_j

        if np.max(np.abs(theta - theta_old)) < tol:
            break

    return theta   

def group_lasso_path(Z, y, lams, groups):
    """Compute group lasso solution for multiple lambda values."""
    theta_init = np.zeros(Z.shape[1])
    thetas = []

    for lam in lams:
        theta = group_lasso(Z, y, lam, groups, theta_init)
        thetas.append(theta)
        theta_init = theta.copy()

    return np.array(thetas)   

def check_lambda_max(Z, y, groups):
    """Sanity check for group_lasso: all groups zero at lambda_max, a group enters just below it."""
    lam_max = lambda_max(Z, y, groups)
    grad_norms = np.array([np.linalg.norm(Z[:, g].T @ y) for g in groups])
    theta0 = np.zeros(Z.shape[1])

    theta_at = group_lasso(Z, y, lam_max, groups, theta0)
    theta_below = group_lasso(Z, y, 0.99 * lam_max, groups, theta0)
    norms_at = np.array([np.linalg.norm(theta_at[g]) for g in groups])
    norms_below = np.array([np.linalg.norm(theta_below[g]) for g in groups])

    print(f"lambda_max = {lam_max:.4f}")
    print(f"  at lambda_max:        all groups zero? {np.allclose(norms_at, 0)}")
    print(f"  at 0.99 * lambda_max: nonzero sensors = {np.flatnonzero(norms_below > 0) + 1}")
    print(f"  expected first sensor (largest ||Z_j^T y||): {np.argmax(grad_norms) + 1}")
    return lam_max

def cv_group_lasso(Z, y, lams, group, k=5, seed=0):

    permutations = np.random.default_rng(seed).permutation(len(y))
    folds = np.array_split(permutations, k)
    mse_by_folds = np.zeros((k, len(lams)))

    for fold, val_idx in enumerate(folds):
        train_idx = np.setdiff1d(permutations, val_idx)
        Z_train, Z_val = Z[train_idx], Z[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        Z_mean, y_mean = Z_train.mean(axis=0), y_train.mean()

        thetas = group_lasso_path(Z_train - Z_mean, y_train - y_mean, lams, group)
        preds = y_mean + (Z_val - Z_mean) @ thetas.T
        mse_by_folds[fold] = np.mean((preds - y_val[:, None]) ** 2, axis=0)

    cv_mean = mse_by_folds.mean(axis=0)
    cv_se = mse_by_folds.std(axis=0, ddof=1) / np.sqrt(k)

    return cv_mean, cv_se
        

def main():
    # Lists (variable_name, shape, data_type) without loading data into RAM
    info = whosmat("../data/Sensors.mat")
    #for name, shape, dtype in info:
    #    print(f"{name}: shape={shape}, type={dtype}")

    data = loadmat("../data/Sensors.mat")
    Xtrain = data['Xtrain'] # Xtrain: shape=(120, 100, 10), type=double; sensors share the same scale
    ytrain = data['ytrain'].ravel() # ytrain: flattened to vector shape=(1, 120), type=double
    Xtest = data['Xtest'] # Xtest: shape=(60, 100, 10), type=double
    ytest = data['ytest'].ravel() # ytest: flattened to vector shape=(1, 60), type=double
    t = data['t'].ravel() # t: flattened to vector shape=(1, 100), type=double

    # Sensor plot_sensor
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    for j, ax in enumerate(axes.ravel()):
        ax.plot(t, Xtrain[:, :, j].T, linewidth=0.6, alpha=0.4)
        mean_line, = ax.plot(t, Xtrain[:, :, j].mean(axis=0), color="red", linewidth=2)   
        ax.set_title(f"Sensor {j+1}")
    fig.supxlabel("Time")
    fig.supylabel("Sensor reading")
    fig.suptitle("Sensors Observations")
    fig.legend([mean_line], ["Mean"], loc="upper right")
    plt.setp(axes, xlim=(0.0, 1.0), ylim=(-5.0, 5.0))
    plt.tight_layout()
    plt.savefig("../outputs/sensors.png")
    plt.close()

    # BSpline
    # Knots
    degree = 3
    inner_knots = np.linspace(0, 1, 8)
    knots = np.pad(inner_knots, pad_width=(degree, degree), mode='edge')  
    # Basis
    B = BSpline.design_matrix(t, knots, degree).toarray() # shape: (100, 10) 

    dt = t[1] - t[0]
    Ztrain = build_reduced_features(Xtrain, B, dt)
    Ztest = build_reduced_features(Xtest, B, dt)

    groups = [np.arange(10*j, 10*j + 10) for j in range(10)]

    ycentered = ytrain - ytrain.mean()
    Zmean = Ztrain.mean(axis=0)
    Ztrain_centered = Ztrain - Zmean # Shape: (120, 100)
    Ztest_centered = Ztest - Zmean # Shape: (60, 100)

    # Lambda_max and solver sanity check
    lam_max = check_lambda_max(Ztrain_centered, ycentered, groups)
    lams = np.logspace(np.log10(lam_max), np.log10(lam_max * 1e-3), 50)

    # Group Lasso 
    # thetas = group_lasso_path(Ztrain_centered, ycentered, lams, groups)

    # CV Group Lasso
    cv_mean, cv_se = cv_group_lasso(Ztrain, ytrain, lams, groups, k=5, seed=0)

    i_min = np.argmin(cv_mean)
    lam_min = lams[i_min]
    threshold = cv_mean[i_min] + cv_se[i_min]
    lam_1se = lams[cv_mean <= threshold].max() # largest lambda within 1 SE 

    plt.errorbar(lams, cv_mean, yerr=cv_se, fmt = ',-', capsize=2, ecolor = "lightgray", elinewidth=1)
    plt.axvline(x = lam_min, color = 'g', linestyle = '--', label = rf"$\lambda_{{min}}$: {lam_min:.3f}")
    plt.axvline(x = lam_1se, color = 'r', linestyle = '--', label = rf"$\lambda_{{1se}}$: {lam_1se:.3f}")
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Lambda (log scale)')
    plt.ylabel('MSE')
    plt.legend()
    plt.title('Group Lasso Cross-Validation Curve')
    plt.savefig('../outputs/group_lasso_cv_curve.png')
    plt.close()

    theta_min = group_lasso(Ztrain_centered, ycentered, lam_min, groups, np.zeros(100))
    theta_1se = group_lasso(Ztrain_centered, ycentered, lam_1se, groups, np.zeros(100))

    norms_min = [np.linalg.norm(theta_min[g]) for g in groups]
    norms_1se = [np.linalg.norm(theta_1se[g]) for g in groups]

    for j in range(10):
        print(f"Sensor {j+1:2d}: {norms_min[j]:.4f}  {norms_1se[j]:.4f}")

    # Retained sensors 
    retained = [j for j in range(10) if norms_1se[j] > 0]  
    for j in retained:
        beta_j = B @ theta_1se[groups[j]]
        plt.plot(t, beta_j, label=f"Sensor {j+1}")
    plt.xlabel("Time")
    plt.ylabel(r"$\hat\beta_j(\tau)$")
    plt.title(r"Estimated coefficient functions ($\lambda_{1se}$)")
    plt.legend()
    plt.savefig("../outputs/group_lasso_coef_functions.png")
    plt.close()

    # Part (d): test-set prediction
    y_mean = ytrain.mean()

    def test_mse(theta):
        yhat = y_mean + Ztest_centered @ theta   # center test Z with TRAINING means
        return np.mean((ytest - yhat) ** 2)

    # Unpenalized fit on the same 100 B-spline coefficients (OLS, lambda = 0)
    theta_ols, *_ = np.linalg.lstsq(Ztrain_centered, ycentered, rcond=None)

    print("\nPart (d): test MSE")
    print(f"  Group LASSO (lambda_1se = {lam_1se:.3f}): {test_mse(theta_1se):.4f}")
    print(f"  Group LASSO (lambda_min = {lam_min:.3f}): {test_mse(theta_min):.4f}")
    print(f"  Unpenalized OLS (100 coefficients):   {test_mse(theta_ols):.4f}")
    print(f"  Train MSE, OLS:        {np.mean((ycentered - Ztrain_centered @ theta_ols) ** 2):.4f}")
    print(f"  Train MSE, lambda_1se: {np.mean((ycentered - Ztrain_centered @ theta_1se) ** 2):.4f}")
    print(f"  cond(Ztrain_centered): {np.linalg.cond(Ztrain_centered):.2e}")

if __name__ == "__main__":
    main()

