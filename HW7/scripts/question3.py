# %%
from scipy.io import loadmat
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# %%
def soft_thresholding(Y, threshold):
    
    U, S_tau, V_T = np.linalg.svd(Y, full_matrices=False)
    S_tau = np.maximum(S_tau - threshold, 0 )
    rank = int((S_tau > 0 ).sum())

    return (U[:, :rank] * S_tau[:rank]) @ V_T[:rank, :], rank

# %%
def SVT(X, Omega, tau, delta, X_true=None, max_iter = 1000, tol = 1e-4):
    X_true = X if X_true is None else X_true 
    
    Y_prev = np.zeros_like(X)
    for i in range(1, max_iter+1):
        Zk, rank = soft_thresholding(Y_prev, tau)
        Y = Y_prev + delta * Omega * (X - Zk)
        error = np.linalg.norm((X - Zk)[Omega]) / np.linalg.norm(X[Omega])
        if error < tol: 
            print(f"Converged in {i} iterations.")
            break
        Y_prev = Y
    else: 
        print(f"Did not converge after {max_iter} iterations.")

    final_err = np.linalg.norm((X_true-Zk)[~Omega]) / np.linalg.norm((X_true)[~Omega])

    return Zk, i, final_err, rank
    
# %%
def PFBS(X, Omega, lam, delta=1, X_true=None, max_iter = 1000, tol = 1e-6):
    X_true = X if X_true is None else X_true 
    
    Y_prev = np.zeros_like(X)
    Z_prev = np.zeros_like(X)
    for i in range(1, max_iter+1):
        Zk, rank = soft_thresholding(Y_prev, lam*delta)
        Y = Zk+ delta * Omega * (X - Zk)
        if i >1 and np.linalg.norm(Z_prev) > 0:
            error = np.linalg.norm((Zk - Z_prev))/ np.linalg.norm(Z_prev)
            if error < tol: 
                print(f"Converged in {i} iterations.")
                break
        Y_prev = Y
        Z_prev = Zk
    else: 
        print(f"Did not converge after {max_iter} iterations.")

    final_err = np.linalg.norm((X_true-Zk)[~Omega]) / np.linalg.norm((X_true)[~Omega])

    return Zk, i, final_err, rank

# %%
def main():

    # %%
    ROOT = Path(__file__).resolve().parents[1]
    data = loadmat(ROOT / "data" / "Question3-2.mat") 
    
    
    X, Omega = data["X"], data["Omega"].astype(bool) 
    Xn = data["Xn"]
    # %%
    p = Omega.mean()
    delta = 1.2 / p
    taus = [200, 500, 1000, 2000, 4000]

    results = []
    for tau in taus:
        results.append(SVT(X, Omega, tau, delta)) 
    
    table = pd.DataFrame([(tau, it, rank, err) for tau, (_, it, err, rank) in zip(taus, results)], columns = ["tau", "iterations", "rank", "rel_err_missing"])
    print(table)

    best_idx = table["rel_err_missing"].idxmin()
    best_tau = table.loc[best_idx, "tau"]
    best_recovered = results[best_idx][0]
    observed = np.where(Omega, X, np.nan)

    # plots
    fig, axes = plt.subplots(1, 3, figsize = (12, 3.6), sharex=True, sharey=True, constrained_layout=True) 
    v = np.percentile(np.abs(X), 99)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    kw = dict(cmap=cmap, vmin=-v, vmax=v, aspect="auto", interpolation="nearest")

    panels = [(X, r"True $X$"),
            (observed, "Observed (40% missing)"),
            (best_recovered, rf"Recovered, $\tau$ = {best_tau}")]
    
    for ax, (M, title) in zip(axes, panels):
        im = ax.imshow(M, **kw)
        ax.set_title(title)
        ax.set_xlabel("Time epoch")
    axes[0].set_ylabel("Sensor")
    fig.colorbar(im, ax=axes, shrink=0.8, extend="both")
    fig.savefig(ROOT / "outputs" / "question3_SVT.png", dpi=200)

    # Noisy Data
    Zk, i, err, rank = SVT(Xn, Omega, best_tau, delta, X_true=X)
    table = pd.DataFrame([(i, err, rank)], columns = ["iter", "rel_err", "rank"])
    print(table)

    # %%
    lambdas = [1, 3, 5, 5.5, 6, 6.5, 7, 8, 10, 12, 15, 20, 30, 50, 100]
    results_PFBS = []
    for lam in lambdas: 
        results_PFBS.append(PFBS(Xn, Omega, lam, X_true=X))

    table_PFBS = pd.DataFrame([(lam, it, rank, err) for lam, (_, it, err, rank) in zip(lambdas, results_PFBS)], columns = ["lambda", "iterations", "rank", "rel_err_missing"])
    print(table_PFBS)

    # PFBS: error and rank vs lambda
    best_lam_idx = table_PFBS["rel_err_missing"].idxmin()
    best_lam = table_PFBS.loc[best_lam_idx, "lambda"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True, constrained_layout=True)

    ax1.plot(table_PFBS["lambda"], table_PFBS["rel_err_missing"], "o-", color="tab:blue", label="PFBS")
    ax1.axhline(err, color="tab:red", ls="--", lw=1, label=rf"SVT on $X_n$ ($\tau$ = {best_tau})")
    ax1.set_yscale("log")
    ax1.set_yticks([0.05, 0.1, 0.2, 0.4])
    ax1.set_yticklabels(["0.05", "0.10", "0.20", "0.40"])
    ax1.minorticks_off()
    ax1.set_ylabel(r"Error on missing entries $\varepsilon$")
    ax1.legend()
    ax1.set_title(rf"PFBS on noisy data (lowest error at $\lambda$ = {best_lam:g})")

    ax2.plot(table_PFBS["lambda"], table_PFBS["rank"], "s-", color="tab:orange", label=r"rank$(\hat{Z})$")
    ax2.axhline(6, color="gray", ls="--", lw=1, label="true rank 6")
    ax2.set_ylabel(r"rank$(\hat{Z})$")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"$\lambda$")
    ax2.legend()

    for ax in (ax1, ax2):
        ax.axvline(best_lam, color="gray", ls=":", lw=1)
        ax.grid(True, which="major", alpha=0.3)
    fig.savefig(ROOT / "outputs" / "question3_PFBS.png", dpi=200)


# %%
if __name__ == "__main__":
    main()



