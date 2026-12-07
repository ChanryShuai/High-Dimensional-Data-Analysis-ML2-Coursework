# %%
from scipy.io import loadmat
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

def singular_value_thresholding(Y, threshold):
    
    U, S_tau, V_T = np.linalg.svd(Y, full_matrices=False)
    S_tau = np.maximum(S_tau - threshold, 0 )
    rank = int((S_tau > 0 ).sum())

    return (U[:, :rank] * S_tau[:rank]) @ V_T[:rank, :], rank

def l1_soft_thresholding(X, threshold):
    return np.sign(X) * np.maximum(np.abs(X) - threshold, 0)

def RPCA(M, lam, tol=1e-7, max_iter=10000):

    n1, n2 = M.shape
    mu = n1 * n2 / (4 * np.abs(M).sum())
    normM = np.linalg.norm(M, "fro")

    S = np.zeros_like(M)
    Y = np.zeros_like(M)
    for i in range(1, max_iter + 1):
        L, _ = singular_value_thresholding(M - S + Y / mu, 1 / mu)
        S = l1_soft_thresholding(M - L + Y / mu, lam / mu)
        Y = Y + mu * (M - L - S)
        if np.linalg.norm(M - L - S, "fro") / normM < tol:
            break
    return L, S, i

# %%
ROOT = Path(__file__).resolve().parents[1]
data = loadmat(ROOT / "data" / "Question4-7.mat") 

M, height, width = data['M'].astype(float), data['height'].item(), data['width'].item()
n1, n2 = M.shape
print("pixel range:", M.min(), M.max()) 

# %%
lam0 = 1/ np.sqrt(np.max(M.shape))
L, S, iters = RPCA(M, lam0)
sv = np.linalg.svd(L, compute_uv=False)
eff_rank = int((sv > 0.01 * sv[0]).sum())
frac_nonzero = np.mean(S != 0)
print(iters, eff_rank, frac_nonzero)
print("relative residual:", np.linalg.norm(M - L - S) / np.linalg.norm(M)) 

# %%
absS = np.abs(S)
print("top singular values of L:", sv[:4].round(2))
print("median |S|:", np.median(absS))
print("fraction |S| > 1:", np.mean(absS > 1), " fraction |S| > 5:", np.mean(absS > 5))
print("foreground pixels (|S| > 5) per frame:", (absS > 5).sum(axis=0))
print("mean intensity per frame, M:", M.mean(axis=0).round(1))
print("mean intensity per frame, L:", L.mean(axis=0).round(1))

# %%
frames = [2, 8, 16, 22, 30, 38]
rows = [("Original", M), ("Low-rank L", L), ("|S|", np.abs(S))]
fig, axes = plt.subplots(3, 6, figsize=(13, 6.5))
for i, (name, A) in enumerate(rows):
    for j, frame in enumerate(frames):
        ax = axes[i, j]
        ax.imshow(A[:, frame - 1].reshape(height, width, order="F"), cmap='gray') 
        if i == 0: ax.set_title(f"Frame {frame}")
        if j == 0: ax.set_ylabel(name)
fig.tight_layout()
fig.savefig(ROOT / "outputs" / "question4.png") 

# %%
lambdas = [1/ np.sqrt(np.max(M.shape)) * f for f in [0.5, 2, 3, 6]]
for lam in lambdas:
    L, S, iters = RPCA(M, lam)
    sv = np.linalg.svd(L, compute_uv=False)
    eff_rank = int((sv > 0.01 * sv[0]).sum())
    frac_nonzero = np.mean(S != 0)
    print("lambda=",lam, " iters:",iters,"eff_rank:",eff_rank," frac_nonzero:",frac_nonzero)


# %%
