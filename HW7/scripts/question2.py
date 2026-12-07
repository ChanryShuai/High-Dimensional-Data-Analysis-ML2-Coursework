# %% setup
import numpy as np
import pandas as pd
from scipy.fft import dct
import scipy.linalg as sl
import cvxpy as cp
from pathlib import Path
import matplotlib.pyplot as plt

seed = 42
rng = np.random.default_rng(seed)

tol = 1e-3

def make_phi(M, N, DCT, rng):

    def _gaussian_matrix(M, N, rng):
        return 1/np.sqrt(M)*rng.standard_normal(size=(M, N))

    def _partial_DCT(M, N, DCT, rng):
        idx = rng.choice(N, size=M, replace=False) # randomly select M rows 
        return np.sqrt(N/M) * DCT[idx, :] # partial DCT matrix


    def _toeplitz_matrix(M, N, rng):
        c = rng.standard_normal(M)
        r = rng.standard_normal(N)
        return 1/np.sqrt(M) * sl.toeplitz(c, r)

    phi_gaussian = _gaussian_matrix(M, N, rng)
    phi_DCT = _partial_DCT(M, N, DCT, rng)
    phi_Toeplitz = _toeplitz_matrix(M, N, rng)

    return phi_gaussian, phi_DCT, phi_Toeplitz


def sparse_signal(N, S, rng):
    x = np.zeros(N)
    idx = rng.choice(N, size=S, replace=False)
    x[idx] = rng.standard_normal(S)
    return x


def l1_recovery(Phi, y):
    x = cp.Variable(Phi.shape[1])
    objective = cp.Minimize(cp.norm(x, 1))
    constraints = [Phi @ x == y]
    problem = cp.Problem(objective, constraints)
    
    try:
        problem.solve()
    except cp.error.SolverError:
        return None
    
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or x.value is None:
        return None

    return x.value


def run_trial(make_phi, M, S, N, DCT, rng):

    phi_gaussian, phi_DCT, phi_Toeplitz = make_phi(M, N, DCT, rng)
    x_signal = sparse_signal(N, S, rng)
    x_hat_results = {}

    for name, phi in zip(['Gaussian', 'DCT', 'Toeplitz'], [phi_gaussian, phi_DCT, phi_Toeplitz]):
        y = phi @ x_signal
        x_hat = l1_recovery(phi, y) 
        if x_hat is None: x_hat_results[name] = np.inf
        else: x_hat_results[name] = np.linalg.norm(x_signal - x_hat)

    return x_hat_results


# %% Main 

def main():

    N = 256
    T = 20
    Ms = np.arange(20, 200+20, 20)
    Ss = np.arange(5, 50+5, 5)
    
    DCT = dct(np.eye(N), norm='ortho', axis=0) # default type II: discrete cosine transform basis 

    P = np.zeros((3, len(Ms), len(Ss)))
    names = ['Gaussian', 'DCT', 'Toeplitz']

    for i, M in enumerate(Ms):
        for j, S in enumerate(Ss):
            counter = {name: 0 for name in names}
            for _ in range(T):
                errors = run_trial(make_phi, M, S, N, DCT, rng)
                for name in names:
                    if errors[name] < tol:
                        counter[name] += 1
            for k, name in enumerate(names):
                P[k, i, j] = counter[name] / T
        print(f"Progress: M={M}, P={P[:, i, :]}")
    
    print(pd.concat({n: pd.DataFrame(P[k], index=Ms, columns=Ss) for k, n in enumerate(names)}, names=['matrix', 'M']).round(2))

    return P, Ms, Ss, names, T


if __name__ == "__main__":

    P, Ms, Ss, names, T = main()

    out_dir = Path(__file__).resolve().parent.parent / "outputs" 
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir/"question2.npz"
    np.savez(out_file, P=P, Ms=Ms, Ss=Ss, names=np.array(names), T=T, seed=seed, tol=tol)


# %% plot
d = np.load(out_file)
P, Ms, Ss, names, T = d['P'], d['Ms'], d['Ss'], d['names'], d['T']

fig, axes = plt.subplots(1, 3, figsize = (15, 4.5), sharex=True, sharey=True, constrained_layout=True)

for mode, ax in enumerate(axes):
    Z = P[mode].T 
    mesh = ax.pcolormesh(Ms, Ss, Z, shading="nearest", cmap="viridis", vmin=0, vmax=1)
    ax.set_title(names[mode])
    ax.set_xlabel("M (measurements)")
    ax.set_xticks(Ms)
    ax.set_yticks(Ss)
    cs = ax.contour(Ms, Ss, Z, levels=[0.5], colors="red", linewidths=2)
    ax.clabel(cs, fmt={0.5: "50%"})
axes[0].set_ylabel("S (sparsity)")

# Add colorbar and save figure.
fig.colorbar(mesh, ax=axes, label="Recovery probability $P$")

plt.savefig(out_dir / "question2.png")


# %%
