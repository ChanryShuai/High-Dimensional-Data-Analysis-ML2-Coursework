import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _exact_line_search(grad, x, d, tol=1e-12, max_expand=60, max_bisect=100):
    """Exact line search: return t ≈ argmin over 0 < t <= t_max of f(x + t·d).

    1. Brackets the minimizer by doubling t until φ′(t) = ∇f(x + t·d)ᵀd turns positive
    2. Bisects on the sign of φ′. (uses φ′ rather than f because near the optimum f is too flat to compare reliably in floating point.)
    """

    def dphi(t):
        """search for where the slope changes from negative to positive: φ′(t) = ∇f(x + t·d)ᵀd"""
        return grad(x + t*d) @ d

    # largest step that keeps every coordinate positive (k, c > 0)
    mask = d < 0
    if np.any(mask):
        t_max = 0.99 * np.min(x[mask] / -d[mask])
    else:
        t_max = np.inf

    # 1. Bracket: double t_hi until φ′(t_hi) > 0 or the cap is hit - minimizer lies in [t_low, t_hi]
    t_low = 0.0
    t_hi = min(1 / np.linalg.norm(d), t_max)
    for i in range(max_expand):
        if t_hi >= t_max or dphi(t_hi) > 0:
            break
        t_low = t_hi
        t_hi = min(2*t_hi, t_max)

    # 2. Bisect: keep φ′(t_low) < 0 <= φ′(t_hi) and halve the interval
    for i in range(max_bisect):
        t_mid = (t_low + t_hi) / 2
        if dphi(t_mid) < 0:
            t_low = t_mid
        else:
            t_hi = t_mid
        if t_hi - t_low <= tol * t_hi:
            break

    return (t_low + t_hi) / 2

def gradient_descent(f, grad, x0, tol, max_iter):

    x_opt = np.asarray(x0, dtype=float).copy()
    f_opt = f(x_opt)
    x_list = [x_opt]
    f_list = [f_opt]
    converged = False

    for i in range(max_iter):
        g = grad(x_opt)
        if np.linalg.norm(g) <= tol:
            converged = True
            break
        # descent direction
        d = -g
        t = _exact_line_search(grad, x_opt, d)
        if t == 0.0:
            converged = False 
            print("Line search stalled: no descent direction.")
            break
        else:
            x_opt = x_opt + t*d
            f_opt = f(x_opt)
            x_list.append(x_opt)
            f_list.append(f_opt)

    if not converged:
        print(f"gradient_descent: no convergence after {i+1} iterations "
              f"(||grad|| = {np.linalg.norm(grad(x_opt)):.3e})")

    n_iter = len(x_list) - 1

    return x_opt, n_iter, f_opt, np.array(x_list), np.array(f_list), converged


def accelerated_gradient_descent(f, grad, x0, tol, max_iter):

    x_opt = np.asarray(x0, dtype=float).copy()
    f_opt = f(x_opt)
    x_list = [x_opt]
    f_list = [f_opt]
    converged = False

    it = 1
    x_prev = x_opt
    y_mom = x_opt

    for i in range(max_iter):
        g = grad(y_mom)
        if np.linalg.norm(g) <= tol:
            converged = True
            break
        # descent direction
        d = -g  
        t = _exact_line_search(grad, y_mom, d)
        if t == 0.0:
            converged = False 
            print("Line search stalled: no descent direction.")
            break
        else:
            x_opt = y_mom + t*d
            y_mom = x_opt + (it - 1) / (it + 2) * (x_opt - x_prev)
            # momentum can overshoot out of k, c > 0; drop it for this step
            if np.any(y_mom <= 0):
                y_mom = x_opt
            f_opt = f(x_opt)
            x_prev = x_opt
            x_list.append(x_opt)
            f_list.append(f_opt)
            it += 1

    if not converged:
        print(f"accelerated_gradient_descent: no convergence after {i+1} iterations "
              f"(||grad|| = {np.linalg.norm(grad(x_opt)):.3e})")

    n_iter = len(x_list) - 1

    return x_opt, n_iter, f_opt, np.array(x_list), np.array(f_list), converged

def stochastic_gradient_descent(f, grad_i, x0, n, alpha, max_iter, record_every=None, seed=42,
                                shuffle=True):
    """SGD: max_iter epochs of n updates each, every update using one randomly
    drawn observation and fixed step alpha.

    shuffle=True  (random reshuffling): each epoch visits all n observations once,
                  in a fresh random order.
    shuffle=False (as in the slides' MATLAB): each update draws an observation
                  uniformly with replacement, so an epoch repeats some observations
                  and skips about 37% of them.
    Reshuffling makes each epoch's updates add up to roughly one full-gradient step,
    so the iterates wobble far less around the optimum at the same alpha.

    grad_i(x, s) is the gradient of observation s's term alone.
    History is recorded every record_every updates (default n, once per epoch),
    since each f evaluation is a full pass over the data.
    """

    rng = np.random.default_rng(seed)
    if record_every is None:
        record_every = n

    x_opt = np.asarray(x0, dtype=float).copy()
    f_opt = f(x_opt)
    x_list = [x_opt]
    f_list = [f_opt]
    iter_list = [0]
    n_iter = 0

    for epoch in range(max_iter):
        if shuffle:
            order = rng.permutation(n)
        else:
            order = rng.integers(n, size=n)
        for s in order:
            x_opt = x_opt - alpha * grad_i(x_opt, s)
            # no line search to keep k, c > 0, so project back onto the feasible set
            x_opt = np.maximum(x_opt, 1e-6)
            n_iter += 1
            if n_iter % record_every == 0:
                f_opt = f(x_opt)
                x_list.append(x_opt)
                f_list.append(f_opt)
                iter_list.append(n_iter)

    f_opt = f(x_opt)

    return x_opt, n_iter, f_opt, np.array(x_list), np.array(f_list), np.array(iter_list)


def newtons_method(f, grad, hess, x0, tol, max_iter):

    x_opt = np.asarray(x0, dtype=float).copy()
    f_opt = f(x_opt)
    x_list = [x_opt]
    f_list = [f_opt]
    converged = False

    for i in range(max_iter):
        g = grad(x_opt)
        if np.linalg.norm(g) <= tol:
            converged = True
            break
        # descent direction
        d = np.linalg.solve(hess(x_opt), -g)
        if d @ g >= 0:
            # not a descent direction
            d = -g
        t = _exact_line_search(grad, x_opt, d)
        if t == 0.0:
            converged = False 
            print("Line search stalled: no descent direction.")
            break
        else:
            x_opt = x_opt + t*d
            f_opt = f(x_opt)
            x_list.append(x_opt)
            f_list.append(f_opt)

    if not converged:
        print(f"newton's method: no convergence after {i+1} iterations "
              f"(||grad|| = {np.linalg.norm(grad(x_opt)):.3e})")

    n_iter = len(x_list) - 1

    return x_opt, n_iter, f_opt, np.array(x_list), np.array(f_list), converged


def _softplus(z):
    """log(1 + e^z) without overflow, i.e. log(1 + y^c) with z = c·log y."""
    return np.logaddexp(0, z)


def _sigmoid(z):
    """1 / (1 + e^-z) without overflow, i.e. y^c / (1 + y^c) with z = c·log y."""
    return 0.5 * (1 + np.tanh(z / 2))


def make_neg_loglik(y):
    """Build f = -ℓ(k, c) and its derivatives from part (c), for minimization.

    ℓ(k, c) = n log k + n log c + (c-1) Σ log y_i - (k+1) Σ log(1 + y_i^c)

    Returns f, grad, hess (full data) and grad_i (one observation, for SGD).
    Each takes x = [k, c].
    """

    s = np.log(y)
    n = len(y)
    sum_s = s.sum()

    def f(x):
        k, c = x
        if k <= 0 or c <= 0:
            return np.inf
        loglik = n*np.log(k) + n*np.log(c) + (c - 1)*sum_s - (k + 1)*_softplus(c*s).sum()
        return -loglik

    def grad(x):
        k, c = x
        sig = _sigmoid(c*s)
        dl_dk = n/k - _softplus(c*s).sum()
        dl_dc = n/c + sum_s - (k + 1)*(sig*s).sum()
        return -np.array([dl_dk, dl_dc])

    def hess(x):
        k, c = x
        sig = _sigmoid(c*s)
        d2l_dk2 = -n/k**2
        d2l_dkdc = -(sig*s).sum()
        # y^c (log y / (1 + y^c))^2 = (log y)^2 · σ(1 - σ)
        d2l_dc2 = -n/c**2 - (k + 1)*(s**2 * sig*(1 - sig)).sum()
        return -np.array([[d2l_dk2, d2l_dkdc],
                          [d2l_dkdc, d2l_dc2]])

    def grad_i(x, i):
        """Gradient of observation i's term of f alone (sums dropped, n -> 1)."""
        k, c = x
        z = c*s[i]
        dl_dk = 1/k - _softplus(z)
        dl_dc = 1/c + s[i] - (k + 1)*_sigmoid(z)*s[i]
        return -np.array([dl_dk, dl_dc])

    return f, grad, hess, grad_i

def _plot(f_list, x_list, iters, method, xlabel = "Iteration"):

    loglik = -f_list
    k = x_list[:, 0]
    c = x_list[:, 1]
    
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 8))
    for ax, data, param_name in zip(axes, [loglik, k, c], ["Log-Likelihood", "k", "c"]):
        ax.plot(iters, data, marker="o", mfc='r', mec='r', markersize=3) 
        ax.set_ylabel(param_name) 
        ax.grid(True)
    axes[-1].set_xlabel(xlabel)
    fig.suptitle(method)
    fig.tight_layout()
    # plain filename (no spaces or apostrophes) so LaTeX can include it
    fname = method.lower().replace("'", "").replace(" ", "_")
    fig.savefig(f"{fname}.png", dpi=150)
    plt.close(fig)
    

def main():

    data = pd.read_csv("Question2-4.csv")
    y = data.to_numpy()[:, 0]
    n = len(y)
    f, grad, hess, grad_i = make_neg_loglik(y)

    # Gradient Descent
    x0 = np.array([1.0, 1.0])
    tol = 1e-5
    max_iter = 1000
    x_opt, n_iter, f_opt, x_list, f_list, converged = gradient_descent(f, grad, x0, tol, max_iter)
    print(f"Gradient Descent:")
    print(f"Optimal x: {x_opt}")
    print(f"Optimal f(x): {f_opt}")
    print(f"Number of iterations: {n_iter}")
    print(f"Converged: {converged}")
    _plot(f_list, x_list, np.arange(n_iter + 1), "Gradient Descent")

    # Accelerated Gradient Descent
    x_opt, n_iter, f_opt, x_list, f_list, converged = accelerated_gradient_descent(f, grad, x0, tol, max_iter)
    print(f"\nAccelerated Gradient Descent:")
    print(f"Optimal x: {x_opt}")
    print(f"Optimal f(x): {f_opt}")
    print(f"Number of iterations: {n_iter}")
    print(f"Converged: {converged}")
    _plot(f_list, x_list, np.arange(n_iter + 1), "Accelerated Gradient Descent")

    # Stochastic Gradient Descent
    alpha = 1e-3
    max_iter = 100
    x_opt, n_iter, f_opt, x_list, f_list, iter_list = stochastic_gradient_descent(f, grad_i, x0, n, alpha, max_iter)
    print(f"\nStochastic Gradient Descent:")
    print(f"Optimal x: {x_opt}")
    print(f"Optimal f(x): {f_opt}")
    print(f"Number of iterations: {n_iter}")
    _plot(f_list, x_list, iter_list, "Stochastic Gradient Descent", "Updates")

    # Newton's Method
    max_iter = 1000
    x_opt, n_iter, f_opt, x_list, f_list, converged = newtons_method(f, grad, hess, x0, tol, max_iter)
    print(f"\nNewton's Method:")
    print(f"Optimal x: {x_opt}")
    print(f"Optimal f(x): {f_opt}")
    print(f"Number of iterations: {n_iter}")
    print(f"Converged: {converged}")
    _plot(f_list, x_list, np.arange(n_iter + 1), "Newton's Method")

    


if __name__ == "__main__":
    main()
