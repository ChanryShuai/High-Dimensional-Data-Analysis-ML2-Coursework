import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def gauss_newton(g, jacobian, L, x0, tol, max_iter, max_backtrack=50, lam = 1e-10):

    x = np.asarray(x0, dtype=float).copy()
    L_x = L(x)
    alpha = 1.0
    x_list = [x]
    L_list = [L_x]
    converged = False

    for k in range(max_iter):

        res = g(x)
        J = jacobian(x)
        Omega = np.linalg.solve(J.T @ J + lam * np.eye(len(x)), -J.T @ res)

        if np.max(np.abs(Omega)) < tol:
            converged = True
            break
        
        x_new = x + alpha * Omega
        L_new = L(x_new)

        for i in range(max_backtrack):
            if L_new <= L_x:
                break
            alpha *= 0.1
            x_new = x+ alpha * Omega
            L_new = L(x_new)
        
        if L_new > L_x: break

        x = x_new
        L_x = L_new
        x_list.append(x)
        L_list.append(L_x)
        alpha = alpha ** 0.5

    n_iter = len(x_list) - 1

    return x, n_iter, L_x, np.array(x_list), np.array(L_list), converged

def make_residuals(t, T, F):

    def g(betas):
        b0, b1, b2 = betas
        res = F - (b0 + b1 * T)* (1 - np.exp(-2*b2*t))
        return res

    def jacobian(betas):
        b0, b1, b2 = betas
        e_term = np.exp(-2*b2*t)
        J1 = e_term - 1
        J2 = T * (e_term - 1)
        J3 = -2 * t * (b0 + b1*T) * e_term
        
        return np.column_stack([J1, J2, J3])

    def L(betas):
        return g(betas) @ g(betas)
    
    
    return g, jacobian, L

def main():

    data = pd.read_csv("../data/Question3-5.csv")

    t_data = data["time"].to_numpy()
    T_data = data["temperature"].to_numpy()
    F_data = data["flow"].to_numpy()
    
    tol = 1e-8
    max_iter = 50
    betas_0 = np.array([1,0.1,1])

    g, jacobian, L = make_residuals(t_data, T_data, F_data) 
    x_opt, n_iter, L_opt, x_list, L_list, converged = gauss_newton(g, jacobian, L, betas_0, tol, max_iter)

    RMSE = np.sqrt(np.mean(g(x_opt)**2))
    T_unique = np.unique(T_data) 
    RMSE_T = [np.sqrt(np.mean(g(x_opt)[T_data == T_i]**2)) for T_i in T_unique]
    RMSE_dict = dict(zip(T_unique, RMSE_T))

    print("betas: ", x_opt)
    print("number of iterations: ", n_iter)
    print("optimal value: ", L_opt)
    print("converged: ", converged)
    print("RMSE: ", RMSE)
    print("RMSE_T: ", RMSE_T)
    print("RMSE_dict: ", RMSE_dict)

    # Plotting: 
    plt.figure()
    plt.plot(np.arange(n_iter + 1), L_list, marker='o', mfc='r', mec='r', markersize=3)
    plt.xlabel("Iteration")
    plt.xticks(np.arange(n_iter + 1))
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.title("Gauss-Newton Loss")
    plt.grid(True)
    plt.savefig("../outputs/loss_function.png", dpi=150)

    plt.figure() 

    t_grid = np.linspace(0, 10, 200)
    for T_i in T_unique:
        mask = T_data == T_i
        F_fit = (x_opt[0] + x_opt[1] * T_i)* (1 - np.exp(-2*x_opt[2]*t_grid))
        line, = plt.plot(t_grid, F_fit, label = f"T = {T_i:g} fitted")
        plt.scatter(t_data[mask], F_data[mask], s=15, color = line.get_color(), label=f"T = {T_i:g} observed") 
    plt.xlabel("Time")
    plt.ylabel("Flow")
    plt.title("Gauss-Newton Fit")
    plt.legend(loc="lower right", ncol=2, fontsize="small")
    plt.savefig("../outputs/gauss_newton_fit.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()