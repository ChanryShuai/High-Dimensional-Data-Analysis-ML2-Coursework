import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.linalg import khatri_rao
from scipy.optimize import linear_sum_assignment


def cl_als(X,R, max_iter= 200, tol = 1e-5):

    # Unfold the tensor into three matrices
    X1 = X.transpose(0, 2, 1).reshape(21, -1)
    X2 = X.transpose(1, 2, 0).reshape(21, -1)
    X3 = X.transpose(2, 1, 0).reshape(10, -1)

    # initialize random factor matrices
    A1, A2, A3 = np.random.rand(21, R), np.random.rand(21, R), np.random.rand(10, R)
    A1, A2, A3 = A1/np.linalg.norm(A1, axis=0), A2/np.linalg.norm(A2, axis=0), A3/np.linalg.norm(A3, axis=0)
    
    # Convergence test
    for iter in range(max_iter):
        A1_old, A2_old, A3_old = A1.copy(), A2.copy(), A3.copy()

        # Update Factor matrices
        A1, A2, A3, lam = _update_factor_matrices(A1, A2, A3, X1, X2, X3)
        
        # Compute X hat
        X_hat = np.einsum('ir, jr, kr, r -> ijk', A1, A2, A3, lam)
        err = np.linalg.norm(X - X_hat) 
    
        if iter > 0 and abs(err_old - err) / err_old < tol:
            break
        err_old = err

    SSE = err**2
    AIC = 2 * SSE + 2 * R 
    
    return A1, A2, A3, lam, AIC

def _update_factor_matrices(A1, A2, A3, X1, X2, X3): 

    V1 = ((np.transpose(A2)) @ A2) * ((np.transpose(A3)) @ A3)
    W1 = khatri_rao(A3, A2)
    A1_update = X1 @ W1 @ np.linalg.pinv(V1)
    A1_norm = A1_update/np.linalg.norm(A1_update, axis=0)

    V2 = ((np.transpose(A1_norm)) @ A1_norm) * ((np.transpose(A3)) @ A3)
    W2 = khatri_rao(A3, A1_norm)
    A2_update = X2 @ W2 @ np.linalg.pinv(V2)
    A2_norm = A2_update/np.linalg.norm(A2_update, axis=0)
    
    V3 = ((np.transpose(A1_norm)) @ A1_norm) * ((np.transpose(A2_norm)) @ A2_norm)
    W3 = khatri_rao(A2_norm, A1_norm)
    A3_update = X3 @ W3 @ np.linalg.pinv(V3)
    final_lam = np.linalg.norm(A3_update, axis=0)
    A3_norm = A3_update/final_lam
    
    return A1_norm, A2_norm, A3_norm, final_lam


def material_comparison(X, Y, R, name_x="Material 1", name_y="Specimen 3"):

    np.random.seed(42)
    ar1, br1, cr1, lam1, AIC1 = cl_als(X, R, max_iter= 200, tol = 1e-5) 
    np.random.seed(42)
    ar2, br2, cr2, lam2, AIC2 = cl_als(Y, R, max_iter= 200, tol = 1e-5)  
    
    # build 4x4 paired similarity matrix
    # Temporal (cosine) similarity:
    temporal_sim = np.zeros((R,R))
    fms = np.zeros((R,R))
    for i in range(R):
        for j in range(R):
            temporal_sim[i, j] = abs(np.dot(cr1[:, i], cr2[:, j]))
            fms[i, j] = (abs(np.dot(ar1[:, i], ar2[:, j])) * 
                         abs(np.dot(br1[:, i], br2[:, j])) * 
                         abs(np.dot(cr1[:, i], cr2[:, j])))

    print(f"\n==========================================")
    print(f"Comparing {name_x} vs {name_y} (R={R})")
    print(f"==========================================")
    print("Temporal similarity matrix:")
    print(np.round(temporal_sim, 4))
    print("\nFactor Match Score matrix:")
    print(np.round(fms, 4))

    # Hungarian algorithm based on FMS
    row_ind, col_ind = linear_sum_assignment(fms, maximize=True)

    # Extract matched pairs
    temp_pairs, fms_pairs = temporal_sim[row_ind, col_ind], fms[row_ind, col_ind]  
    
    print("\nMatched component pairs (based on FMS):")
    for k, (i, j) in enumerate(zip(row_ind, col_ind)):
        print(f"Pair {k + 1}: X component {i + 1} <-> Y component {j + 1}")
        print(f"  Temporal similarity = {temporal_sim[i, j]:.4f}")
        print(f"  Factor Match Score  = {fms_pairs[k]:.4f}")

    # Calculate average metrics
    mean_temp = np.mean(temp_pairs)
    mean_fms = np.mean(fms_pairs)

    print(f"Average temporal similarity = {mean_temp:.4f}")
    print(f"Average factor match score = {mean_fms:.4f}")

    # Plot Temporal Loadings Comparison
    # Sign Alignment 
    cr2_aligned = cr2.copy()
    for i, j in zip(row_ind, col_ind):
        # If matched temporal vectors point in opposite directions
        if np.dot(cr1[:, i], cr2_aligned[:, j]) < 0:
            cr2_aligned[:, j] *= -1

    # Plot 
    time_steps = np.arange(1, 11)  # t = [1, 2, 3, ..., 10]
    color_x = 'tab:blue'
    color_y = 'tab:orange'
    markers = ['o', 's', '^', 'd'] 

    plt.figure(figsize=(9, 5.5)) 
    for k, (i, j) in enumerate(zip(row_ind, col_ind)):
        m = markers[k % len(markers)]
        plt.plot(time_steps, cr1[:, i], linestyle='-', marker=m, color=color_x,
                 linewidth=2.2, markersize=8, label=name_x if k == 0 else "")
        plt.plot(time_steps, cr2_aligned[:, j], linestyle='--', marker=m, color=color_y,
                 linewidth=2.0, markersize=6, label=name_y if k == 0 else "")
    plt.xlabel(r'Time Step $t$ (Frame 1 to 10)', fontsize=12)
    plt.ylabel(r'Temporal Loading $c_r(t)$', fontsize=12)
    plt.title(f'Comparison of Temporal Loadings: {name_x} vs {name_y}', fontsize=14, fontweight='bold')
    plt.xticks(time_steps)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f'output/temporal_loadings_comparison_{name_x}_{name_y}.png', dpi=300)
 
    
def __main__():

    np.random.seed(42)

    heatT = scipy.io.loadmat("data/heatT-1.mat")
    M1 = heatT['tensor1']
    M2 = heatT['tensor2']
    M3 = heatT['tensor3'] 

    tensor_dict = {'Material 1': M1, 'Material 2': M2, 'Unlabelled Specimen': M3}

    best_factors_M1 = None
    for name, tensor in tensor_dict.items():
        print("="*30)  
        aic_list = []
        for r in range(1, 9):
            A1, A2, A3, lam, AIC = cl_als(tensor,r, max_iter= 200, tol = 1e-5) 
            aic_list.append(AIC)
            print(f"AIC for R={r}: {AIC}")
        best_r = np.argmin(aic_list) + 1 
        print(f"Best R for {name}: {best_r} with min AIC = {min(aic_list)}")

        plt.figure(figsize=(10, 6))
        plt.plot(range(1, 9), aic_list,marker='o')
        plt.xlabel("Rank (R)")
        plt.ylabel("AIC")
        plt.title(f"AIC for {name}")
        plt.xticks(range(1, 9))
        plt.grid(True)
        plt.savefig(f"output/AIC_{name}.png")
    
    
    # b). Temporal loadings and leading spatial patterns for Material 1 (R = 4)
    print("="*30)
    print("Running Part (b): Analysis for Material 1 at optimal rank R = 4...")

    # Decompose Material 1 at optimal rank R = 4 with consistent seed
    np.random.seed(42)
    ar, br, cr, lam, AIC = cl_als(M1, 4, max_iter= 200, tol = 1e-5) 

    # Sort components by strength of lambda (leading components first)
    sort_idx = np.argsort(lam)[::-1]
    lam = lam[sort_idx]
    ar = ar[:, sort_idx]
    br = br[:, sort_idx]
    cr = cr[:, sort_idx]

    # Standardize sign ambiguity: ensure positive orientation for spatial factors
    # compensate in cr
    for r in range(4):
        if np.sum(ar[:, r]) < 0:
            ar[:, r] = -ar[:, r]
            cr[:, r] = -cr[:, r]
        if np.sum(br[:, r]) < 0:
            br[:, r] = -br[:, r]
            cr[:, r] = -cr[:, r]

    print("Optimal R=4 Lambdas (sorted):", lam)
    for r in range(4):
        print(f"Component {r+1}: lambda_{r+1} = {lam[r]:.4f}")
        print(f"  cr values: {np.round(cr[:, r], 4)}")

    # Plot Temporal Loadings c_r
    time_steps = np.arange(1, 11)  # t = [1, 2, 3, ..., 10]
    plt.figure(figsize=(9, 5.5))
    markers = ['o', 's', '^', 'd']
    for r in range(4):
        plt.plot(time_steps, cr[:, r], marker=markers[r], linewidth=2, markersize=7,
                 label=rf'Component {r+1} ($\lambda_{r+1} = {lam[r]:.2f}$)')
    plt.xlabel(r'Time Step $t$ (Frame 1 to 10)', fontsize=12)
    plt.ylabel(r'Temporal Loading $c_r(t)$', fontsize=12)
    plt.title(r'Temporal Loadings $c_r$ for Material 1 ($R = 4$)', fontsize=14, fontweight='bold')
    plt.xticks(time_steps)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('output/temporal_loadings_M1.png', dpi=300)

    # Display Leading Spatial Patterns lambda_r * (ar outer br) as images
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for r in range(4):
        spatial_pattern = lam[r] * np.outer(ar[:, r], br[:, r])
        im = axes[r].imshow(spatial_pattern, cmap='hot', origin='lower')
        axes[r].set_title(rf'Pattern {r+1}: $\lambda_{r+1} a_{r+1} \circ b_{r+1}$' + f'\n($\\lambda_{r+1} = {lam[r]:.2f}$)', fontsize=12)
        axes[r].set_xlabel(r'Spatial index $x$ (0 to 20)', fontsize=10)
        axes[r].set_ylabel(r'Spatial index $y$ (0 to 20)', fontsize=10)
        cbar = fig.colorbar(im, ax=axes[r], fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=9)
    plt.suptitle(r'Leading Spatial Patterns $\lambda_r a_r \circ b_r$ for Material 1 ($R = 4$)', fontsize=15, fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig('output/spatial_patterns_M1.png', dpi=300, bbox_inches='tight')


    # c). Material Comparison
    M1_v_Specimen = material_comparison(M1, M3, 4, name_x="Material 1", name_y="Specimen 3") 
    M2_v_Specimen = material_comparison(M2, M3, 4, name_x="Material 2", name_y="Specimen 3")




if __name__ == "__main__":
    __main__()

