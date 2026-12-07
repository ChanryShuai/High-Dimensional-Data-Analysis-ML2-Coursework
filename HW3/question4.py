import matplotlib.pyplot as plt
import numpy as np
import scipy.io 

def _HOSVD(X, R1, R2, R3):

    # Unfold the tensor into three matrices
    X1 = np.moveaxis(X, 0, 0).reshape(X.shape[0], -1)
    X2 = np.moveaxis(X, 1, 0).reshape(X.shape[1], -1)
    X3 = np.moveaxis(X, 2, 0).reshape(X.shape[2], -1)

    # SVD for each matrix: left singular matrix
    U1,_,_ = np.linalg.svd(X1, full_matrices=False)
    U2,_,_ = np.linalg.svd(X2, full_matrices=False)
    U3,_,_ = np.linalg.svd(X3, full_matrices=False)
    
    U1 = U1[:,:R1]
    U2 = U2[:,:R2]
    U3 = U3[:,:R3]

    return U1, U2, U3


def tucker_als(X, R1, R2, R3, max_iter = 200, tol = 1e-5):
    
    # initialize using HOSVD
    U1, U2, U3 = _HOSVD(X, R1, R2, R3) # (64xR1, 64xR2, 40xmin(R,40)) 

    for iter in range(max_iter):
        U1_old, U2_old, U3_old = U1.copy(), U2.copy(), U3.copy()

        # Update U1
        Y =np.einsum('ijk, jr, ks -> irs', X, U2, U3) # (64, R2, R3)

        #unfold along Mode 1
        Y_matrix = Y.reshape(64, -1) # (64, R2* R3)
        U_temp, _, _ = np.linalg.svd(Y_matrix, full_matrices=False)
        U1 = U_temp[:, :R1]

        # Update U2
        Y =np.einsum('ijk, ir, ks -> jrs', X, U1, U3) # (64, R2, R3)

        #unfold along Mode 2
        Y_matrix = Y.reshape(64, -1) # (64, R2* R3)
        U_temp, _, _ = np.linalg.svd(Y_matrix, full_matrices=False)
        U2 = U_temp[:, :R2]

        # Update U3
        Y =np.einsum('ijk, ir, js -> krs', X, U1, U2) # (40, R1, R2)
        
        #unfold along Mode 2
        Y_matrix = Y.reshape(40, -1) # (40, R1* R2)
        U_temp, _, _ = np.linalg.svd(Y_matrix, full_matrices=False)
        U3 = U_temp[:, :R3]

        # Core Tensor
        G = np.einsum('ijk, ir, js, kt -> rst', X, U1, U2, U3, optimize=True) # G = X×​U1_T​×​U2_T​×​U3_T​ shape: (R1, R2, R3)
        norm_G = np.linalg.norm(G)

        # Convergence check
        if iter > 0 and abs(norm_old - norm_G) / norm_old < tol:
            break
        norm_old = norm_G

    # Reconstructrion
    X_hat = np.einsum('rst, ir, js, kt -> ijk', G, U1, U2, U3, optimize=True) # X^ = U1×G×U2_T×U3_T  
    
    return U1, U2, U3, G, X_hat


def error_computation(X):

    ranks = [2, 4, 6, 8, 10, 15, 20, 25, 30, 40]

    errors = [] 
    compression_ratios = []
    for r in ranks:
        R1 = r
        R2 = r
        R3 = min(r, 40)
        U1, U2, U3, G, X_hat = tucker_als(X, R1, R2, R3, max_iter = 200, tol = 1e-5)

        # Error by relative Frobenius norm
        err = np.linalg.norm(X - X_hat) / np.linalg.norm(X) # By default, NumPy computes the 2-norm across all elements, which is the definition of the Frobenius norm.
        errors.append(err)
        print(f"Relative Frobenius norm for R={r}: {err}")

        # Compression ratio
        num_params = R1*64 + R2*64 + R3*40 + R1*R2*R3
        compression_ratio = X.size / num_params
        compression_ratios.append(compression_ratio)
        print(f"Compression ratio for R={r}: {compression_ratio}")
        
    # Plot 1: Relative error against Rank (R)
    plt.figure(figsize=(8, 5))
    plt.plot(ranks, errors, marker='o', color='#1f77b4', linewidth=2, markersize=6)
    plt.xlabel("Rank ($R$)", fontsize=12)
    plt.ylabel("Relative Frobenius Error ($\\varepsilon$)", fontsize=12)
    plt.title("Relative Reconstruction Error vs. Rank $R$", fontsize=13, fontweight='bold')
    plt.xticks(ranks)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig("output/Relative_Frobenius_norm.png", dpi=300)
    plt.close()

    # Plot 2: Relative error against Compression Ratio
    plt.figure(figsize=(8, 5))
    plt.plot(compression_ratios, errors, marker='s', color='#d62728', linewidth=2, markersize=6)
    plt.xlabel("Compression Ratio", fontsize=12)
    plt.ylabel("Relative Frobenius Error ($\\varepsilon$)", fontsize=12)
    plt.title("Relative Reconstruction Error vs. Compression Ratio", fontsize=13, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig("output/Relative_Frobenius_norm_compression.png", dpi=300)
    plt.close()

def numerical_verification(X, R1=30, R2=30, R3=20):
    """
    Question 4(b): Verify the relative error identity:
    epsilon = sqrt(||X||_F^2 - ||G||_F^2) / ||X||_F
    on the R1=30, R2=30, R3=20 Tucker decomposition.
    """
    print("\n" + "=" * 60)
    print("Question 4(b): Numerical Verification (R1=30, R2=30, R3=20)")
    print("=" * 60)
    
    U1, U2, U3, G, X_hat = tucker_als(X, R1, R2, R3, max_iter=200, tol=1e-5)
    
    norm_X = np.linalg.norm(X)
    norm_G = np.linalg.norm(G)
    norm_diff = np.linalg.norm(X - X_hat)
    
    err_direct = norm_diff / norm_X
    err_formula = np.sqrt(norm_X**2 - norm_G**2) / norm_X
    abs_diff = abs(err_direct - err_formula)
    
    print(f"Norm of original X:           {norm_X:.4f}")
    print(f"Norm of core G:               {norm_G:.4f}")
    print(f"Norm of residual (X - X_hat): {norm_diff:.4f}")
    print(f"Direct relative error:        {err_direct:.10f}")
    print(f"Formula-based relative error: {err_formula:.10f}")
    print(f"Absolute difference:          {abs_diff:.2e}")
    
    return U1, U2, U3, G, X_hat


def hard_thresholding(X, U1, U2, U3, G):
    
    """Fix R1 = R2 = 30, R3 = 20. Perform hard thresholding on the core tensor: keep only the 10%, 20%, 30%, 40% and 50% of core coeﬀicients with the largest absolute value and set the rest to zero. Report the relative error in each case and display frames 5, 15 and 30 of the reconstruction."""

    percentages = [0.10, 0.20, 0.30, 0.40, 0.50]
    total_coeffs = G.size  # 30 * 30 * 20 = 18,000
    abs_G = np.abs(G).flatten()
    sorted_idx = np.argsort(abs_G)[::-1]
    norm_X = np.linalg.norm(X)
    norm_G_sq = np.linalg.norm(G)**2

    reconstructions = {}
    thresh_errors = []

    for p in percentages:
        k = int(np.round(p * total_coeffs))
        G_thresh = np.zeros_like(G)
        top_k_indices = sorted_idx[:k]
        G_thresh.flat[top_k_indices] = G.flat[top_k_indices]
        
        # Reconstruct tensor from thresholded core
        X_hat_thresh = np.einsum('rst, ir, js, kt -> ijk', G_thresh, U1, U2, U3, optimize=True)
        err = np.linalg.norm(X - X_hat_thresh) / norm_X
        thresh_errors.append(err)
        reconstructions[p] = X_hat_thresh
        
        # Energy retained in thresholded core
        energy_pct = (np.linalg.norm(G_thresh)**2 / norm_G_sq) * 100.0
        print(f"Top {int(p*100):2d}% core entries ({k:5d}/{total_coeffs}): "
              f"Relative error = {err:.6f} ({err*100:.2f}%), "
              f"Core energy retained = {energy_pct:.2f}%")

    # Display frames 5, 15, and 30
    # Note: 1-indexed frames 5, 15, 30 correspond to 0-indexed indices 4, 14, 29
    frame_indices = [4, 14, 29]
    frame_numbers = [5, 15, 30]

    fig, axes = plt.subplots(3, 6, figsize=(15, 7.5))
    col_titles = ['Original', 'Top 10%', 'Top 20%', 'Top 30%', 'Top 40%', 'Top 50%']

    for r_idx, (f_idx, f_num) in enumerate(zip(frame_indices, frame_numbers)):
        # Column 0: Original frame
        axes[r_idx, 0].imshow(X[:, :, f_idx], cmap='hot')
        axes[r_idx, 0].set_ylabel(f'Frame {f_num}', fontsize=12, fontweight='bold')
        axes[r_idx, 0].set_xticks([])
        axes[r_idx, 0].set_yticks([])
        if r_idx == 0:
            axes[r_idx, 0].set_title(col_titles[0], fontsize=12, fontweight='bold')

        # Columns 1 to 5: Thresholded reconstructions
        for c_idx, p in enumerate(percentages, start=1):
            ax = axes[r_idx, c_idx]
            ax.imshow(reconstructions[p][:, :, f_idx], cmap='hot')
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig('output/thresholded_frames.png', dpi=300)
    plt.close()
    print("Saved reconstructed frame comparisons to 'output/thresholded_frames.png'")


def main():
    data = scipy.io.loadmat("data/QUestion4-6.mat")
    X = data['X']
    
    # Part (a): Error computation across ranks
    error_computation(X)

    # Part (b): Numerical verification for R1=R2=30, R3=20
    U1, U2, U3, G, X_hat = numerical_verification(X, R1=30, R2=30, R3=20)

    # Part (c): Hard thresholding on core tensor
    hard_thresholding(X, U1, U2, U3, G)


if __name__ == "__main__":
    main()