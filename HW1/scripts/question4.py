from pandas.core import accessor
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from scipy.interpolate import BSpline
from scipy.interpolate import make_smoothing_spline
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix

# Load Data - Separate the first 128 columns (signals) and the last column (labels)
test_df = pd.read_csv("data/Question4_test.csv", header=None)
train_df = pd.read_csv("data/Question4_train.csv", header=None)
x_train = train_df.iloc[:, :-1].values
y_train = train_df.iloc[:,-1].values
x_test = test_df.iloc[:,:-1].values
y_test = test_df.iloc[:,-1].values

# Part 1. Cubic B-splines + SVM
def cubic_BSpline(x_train, y_train, x_test, _test):
    """Projects 128 raw signals -> 14 B-Spline Coefficients, then train SVM with Gaussian (RBF) Kernel"""

    # B-Spline Design Matrix H
    t = np.linspace(0, 1, 128)
    knot_interior = np.linspace(0, 1, 10 + 2)[1:-1] # 10 interior nots between [0, 1]
    full_knots = np.concatenate(([0] * 4, knot_interior, [1] * 4)) # Boundary knots (4 for cubic spline of degree k=3)
    H = BSpline.design_matrix(t, full_knots, k=3).toarray()
    
    # Project each signal onto B-Spline Basis: x = Hc
    # Solve using OLS: c = argmin ||x - Hc||^2_2 
    C_train = np.linalg.lstsq(H, x_train.T, rcond=None)[0].T
    C_test = np.linalg.lstsq(H, x_test.T, rcond=None)[0].T
   
    # Train SVM with Gaussian (RBF) Kernel: project Coefficient C space
    svm_model = SVC(kernel="rbf")
    svm_model.fit(C_train, y_train)

    # Evaluate on Test Set
    y_pred = svm_model.predict(C_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:")
    print(cm)

    return accuracy, cm
        

# Part 2. Functional PCA + SVM
def functional_PCA(x_train, y_train, x_test, y_test):
    """ Perform Functional PCA on training data:
        1. Compute """
    
    t = np.linspace(0, 1, 128)
    dt = 1.0 / (128 - 1)
    
    # Center the curves using the training mean function
    mean_curve = np.mean(x_train, axis = 0)
    x_train_centered = x_train - mean_curve
    x_test_centered = x_test - mean_curve
    
    # Fit PCA on centered trining singals
    pca = PCA(n_components=10) # choosing top 10 principal components
    pca.fit(x_train_centered)

    # Compute variance explained by First 10 Harmonics
    var_exp = pca.explained_variance_ratio_
    cum_var_exp = np.cumsum(var_exp)
 
    for i in range(10):     
        print(f"Harmonic {i+1:2d}: {var_exp[i]*100:6.2f}% | Cumulative:{cum_var_exp[i]*100:6.2f}%")    
    
    # Plot the first 4 Eigenfunctions
    eigenfunctions = pca.components_[:4, :] / np.sqrt(dt) # normalized so that integral phi(t)^2 dt = 1 

    plt.figure(figsize=(9, 6))
    for i in range(4):
        plt.plot(t, eigenfunctions[i], label=f"Eigenfunction {i+1}({var_exp[i]*100:.1f}% var)")
    plt.title("First 4 Estimated Eigenfunctions")
    plt.xlabel("Normalized Time t in [0, 1]", fontsize=11)
    plt.ylabel("psi(t)", fontsize=11)
    plt.axhline(0, color="gray", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("question4_eigenfunctions.png")
    plt.show()

    # Compute PCA Scores - Projection Integral (s_i(t) - mean(t)) * phi(t)dt
    psi_train = pca.transform(x_train_centered)
    psi_test = pca.transform(x_test_centered)
    
    # Building SVM classifers for k in [2, 5, 8, 10]:
    results = {}
    for k in [2, 5, 8, 10]:
        svm = SVC(kernel="rbf")
        svm.fit(psi_train[:, :k], y_train)

        y_pred = svm.predict(psi_test[:, :k])
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        results[k] = {"accuracy": accuracy, "confusion matrix": cm}
        
        print("=" * 60)
        print(f"k ={k:2d} FPC-scores:")
        print(f"  Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
        print("  Confusion Matrix:")
        print(f"  {cm[0]}")
        print(f"  {cm[1]}\n")


    return results, cum_var_exp




if __name__ == "__main__":
    print("=" * 60)
    print("Part 1: Cubic B-splines + SVM")
    print("=" * 60)
    accuracy_bspline, cm_bspline = cubic_BSpline(x_train, y_train, x_test, y_test)
    
    print("\n" + "=" * 60)
    print("Part 2: Functional PCA + SVM")
    print("=" * 60)
    results_fpca, cum_var_exp = functional_PCA(x_train, y_train, x_test, y_test)
