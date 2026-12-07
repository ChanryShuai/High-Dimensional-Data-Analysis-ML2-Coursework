# High Dimensional Data Analytics (ISYE 6525 / ML2) Coursework

This repository contains Python implementations for homework assignments in **ISYE 6525: High Dimensional Data Analytics / Machine Learning 2** at Georgia Tech.

## Coursework Index

- **[HW1: Functional Data Analysis, Splines & FPCA](./HW1)**
  - **Topics**: Uniform Quadratic B-Splines, Cubic Truncated Power Splines, Cubic B-Splines, Smoothing Splines (GCV), Gaussian Kernel Regression, Functional Principal Component Analysis (FPCA), SVM Classification.
  - **Contents**:
    - `scripts/question2.py`: Cox–de Boor recursive evaluation and plotting of uniform quadratic B-spline basis functions.
    - `scripts/question3.py`: 5-fold cross-validated comparison of truncated power cubic splines, cubic B-splines, GCV smoothing splines, and Gaussian kernel regression.
    - `scripts/question4.py`: Functional feature extraction via cubic B-splines and FPCA paired with RBF-kernel SVM classification.

- **[HW2: Image Processing, Filtering, Edge Detection & Segmentation](./HW2)**
  - **Topics**: Intensity Transformations (Linear, Log, Power-Law, Thresholding, Histogram Shift/Stretch), Spatial Filtering (Arithmetic Mean, Gaussian, Median, Min/Max), Laplacian of Gaussian (LoG), Sobel & Prewitt Edge Detection, Multi-Otsu & K-Means Segmentation.
  - **Contents**:
    - `script/question2.py`: Image resizing, grayscale/binary conversion, histogram analysis, and point intensity transformations.
    - `script/question3.py`: Custom 2D spatial filtering (`my_imfilter`) and denoising under Gaussian and salt-and-pepper noise.
    - `script/question4.py`: LoG convolution, Sobel/Prewitt edge maps, and Multi-Otsu vs. K-Means image segmentation.

- **[HW3: Tensor Data Analysis (CP-ALS & Tucker-ALS)](./HW3)**
  - **Topics**: CANDECOMP/PARAFAC (CP) Decomposition via Alternating Least Squares (CP-ALS), AIC Rank Selection, Higher-Order SVD (HOSVD), Tucker Decomposition via ALS (HOOI), Core Tensor Hard Thresholding & Data Compression.
  - **Contents**:
    - `question3.py`: From-scratch CP-ALS implementation, AIC rank selection, and factor-based material identification.
    - `question4.py`: From-scratch HOSVD and Tucker-ALS implementation, Frobenius norm error verification, and core hard-thresholding compression.

- **[HW4: Optimization Methods I (Convex & Nonlinear Optimization)](./HW4)**
  - **Topics**: Maximum Likelihood Estimation (MLE), Gradient Descent, Nesterov Accelerated Gradient Descent, Stochastic Gradient Descent (SGD), Newton's Method, Exact Line Search, Nonlinear Least Squares, Gauss–Newton Algorithm.
  - **Contents**:
    - `scripts/question2.py`: From-scratch Gradient Descent, Accelerated Gradient Descent, SGD, and Newton's Method with exact line search for MLE.
    - `scripts/question3.py`: From-scratch Gauss–Newton solver with adaptive step size for nonlinear least-squares regression.

- **[HW5: Optimization Methods II (Proximal Methods & ADMM)](./HW5)**
  - **Topics**: Alternating Direction Method of Multipliers (ADMM) for Elastic Net, Cyclic Coordinate Descent for LASSO, Soft Thresholding, Proximal Gradient Descent (ISTA), Accelerated Proximal Gradient Descent (FISTA), Regularization Paths.
  - **Contents**:
    - `scripts/question2.py`: Scaled-form ADMM implementation for elastic net regression and penalty-parameter sensitivity analysis.
    - `scripts/question3.py`: Cyclic coordinate descent for LASSO with KKT optimality checks, `scikit-learn` verification, and warm-started regularization path.
    - `scripts/question4.py`: ISTA and FISTA implementations for LASSO with convergence-rate comparison against ADMM and coordinate descent.

- **[HW6: Regularized Regression & Functional Group LASSO](./HW6)**
  - **Topics**: Ridge Regression, LASSO, Adaptive LASSO, Elastic Net, Cross-Validation & Regularization Paths, Functional Linear Regression, Block Coordinate Proximal Gradient Descent for Group LASSO.
  - **Contents**:
    - `scripts/question3.py`: 5-fold CV comparison of OLS, Ridge, LASSO, Adaptive LASSO, and Elastic Net under collinear predictors.
    - `scripts/question4.py`: From-scratch block coordinate proximal gradient descent for functional Group LASSO with cubic B-spline basis reduction and 5-fold CV (`lambda_min` and `lambda_1se`).

- **[HW7: Regularization Applications (Compressive Sensing, Matrix Completion & RPCA)](./HW7)**
  - **Topics**: Compressive Sensing Phase Transitions (Gaussian, Partial DCT, and Random Toeplitz Sensing Matrices), Matrix Completion via Singular Value Thresholding (SVT) and Proximal Forward–Backward Splitting (PFBS), Robust PCA (RPCA) via ALM/ADMM.
  - **Contents**:
    - `scripts/question2.py`: Monte Carlo phase-transition experiments for $\ell_1$ sparse recovery across Gaussian, DCT, and Toeplitz sensing matrices.
    - `scripts/question3.py`: From-scratch SVT and PFBS algorithms for noiseless and noisy low-rank matrix completion.
    - `scripts/question4.py`: From-scratch Robust PCA (ALM/ADMM) for low-rank background and sparse foreground separation.

## Academic Integrity Note

Course assignment prompts, course-provided datasets, written reports/PDFs, generated figures, and exam materials are intentionally excluded from this repository.
