# ML & AI Foundations — First-Principles Derivations & From-Scratch Implementations

A self-written, from-scratch study repository covering the mathematical foundations, optimization theory, and pure NumPy implementations of core Machine Learning algorithms—aligned with the **GATE DA (Data Science & Artificial Intelligence)** syllabus and foundational ML theory.

Every major topic follows a strict **Derive → Code → Verify** workflow:
1. **First-Principles Theory:** Handwritten derivations written from memory without shortcuts (geometry, convex optimization, KKT conditions, duality, subgradients, and kernel validity).
2. **From-Scratch Code:** Pure `NumPy` implementations without relying on solver/ML black boxes (`scikit-learn` is used *only* for numerical cross-verification).
3. **Logged Outputs & Plots:** Saved terminal benchmarks, duality checks, and 2D decision-boundary visualizations.

---

## Repository Index

| # | Folder | Theory / Notes | From-Scratch Implementation | Outputs & Plots |
| :-: | :--- | :--- | :--- | :--- |
| 1 | [TOPIC_1_OLS](./1.%20TOPIC_1_OLS) | Normal Equation | `Ordinary_Least_Square.py` | [`output`](./1.%20TOPIC_1_OLS/output) |
| 2 | [TOPIC_2_SGD_BGD_MiniBGD](./2.%20TOPIC_2_SGD_BGD_MiniBGD) | Exact Line Search & Eigenvalue Step Sizing | `Batch_Gradient_OLS.py` | [`output`](./2.%20TOPIC_2_SGD_BGD_MiniBGD/output) |
| 3 | [TOPIC_3_L1_and_L2_Regularization](./3.%20TOPIC_3_L1_and_L2_Regularization) | Ridge ($L_2$) & Lasso ($L_1$) Soft-Thresholding | `Ridge_and_Lasso_Regularization.py` | [`output`](./3.%20TOPIC_3_L1_and_L2_Regularization/output) |
| 4 | [TOPIC_4_Logistic_Regression](./4.%20TOPIC_4_Logistic_Regression) | Sigmoid, Log-Loss, GD & Newton's Method | `Logistic_Regression.py` | [`output`](./4.%20TOPIC_4_Logistic_Regression/output) |
| 5 | [TOPIC_5_LDA_and_QDA](./5.%20TOPIC_5_LDA_and_QDA) | Gaussian Discriminant Analysis (LDA & QDA) | `LDA_AND_QDA.py` | [`output`](./5.%20TOPIC_5_LDA_and_QDA/output) |
| 6 | [TOPIC_1_to_5 Consolidated Suite](./6.%20TOPIC_1_to_5_OLS_LogisticRegression_SoftMax_LDA_QDA_L1_L2_BGD_SGD_MiniBGD) | [`Day6_ML.pdf`](./6.%20TOPIC_1_to_5_OLS_LogisticRegression_SoftMax_LDA_QDA_L1_L2_BGD_SGD_MiniBGD/Day6_ML.pdf), [`Softmax_Regression_Notes_HQ.pdf`](./6.%20TOPIC_1_to_5_OLS_LogisticRegression_SoftMax_LDA_QDA_L1_L2_BGD_SGD_MiniBGD/Softmax_Regression_Notes_HQ.pdf) | `OLS_BGD_SGD_MiniBGD_Lasso_Ridge_LogisticRegression_LDA_QDA.py` | [`code_file_testing_result`](./6.%20TOPIC_1_to_5_OLS_LogisticRegression_SoftMax_LDA_QDA_L1_L2_BGD_SGD_MiniBGD/code_file_testing_result) |
| 7 | [TOPIC_1_to_5_Theory_Questions](./7.%20TOPIC_1_to_5_Theory_Questions) | Theory Question Bank *(In Progress)* | — | — |
| 8 | [TOPIC_6_Hard_Margin_KKT](./8.%20TOPIC_6_Hard_Margin_KKT) | [`SVM_HardMargin_Dual_Primal.pdf`](./8.%20TOPIC_6_Hard_Margin_KKT/SVM_HardMargin_Dual_Primal.pdf) | `Hard_Margin_KKT_dual_primal_system.py` | [`output.txt`](./8.%20TOPIC_6_Hard_Margin_KKT/output.txt) |
| 9 | [TOPIC_7_Soft_Margin_KKT_Hinge_Loss](./9.%20TOPIC_7_Soft_Margin_KKT_Hinge_Loss) | [`SoftMargin_KKT_Dual_Primal_HingeLoss.pdf`](./9.%20TOPIC_7_Soft_Margin_KKT_Hinge_Loss/SoftMargin_KKT_Dual_Primal_HingeLoss.pdf) | `Soft_Margin_KKT_Hinge_Loss_primal_dual_system.py` | [`output.md`](./9.%20TOPIC_7_Soft_Margin_KKT_Hinge_Loss/output.md), `input.png`, `output.png` |
| 10 | [Topic_8_SVM_Kernel_Polynomial_RBF_Kernel_Validity](./10.%20Topic_8_SVM_Kernel_Polynomial_RBF_Kernel_Validity) | [`SVM_Kernel_Polynomial_RBF_Notes.pdf`](./10.%20Topic_8_SVM_Kernel_Polynomial_RBF_Kernel_Validity/SVM_Kernel_Polynomial_RBF_Notes.pdf) | `SVM_Kernel_Polynomial_RBF_Validity.py` | [`output.md`](./10.%20Topic_8_SVM_Kernel_Polynomial_RBF_Kernel_Validity/output.md), `input_3.png`, `output_1..3.3.png` |
| — | [SVM_FORMULA_LIST](./SVM_FORMULA_LIST) | [`SVM_Formula_List.pdf`](./SVM_FORMULA_LIST/SVM_Formula_List.pdf) | — | — |

---

## Topic Details

### Part I — Linear Models, Regularization & Discriminant Analysis (Topics 1–5)

1. **Ordinary Least Squares (`1. TOPIC_1_OLS`)**
   * Closed-form normal equation $\beta = (X^\top X)^{-1} X^\top y$, prediction, and Residual Sum of Squares (RSS) evaluation on 1-feature and 2-feature datasets.

2. **Gradient Descent Optimization (`2. TOPIC_2_SGD_BGD_MiniBGD`)**
   * Batch Gradient Descent (BGD) for OLS minimizing $J(\beta) = \frac{1}{2m}(X\beta - y)^\top(X\beta - y)$ with **exact line search** $\alpha = \frac{g^\top g}{g^\top H g}$ for small feature spaces and $\alpha = \frac{1.5}{\lambda_{\max}(H)}$ for larger feature spaces, verified against analytical OLS.

3. **L1 & L2 Regularization (`3. TOPIC_3_L1_and_L2_Regularization`)**
   * Closed-form Ridge ($L_2$) shrinkage and Lasso ($L_1$) soft-thresholding under standardized, uncorrelated feature assumptions, plus invertibility checks ($\det(X^\top X + \lambda I)$) verified against `sklearn.linear_model.Ridge` and `Lasso`.

4. **Logistic Regression (`4. TOPIC_4_Logistic_Regression`)**
   * Binary classification with sigmoid activation, log-loss, L2 regularization, Gradient Descent with early stopping, and **Newton's Method** (second-order updates), matching `scikit-learn` accuracy (`0.8442`).

5. **Linear & Quadratic Discriminant Analysis (`5. TOPIC_5_LDA_and_QDA`)**
   * Generative Gaussian Discriminant Analysis (Binary/Multiclass LDA and Multiclass QDA) with class priors, shared vs. class-specific covariances, and pseudoinverse handling for singular covariances—matching `scikit-learn` across binary (`0.968`) and multiclass (`0.9903`) benchmarks.

6. **Consolidated Topics 1–5 Suite (`6. TOPIC_1_to_5_...`)**
   * **Theory:** Handwritten notes (`Day6_ML.pdf`, `Softmax_Regression_Notes_HQ.pdf`).
   * **Code (1,771 lines):** Unified from-scratch library covering OLS, Ridge, Lasso, Locally Weighted Linear Regression, BGD/SGD/Mini-BGD, Binary & One-vs-Rest Logistic Regression, Softmax Regression, LDA, and QDA.
   * **Verification:** Side-by-side benchmark (`code_file_testing_result`) tracking Prediction MSE, Coefficient Correlation, Mean Absolute Difference, and Max Difference against `scikit-learn`.

---

### Part II — Support Vector Machines & Kernel Methods (Topics 6–8)

8. **Hard-Margin SVM & KKT Block System (`8. TOPIC_6_Hard_Margin_KKT`)**
   * **Theory (`SVM_HardMargin_Dual_Primal.pdf`):** Point-to-hyperplane distance proofs, functional vs. geometric margin & canonical normalization, Hessian convexity check, Lagrangian duality, KKT conditions, $\|w^*\|^2 = \sum \alpha_i^*$, and the signed Gram matrix $G = Y(X^\top X)Y$.
   * **Code (`Hard_Margin_KKT_dual_primal_system.py`):** Solves the active-SV KKT block linear system $\begin{bmatrix} G & y \\ y^\top & 0 \end{bmatrix} \begin{bmatrix} \alpha \\ b \end{bmatrix} = \begin{bmatrix} \mathbf{1} \\ 0 \end{bmatrix}$ via pseudoinverse, verifying strong duality ($P^* = D^* = 0.4444$) and exact agreement with `sklearn.svm.SVC`.

9. **Soft-Margin SVM, KKT & Hinge Loss (`9. TOPIC_7_Soft_Margin_KKT_Hinge_Loss`)**
   * **Theory (`SoftMargin_KKT_Dual_Primal_HingeLoss.pdf`):** Slack variables $\xi_i \ge 0$, error bound $E \le \sum \xi_i$, box-constrained dual ($0 \le \alpha_i \le C$), concavity proof ($-v^\top G v \le 0$), free vs. bounded support vectors, and subgradient derivation at the hinge-loss kink ($u_i = 1 \implies g \in [-1, 0]$).
   * **Code (`Soft_Margin_KKT_Hinge_Loss_primal_dual_system.py`):** Implements both **Primal** subgradient descent (BGD, SGD, Mini-BGD with $\lambda = \frac{1}{mC}$) and **Dual** projected gradient ascent-descent, verifying primal-dual consistency (~94.8% test accuracy) and decision boundaries (`input.png`, `output.png`).

10. **SVM Kernels, Polynomial, RBF & Kernel Validity (`10. Topic_8_SVM_Kernel_Polynomial_RBF_Kernel_Validity`)**
    * **Theory (`SVM_Kernel_Polynomial_RBF_Notes.pdf`):** Kernel trick, Stars & Bars feature-dimension counting for homogeneous $\binom{p+d-1}{d-1}$ and non-homogeneous $\binom{p+d}{d}$ polynomial kernels, 1D and general $d$-D RBF infinite-dimensional Taylor/multinomial expansion, kernel closure rules, PSD Gram matrix proof ($v^\top K v = \|v^\top \Phi\|^2 \ge 0$), dual concavity via $Y^2 = I$, Mercer's theorem, feature standardization, and $O(m^2)$ Gram matrix cost.
    * **Code (`SVM_Kernel_Polynomial_RBF_Validity.py`):** Hybrid dual solver using kernelized mini-batch gradient ascent with box projection and Lagrange multiplier updates for $\sum \alpha_i y_i = 0$ across **Linear**, **Polynomial**, and **RBF** kernels—tested on Concentric Circles, Two Moons + Outliers, and a synthetic Galaxy dataset (`output.md` + decision-boundary plots `output_1..3.3.png`).

* **Quick Reference:** [`SVM_Formula_List.pdf`](./SVM_FORMULA_LIST/SVM_Formula_List.pdf) consolidates all Hard-Margin, Soft-Margin, Hinge Loss, and Kernel formulas.

---

## Tech Stack
* **Language:** Python 3
* **Core Implementation:** `NumPy`
* **Visualization & Benchmarking:** `Matplotlib`, `scikit-learn` (for reference verification and synthetic datasets)
*