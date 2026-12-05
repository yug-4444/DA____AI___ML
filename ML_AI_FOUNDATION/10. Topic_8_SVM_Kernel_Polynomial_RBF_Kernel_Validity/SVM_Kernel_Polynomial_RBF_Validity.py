#========================================================================================================
#========================================================================================================
#========================================================================================================
#========================================================================================================
#
#              HYBRID DUAL SVM SOLVER USING KERNELIZED GRADIENT ASCENT
#                    WITH MINI-BATCH UPDATES AND CONSTRAINT PROJECTION
#
#========================================================================================================
#========================================================================================================
#
# Implemented from scratch using the dual Support Vector Machine (SVM)
# formulation with support for Linear, Polynomial, and RBF kernels.
#
# Core Features:
# - Explicit Gram Matrix construction and kernelized optimization.
# - Dual-variable optimization through gradient-ascent updates.
# - Hard-margin and Soft-margin SVM support.
# - Mini-batch based dual parameter updates.
# - Constraint projection to maintain feasible alpha values.
# - Lagrange multiplier based enforcement of the dual equality constraint:
#       Σ(αᵢyᵢ) = 0
# - Automatic support vector identification.
# - Bias estimation from learned support vectors.
# - Fully kernelized prediction without explicit feature transformations.
#
# Educational Contributions:
# - Manual implementation of the dual SVM objective.
# - Complete kernel trick implementation from scratch.
# - Practical demonstration of constrained optimization using
#   Lagrange multipliers and projection methods.
# - Provides insight into support vectors, Gram matrices,
#   kernel functions, and dual-space learning.
#
# Optimization Strategy:
# This solver employs a hybrid approach that combines global dual-gradient
# computation with mini-batch parameter updates and constraint projection.
# It is intended primarily for learning, experimentation, visualization,
# and small-scale datasets rather than large-scale production deployment.
#
#========================================================================================================
#========================================================================================================
#========================================================================================================
#========================================================================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

class SVM_Kernel:
    def __init__(self,X,y,kernel_type=None,noise_type=None,p_degree=2,c_offset=0,gamma=1,c_penality=1):
        self.X=X
        if self.X.ndim==1:
            self.X=self.X.reshape(-1,1)
        self.m,self.n=self.X.shape
        self.y=np.array(y).reshape(-1,1)
        self.kernel_type=kernel_type
        self.p_degree=p_degree
        self.c_offset=c_offset
        self.gamma=gamma
        self.c_penality=c_penality
        self.alpha=None
        self.b=None
        self.gram_matrix=None
        self.G_matrix=None
        self.noise_type=noise_type

    def compute_gram_matrix(self):
        self.gram_matrix=np.zeros((self.m,self.m))
        self.G_matrix=np.zeros((self.m,self.m))
        for i in range(self.m):
            for j in range(self.m):
                self.gram_matrix[i,j]=self.kernel_function(self.X[i],self.X[j])
                self.G_matrix[i,j]=self.gram_matrix[i,j]*self.y[i,0]*self.y[j,0]

    def linear_kernel_function(self,x,z):
        return np.dot(x,z)+self.c_offset
    def polynomial_kernel_function(self,x,z):
        return (np.dot(x,z)+self.c_offset)**self.p_degree
    def rbf_kernel_function(self,x,z):
        return np.exp(-self.gamma*np.linalg.norm(x-z)**2)
    def kernel_function(self,x,z):
        if self.kernel_type=='linear':
            return self.linear_kernel_function(x,z)
        elif self.kernel_type=='polynomial':
            return self.polynomial_kernel_function(x,z)
        elif self.kernel_type=='rbf':
            return self.rbf_kernel_function(x,z)
        else:
            raise ValueError("Invalid kernel type. Please specify 'linear', 'polynomial', or 'rbf'")
        
    def optimize_mini_bgd(self,learning_rate=0.01,epoch=1000,batch_size=32):#best vesion as hybrid
        if self.gram_matrix is None:
            self.compute_gram_matrix()
        self.alpha=np.zeros(self.m)
        self.beta=0
        for e in range(epoch):
            if e%100==0:
                print(f"Epoch: {e},\t No. of Support Vectors: {self.alpha[(self.alpha>1e-3) & (self.alpha<self.c_penality-1e-3)].size},\t Beta: {self.beta}")
            indices=np.random.permutation(self.m)
            for i in range(0,self.m,batch_size):
                batch_indices=indices[i:i+batch_size]
                full_gradient=1-self.G_matrix@self.alpha
                alpha_gradient=full_gradient[batch_indices]+self.beta*self.y[batch_indices].flatten()
                beta_gradient=np.sum(self.y.flatten()*self.alpha)
                self.alpha[batch_indices]+=learning_rate*alpha_gradient
                self.beta-=learning_rate*beta_gradient
                if self.noise_type=='soft':
                    self.alpha[batch_indices]=np.clip(self.alpha[batch_indices],0,self.c_penality)
                else:
                    self.alpha[batch_indices]=np.clip(self.alpha[batch_indices],0,None)
    
    def support_vectors(self):
        if self.alpha is None:
            raise ValueError("Model has not been trained yet. Please call the 'solve' method first.")
        if self.noise_type=='soft':
            support_indices=np.where((self.alpha>1e-3) & (self.alpha<self.c_penality-1e-3))[0]
        else:
            support_indices=np.where(self.alpha>1e-3)[0]
        return self.X[support_indices],self.y[support_indices],support_indices

    def compute_b(self):
        if self.alpha is None:
            raise ValueError("Model has not been trained yet. Please call the 'solve' method first.")
        _,_,alpha_support_indices=self.support_vectors()
        if len(alpha_support_indices)==0:
            raise ValueError("No support vectors found.")
        b_values=[]
        for i in alpha_support_indices:
            b_i=self.y[i,0]-np.sum(self.alpha*self.y.flatten()*self.gram_matrix[:,i])
            b_values.append(b_i)
        self.b=np.mean(b_values)

    def solve(self):
        if self.noise_type==None or self.noise_type not in ['hard', 'soft']:
            raise ValueError("Please specify the noise type as 'hard' or 'soft'")
        if self.kernel_type==None or self.kernel_type not in ['linear', 'polynomial', 'rbf']:
            raise ValueError("Please specify the kernel type as 'linear', 'polynomial', or 'rbf'")
        self.optimize_mini_bgd()
        self.compute_b()

    def predict(self,x_test):
        if self.alpha is None or self.b is None:
            raise ValueError("Model has not been trained yet. Please call the 'solve' method first.")
        if x_test.ndim == 1:
            x_test = x_test.reshape(1,-1)
        m_test = x_test.shape[0]
        predictions = np.zeros(m_test)
        for i in range(m_test):
            kernel_values=np.array([self.kernel_function(x_test[i],self.X[j]) for j in range(self.m)])
            predictions[i]=np.sum(self.alpha*self.y.flatten()*kernel_values)+self.b
        return np.sign(predictions)

    def accuracy(self,y_true,y_pred):
        return np.mean(y_true==y_pred)

# ============================================================
# COMPLEX NON-LINEAR DATASET TEST
# Compare Linear, Polynomial, and RBF Kernels
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.svm import SVC

# ============================================================
# Generate Concentric Circle Dataset
# ============================================================

X, y = make_circles(
    n_samples=500,
    factor=0.35,
    noise=0.08,
    random_state=42
)

y = np.where(y == 0, -1, 1)

# ============================================================
# Train Custom SVM Models
# ============================================================

print("Training Linear Kernel...")
linear_model = SVM_Kernel(
    X=X,
    y=y,
    kernel_type="linear",
    noise_type="soft",
    c_penality=10
)
linear_model.solve()

print("\nTraining Polynomial Kernel...")
poly_model = SVM_Kernel(
    X=X,
    y=y,
    kernel_type="polynomial",
    noise_type="soft",
    p_degree=3,
    c_offset=1,
    c_penality=10
)
poly_model.solve()

print("\nTraining RBF Kernel...")
rbf_model = SVM_Kernel(
    X=X,
    y=y,
    kernel_type="rbf",
    noise_type="soft",
    gamma=3,
    c_penality=10
)
rbf_model.solve()

# ============================================================
# Training Accuracy
# ============================================================

linear_pred = linear_model.predict(X)
poly_pred = poly_model.predict(X)
rbf_pred = rbf_model.predict(X)

print("\n================================================")
print("CUSTOM SVM RESULTS")
print("================================================")
print("Linear Kernel Accuracy     :", linear_model.accuracy(y, linear_pred))
print("Polynomial Kernel Accuracy :", poly_model.accuracy(y, poly_pred))
print("RBF Kernel Accuracy        :", rbf_model.accuracy(y, rbf_pred))

# ============================================================
# Compare Against Scikit-Learn
# ============================================================

print("\n================================================")
print("SCIKIT-LEARN SVC RESULTS")
print("================================================")

for kernel in ["linear", "poly", "rbf"]:

    clf = SVC(
        kernel=kernel,
        degree=3,
        gamma=3,
        C=10
    )

    clf.fit(X, y)

    print(
        f"{kernel.upper():<10} Accuracy : "
        f"{clf.score(X, y):.4f}"
    )

# ============================================================
# Decision Boundary Plot Function
# ============================================================

def plot_decision_boundary(model, X, y, title):

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]

    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.contourf(
        xx,
        yy,
        Z,
        alpha=0.30,
        cmap="coolwarm"
    )

    plt.contour(
        xx,
        yy,
        Z,
        levels=[0],
        colors="black",
        linewidths=2
    )

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        cmap="coolwarm",
        edgecolors="k",
        s=30
    )

    sv_x, sv_y, _ = model.support_vectors()

    plt.scatter(
        sv_x[:, 0],
        sv_x[:, 1],
        s=120,
        facecolors="none",
        edgecolors="black",
        linewidths=2,
        label="Support Vectors"
    )

    plt.title(title)
    plt.legend()

# ============================================================
# Visualize All Three Kernels
# ============================================================

plt.figure(figsize=(18, 5))

plt.subplot(1, 3, 1)
plot_decision_boundary(
    linear_model,
    X,
    y,
    "Linear Kernel"
)

plt.subplot(1, 3, 2)
plot_decision_boundary(
    poly_model,
    X,
    y,
    "Polynomial Kernel (Degree=3)"
)

plt.subplot(1, 3, 3)
plot_decision_boundary(
    rbf_model,
    X,
    y,
    "RBF Kernel (Gamma=3)"
)

plt.tight_layout()
plt.show()

# ============================================================
# COMPLEX NON-LINEAR BOUNDARY TEST
# Two Moons + Noise + Outliers
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.svm import SVC

# ============================================================
# Generate Complex Dataset
# ============================================================

X, y = make_moons(
    n_samples=600,
    noise=0.25,
    random_state=42
)

y = np.where(y == 0, -1, 1)

# Add random outliers
np.random.seed(42)

n_outliers = 40

outliers = np.random.uniform(
    low=-2,
    high=3,
    size=(n_outliers, 2)
)

outlier_labels = np.random.choice(
    [-1, 1],
    size=n_outliers
)

X = np.vstack([X, outliers])
y = np.concatenate([y, outlier_labels])

# ============================================================
# Train Custom SVM Models
# ============================================================

print("Training Linear Kernel...")
linear_model = SVM_Kernel(
    X=X,
    y=y,
    kernel_type="linear",
    noise_type="soft",
    c_penality=10
)
linear_model.solve()

print("\nTraining Polynomial Kernel...")
poly_model = SVM_Kernel(
    X=X,
    y=y,
    kernel_type="polynomial",
    noise_type="soft",
    p_degree=4,
    c_offset=1,
    c_penality=10
)
poly_model.solve()

print("\nTraining RBF Kernel...")
rbf_model = SVM_Kernel(
    X=X,
    y=y,
    kernel_type="rbf",
    noise_type="soft",
    gamma=2.5,
    c_penality=10
)
rbf_model.solve()

# ============================================================
# Accuracy
# ============================================================

linear_pred = linear_model.predict(X)
poly_pred = poly_model.predict(X)
rbf_pred = rbf_model.predict(X)

print("\n===================================================")
print("CUSTOM SVM RESULTS")
print("===================================================")
print("Linear Accuracy     :", linear_model.accuracy(y, linear_pred))
print("Polynomial Accuracy :", linear_model.accuracy(y, poly_pred))
print("RBF Accuracy        :", rbf_model.accuracy(y, rbf_pred))

# ============================================================
# Sklearn Reference
# ============================================================

print("\n===================================================")
print("SCIKIT-LEARN REFERENCE")
print("===================================================")

for kernel in ["linear", "poly", "rbf"]:

    clf = SVC(
        kernel=kernel,
        degree=4,
        gamma=2.5,
        C=10
    )

    clf.fit(X, y)

    print(
        f"{kernel.upper():<10} Accuracy : {clf.score(X,y):.4f}"
    )

# ============================================================
# Decision Boundary Plotting
# ============================================================

def plot_boundary(model, X, y, title):

    x_min = X[:,0].min() - 1
    x_max = X[:,0].max() + 1

    y_min = X[:,1].min() - 1
    y_max = X[:,1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 350),
        np.linspace(y_min, y_max, 350)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]

    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.contourf(
        xx,
        yy,
        Z,
        alpha=0.30,
        cmap="coolwarm"
    )

    plt.contour(
        xx,
        yy,
        Z,
        levels=[0],
        colors="black",
        linewidths=2
    )

    plt.scatter(
        X[:,0],
        X[:,1],
        c=y,
        cmap="coolwarm",
        edgecolors="k",
        s=25
    )

    sv_x, sv_y, _ = model.support_vectors()

    plt.scatter(
        sv_x[:,0],
        sv_x[:,1],
        s=120,
        facecolors="none",
        edgecolors="black",
        linewidths=2,
        label="Support Vectors"
    )

    plt.title(title)
    plt.legend()

# ============================================================
# Plot Results
# ============================================================

plt.figure(figsize=(18,5))

plt.subplot(1,3,1)
plot_boundary(
    linear_model,
    X,
    y,
    "Linear Kernel"
)

plt.subplot(1,3,2)
plot_boundary(
    poly_model,
    X,
    y,
    "Polynomial Kernel (Degree=4)"
)

plt.subplot(1,3,3)
plot_boundary(
    rbf_model,
    X,
    y,
    "RBF Kernel (Gamma=2.5)"
)

plt.tight_layout()
plt.show()

# ==========================================================
# SAFE GALAXY DATASET FOR CUSTOM SVM
# Designed for the SVM_Kernel class shown above
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

np.random.seed(42)

# ==========================================================
# INTERTWINED SPIRALS
# ==========================================================

n_spiral = 250

theta = np.linspace(0, 4*np.pi, n_spiral)

spiral_pos = np.c_[
    0.15*theta*np.cos(theta),
    0.15*theta*np.sin(theta)
]

spiral_neg = np.c_[
    0.15*theta*np.cos(theta + np.pi),
    0.15*theta*np.sin(theta + np.pi)
]

spiral_pos += np.random.normal(0,0.12,spiral_pos.shape)
spiral_neg += np.random.normal(0,0.12,spiral_neg.shape)

# ==========================================================
# POSITIVE ISLAND
# ==========================================================

pos_island = np.random.multivariate_normal(
    mean=[2.5,2.5],
    cov=[[0.15,0],[0,0.15]],
    size=120
)

# ==========================================================
# NEGATIVE ISLAND
# ==========================================================

neg_island = np.random.multivariate_normal(
    mean=[-2.5,-2.5],
    cov=[[0.15,0],[0,0.15]],
    size=120
)

# ==========================================================
# RING STRUCTURE
# ==========================================================

theta_ring = np.random.rand(150)*2*np.pi

radius = 0.8 + 0.08*np.random.randn(150)

ring = np.c_[
    radius*np.cos(theta_ring)+3,
    radius*np.sin(theta_ring)-2
]

# ==========================================================
# OUTLIERS
# ==========================================================

outliers = np.random.uniform(
    low=-4,
    high=4,
    size=(60,2)
)

outlier_labels = np.random.choice(
    [-1,1],
    size=60
)

# ==========================================================
# COMBINE
# ==========================================================

X = np.vstack([
    spiral_pos,
    spiral_neg,
    pos_island,
    neg_island,
    ring,
    outliers
])

y = np.hstack([
    np.ones(len(spiral_pos)),
    -np.ones(len(spiral_neg)),
    np.ones(len(pos_island)),
    -np.ones(len(neg_island)),
    np.ones(len(ring)),
    outlier_labels
])

# ==========================================================
# VISUALIZE DATASET
# ==========================================================

plt.figure(figsize=(8,8))

plt.scatter(
    X[y==1,0],
    X[y==1,1],
    c='crimson',
    s=15,
    label='Class +1'
)

plt.scatter(
    X[y==-1,0],
    X[y==-1,1],
    c='royalblue',
    s=15,
    label='Class -1'
)

plt.title("Galaxy Dataset")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================================
# CUSTOM LINEAR SVM
# ==========================================================

linear_model=SVM_Kernel(
    X_train,
    y_train,
    kernel_type="linear",
    noise_type="soft",
    c_penality=1
)

print("\nTraining Linear Kernel...")
linear_model.solve()

linear_pred=linear_model.predict(X_test)

# ==========================================================
# CUSTOM POLYNOMIAL SVM
# ==========================================================

poly_model=SVM_Kernel(
    X_train,
    y_train,
    kernel_type="polynomial",
    noise_type="soft",
    p_degree=2,
    c_offset=1,
    c_penality=1
)

print("\nTraining Polynomial Kernel...")
poly_model.solve()

poly_pred=poly_model.predict(X_test)

# ==========================================================
# CUSTOM RBF SVM
# ==========================================================

rbf_model=SVM_Kernel(
    X_train,
    y_train,
    kernel_type="rbf",
    noise_type="soft",
    gamma=1,
    c_penality=1
)

print("\nTraining RBF Kernel...")
rbf_model.solve()

rbf_pred=rbf_model.predict(X_test)

# ==========================================================
# RESULTS
# ==========================================================

print("\n")
print("="*60)
print("CUSTOM SVM RESULTS")
print("="*60)

print("Linear Accuracy     :",linear_model.accuracy(y_test,linear_pred))
print("Polynomial Accuracy :",poly_model.accuracy(y_test,poly_pred))
print("RBF Accuracy        :",rbf_model.accuracy(y_test,rbf_pred))

# ==========================================================
# SCIKIT REFERENCE
# ==========================================================

svc_linear=SVC(kernel="linear")
svc_poly=SVC(kernel="poly",degree=2)
svc_rbf=SVC(kernel="rbf",gamma=1)

svc_linear.fit(X_train,y_train)
svc_poly.fit(X_train,y_train)
svc_rbf.fit(X_train,y_train)

print("\n")
print("="*60)
print("SCIKIT-LEARN REFERENCE")
print("="*60)

print("LINEAR Accuracy     :",svc_linear.score(X_test,y_test))
print("POLY Accuracy       :",svc_poly.score(X_test,y_test))
print("RBF Accuracy        :",svc_rbf.score(X_test,y_test))
# ==========================================================
# CUSTOM SVM DECISION BOUNDARY
# ==========================================================

def plot_decision_boundary(model, X, y, title):

    x_min, x_max = X[:,0].min() - 0.5, X[:,0].max() + 0.5
    y_min, y_max = X[:,1].min() - 0.5, X[:,1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]

    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(9,9))

    plt.contourf(
        xx,
        yy,
        Z,
        alpha=0.25,
        cmap='coolwarm'
    )

    plt.contour(
        xx,
        yy,
        Z,
        levels=[0],
        colors='black',
        linewidths=2
    )

    plt.scatter(
        X[y==1,0],
        X[y==1,1],
        c='crimson',
        s=20,
        edgecolors='black',
        label='Class +1'
    )

    plt.scatter(
        X[y==-1,0],
        X[y==-1,1],
        c='royalblue',
        s=20,
        edgecolors='black',
        label='Class -1'
    )

    try:
        sv_x, sv_y, sv_idx = model.support_vectors()

        plt.scatter(
            sv_x[:,0],
            sv_x[:,1],
            s=120,
            facecolors='none',
            edgecolors='gold',
            linewidths=2,
            label='Support Vectors'
        )
    except:
        pass

    plt.title(title, fontsize=14)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.show()


# ==========================================================
# PLOT FINAL BOUNDARIES
# ==========================================================

plot_decision_boundary(
    linear_model,
    X_train,
    y_train,
    "Custom Linear SVM"
)

plot_decision_boundary(
    poly_model,
    X_train,
    y_train,
    "Custom Polynomial SVM"
)

plot_decision_boundary(
    rbf_model,
    X_train,
    y_train,
    "Custom RBF SVM"
)

# ========================================================================================
# FINAL PROJECT SUMMARY
# ========================================================================================
#
# This project presents a complete implementation of a kernelized Support Vector
# Machine (SVM) developed entirely from scratch using the dual optimization
# formulation. Unlike standard implementations that rely on quadratic programming
# solvers, this work employs a custom Hybrid Dual Gradient-Ascent strategy with
# mini-batch updates, alpha projection, and Lagrange multiplier based constraint
# enforcement to satisfy the dual feasibility conditions.
#
# Implemented Features:
# ---------------------
# • Linear Kernel SVM
# • Polynomial Kernel SVM
# • Radial Basis Function (RBF) Kernel SVM
# • Explicit Gram Matrix Construction
# • Dual Optimization Using Kernelized Gradient Ascent
# • Hard-Margin and Soft-Margin Learning
# • Support Vector Identification
# • Bias Estimation from Learned Support Vectors
# • Fully Kernelized Prediction Mechanism
# • Decision Boundary Visualization
# • Performance Comparison with Scikit-Learn SVC
#
# Experimental Evaluation:
# ------------------------
#
# 1. Concentric Circle Dataset
# ----------------------------
# A highly nonlinear dataset was generated using concentric circles.
#
# Observations:
# • Linear Kernel failed because a straight hyperplane cannot separate the
#   inner and outer circular regions.
# • Polynomial Kernel successfully captured the nonlinear circular boundary.
# • RBF Kernel achieved near-perfect separation by mapping data into a higher
#   dimensional feature space.
#
# This experiment clearly demonstrates the power of the Kernel Trick and shows
# why nonlinear kernels are necessary for complex geometric structures.
#
#
# 2. Moon Dataset with Noise and Outliers
# ---------------------------------------
# A noisy two-moons dataset with randomly injected outliers was used to evaluate
# robustness under real-world imperfections.
#
# Observations:
# • Linear Kernel produced only a coarse approximation.
# • Polynomial Kernel generated curved decision boundaries and improved
#   classification performance.
# • RBF Kernel produced the most accurate and flexible nonlinear boundary.
#
# The experiment highlights how kernelized SVMs remain effective even when
# datasets contain overlap, noise, and irregular data distributions.
#
#
# 3. Galaxy Dataset
# -----------------
# A custom dataset was designed consisting of:
#
# • Intertwined spiral structures
# • Isolated class islands
# • Ring-shaped clusters
# • Random noise
# • Random outliers
#
# This dataset is intentionally difficult and cannot be separated using any
# simple linear decision surface.
#
# Observations:
# • Linear Kernel generated a single global hyperplane and failed to capture
#   the underlying nonlinear relationships.
# • Polynomial Kernel learned partially curved regions but could not fully
#   model the complex geometry.
# • RBF Kernel successfully learned multiple disconnected nonlinear regions,
#   allowing simultaneous separation of spirals, clusters, and ring structures.
#
# The resulting decision boundaries visually demonstrate the superiority of
# nonlinear kernels for highly irregular classification tasks.
#
#
# Validation Against Scikit-Learn:
# --------------------------------
# The custom implementation was benchmarked against Scikit-Learn's SVC.
# Experimental results showed very similar performance, particularly for
# Linear and RBF kernels, confirming the correctness of:
#
# • Gram Matrix Construction
# • Dual Formulation
# • Kernel Functions
# • Support Vector Selection
# • Bias Computation
# • Kernelized Prediction
#
#
# Conclusion:
# -----------
# The project successfully demonstrates how Support Vector Machines can be
# implemented from first principles using dual optimization techniques.
# Through multiple synthetic and complex nonlinear datasets, the implementation
# illustrates the role of support vectors, kernel functions, constrained
# optimization, and nonlinear feature mappings. The close agreement with
# Scikit-Learn validates the correctness of the solver while providing a
# deeper understanding of the mathematical foundations behind modern SVMs.
#
# ========================================================================================