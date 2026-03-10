

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.linalg import lu, qr, svd, eig
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────
# SECTION 1: CORE MATRIX OPERATIONS
# ─────────────────────────────────────────

class MatrixAnalyzer:
    """A class to perform and display core linear algebra operations."""

    def __init__(self, matrix):
        self.A = np.array(matrix, dtype=float)
        self.rows, self.cols = self.A.shape

    def basic_properties(self):
        """Compute rank, trace, determinant, nullity."""
        rank = np.linalg.matrix_rank(self.A)
        nullity = self.cols - rank
        trace = np.trace(self.A)
        det = np.linalg.det(self.A) if self.rows == self.cols else None

        print(f"  Shape     : {self.A.shape}")
        print(f"  Rank      : {rank}")
        print(f"  Nullity   : {nullity}")
        print(f"  Trace     : {trace:.4f}")
        if det is not None:
            print(f"  Determinant: {det:.4f}")

    def gaussian_elimination(self):
        """
        Manual Gaussian Elimination to Row Echelon Form.
        Demonstrates forward elimination step-by-step.
        """
        M = self.A.copy()
        n = M.shape[0]
        steps = [M.copy()]

        for col in range(min(n, M.shape[1])):
            # Find pivot
            pivot_row = None
            for row in range(col, n):
                if abs(M[row, col]) > 1e-10:
                    pivot_row = row
                    break
            if pivot_row is None:
                continue
            M[[col, pivot_row]] = M[[pivot_row, col]]

            for row in range(col + 1, n):
                if abs(M[col, col]) > 1e-10:
                    factor = M[row, col] / M[col, col]
                    M[row] -= factor * M[col]
            steps.append(M.copy())

        return M, steps

    def lu_decomposition(self):
        """LU Decomposition: A = P * L * U"""
        P, L, U = lu(self.A)
        return P, L, U

    def eigenanalysis(self):
        """
        Compute eigenvalues and eigenvectors.
        Only valid for square matrices.
        """
        if self.rows != self.cols:
            print("  ⚠ Eigenanalysis requires square matrix.")
            return None, None
        eigenvalues, eigenvectors = np.linalg.eig(self.A)
        return eigenvalues, eigenvectors

    def svd_decomposition(self):
        """Singular Value Decomposition: A = U Σ V^T"""
        U, sigma, Vt = svd(self.A)
        return U, sigma, Vt

    def matrix_inverse(self):
        """Compute inverse if matrix is non-singular."""
        if self.rows != self.cols:
            return None
        det = np.linalg.det(self.A)
        if abs(det) < 1e-10:
            print("  ⚠ Matrix is singular (det ≈ 0). Inverse does not exist.")
            return None
        return np.linalg.inv(self.A)


# ─────────────────────────────────────────
# SECTION 2: GEOMETRIC TRANSFORMATIONS
# ─────────────────────────────────────────

def apply_transformation(points, matrix):
    """Apply a 2D linear transformation matrix to a set of points."""
    return (matrix @ points.T).T


def get_unit_square():
    """Returns corners of unit square as points."""
    return np.array([[0,0],[1,0],[1,1],[0,1],[0,0]], dtype=float)


TRANSFORMATIONS = {
    "Rotation 45°": np.array([[np.cos(np.pi/4), -np.sin(np.pi/4)],
                               [np.sin(np.pi/4),  np.cos(np.pi/4)]]),
    "Shear X":      np.array([[1, 0.5],
                               [0, 1.0]]),
    "Scale (2x1.5)":np.array([[2,   0],
                               [0, 1.5]]),
    "Reflection Y": np.array([[-1, 0],
                               [ 0, 1]]),
}


# ─────────────────────────────────────────
# SECTION 3: PCA (Principal Component Analysis)
# ─────────────────────────────────────────

def manual_pca(data):
    """
    Principal Component Analysis from scratch using NumPy:
    1. Center the data
    2. Compute covariance matrix
    3. Eigendecompose covariance matrix
    4. Sort eigenvectors by eigenvalue
    """
    # Step 1: Center
    mean = np.mean(data, axis=0)
    centered = data - mean

    # Step 2: Covariance matrix
    cov = np.cov(centered.T)

    # Step 3: Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    # Step 4: Sort by eigenvalue (descending)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Project data onto principal components
    projected = centered @ eigenvectors

    explained_variance = eigenvalues / np.sum(eigenvalues) * 100

    return projected, eigenvalues, eigenvectors, explained_variance, mean


# ─────────────────────────────────────────
# SECTION 4: SOLVING LINEAR SYSTEMS
# ─────────────────────────────────────────

def solve_system(A, b, method="numpy"):
    """Solve Ax = b using different methods."""
    results = {}

    # Method 1: NumPy direct
    try:
        x_np = np.linalg.solve(A, b)
        results['numpy'] = x_np
    except np.linalg.LinAlgError:
        results['numpy'] = None

    # Method 2: Least Squares (for overdetermined or underdetermined)
    x_lstsq, residuals, rank, sv = np.linalg.lstsq(A, b, rcond=None)
    results['least_squares'] = x_lstsq

    # Method 3: Via inverse
    det = np.linalg.det(A)
    if abs(det) > 1e-10:
        x_inv = np.linalg.inv(A) @ b
        results['via_inverse'] = x_inv

    return results


# ─────────────────────────────────────────
# SECTION 5: VISUALIZATION
# ─────────────────────────────────────────

def plot_all():
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Linear Algebra: Matrix Operations, Transformations & PCA\n"
                 "BSc Mathematics Project | Python + NumPy + SciPy",
                 fontsize=13, fontweight='bold')

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

    # ── Plot 1: 2D Transformations ──
    colors = ['royalblue', 'tomato', 'green', 'purple']
    ax1 = fig.add_subplot(gs[0, 0])
    square = get_unit_square()
    ax1.plot(square[:,0], square[:,1], 'k-', linewidth=2, label='Original')
    for (name, T), color in zip(TRANSFORMATIONS.items(), colors):
        transformed = apply_transformation(square, T)
        ax1.plot(transformed[:,0], transformed[:,1], '-', color=color,
                 linewidth=1.5, label=name, alpha=0.8)
    ax1.set_xlim(-2.5, 3)
    ax1.set_ylim(-1.5, 2.5)
    ax1.axhline(0, color='gray', linewidth=0.5)
    ax1.axvline(0, color='gray', linewidth=0.5)
    ax1.legend(fontsize=6.5)
    ax1.set_title("2D Linear Transformations\nof Unit Square", fontsize=9, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # ── Plot 2: Eigenvalue Spectrum ──
    ax2 = fig.add_subplot(gs[0, 1])
    test_matrix = np.array([[4, 2, 1],
                             [2, 5, 3],
                             [1, 3, 6]], dtype=float)
    eigenvalues, eigenvectors = np.linalg.eig(test_matrix)
    eigenvalues_real = np.real(eigenvalues)
    bars = ax2.bar(range(len(eigenvalues_real)), sorted(eigenvalues_real, reverse=True),
                   color=['steelblue', 'tomato', 'green'])
    ax2.set_xticks(range(len(eigenvalues_real)))
    ax2.set_xticklabels([f'λ{i+1}' for i in range(len(eigenvalues_real))])
    ax2.set_ylabel('Eigenvalue')
    ax2.set_title("Eigenvalue Spectrum\n3×3 Symmetric Matrix", fontsize=9, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, sorted(eigenvalues_real, reverse=True)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f'{val:.2f}', ha='center', fontsize=9)

    # ── Plot 3: SVD Singular Values ──
    ax3 = fig.add_subplot(gs[0, 2])
    random_matrix = np.random.default_rng(42).random((6, 4)) * 10
    _, sigma, _ = svd(random_matrix)
    ax3.bar(range(len(sigma)), sigma, color='darkorange', edgecolor='black', linewidth=0.7)
    ax3.set_xlabel('Component')
    ax3.set_ylabel('Singular Value')
    ax3.set_title("SVD — Singular Values\n(Information per Component)", fontsize=9, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')

    # ── Plot 4: PCA on 2D Data ──
    ax4 = fig.add_subplot(gs[1, 0])
    np.random.seed(42)
    cov_data = [[3, 2.5], [2.5, 3]]
    raw_data = np.random.multivariate_normal([5, 5], cov_data, 200)
    projected, eigenvalues_pca, eigenvectors_pca, explained, mean = manual_pca(raw_data)
    ax4.scatter(raw_data[:,0], raw_data[:,1], alpha=0.4, s=15, color='steelblue', label='Data')
    for i, (color, label) in enumerate(zip(['red', 'green'], ['PC1', 'PC2'])):
        scale = np.sqrt(eigenvalues_pca[i]) * 2
        ax4.annotate('', mean + scale * eigenvectors_pca[:,i],
                     mean - scale * eigenvectors_pca[:,i],
                     arrowprops=dict(arrowstyle='<->', color=color, lw=2))
    ax4.set_title(f"PCA — Principal Components\nPC1: {explained[0]:.1f}%  PC2: {explained[1]:.1f}%",
                  fontsize=9, fontweight='bold')
    ax4.legend(fontsize=7)
    ax4.grid(True, alpha=0.3)

    # ── Plot 5: LU Decomposition Visualization ──
    ax5 = fig.add_subplot(gs[1, 1])
    A_lu = np.array([[2,1,1],[4,3,3],[8,7,9]], dtype=float)
    P, L, U = lu(A_lu)
    def show_matrix(ax, M, title, cmap='Blues'):
        im = ax.imshow(np.abs(M), cmap=cmap, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f'{M[i,j]:.1f}', ha='center', va='center', fontsize=8)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    show_matrix(ax5, L, "L Matrix (LU Decomp)", 'Greens')

    ax6 = fig.add_subplot(gs[1, 2])
    show_matrix(ax6, U, "U Matrix (LU Decomp)", 'Oranges')

    plt.savefig("project2_linear_algebra.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Plot saved as 'project2_linear_algebra.png'")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    print("=" * 60)
    print("PROJECT 2: Linear Algebra — Operations & Applications")
    print("BSc Mathematics | IGNOU | Python + NumPy + SciPy")
    print("=" * 60)

    # Example 1: 3x3 matrix analysis
    A = [[4, 2, 1],
         [2, 5, 3],
         [1, 3, 6]]

    print("\n📌 Matrix A:")
    print(np.array(A))

    analyzer = MatrixAnalyzer(A)

    print("\n📌 Basic Properties:")
    analyzer.basic_properties()

    print("\n📌 Eigenvalues & Eigenvectors:")
    vals, vecs = analyzer.eigenanalysis()
    for i, (val, vec) in enumerate(zip(np.real(vals), np.real(vecs.T))):
        print(f"  λ{i+1} = {val:.4f}   v{i+1} = {np.round(vec, 4)}")

    print("\n📌 LU Decomposition of A:")
    P, L, U = analyzer.lu_decomposition()
    print("  L =\n", np.round(L, 4))
    print("  U =\n", np.round(U, 4))

    print("\n📌 SVD:")
    U_s, sigma, Vt = analyzer.svd_decomposition()
    print(f"  Singular values: {np.round(sigma, 4)}")

    print("\n📌 Solving Ax = b  (b = [1, 2, 3]):")
    b = np.array([1, 2, 3], dtype=float)
    solutions = solve_system(np.array(A, dtype=float), b)
    for method, x in solutions.items():
        if x is not None:
            print(f"  [{method}] x = {np.round(x, 6)}")

    print("\n📌 Gaussian Elimination:")
    B = [[2, 1, -1, 8],
         [-3, -1, 2, -11],
         [-2, 1, 2, -3]]
    analyzer2 = MatrixAnalyzer(B)
    ref, _ = analyzer2.gaussian_elimination()
    print("  Row Echelon Form:\n", np.round(ref, 4))

    print("\n📊 Generating visualizations...")
    plot_all()


if __name__ == "__main__":
    main()
