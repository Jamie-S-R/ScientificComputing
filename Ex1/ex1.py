"""
Finite-difference discretization of the 2D Poisson problem on the unit square.

    -Laplace(u) = f  in (0,1)^2,      u = b  on the boundary.

Grid: N subintervals per direction, h = 1/N, nodes x_i = i*h, i = 0..N.
All (N+1)^2 nodes (boundary included) are unknowns, ordered lexicographically
with x running fastest:  k = i + j*(N+1)  <->  (x_i, y_j).
"""
import numpy as np
import scipy.sparse as sp


# ---------- Exact solution (pen-and-paper Q1) ----------
def u_exact(x, y):
    return np.sin(x * y)


def f_source(x, y):
    # -Laplace(sin(xy)) = (x^2 + y^2) sin(xy)
    return (x**2 + y**2) * np.sin(x * y)


def b_boundary(x, y):
    return u_exact(x, y)


# ---------- Grid ----------
def grid(N):
    """Nodal coordinates (flattened, lexicographic) and boundary mask."""
    x = np.linspace(0.0, 1.0, N + 1)                    # y is the same
    X, Y = np.meshgrid(x, x, indexing="xy")             # 2D coordinate arrays: X[j, i] = x_i, Y[j, i] = y_j (row j = y-direction)
    X, Y = X.ravel(), Y.ravel()                         # flatten row by row -> node (i, j) at position k = i + j*(N+1) (x runs fastest)
    on_bnd = (X == 0.0) | (X == 1.0) | (Y == 0.0) | (Y == 1.0)  # True on the four edges of the square 
    return X, Y, on_bnd                                 


# ---------- Assembly ----------
def laplacian_1d(N):
    """1D operator (1/h^2) tridiag(-1, 2, -1) on all N+1 nodes."""
    h = 1.0 / N
    e = np.ones(N + 1)
    return sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1], format="csr") / h**2  # e[:-1] drops the last entry -> N ones | format="csr" (Compressed Sparse Row) stores only the nonzeros


def assemble(N, f=f_source, b=b_boundary):
    """Return A^h (CSR, SPD), f^h and the grid (X, Y, on_bnd).

    1. 2D operator via tensor products: A = I (x) T + T (x) I.
    2. Dirichlet conditions, keeping the boundary unknowns:
       - move the known boundary values to the right-hand side,
         f_I <- f_I - A_IB b_B   (symmetric elimination),
       - zero the boundary rows AND columns and put 1 on their diagonal,
         so the boundary equations read u_k = b_k.
    """
    T = laplacian_1d(N)
    I1 = sp.identity(N + 1, format="csr")
    A = sp.kron(I1, T) + sp.kron(T, I1)  # 5-point stencil, lexicographic order

    X, Y, on_bnd = grid(N)               # coordinates of all n = (N+1)^2 nodes (lexicographic k) and boundary mask (True on the edges)

    # interior: vector of length n such that interior[k] = 1.0 if node k is interior
    # and 0.0 if it lies on the boundary (~ negates the boolean mask, .astype(float)
    interior = (~on_bnd).astype(float)     

    # Right-hand side: f at interior nodes, b at boundary nodes

    # u_B: vector of length n such that u_B[k] = b(x_i, y_j) if node k is on the boundary
    # and 0.0 if it is interior (np.where(cond, a, b) picks a where cond is True, b elsewhere)
    u_B = np.where(on_bnd, b(X, Y), 0.0)

    # Right-hand side f^h, built node by node:
    #  (1) boundary node k:  f^h_k = b_k      (trivial equation u_k = b_k)
    #  (2) interior node k:  f^h_k = f_k - (A u_B)_k
    # Why f_k - (A u_B)_k?  Row k of the 5-point operator A reads
    #           (4 u_k - u_left - u_right - u_down - u_up) / h^2 = f_k .
    #       The neighbours on the boundary are known (u = b there), so their terms are moved
    #       to the right-hand side.  A @ u_B computes exactly these terms: u_B holds b on the
    #       boundary and 0 inside, so only the boundary neighbours contribute, each
    #       Subtracting it gives f^h_k = f_k + (sum of b over boundary neighbours)/h^2.
    #
    # (A must still be the full operator here, before its boundary rows/columns are zeroed.)

    rhs = np.where(on_bnd, u_B, f(X, Y) - A @ u_B)
    rhs = np.where(on_bnd, u_B, f(X, Y) - A @ u_B)
    
    # identity on boundary equations
    P = sp.diags(interior)                                       # P = diag(1 interior, 0 boundary)

    # Goal: boundary unknowns are already known (u = b), so they must not appear in the
    # equations of the other unknowns, and their own equation must simply read u_k = b_k.
    #  (*) P = diag(p) with p_k = 1 (interior) or 0 (boundary), so (P A P)_kl = p_k * a_kl * p_l:
    #       - k or l on the boundary -> p_k * p_l = 0 -> the entry becomes 0  
    #       - k and l both interior  -> p_k * p_l = 1 -> a_kl is kept
    #  (*) P @ A @ P erases every entry in a boundary row or boundary column (their effect
    #    was already moved to rhs above); interior-interior couplings are untouched.
    #
    #  (*) + diag(on_bnd) puts a 1 on the diagonal of each boundary row -> equation u_k = b_k.
    # 
    A = (P @ A @ P + sp.diags(on_bnd.astype(float))).tocsr()     # .tocsr() format    
    A.eliminate_zeros()                                          # drop entries that became 0 from storage
    return A, rhs, (X, Y, on_bnd)
