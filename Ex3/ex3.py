import csv
import os

# Use a single thread in numpy's linear algebra (no multithreading), so that the timings
# are stable and comparable between methods. Must be set before importing numpy.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import matplotlib.pyplot as plt

FIG_DIR = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(FIG_DIR, "..", "latex.mplstyle"))  # Computer Modern fonts

# taken from ex1
sys.path.insert(0, os.path.join(FIG_DIR, "..", "Ex1"))
from ex1 import assemble


def ssor(A, f, u0, omega=1.5, tol=1e-10, maxit=20000):
    """
    SSOR iteration for the linear system A u = f.

    Parameters
    ----------
    A     : sparse matrix, system matrix
    f     : right-hand side vector
    u0    : initial guess
    omega : relaxation parameter, 0 < omega < 2
    tol   : tolerance for the relative residual ||r_k||_2 / ||f||_2
    maxit : maximum number of iterations

    Returns
    -------
    u   : approximate solution
    res : relative residuals, res[k] after k iterations (res[0] is the initial one)
    """
    A = A.tocsr() 
    d = A.diagonal()
    D = sp.diags(d)
    lower = (D + omega * sp.tril(A, k=-1)).tocsc()  # D + omega*L (forward sweep)
    upper = (D + omega * sp.triu(A, k=1)).tocsc()  # D + omega*U (backward sweep)

    # Prepare fast triangular solves with SuperLU. No real factorization happens: the matrices are
    # already triangular, and natural ordering + no pivoting keep them as they are.
    
    lu_lower = splu(lower, permc_spec="NATURAL", diag_pivot_thresh=0.0)   # for (D - omega E) y = r   (forward)
    lu_upper = splu(upper, permc_spec="NATURAL", diag_pivot_thresh=0.0)   # for (D - omega F) z = D y (backward)

    scale = omega * (2 - omega)  # SSOR scaling factor

    u = u0.copy() 
    nf = np.linalg.norm(f)  # ||f||_2, used to normalize the residual
    r = f - A @ u  # initial residual
    res = [np.linalg.norm(r) / nf]  # initial relative residual
    for k in range(maxit):
        y = lu_lower.solve(r)  # forward sweep: solve (D + omega L) y = r
        u = u + scale * lu_upper.solve(d * y)  # backward sweep solve (D + omega U) z = D y, then update u
        r = f - A @ u  # residual of the new iterate, reused in the next iteration
        res.append(np.linalg.norm(r) / nf)  # relative residual after this iteration
        if res[-1] < tol:  # stopping criterion
            break
    return u, np.array(res)


if __name__ == "__main__":
    omega = 1.5
    Ns = [16, 32, 64, 128, 256]  # grid sizes, n = (N+1)^2 unknowns
    csv_path = os.path.join(FIG_DIR, "ex3_results.csv")

    # ---------- compute and save ----------
    rows = []
    for N in Ns:
        n = (N + 1) ** 2
        A, rhs, (X, Y, on_bnd) = assemble(N)
        u0 = np.zeros(n)  # zero initial guess everywhere

        # CPU time of the solve only (assembly is not timed)
        t0 = time.perf_counter()
        u, res = ssor(A, rhs, u0, omega, maxit=60000)
        cpu = time.perf_counter() - t0

        for k, rk in enumerate(res):      # one row per iteration
            rows.append([N, n, k, rk, cpu])

    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "n", "k", "rel_residual", "cpu_time_s"])
        w.writerows(rows)

    # ---------- read and plot ----------
    data = np.genfromtxt(csv_path, delimiter=",", names=True)

    plt.figure()
    for N in np.unique(data["N"]):
        d = data[data["N"] == N]
        n = int(d["n"][0])
        plt.semilogy(d["k"], d["rel_residual"], label=rf"$N={int(N)},\ n={n}$")
    plt.xlabel("iteration k")
    plt.ylabel(r"$\|r_k\|_2 / \|f_h\|_2$")
    plt.title(r"SSOR convergence history, $\omega = 1.5$")
    plt.grid(True, which="both", alpha=0.4)
    plt.legend(title=r"$n=(N+1)^2$", loc="upper right", fontsize="small")
    plt.savefig(os.path.join(FIG_DIR, "q3_convergence.pdf"), bbox_inches="tight")
    plt.close()