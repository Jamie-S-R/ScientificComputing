import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular
import matplotlib.pyplot as plt
from pathlib import Path

# taken from ex1

def u_exact(x, y):
    return np.sin(x * y)


def f_source(x, y):
    return (x**2 + y**2) * np.sin(x * y)


def b_boundary(x, y):
    return u_exact(x, y)

def grid(N):
    """Nodal coordinates (flattened, lexicographic) and boundary mask."""
    x = np.linspace(0.0, 1.0, N + 1)
    X, Y = np.meshgrid(x, x, indexing="xy")  # X[j, i] = x_i, Y[j, i] = y_j
    X, Y = X.ravel(), Y.ravel()               # k = i + j*(N+1)
    on_bnd = (X == 0.0) | (X == 1.0) | (Y == 0.0) | (Y == 1.0)
    return X, Y, on_bnd


# ---------- Assembly (implementation question 1) ----------
def laplacian_1d(N):
    h = 1.0 / N
    e = np.ones(N + 1)
    return sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1], format="csr") / h**2


def assemble(N, f=f_source, b=b_boundary):
    T = laplacian_1d(N)
    I1 = sp.identity(N + 1, format="csr")
    A = sp.kron(I1, T) + sp.kron(T, I1)

    X, Y, on_bnd = grid(N)
    interior = (~on_bnd).astype(float)

    u_B = np.where(on_bnd, b(X, Y), 0.0)
    rhs = np.where(on_bnd, u_B, f(X, Y) - A @ u_B)

    P = sp.diags(interior)
    A = (P @ A @ P + sp.diags(on_bnd.astype(float))).tocsr()
    A.eliminate_zeros()
    return A, rhs, (X, Y, on_bnd)

# ex3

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
    lower = (D + omega * sp.tril(A, k=-1)).tocsr()  # D + omega*L (forward sweep)
    upper = (D + omega * sp.triu(A, k=1)).tocsr()  # D + omega*U (backward sweep)
    scale = omega * (2 - omega)  # SSOR scaling factor

    u = u0.copy() 
    nf = np.linalg.norm(f)  # ||f||_2, used to normalize the residual
    res = [np.linalg.norm(f - A @ u) / nf]  # initial relative residual
    for k in range(maxit):
        r = f - A @ u  # current residual
        y = spsolve_triangular(lower, r, lower=True)  # forward sweep: solve (D + omega L) y = r
        u = u + scale * spsolve_triangular(upper, d * y, lower=False)  # backward sweep: solve (D + omega U) z = D y, then update u
        res.append(np.linalg.norm(f - A @ u) / nf)  # relative residual after this iteration
        if res[-1] < tol:  # stopping criterion
            break
    return u, np.array(res)

if __name__ == "__main__":
    omega = 1.5
    Ns = [16, 32, 64, 128, 256]  # grid sizes, n = (N+1)^2 unknowns
    results = []
    here = Path(__file__).resolve().parent

    # run each experiment once
    for N in Ns:
        A, rhs, (X, Y, on_bnd) = assemble(N)     # Initial guess: correct boundary values, zero in the interior
        u0 = np.where(on_bnd, rhs, 0.0)

        # CPU time of the solve only (assembly is not timed)
        t0 = time.process_time()
        u, res = ssor(A, rhs, u0, omega, maxit=60000)
        cpu = time.process_time() - t0
        results.append({"N": N, "n": (N + 1) ** 2, "res": res,
                        "iters": len(res) - 1, "cpu": cpu})


    # ---------- Q3: convergence history ----------
    print("\nQ3: Number of iterations to reach tolerance")
    print(f"{'N':>5} {'n':>7} {'iterations':>11}")
    print("-" * 25)
    for r in results:
        print(f"{r['N']:>5} {r['n']:>7} {r['iters']:>11}")

    # Relative residual versus iteration number, one curve per grid size
    plt.figure()
    for r in results:
        plt.semilogy(r["res"], label=rf"$N={r['N']},\ n={r['n']}$")
    plt.xlabel("iteration k")
    plt.ylabel(r"$\|r_k\|_2 / \|f_h\|_2$")
    plt.title(r"SSOR convergence history, $\omega = 1.5$")
    plt.grid(True, which="both", alpha=0.4)
    plt.legend(title=r"$n=(N+1)^2$")
    plt.savefig(here / "q3_convergence.pdf", bbox_inches="tight")
    plt.close()





    # ---------- Q4: reduction factors ----------
    print("\nQ4: ||r_k|| / ||r_{k-1}|| in the final five iterations")
    print(f"{'N':>5} {'n':>7} | " + " ".join(f"{'k=K-'+str(j):>9}" for j in range(4, -1, -1))
            + f" | {'mean':>9} {'last':>9}")
    for r in results:
        res = r["res"]
        ratios = res[-5:] / res[-6:-1]         # Ratios ||r_k|| / ||r_{k-1}|| of the last five iterations
        r["rho"] = ratios.mean()
        print(f"{r['N']:>5} {r['n']:>7} | " + " ".join(f"{q:9.6f}" for q in ratios)
                + f" | {ratios.mean():9.6f} {ratios[-1]:9.6f}")

    plt.figure()
    n_arr = np.array([r["n"] for r in results], dtype=float)
    rho = np.array([r["rho"] for r in results])
    plt.loglog(n_arr, rho, "o-")
    plt.xlabel("n")
    plt.ylabel(r"$\rho$")
    plt.title(r"Asymptotic convergence factor: $\rho$ vs $n$")
    plt.grid(True, which="both", alpha=0.4)
    plt.savefig(here / "q4_asymptotic_factor.pdf", bbox_inches="tight")
    plt.close()



    # ---------- Q5: cost ----------
    print("\nQ5: cost to reach the tolerance")
    print(f"{'N':>5} {'n':>7} {'iterations':>11} {'CPU time [s]':>17}")
    for r in results:
        print(f"{r['N']:>5} {r['n']:>7} {r['iters']:>11} {r['cpu']:>17.6f}")

    iters = np.array([r["iters"] for r in results], dtype=float)
    cpu = np.array([r["cpu"] for r in results])
    # Power-law fits y ~ C n^p: the slope of a straight line fit in log-log
    # coordinates is the exponent p (p for iterations, q for CPU time)
    p = np.polyfit(np.log(n_arr), np.log(iters), 1)[0]
    q = np.polyfit(np.log(n_arr), np.log(cpu), 1)[0]
    print(f"\nFit: iterations ~ n^{p:.2f},  CPU time ~ n^{q:.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    # --- Iterations: reference O(n) ---
    ref1 = iters[-1] * (n_arr / n_arr[-1]) ** 1
    ax[0].loglog(n_arr, iters, "o-", label="measured")
    ax[0].loglog(n_arr, iters[0] * (n_arr / n_arr[0]) ** p, "--", label=rf"fit $n^{{{p:.2f}}}$")
    ax[0].loglog(n_arr, ref1, "k:", linewidth=1.2, label=r"$\mathcal{O}(n)$")
    ax[0].set_xlabel("n"); ax[0].set_ylabel("iterations")
    ax[0].set_title("Iterations to reach tolerance")
    ax[0].legend()
    ax[0].grid(alpha=0.3, which="both")

    # --- CPU time: reference O(n^2) ---
    ref2 = cpu[-1] * (n_arr / n_arr[-1]) ** 2
    ax[1].loglog(n_arr, cpu, "o-", label="measured")
    ax[1].loglog(n_arr, cpu[0] * (n_arr / n_arr[0]) ** q, "--", label=rf"fit $n^{{{q:.2f}}}$")
    ax[1].loglog(n_arr, ref2, "k:", linewidth=1.2, label=r"$\mathcal{O}(n^2)$")
    ax[1].set_xlabel("n"); ax[1].set_ylabel("CPU time [s]")
    ax[1].set_title("CPU time")
    ax[1].legend()
    ax[1].grid(alpha=0.3, which="both")

    for a in ax:
        a.grid(True, which="both", alpha=0.4)
        a.legend()
    fig.tight_layout()
    fig.savefig(here / "q5_cost.pdf", bbox_inches="tight")
    plt.close(fig)