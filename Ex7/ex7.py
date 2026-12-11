# Additive Schwarz Implementation

"""
Task (implementation question 7):
Implement the one-level additive Schwarz preconditioner (4) and use it in PCG,
with the subdomain index sets defined in the assignment.

In a single setup phase, construct
  - the subdomain index sets,
  - the local matrices A_i,
  - the sparse factorizations for the local solves,
and reuse these setup objects throughout PCG. Do not form A_i^-1 explicitly.
For a global residual r: restrict, solve locally and accumulate,
  r_i = R_i r,   A_i z_i = r_i   (i = 1, ..., p),   z = sum_i R_i^T z_i.

Verify that additive Schwarz-preconditioned CG converges to the same discrete solution
as the sparse direct solver.
"""


"""
General setup: From Ex. 1, we have that:
k = i + j*(N+1) for the lexicographic ordering of the grid points, with x running fastest (0-based, the report's k(i,j) in Q2 is this + 1)
-> grid column of node k is i = k mod (N+1), that is all we need to cut the grid into vertical strips

Run (from the project root): python3 Ex7/ex7.py
Needs: numpy, scipy; Ex1/ex1.py (assembly)
Output: printed table + Ex7/ex7_verification.csv + Ex7/ex7_verification.tex
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]                      # project root (folder that contains Ex1, ..., Ex8)
sys.path.append(str(ROOT / "Ex1"))                              # make ex1.py importable from here (every exercise has its own folder)
from ex1 import assemble, u_exact

# subdomain index sets

def strip_index_sets(N, p, ell):
    """
    index sets of the overlapping strips
    ownership (columns i = 0...N, m = N/p intervals):
    for strip s = 0, 1, ..., p-1 owns columns s*m, ..., (s+1)*m-1
    last strip s = p-1 additionally owns column N (otherwise column N would have no owner)
    -> internal interface column i = s*m belongs to the strip on its RIGHT
    -> physical boundary nodes are treated like every other node (they are unknowns too, Ex. 1)
    -> without overlap every node has exactly one owner

    overlap: extend [lo, hi] by ell columns on each side, cut off at the physical boundary (columns 0 and N)
    -> ell = 0: disjoint index sets (block Jacobi)
    -> ell > 0: two neighbouring strips share 2*ell grid columns, delta = ell*h is the one-sided extension
    -> every unknown is covered for every ell

    returns: list of p integer arrays, I_s = global indices k of all nodes in Omega_s
    """


    if N % p != 0:
        raise ValueError(f"p = {p} must divide N = {N}")

    m = N // p                                                  # number of intervals (= owned columns) per strip
    col = np.arange((N+1)**2) % (N+1)                           # column index i of every node k, from k = i + j*(N+1) -> i = k mod (N+1)
    sets = []

    for s in range(p):                                          # iterate over the strips s = 0, ..., p-1, strip s owns columns s*m ... (s+1)*m - 1
        lo = s * m                                              # by def above first column of strip
        hi = (s+1)*m -1 if s < p-1 else N                       # hi -> last column the strip owns, the last strip (s = p-1) also owns column N (ownership rule above)

        lo, hi = max(lo - ell,0), min(hi + ell, N)              # bounds of strip s; ell = 0 -> disjoint sets (block Jacobi), else ell extra columns to the left and right, clipped at columns 0 and N

        sets.append(np.flatnonzero((col >= lo) & (col <= hi)))  # mask is True for all nodes in columns lo..hi (all rows j), flatnonzero returns the indices k where mask is True
                                                                #   -> sorted global indices of Omega_s, this array IS R_s (R_s r = r[I_s])
    return sets

# Preconditioner

class AdditiveSchwarz:
    """
    general idea: every PCG iteration leaves a residual r, the ideal correction would be z = A^-1 r, but that would be a full solve.
    Therefore AS:
        1. cut the grid into p overlapping strips
        2. on each strip solve a small Poisson problem with r as RHS, treating the region outside the strip as zero
        3. add the strip solutions back together
    then z is a cheap guess at A^-1 r

    M_AS^-1 = sum_i R_i^T A_i^-1 R_i is never built as a matrix, the class only stores what is needed to apply it:
        __init__ -> setup (index sets, A_i, LU factors), done once
        apply    -> z = M_AS^-1 r, done once per PCG iteration
    """
    def __init__(self, A, N, p, ell):                           # does the expensive work once
        t0 = time.perf_counter()                                # for computing time

        A = A.tocsr()                                           # converts matrix into Compressed Sparse Row format -> fast row slicing A[I, :] below

        self.idx = strip_index_sets(N, p, ell)                  # list of p integer arrays, I_i holds the global indices k of every node in Omega_i,
                                                                #   this is R_i: applying R_i to a vector r is just r[I_i]
        self.lu = []

        for I in self.idx:
            A_i = A[I, :][:, I].tocsc()                         # A_i = R_i A R_i^T: R_i keeps the rows in I, R_i^T keeps the columns in I
                                                                #   i.e. the principal submatrix A[I, I] of A, stored in CSC format
                                                                #   -> only couplings between nodes inside Omega_i survive, couplings to nodes outside are dropped
                                                                #   -> same as setting u = 0 outside Omega_i: 5-point Laplacian on the strip with zero Dirichlet on its artificial edges
                                                                #   -> principal submatrix of SPD A is SPD, so every local solve is well defined
                                                                #   csc because splu wants csc

            self.lu.append(spla.splu(A_i))                      # self.lu: one LU factorization (SuperLU object, library routine) per A_i
                                                                #   factorized once here, every PCG iteration only does forward/backward substitution
                                                                #   -> A_i^-1 is never formed (would be dense)

        self.setup_time = time.perf_counter() - t0              # elapsed time (index sets + A_i + factorizations = setup time for Ex. 8)
        self.local_sizes = [len(I) for I in self.idx]           # number of unknowns per subdomain, only for reporting (Ex. 8: local problems grow with ell)
                                                                #   list, not (...): a generator could only be read once

    def apply(self, r):                                         # runs once per PCG iteration
        """
        z = sum_i R_i^T A_i^{-1} R_i r -> restrict, solve locally, accumulate
        """
        z = np.zeros_like(r)                                    # zero vector with the same shape as r, the local corrections are added into it

        for I, lu in zip(self.idx, self.lu):                    # iterate over idx and lu at the same time (cleaner than indexing both lists)
            r_i = r[I]                                          # r_i = R_i r
            z_i = lu.solve(r_i)                                 # A_i z_i = r_i, forward/backward substitution with the stored LU factors
            z[I] += z_i                                         # z += R_i^T z_i, put local correction back at its global positions
                                                                #   += because nodes in the overlap get a contribution from both strips (sum in (4))
                                                                #   fine with fancy indexing since no index appears twice inside one I

        return z


# PCG (stopping on ||r_k||_2 / ||f||_2, eq. (3))

def pcg(A, b, M = None, tol = 1e-10, maxit = 10_000):
    """
    M: callable r -> z (preconditioner solve), None = plain CG
    Zero initial guess

    r is the unpreconditioned residual b - A x (CG recurrence),
      z is used for search direction,
      so the stopping test is (3),
      not a preconditioned residual
    """

    x = np.zeros_like(b)                                        # zero initial guess u^{h,0} = 0 (required by the task)

    r = b.copy()                                                # r_0 = b - A*0 = b, copy so that r -= ... does not overwrite b

    nb = np.linalg.norm(b)                                      # ||f^h||_2, denominator of the stopping criterion (3)

    hist = [1.0]                                                # relative residual history, ||r_0|| / ||b|| = 1
                                                                #   used for the convergence plots

    z = M(r) if M else r.copy()                                 # preconditioned residual z_0 = M^-1 r_0, without M: z = r -> plain CG

    d = z.copy()                                                # first search direction d_0 = z_0

    rz = r @ z                                                  # (r_k, z_k), needed for alpha and beta

    for k in range(1, maxit + 1):
        Ad = A @ d                                              # the only matvec per iteration

        alpha = rz / (d @ Ad)                                   # step length, minimizes the A-norm of the error along d

        x += alpha * d                                          # update solution

        r -= alpha * Ad                                         # update residual by recurrence, equals b - A x in exact arithmetic (no extra matvec)

        hist.append(np.linalg.norm(r) / nb)                     # ||r_k||_2 / ||f^h||_2, unpreconditioned residual as required by (3)

        if hist[-1] <= tol:                                     # stopping criterion (3)
            break

        z = M(r) if M else r.copy()                             # preconditioner solve, for AS: restrict, solve locally, accumulate

        rz_new = r @ z

        d = z + (rz_new / rz) * d                               # new search direction, beta = (r_k+1, z_k+1) / (r_k, z_k)

        rz = rz_new

    return x, k, np.array(hist)                                 # solution, number of iterations, relative residual history


# Checks and verification against the sparse direct solver

def check_index_sets(N, p, ell):
    """
    checks the two properties required by the task:
    every unknown is covered for every ell, and ell = 0 gives disjoint index sets
    """
    covered = np.zeros((N+1)**2, dtype=int)                     # counts in how many subdomains each node lies
    for I in strip_index_sets(N, p, ell):
        covered[I] += 1
    assert covered.min() >= 1, "some unknown is in no subdomain"# covered
    if ell == 0:
        assert covered.max() == 1, "ell = 0 must give disjoint sets"# disjoint


def symmetry_defect(AS, n, seed=0):
    """
    PCG needs an SPD preconditioner: check v^T M_AS^-1 w = w^T M_AS^-1 v for random v, w (AS.apply applies M_AS^-1)
    -> relative defect should be rounding error only (1e-16 ... 1e-13 in the runs)
    -> this only tests symmetry, positive definiteness follows from the A_i being SPD and every node being covered
    """
    rng = np.random.default_rng(seed)
    v, w = rng.standard_normal(n), rng.standard_normal(n)
    vMw, wMv = v @ AS.apply(w), w @ AS.apply(v)
    return abs(vMw - wMv) / abs(vMw)


def verify(N, p, ell):
    """
    general idea: solve the same system twice, once with spsolve (sparse direct, Ex. 2) and once with AS-PCG
    -> if AS-PCG is correct, both give the same discrete solution u^h up to the stopping tolerance
    -> compare with the discretization error ||u^h - u_ex||_inf: difference between the solvers must be much smaller
    """
    A, f, (X, Y, _) = assemble(N)
    n = A.shape[0]
    check_index_sets(N, p, ell)

    u_direct = spla.spsolve(A.tocsc(), f)                       # reference: sparse direct solver

    AS = AdditiveSchwarz(A, N, p, ell)                          # setup phase (not in the PCG time)
    t0 = time.perf_counter()
    u_as, k, hist = pcg(A, f, AS.apply)                         # AS-PCG, setup objects reused in every iteration
    t_pcg = time.perf_counter() - t0

    return dict(
        N=N, n=n, p=p, ell=ell, delta=ell / N, it=k,
        t_setup=AS.setup_time, t_pcg=t_pcg,
        res=np.linalg.norm(f - A @ u_as) / np.linalg.norm(f),   # true relative residual at the end (not the recurrence one)
        diff=np.max(np.abs(u_as - u_direct)),                   # ||u_AS - u_direct||_inf
        disc=np.max(np.abs(u_direct - u_exact(X, Y))),          # ||u^h - u_ex||_inf, discretization error from Ex. 2
        sym=symmetry_defect(AS, n),
    )


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)                   # outputs land in Ex7/, next to ex7.py

    cases = [(32, 4, 2), (64, 4, 2), (128, 8, 2), (256, 8, 4),  # (N, p, ell), h = 2^-q like in Ex. 2
             (64, 1, 0)]                                        # sanity check: p = 1 -> M_AS^-1 = A^-1 -> must converge in 1 iteration
    rows = [verify(N, p, ell) for N, p, ell in cases]           # run every case once, then print and save the same numbers

    head = f"{'N':>5} {'n':>7} {'p':>3} {'ell':>3} {'delta':>8} {'it':>4} {'setup [s]':>10} {'PCG [s]':>10} " \
           f"{'true res':>9} {'|u_AS-u_dir|':>13} {'|u_h-u_ex|':>11} {'sym. defect':>11}"
    print("Ex. 7: AS-PCG vs sparse direct solver (timing: time.perf_counter)")
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['N']:>5} {r['n']:>7} {r['p']:>3} {r['ell']:>3} {r['delta']:>8.5f} {r['it']:>4} "
              f"{r['t_setup']:>10.3e} {r['t_pcg']:>10.3e} {r['res']:>9.2e} {r['diff']:>13.2e} "
              f"{r['disc']:>11.2e} {r['sym']:>11.1e}")

    with open("ex7_verification.csv", "w") as fh:               # all numbers, for checking / plotting later
        fh.write("N,n,p,ell,delta,iterations,setup_s,pcg_s,true_res,diff_direct,disc_err,sym_defect\n")
        for r in rows:
            fh.write(f"{r['N']},{r['n']},{r['p']},{r['ell']},{r['delta']:.6f},{r['it']},{r['t_setup']:.4e},"
                     f"{r['t_pcg']:.4e},{r['res']:.2e},{r['diff']:.2e},{r['disc']:.2e},{r['sym']:.1e}\n")

    lines = [r"\begin{tabular}{rrrrrrrr}", r"\hline",
             r"$N$ & $n$ & $p$ & $\ell$ & it. & $\|r\|_2/\|f^h\|_2$ & "
             r"$\|u_{AS}-u_{dir}\|_\infty$ & $\|u^h-u^h_{ex}\|_\infty$ \\", r"\hline"]
    for r in rows:
        lines.append(f"{r['N']} & {r['n']} & {r['p']} & {r['ell']} & {r['it']} & {r['res']:.1e} & "
                     f"{r['diff']:.1e} & {r['disc']:.1e} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    with open("ex7_verification.tex", "w") as fh:               # LaTeX table for the report: \input{ex7_verification.tex}
        fh.write("\n".join(lines) + "\n")

    print("saved: Ex7/ex7_verification.csv, Ex7/ex7_verification.tex")
