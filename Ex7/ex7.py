# Additive Schwarz Implementation 

"""
Task:
mplement the one-level additive Schwarz preconditioner (4) 
and use it in PCG. Use the subdomain index sets defined above. 

In a single setup phase, construct 
• the subdomain index sets; 
• the local matrices Ai; 
• the sparse factorizations for the local solves. 

Reuse these setup objects throughout PCG. 
Do not form A−1 i explicitly. For a global residual r, 
let ri be its restriction to Ωi, zi the local correction, 
and z the resulting preconditioned residual. Compute these by restricting, 
solving locally, and accumulating: 
ri = Rir, i = 1, . . . , p, 
Aizi = ri, i = 1, . . . , p, z = p∑︂ i=1 RT i zi. 

Verify that additive Schwarz-preconditioned CG converges to the same discrete solution 
as the sparse direct solver.
"""


"""
General setup: From Ex. 1, we have that: 
k = i + j*(N+1) for the lexicographic ordering of the grid points, with x running the fastest
"""

import time
import numpy as np
import scipy.sparse.linalg as spla

from poisson import assemble, u_exact

# subdomain index sets

def strip_index_sets(N, p, ell):
    """
    index sets of overlapping stripts
    ownership (columns i = 0...N, m = N/p intervals):
    for strip s = 0, 1, ..., p-1 owns columns s*m, ..., (s+1)*m-1 
    .....
    ....
    .
    ..
    .
    .
    .
    Note to self: finish explainiation here
    """


    if N % p != 0:
        raise ValueError(f"p = {p} must divide N = {N}")
    
    m = N // p
    col =  np.arange (( N+1) **2 % (N+1))
    sets = []

    for s in range(p):                                          # itterating through s(trip) 0...p-1 who owns columns s*m ... (s+1)*m -1
        lo = s * m                                              # by def above first column of strip
        hi = (s+1)*m -1 if s < p-1 else N                       #hi -> last column that strip owns, with guardraile, that if s =  p-1 (last strip) it also owns N (by def of the algo)

        lo, hi = max(lo - ell,0), min(hi + ell, N)              # bounds of strip 0..p-1; if ell = 0 -> disjoint sets (block Jacobi); else overlap by having ell columns to the right and left

        sets.append(np.flatnonzero((col >= lo) & (col <= hi)))  # flattens array into 1D sequence, returns 1D array of indicies of all non-zero elements
    return sets

# Preconditioner

class AdditiveSchwarz:
    """
    general idea: PCG itteration leaves a residual r, the ideal correction would be z = A^-1r, but that would entail a full solve.
    Therefore AS:
        1. Cut into r overlapping strips
        2. On each strip solve small poison prblem with r as RHS, treating region outside of strip as zero
        3. add the stip solutions back together 
    then z is a cheap guess at A^-1 r
    """
    def __init__(self, A, N, p, ell):                           # does the expensive work once
        t0 = time.perf_counter()                                # for computing time

        A = A.tocsr()                                           # converts matrix into Compressed Sparse Row format 
        
        self.idx = strip_index_sets(N, p, ell)                  # list of p integer arrays, I_i holds the global indicies k of every node in Omega_i, 
                                                                #   this is R_i: applying R_i to a vector r is just r[I_i]
        self.lu = []                                            

        for I in self.idx:
            A_i = A[I, :][:, I].tocsc()                         # A_i = R_i A R_i^T -> why??? 
                                                                #   Sets Ai as part of A in compressed sparse column format, extracts a principal submatrix from sparse matrix A
            
            self.lu.append(spla.splu(A_i))                      # self.lu is array  LU decomp of A_i

        self.setup_time = time.perf_counter() - t0              #elapsed time
        self.local_sizes = (len(I) for I in self.idx)       # what for??

    def apply(self, r):                                         #runes once per PCG itteration
        """
        z = sum_i R_i^T A_i^{-1} R_i r -> restric, solve locally, accumalate
        """
        z = np.zeros_like(r)                                    #create zero matrix that is like r

        for I, lu in zip(self.idx, self.lu):                    # itterate idx and lu at the same time (more ellegant that 2x for )
            r_i = r[I]                                      # r_i = R_i r
            z_i = lu.solver(r_i)
            z[I] += z_i

        return z


# PCG (stopping on ||r_k||_2 / ||f||_2, eq. (3))

def pcg(A, b, M = None, tol = 1e-10, maxit = 10_000):
    """
    M: callabla r -> z (preconditioner solve), None = plain CG
    Zero initial guess

    r is the unpreconditioned residual b - A x (CG recurrence),
      z is used for search direction,
      so the stopping test is (3),
      not a precinditioned residual
    """

    x = np.zeros_like(b)                                    #
    
    r = b.copy()

    nb = np.linalg.norm(b)
    
    hist = [1.0]

    z = M(r) if M else r.copy()
    
    d = z.copy()
    
    rz = r @ z

    for k in range(1, maxit + 1):
        Ad = A @ d

        alpha = rz / (d @ Ad)
        
        x += alpha * d
        
        r -= alpha * Ad
        
        hist.append(np.linalg.norm(r) / nb)
        
        if hist[-1] <= tol:
            break
        
        z = M(r) if M else r.copy()
        
        rz_new = r @ z
        
        d = z + (rz_new / rz) * d
        
        rz = rz_new
    
    return x, k, np.array(hist)