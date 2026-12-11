# WI4201 Computer exercise — Group 36

## Required software

- Python 3 
- Packages: `numpy`, `scipy`, `matplotlib` (see `requirements.txt`), e.g. `pip install -r requirements.txt`

## Running the experiments

Run from this folder, in this order (no interactive input is needed):

```bash
python Q1_Pen_and_paper_plot/plot_exact_solution.py    # Q1: plots of u_ex and f
python Ex2/ex2.py                                      # I2: discretization error
python Ex3/ex3.py                                      # I3: SSOR convergence history (~2 min)
python Ex4/ex4.py                                      # I4: residual reduction factors
python Ex4/ex4_eigenmodes.py                           # I4: rho from eigenvalues, slowest eigenmode
python Ex5/ex5.py                                      # I5: SSOR computational cost
python Ex6/ex6.py                                      # I6: CG and SSOR-preconditioned CG
python Ex7/ex7.py                                      # I7: additive Schwarz, verification
python Ex8/ex8.py                                      # I8: subdomains and overlap (N = 512, ~15 min)
```

`Ex1/ex1.py` (I1, assembly of $A^h$ and $f^h$) is imported by all scripts. Ex4 and Ex5 reuse the
results of Ex3, so Ex3 must be run first. Each script writes its figures and tables into its own folder.

## Own implementations and library routines

Implemented by us: assembly of $A^h$ and $f^h$ (incl. boundary conditions), SSOR, CG, PCG, the SSOR
preconditioner, the additive Schwarz preconditioner (index sets, local matrices, restriction / local
solve / prolongation) and all post-processing.

Library routines: sparse matrices and products (`scipy.sparse`), vector operations and norms (`numpy`),
sparse direct solver `scipy.sparse.linalg.spsolve` (reference solution), sparse LU
`scipy.sparse.linalg.splu` (triangular solves in SSOR and local solves in additive Schwarz),
`scipy.sparse.linalg.eigsh` (eigenvalue check in I4) and `matplotlib` (plots).
