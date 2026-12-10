import csv
import os
import numpy as np
import matplotlib.pyplot as plt

FIG_DIR = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(FIG_DIR, "..", "latex.mplstyle"))  # Computer Modern fonts

if __name__ == "__main__":
    ex3_csv = os.path.join(FIG_DIR, "..", "Ex3", "ex3_results.csv")
    csv_path = os.path.join(FIG_DIR, "ex5_results.csv")

    # ---------- extract cost from Ex3's results and save ----------
    hist = np.genfromtxt(ex3_csv, delimiter=",", names=True)
    rows = []
    for N in np.unique(hist["N"]):
        d = hist[hist["N"] == N]
        rows.append([int(N), int(d["n"][0]), int(d["k"].max()), d["cpu_time_s"][0]])

    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "n", "iterations", "cpu_time_s"])
        w.writerows(rows)

    # ---------- read and plot ----------
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    n_arr = data["n"]
    iters = data["iterations"]
    cpu = data["cpu_time_s"]

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    # --- Iterations: reference O(n) ---
    ref1 = iters[-1] * (n_arr / n_arr[-1])
    ax[0].loglog(n_arr, iters, "o-", label="measured")
    ax[0].loglog(n_arr, ref1, "k:", linewidth=1.2, label=r"$\mathcal{O}(n)$")
    ax[0].set_xlabel("n")
    ax[0].set_ylabel("iterations")
    ax[0].set_title("Iterations to reach tolerance")

    # --- CPU time: reference O(n^2) ---
    ref2 = cpu[-1] * (n_arr / n_arr[-1]) ** (2)
    ax[1].loglog(n_arr, cpu, "o-", label="measured")
    ax[1].loglog(n_arr, ref2, "k:", linewidth=1.2, label=r"$\mathcal{O}(n^2)$")
    ax[1].set_xlabel("n")
    ax[1].set_ylabel("CPU time [s]")
    ax[1].set_title("CPU time")

    for a in ax:
        a.grid(True, which="both", alpha=0.4)
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "q5_cost.pdf"), bbox_inches="tight")
    plt.close(fig)
    # --- Time per iteration and unknown, T/(K n): constant if one iteration costs O(n) (Q4) ---
    t_per = 1e9 * cpu / (iters * n_arr)                       # [ns]
    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    ax.semilogx(n_arr, t_per, "s-", color="C1", label="SSOR")
    ax.axhline(t_per[2:].mean(), color="k", ls="--", lw=1, label=r"constant: $\mathcal{O}(n)$ per iteration")
    ax.set_ylim(0, 1.1 * t_per.max())
    ax.set_xlabel(r"$n$", fontsize=16)
    ax.set_ylabel(r"$T/(Kn)$ [ns]", fontsize=14)
    ax.tick_params(labelsize=13)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=11)
    fig.savefig(os.path.join(FIG_DIR, "q5_time_per_iteration.pdf"))
    plt.close(fig)
