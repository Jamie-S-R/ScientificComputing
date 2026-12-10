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

    def loglog_with_ref(y, power, ylabel, ref_label, fname, color):
        """y versus n on log-log axes with a reference line n^power through the last point."""
        fig, ax = plt.subplots(figsize=(4.0, 2.7))
        ax.loglog(n_arr, y, "o-", color=color, label="SSOR")
        ax.loglog(n_arr, y[-1] * (n_arr / n_arr[-1]) ** power, "k--", lw=1, label=ref_label)
        ax.set_xlabel(r"$n$", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.tick_params(labelsize=13)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=12)
        fig.savefig(os.path.join(FIG_DIR, fname))
        plt.close(fig)

    # --- Iterations: reference O(n) ---
    loglog_with_ref(iters, 1, r"$K$", r"$\mathcal{O}(n)$", "q5_iterations.pdf", "C0")
    # --- CPU time: reference O(n^2) ---
    loglog_with_ref(cpu, 2, r"$T$ [s]", r"$\mathcal{O}(n^2)$", "q5_time.pdf", "C3")

    # --- Time per iteration and unknown, T/(K n): constant if one iteration costs O(n) (Q4) ---
    t_per = 1e9 * cpu / (iters * n_arr)                       # [ns]
    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    ax.semilogx(n_arr, t_per, "s-", color="C1", label="SSOR")
    ax.axhline(t_per[2:].mean(), color="k", ls="--", lw=1, label="constant")
    ax.set_ylim(0, 1.1 * t_per.max())
    ax.set_xlabel(r"$n$", fontsize=16)
    ax.set_ylabel(r"$T/(Kn)$ [ns]", fontsize=14)
    ax.tick_params(labelsize=13)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=12)
    fig.savefig(os.path.join(FIG_DIR, "q5_time_per_iteration.pdf"))
    plt.close(fig)
