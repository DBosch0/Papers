"""Paired errors for Paper II, panel (c). Run with OPENBLAS_NUM_THREADS=1."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from orbitscale import run


def estimate(case):
    n, beta = case
    def gap(grid):
        skew, sym = run(n, beta, 0.5, 3, grid, 300, seed=n+1, samples=True)
        return (skew+sym)/n
    base = gap(2048)
    def summary(x):
        return f"{x.mean():.9g} +/- {x.std(ddof=1)/np.sqrt(x.size):.6g}"
    line = f"n={n} beta={beta} gap={summary(base)}"
    if n == 6400:
        fine = gap(3072)
        line += f" fine={summary(fine)} paired_change={summary(fine-base)}"
    return line


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(estimate, [(n,b) for n in (100,400,1600,6400) for b in (1,4)]):
            print(result, flush=True)
