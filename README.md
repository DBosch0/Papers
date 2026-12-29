# Gaussian comparison papers

How does a large random matrix shape the path of a training algorithm or the value of a non-convex optimisation problem? These five papers study both questions through Gaussian comparison. Each directory contains the paper, the scripts used in its numerical experiments, the saved results and the data behind the figures.

The [Lean 4 formalisation](https://github.com/DBosch0/Gaussian-Comparison-Formalization) is maintained separately. Each **Lean claim map** below links statements in the paper to their Lean declarations and records the hypotheses. The numerical experiments are separate from the formal proofs.

## I. A Frozen Gaussian Comparison for High-Dimensional Training Dynamics

Gradient descent uses the same data at every step. We compare the whole trajectory at once to account for the dependence between steps. For Gaussian designs, this gives dynamical mean-field predictions with convergence rates. The experiments compare predicted trajectories with finite-dimensional runs and examine long-time behaviour.

[PDF](paper1/paper1_dynamics.pdf) · [arXiv](https://arxiv.org/abs/2612.20275) · [Scripts](paper1/python/) · [Results](paper1/results/) · [Lean claim map](https://github.com/DBosch0/Gaussian-Comparison-Formalization/blob/master/docs/paper1.md)

## II. A Matrix Gordon Inequality for Non-Convex Min–Max Problems via Nested Gibbs Measures

What survives of Gordon’s comparison when both optimisation variables are matrices and the feasible sets need not be convex? We use nested Gibbs measures to prove an asymptotic inequality on sets with fixed Gram matrices. A counterexample shows why the corresponding finite-dimensional statement fails for two or more columns.

[PDF](paper2/paper2_static.pdf) · [arXiv](https://arxiv.org/abs/2612.20278) · [Scripts](paper2/python/) · [Results](paper2/results/) · [Lean claim map](https://github.com/DBosch0/Gaussian-Comparison-Formalization/blob/master/docs/paper2.md)

## III. The limit of non-convex Gaussian min–max problems: first moments, the spectrum, and condensation

When Gordon’s lower bound falls short, we count how many candidate points achieve a low value. We give conditions under which first and second moments yield matching bounds. For spherical codes, conditioning on the singular values of the Gaussian matrix explains how the spectrum controls the limit.

[PDF](paper3/paper3.pdf) · [Scripts](paper3/python/) · [Results](paper3/results/) · [Lean claim map](https://github.com/DBosch0/Gaussian-Comparison-Formalization/blob/master/docs/paper3.md)

## IV. Positional and Semantic Learning in Dot-Product Attention: Gaussian Comparison Bounds for the Empirical Risk

Does an attention layer learn token position or content? We derive bounds on the training loss for a Gaussian model with tied query and key weights. The experiments compare the positional and semantic solutions with finite-dimensional training runs. The numerical crossing of the two branches leaves open whether there is a unique transition.

[PDF](paper4/paper4.pdf) · [Scripts](paper4/python/) · [Results](paper4/results/) · [Lean claim map](https://github.com/DBosch0/Gaussian-Comparison-Formalization/blob/master/docs/paper4.md)

## V. Upper Bounds for Non-Convex Gaussian Min–Max Problems: Shared Cascades, Cavity, and the Hypercube

Many well-separated points can be nearly optimal. We study the upper bound proposed in Paper III using a cascade whose branches share the same Gaussian matrix. We prove matching bounds in several settings and evaluate a message-passing bound on the hypercube. A matching low-temperature bound for general non-product sets remains open.

[PDF](paper5/paper5.pdf) · [Scripts](paper5/python/) · [Results](paper5/results/) · [Lean claim map](https://github.com/DBosch0/Gaussian-Comparison-Formalization/blob/master/docs/paper5.md)

## Reproduce a figure

Use Python 3 with NumPy and SciPy. Some experiments also require JAX or a C compiler. Run scripts from the paper’s `python/` directory unless the script states otherwise. The `code` link supports the commands in the manuscripts. Keep the papers together because Paper V uses Paper III’s bounds and solver.

For example, rebuild the two crossing panels from the saved Paper II logs.

```sh
cd paper2/python
python3 crossing_table.py
```

Figure data live in each paper’s `paperN_data/` directory. To preview longer experiments from the repository root, run `bash rerun_papers1_5.sh --dry-run core`. Without `--dry-run`, the driver writes to a fresh directory under `build/`.

## Local manuscript builds

The public repository excludes TeX sources, bibliographies and generated TeX tables. With those files present locally, run `python3 make_arxiv.py` from a paper directory. The script uses pdfLaTeX and BibTeX. It writes a flat tar archive and a check PDF to `publish/` and saves compilation logs in `logs/`.
