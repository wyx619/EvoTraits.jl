# Multivariate models

[中文](multivariate_zh.md) · [Index](README.md) · [SIMMAP](simmap.md)

Multivariate trait matrices have one row per tree tip and one column per trait. Available fits include `fit_mvbm1`, `fit_mvbmm`, `fit_mveb`, `fit_mvou1`, `fit_mvoum`, `fit_mvoumv`, `fit_mvouma`, `fit_mvoumva`, and `fit_mvoubm`.

```julia
# tree and sim must come from the same SIMMAP
X = align_traits_to_tree(tree, traits;
    taxon_col = :taxon, trait_cols = [:lnH, :lnVD])
fit = fit_mvoumva(tree, X, sim;
    trait_names = ["lnH", "lnVD"], A_decomp = :diagonal)
fit.loglik, fit.aic, fit.converged
```

OUM models use mapped regimes. OUMV allows regime-specific diffusion; OUMA allows regime-specific attraction; OUMVA allows both. OU1/OUM root choices are described in [Continuous models](continuous.md); multivariate OUMV/OUMA/OUMVA support regime mean and fixed root covariance.

`fit_mvoubm` models OU responses whose optima depend on BM predictors; `kY` specifies how many leading columns are responses. For candidate comparisons see [Workflows](workflows.md).

## Input dimensions and partial observations

Use an `ntips × p` matrix with traits in columns. The same ordered columns must be used in the trait names, parameter matrices and downstream ASR. Partial observations are represented by `NaN`; every retained tip and every trait column must contain at least one observation. Infinite values are invalid.

```julia
X = align_traits_to_tree(tree, traits;
    taxon_col = :taxon, trait_cols = [:lnH, :lnVD])
@assert size(X, 1) == tree.ntips
@assert size(X, 2) == 2
```

The multivariate DataFrame fit wrappers select numeric columns after the first, taxon column. For precise column control, perform explicit alignment and pass a matrix.

## A, Σ and θ

The OU mean follows `dY = A * (theta_r - Y) dt + noise`. `A` describes attraction and cross-trait mean coupling; `Sigma` is the diffusion covariance rate.

```math
d\mathbf{Y} = A\,(\boldsymbol{\theta}_r - \mathbf{Y})\,dt + \Sigma^{1/2}\,d\mathbf{W}
```

| Model | A | Σ | θ |
| --- | --- | --- | --- |
| mvOU1 | Shared | Shared | One vector |
| mvOUM | Shared | Shared | Regime-specific |
| mvOUMV | Shared | Regime-specific | Regime-specific |
| mvOUMA | Regime-specific | Shared | Regime-specific |
| mvOUMVA | Regime-specific | Regime-specific | Regime-specific |

In OU results, `A` and `Sigma` are three-dimensional block arrays. Shared parameters have one block; regime-specific parameters have a block per regime. `theta` has **regimes in rows and traits in columns**. BM results use lowercase `sigma`.

```julia
fit.A[:, :, 1]
fit.Sigma[:, :, 1]
fit.theta
fit.trait_names
fit.regime_names
```

## Attraction-matrix parameterization

| `A_decomp` | Interpretation |
| --- | --- |
| `:cholesky` | Symmetric positive-definite attraction (default) |
| `:diagonal` | Positive diagonal attraction rates |
| `:upper` / `:lower` | Upper or lower triangular attraction, with a positive diagonal |
| `:schur` | Two-trait Schur parameterization allowing asymmetric attraction |
| `:decomposable_positive` | General decomposable attraction with positive real spectrum |

A diagonal `A` removes mean coupling. A triangular `A` allows directional coupling: entry `A[i,j]` controls how trait `j` contributes to the drift of trait `i`. With two traits, `:upper` permits trait 2 to influence trait 1; `:lower` permits the reverse. Each triangular matrix has `p*(p+1)/2` free parameters and does not constrain `Sigma`. Changing units changes matrix entries; report the trait scale when interpreting them.

### Schur fits on a SIMMAP

For two traits, `:schur` allows the two off-diagonal entries of `A` to differ, with eigenvalues that have positive real parts. Compare it with the default on the same data, tree, SIMMAP, and root settings:

```julia
symmetric = fit_mvoum(tree, X, sim)
schur = fit_mvoum(tree, X, sim; A_decomp = :schur)
aic_table(:symmetric => symmetric, :schur => schur)
```

`mvOUM`, `mvOUMV`, `mvOUMA`, and `mvOUMVA` automatically reuse transitions for identical segment lengths when `A_decomp = :schur` and the relevant `A` is unchanged. If `A` varies by regime, transitions are cached separately for each regime. Changing only `Sigma` reuses the transitions and mean design but still requires recomputing the diffusion covariance. The cache does not change the candidate pool, optimization budgets, or convergence criteria.

## Optimization budgets

Multivariate OU fits use `rough` and `polish` instead of `max_iterations` and `polish_iterations`. In two-stage mode, these limit SBPLX objective evaluations and L-BFGS refinement iterations, respectively, per selected start.

| Model | Default `rough` | Default `polish` |
| --- | --- | --- |
| mvOU1 | 400 | 100 |
| mvOUM | 300 | 100 |
| mvOUMV / mvOUMA | 500 | 100 |
| mvOUMVA | 700 | 100 |
| mvOUBM | 300 | 300 |

With a single-stage optimizer (the mvOU1 default is `:L_BFGS`), `rough` supplies that optimizer's budget and `polish` is unused. For ordinary OU fits, `n_starts` adds random starts in two-stage mode, and `random_seed` makes them reproducible. BM, EB, and time-shift fits still use `max_iterations`.

```julia
fit = fit_mvoumva(tree, X, sim; A_decomp=:upper, rough=2000, polish=500)
```

OU1/OUM allow the root combinations in the [univariate guide](continuous.md). OUMV/OUMA/OUMVA expose `:regime + :fixed`. Root choices, parameterization and trait scales must be held constant in a controlled comparison.

In these OU models, zero-length branches identify the same latent trait vector without adding process noise. Complementary observations of different traits are allowed. Repeated observations of the same trait in a connected group of zero-length branches, or an observation connected to a fixed root by zero-length branches, give a singular joint density and raise `ArgumentError`.

## OU responses with BM predictors: mvOUBM

`fit_mvoubm` separates the leading `kY` columns into OU responses Y; the remaining columns are BM predictors X. Response optima depend on predictors through `B`, with regime-specific intercepts. The predictor order is therefore part of the model definition.

```julia
# First column: response; second column: BM predictor.
coupled = fit_mvoubm(tree, X, sim;
    kY = 1, A_decomp = :diagonal, rough = 300, polish = 300,
    trait_names = ["response", "predictor"])
coupled.B
coupled.vX0
coupled.theta
```

This function has its own root treatment and parameterization; it does not inherit the ordinary OU `root_mean_mode` / `root_cov_mode` controls. Its attraction options include `:decomposable_real` and `:upper` / `:lower`; the older `:upper_triangular` / `:lower_triangular` names are also accepted.

See [the executable multivariate example](examples/04_multivariate.jl) and [fitting diagnostics](fitting.md).
