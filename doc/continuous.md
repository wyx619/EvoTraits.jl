# Univariate continuous models

[中文](continuous_zh.md) · [Index](README.md) · [Workflows](workflows.md)

| Model | Fit | Hypothesis |
| --- | --- | --- |
| BM1 | `fit_bm1` | One Brownian diffusion rate |
| BMM | `fit_bmm` | Regime-specific diffusion rates |
| OU1 | `fit_ou1` | One OU optimum |
| OUM | `fit_oum` | Regime-specific optima |
| OUMV / OUMA / OUMVA | `fit_oumv` / `fit_ouma` / `fit_oumva` | Variation in diffusion / attraction / both |
| EB / EBM | `fit_eb` / `fit_ebm` | Time-varying rates / regime-specific EB |

Use a tree-aligned vector; regime models require mapped branch information. Fixed-parameter likelihoods use names such as `ou1_LL` and `oum_LL`.

```julia
fit = fit_ou1(tree, y; rough = 1000, polish = 60)
fit.loglik, fit.aic, fit.converged
asr = estim_node(tree, y, fit)
```

For OU1/OUM, root mean `:regime` and covariance `:fixed` are defaults; `:stationary` mean and `:random` covariance are also supported. Public OUMV/OUMA/OUMVA use `:regime + :fixed`. Root assumptions affect likelihood and reconstruction; inspect `mean_diagnostics` for regime-optimum identifiability. See [Reconstruction](reconstruction.md) and [API conventions](api.md).

## What changes among OU models?

The univariate OU process is written as:

```math
dY = \alpha_r (\theta_r - Y)\,dt + \sqrt{\sigma_r^2}\,dW
```

The active regime `r` comes from the mapped branch segment.

| Model | Attraction α | Diffusion σ² | Optimum θ |
| --- | --- | --- | --- |
| OU1 | Shared | Shared | One |
| OUM | Shared | Shared | Per regime |
| OUMV | Shared | Per regime | Per regime |
| OUMA | Per regime | Shared | Per regime |
| OUMVA | Per regime | Per regime | Per regime |

`sigma2` is a diffusion variance rate, not its square root. `alpha` has inverse-time units; its half-life is `log(2)/alpha`. `theta` has the trait's units and may be negative for log-transformed data.

## Fit a mapped model

```julia
oum = fit_oum(tree, y, sim;
    rough = 1000, polish = 100, rel_tol = 1e-6,
    root_mean_mode = :regime, root_cov_mode = :fixed)
oumva = fit_oumva(tree, y, sim;
    rough = 2000, polish = 500, upper_bound = 10.0, rel_tol = 1e-6)
oumva.theta_regimes
oumva.alpha_regimes
oumva.sigma2
oumva.regime_names
```

The inputs `tree`, `y` and `sim` must be aligned as described in [SIMMAP](simmap.md). In all five univariate OU fits, `n_starts` adds random starts to the built-in structured candidates. The default `n_starts=0` uses only the built-in candidates. Set `random_seed` for reproducible random starts.

`rough` limits coarse-search function evaluations per start, while `polish` limits L-BFGS refinement iterations per start by default. Defaults are `300/60` for OU1, `500/100` for OUM, `600/100` for OUMV and OUMA, and `800/100` for OUMVA.

In all five fits, a finite `upper_bound` above the model's lower limit caps both `alpha` and `sigma2` in every regime. It does not constrain `theta`, observation error, or fixed-parameter likelihood evaluations. When `upper_bound` is supplied or `error=:nuisance` is enabled, `polish` counts bounded L-BFGS objective evaluations, excluding finite-difference probes. The default `nothing` preserves OU1's built-in caps (`exp(5)` and `exp(7)`) and leaves mapped OU models without a fixed upper limit.

## Root mean and covariance are different choices

| Model | Root mean modes | Root covariance modes |
| --- | --- | --- |
| OU1 / OUM | `:regime`, `:stationary` | `:fixed`, `:random` |
| OUMV / OUMA / OUMVA | `:regime` | `:fixed` |

`:regime` starts the mean at the root regime optimum. `:stationary` uses normalized regime design weights. `:fixed` uses no root process variance, whereas `:random` adds the stationary root variance. No independently estimated `theta0` mode is exposed; removed legacy names such as `:free_theta0` should not be used.

Use the same settings for fixed-parameter likelihood evaluation, fitting and ASR. Different root assumptions can change both logLik and reconstructed ancestral values.

## Tip observation error

BM1, BMM, EB, EBM and all five univariate OU models default to `error=:NA` (no observation error). Use `error=:nuisance` to estimate one common standard deviation for independent tip errors. Only the diagonal of the observed trait covariance receives the extra variance; it does not change the evolutionary process or vary by regime.

```julia
fit = fit_bm1(tree, y; error=:nuisance)
fit.nuisance, fit.nuisance_variance
replayed = bm1_LL(tree, y, fit.sigma2; nuisance=fit.nuisance)
asr = estim_node(tree, y, fit)
```

`fit.nuisance` is in trait units and is `nothing` when disabled. The variance is `fit.nuisance_variance` (zero when disabled). The error model adds one parameter to AIC, even when the estimate is zero. The corresponding `*_LL` methods accept a fixed `nuisance` standard deviation. Reconstruction conditions on the noisy observations and estimates latent tip values.

Pass `error=:nuisance` in candidate `kwargs` for [model comparison](workflows.md). To assess an environmental effect against a BM baseline, use matching error assumptions; [`fit_t_env`](environment_shifts.md) still uses `error=missing` to estimate a common nuisance term. Observation error can be hard to distinguish from evolutionary change on short terminal branches.

## Reading the results

| Field | Interpretation |
| --- | --- |
| `loglik`, `aic`, `nparams` | Likelihood, AIC and fitted parameter count |
| `success`, `converged` | Result validity and optimizer convergence; inspect both |
| `iterations`, `f_calls` | Optimizer accounting, not interchangeable time measures |
| `theta_regimes` | Regime optima in multi-regime results |
| `alpha`, `alpha_regimes` | Shared or regime-specific attraction |
| `sigma2` | Shared/rate vector as appropriate to the result type |
| `mean_diagnostics` | Rank and conditioning of the mean design |
| `root_mean_mode`, `root_cov_mode` | Actual root assumptions used |

For single-regime results, the optimum is `theta`. `mean_diagnostics` reports `rank`, `ncoefficients`, `singular_values`, `identifiable` and `condition_number`.

Long branches with large `alpha * length` lose memory of ancestral states, so similar reconstructed values are expected. Check them against optima, branch lengths and identifiability diagnostics.

## BM and EB hypotheses

BM1 has one diffusion rate; BMM assigns rates to regimes. EB models diffusion changing exponentially with elapsed time from the root. A negative EB time coefficient means decreasing diffusion through evolutionary time. EBM adds regime structure to an early-burst process.

Compare these models on identical observations. Transforming height to ln(height) changes the response scale and likelihood; do not compare raw-height AIC against log-height AIC as if only the model changed. See [workflows](workflows.md), [fitting diagnostics](fitting.md), and the [mapped OU example](examples/03_continuous.jl).
