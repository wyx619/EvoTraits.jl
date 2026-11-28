# Environment and time-shift models

[中文](environment_shifts_zh.md) · [Index](README.md) · [Workflows](workflows.md)

## Environmental rates

`fit_t_env` is a univariate model in which the diffusion rate varies with an environmental curve. `EnvExp` and `EnvLin` are the two rate models.

```julia
environment = EnvCurve([0.0, 10.0], [15.0, 20.0])
fit = fit_t_env(tree, y, environment; model=:EnvExp,
    quadrature_order=16, max_iterations=2000)
```

Use `smooth_env(history.age, history.value; df=10, scale=true)` for an explicit smoothed curve. The history must cover the tree time range. Inspect quadrature order and breakpoints for sharp pulses. Compare with BM1 and EB using `fit_compare`; environmental models have no ASR interface.

If `E(t)` is the supplied environmental value, EnvExp uses rate `sigma2 * exp(beta * E(t))`; EnvLin uses `sigma2 * (1 - E(t)) + beta * E(t)`, subject to positive rates. Thus EnvLin `beta` is the rate at environment 1, not the additive slope. Scaling the environment changes the interpretation of both parameters. In the EnvExp case `beta=0` reduces to BM; in EnvLin `beta=sigma2` does so.

Known tip standard errors can be passed to `fit_t_env`; `error=missing` estimates a common nuisance standard deviation.

## Environmental effects by regime

Pass a tree together with one stochastic map as the first argument. The underlying tree must be the one used for the map, and a trait vector must follow its tip order.

```julia
mapped = (tree = tree, simmap = sample)  # One SimmapSample already in memory
# Or pass the complete result of read_simmap("001.simmap") for a single saved map.
fit = fit_t_env(mapped, y, environment; model=:EnvExp)
collect(zip(fit.regime_names, fit.sigma2, fit.beta_regimes))
```

There is no file round trip for an in-memory map. For both `:EnvExp` and `:EnvLin`, the mapped method estimates one baseline and one coefficient per regime, using the same global environmental history. Branches are split at regime transitions, then the segment variances are added. For EnvExp a one-unit increase in the environment multiplies regime `r`'s rate by `exp(beta_regimes[r])`. For EnvLin the slope is `beta_regimes[r] - sigma2[r]`, and rates must stay positive over the environmental range occupied by that regime.

`fit.environment_ranges` gives the environmental range for each regime (sampled at integration nodes for callable histories). A mapped fit rejects regimes without positive-length segments or with a constant environment. A narrow range can still make the individual coefficients difficult to estimate. The model profiles one common root mean, so a map with `k` regimes has `2k + 1` parameters, plus one if estimating nuisance.

`t_env_LL(mapped, y, environment, fit.sigma2, fit.beta_regimes; model=:EnvExp)` evaluates fixed parameters in map order. All coefficients equal to zero for EnvExp, or equal to the corresponding baselines for EnvLin, recover BMM's branch variances and likelihood (without an observation-error term).

Use `:EnvExpM` and `:EnvLinM` to select mapped candidates in `fit_compare`; the unsuffixed candidates still fit one shared pair of environmental parameters for the entire tree:

```julia
candidates = [
    :BMM,
    ContinuousModelCandidate(name=:global_env, model=:EnvExp, kwargs=(; environment)),
    ContinuousModelCandidate(name=:mapped_env, model=:EnvExpM, kwargs=(; environment)),
]
comparison = fit_compare(mapped, y, candidates)
```

Compare fits on the same observations with the same observation-error assumptions. The result is conditional on the supplied map.

## Time shifts

`fit_shift` and `fit_mvshift` test a specified boundary between early and late processes. Models include SR and combinations of BM, OU and EB.

```julia
shift = fit_mvshift(tree, X; model=:OUBMi, age=20.0)
shift.loglik, shift.aic, shift.converged
```

The boundary is a hypothesis supplied by the analyst; the function does not search for it. Time units must match tree branch lengths. Shift models currently do not provide ASR.

## Preparing an environmental history

Environmental time is **age before present**, not elapsed time from the root. For a 100 Ma tree the curve must cover the whole interval 0–100 Ma. No extrapolation is supplied to fill missing ancient history.

```julia
ages = collect(0.0:1.0:100.0)
temperature = 18 .+ 3 .* sin.(ages ./ 12)
linear = EnvCurve(ages, temperature)  # Piecewise linear
smooth = smooth_env(ages, temperature; df = 10, scale = false)
smooth(25.0)
```

`EnvCurve` requires at least two distinct finite nonnegative ages and finite values; it sorts the ages. `smooth_env` requires at least six unique ages, positive finite weights, and `2 < df < number_of_unique_ages`. The effective degrees of freedom control flexibility, not the number of input observations or interpolation points. Both interfaces default to `scale=false`. With `scale=true`, the environmental range is rescaled to [0,1]; constant histories cannot be scaled this way.

Pick smoothing independently of the outcome when possible and examine sensitivity.

## Rate coefficients and positivity

```math
\begin{aligned}
\mathrm{EnvExp}:\quad v(t) &= \sigma^2 e^{\beta E(t)} \\
\mathrm{EnvLin}:\quad v(t) &= \sigma^2 \big(1 - E(t)\big) + \beta E(t)
\end{aligned}
```

In EnvExp, a positive β increases diffusion with E and a negative β decreases it. In EnvLin, σ² and β are the rates at E=0 and E=1. If E is raw temperature, those are 0°C and 1°C; scaling to [0,1] changes that interpretation to environmental endpoints. EnvLin must remain positive over the used environmental history.

These models explain changes in **diffusion rate**. To model the derivative of temperature, supply it as E.

## Numerical integration and observation errors

`quadrature_order=16` is the default. Compare 8, 16, 32 and 64 points for sharp pulses or strong exponential effects, and use `quadrature_breakpoints` to mark relevant ages. Assess both branch variances and fixed-parameter logLik before attributing fit differences to biology.

`error=nothing` disables the common observation-error term. `error=missing` or `NaN` estimates a common nuisance standard deviation. Known standard errors may be supplied as a vector, taxon dictionary or an appropriate DataFrame column; these are standard deviations, not variances. Supplying known errors also enables estimation of the nuisance term. Terminal variances include known SE² plus nuisance². Read `fit.nuisance` and `fit.nuisance_variance` on their respective scales.

Retain `environment`, `edge_variances`, `quadrature_order`, `quadrature_breakpoints`, parameters and convergence diagnostics with results. See [the executable environmental example](examples/05_environment_shifts.jl).

## Shift models in detail

| Family | Early process → late process |
| --- | --- |
| SR | Brownian rate change |
| OUBM / BMOU | OU → BM / BM → OU |
| EBOU / OUEB | EB → OU / OU → EB |
| EBBM / BMEB | EB → BM / BM → EB |

Except SR, each family also has an `i` version (for example `:OUBMi`) allowing separate diffusion covariance parameters for the two periods. Supply exactly one boundary representation: `age`, a compatible two-period `mapped_edge`, or precomputed input from `shift_precalc`. A supplied age must lie strictly between zero and tree height. Reusing precomputation after changing the tree is invalid.

```julia
height = maximum(tree.dist_from_root)
pre = shift_precalc(tree; age = height / 2, ntraits = size(X, 2))
shift = fit_mvshift(tree, X; model = :OUBMi, precalc = pre,
    A_decomp = :diagonal, Sigma_decomp = :diagonal,
    max_iterations = 1000)
```

`fit_shift` accepts a vector and returns the same matrix-based result family with one trait. `Sigma_decomp=:cholesky` gives full positive-definite diffusion; `:diagonal` gives diagonal diffusion; `:equaldiagonal` gives equal diagonal variances with zero off-diagonal entries; `:equal` gives equal diagonal variances while permitting correlation.

`scale_height=false` preserves original time units. With `scale_height=true`, the fit uses a normalized height; examine `source_height`, `height`, `time_scale` and `age` before interpreting rates. Do not treat normalized-time parameters as original-time rates without conversion.

EB `beta_bounds` default to (-2,2). Inputs outside the allowed mapping can map to zero effect; inspect `input_beta`, `beta` and diagnostics.

`diagnose_shift(tree, traits, fit)` computes numerical curvature diagnostics without refitting. It can be expensive because finite-difference Hessians require many likelihood calls. Shift models here assume ultrametric trees, do not accept observation-error modeling, and have no ASR interface.
