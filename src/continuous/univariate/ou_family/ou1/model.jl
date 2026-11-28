"""
    ou1_LL(tree, trait, alpha, sigma2, theta; nuisance=nothing)

Evaluate the single-optimum Ornstein-Uhlenbeck (`OU1`) log-likelihood under the
unified OU engine. `alpha`, `sigma2`, and `theta` are treated as fixed inputs,
and the returned result records the current OU root-mode metadata. Supply a
fixed `nuisance` standard deviation to evaluate a model with tip error.

`root_mean_mode=:regime` (default) and
`:stationary` correspond to mvMORPH's `root=FALSE` and
`"stationary"`. For OU1 the normalized design is identical to the default.
`root_cov_mode=:fixed` (default) or `:random` selects zero or stationary
root process variance.
"""
function ou1_LL(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    alpha::Real,
    sigma2::Real,
    theta::Real,
    ;
    root_mean_mode::Symbol = :regime,
    root_cov_mode::Symbol = :fixed,
    theta0::Union{Nothing,Real} = nothing,
    trait_name = nothing,
    nuisance::Union{Nothing,Real} = nothing,
)
    spec = _ou_public_spec(:OU1; root_mean_mode, root_cov_mode)
    _validate_ou_theta0(root_mean_mode, theta0)
    bundle = OUParameterBundle(theta = [Float64(theta)], alpha = [Float64(alpha)], sigma2 = [Float64(sigma2)], theta0 = theta0)
    tip_variance = _univariate_fixed_tip_variance(nuisance)
    prof = _ou_LL(tree, trait, spec, bundle; tip_variance)
    nparams = _ou_nparams(spec, 1) + (nuisance !== nothing)
    return ContinuousFitResult(
        model = :OU1,
        success = prof.success,
        loglik = prof.loglik,
        aic = prof.success ? compute_aic(prof.loglik, nparams) : Inf,
        nparams = nparams,
        trait_name = _continuous_checked_trait_name(trait_name),
        root_treatment = spec.root_cov_mode,
        root_mean_mode = spec.root_mean_mode,
        root_cov_mode = spec.root_cov_mode,
        sigma2 = bundle.sigma2[1],
        alpha = bundle.alpha[1],
        theta = bundle.theta[1],
        root_state = prof.root_state,
        theta0 = bundle.theta0,
        nuisance = nuisance,
    )
end

"""
    fit_ou1(tree, trait; error=:NA, kwargs...)

Fit the single-trait `OU1` model by maximum likelihood using the unified OU
engine. Keyword arguments provide optimizer controls and optional trait naming.
Root options match [`ou1_LL`](@ref). The root mean is the optimum;
the model has three parameters: `alpha`, `sigma2`, and `theta`. With
`error=:nuisance`, one common tip observation error is also estimated.

For each start, `rough` limits coarse-search evaluations (default: 300) and
`polish` limits refinement iterations (default: 60).
`n_starts` adds random starts to the built-in candidates (default: zero).
Set `random_seed` to reproduce the random starts.

`upper_bound` optionally sets a shared upper limit for all `alpha` and
`sigma2` values. The default `nothing` retains the built-in OU1 caps.
With a supplied limit or `error=:nuisance`, `polish` counts evaluations of
the bounded optimizer.
"""
function fit_ou1(
    tree::CompactTree,
    trait::AbstractVector{<:Real};
    rough::Integer = 300,
    polish::Integer = 60,
    rel_tol::Float64 = 1e-5,
    n_starts::Integer = 0,
    random_seed = nothing,
    upper_bound::Union{Nothing,Real} = nothing,
    root_mean_mode::Symbol = :regime,
    root_cov_mode::Symbol = :fixed,
    trait_name = nothing,
    error = :NA,
)
    spec = _ou_public_spec(:OU1; root_mean_mode, root_cov_mode)
    fit = _ou_fit(
        tree,
        trait,
        spec;
        rough = rough,
        polish = polish,
        rel_tol = rel_tol,
        n_starts = n_starts,
        random_seed = random_seed,
        upper_bound = upper_bound,
        error = error,
    )
    theta = fit.bundle.theta[1]
    nparams = _ou_nparams(spec, 1) + (fit.nuisance !== nothing)
    return ContinuousFitResult(
        model = :OU1,
        success = fit.profile.success,
        loglik = fit.profile.loglik,
        aic = fit.profile.success ? compute_aic(fit.profile.loglik, nparams) : Inf,
        nparams = nparams,
        trait_name = _continuous_checked_trait_name(trait_name),
        root_treatment = spec.root_cov_mode,
        root_mean_mode = spec.root_mean_mode,
        root_cov_mode = spec.root_cov_mode,
        sigma2 = fit.bundle.sigma2[1],
        alpha = fit.bundle.alpha[1],
        theta = theta,
        root_state = fit.profile.root_state,
        converged = _continuous_result_converged(fit.result),
        iterations = _continuous_result_iterations(fit.result),
        f_calls = _continuous_result_f_calls(fit.result),
        theta0 = fit.bundle.theta0,
        mean_diagnostics = hasproperty(fit.profile, :mean_diagnostics) ? fit.profile.mean_diagnostics : nothing,
        nuisance = fit.nuisance,
    )
end

function fit_ou1(
    tree::CompactTree,
    data::AbstractDataFrame;
    trait_col = nothing,
    kwargs...,
)
    trait, trait_name = _continuous_align_dataframe_trait(tree, data; trait_col = trait_col)
    return fit_ou1(tree, trait; trait_name = trait_name, kwargs...)
end

function ou1_LL(
    tree::CompactTree,
    data::AbstractDataFrame,
    alpha::Real,
    sigma2::Real,
    theta::Real;
    trait_col = nothing,
    kwargs...,
)
    trait, trait_name = _continuous_align_dataframe_trait(tree, data; trait_col = trait_col)
    return ou1_LL(tree, trait, alpha, sigma2, theta; trait_name = trait_name, kwargs...)
end

