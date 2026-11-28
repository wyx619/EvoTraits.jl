"""
    oumva_LL(tree, trait, edge_segments, alpha, sigma2, theta; kwargs...)

Evaluate the OUMVA likelihood with `root_cov_mode=:fixed`. The default
`root_mean_mode=:regime` uses the root regime optimum as the root
mean.
"""
function oumva_LL(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    edge_segments::Vector{Vector{SimmapSegment}},
    alpha_regimes::AbstractVector{<:Real},
    sigma2_regimes::AbstractVector{<:Real},
    theta_regimes::AbstractVector{<:Real},
    ;
    root_mean_mode::Symbol = :regime,
    root_cov_mode::Symbol = :fixed,
    theta0::Union{Nothing,Real} = nothing,
    trait_name = nothing,
    regime_names = nothing,
    nuisance::Union{Nothing,Real} = nothing,
)
    spec = _ou_public_spec(:OUMVA; root_mean_mode, root_cov_mode)
    _validate_ou_theta0(root_mean_mode, theta0)
    cache = _prepare_oum_edge_cache(tree, edge_segments)
    length(theta_regimes) == cache.nregimes || throw(ArgumentError("theta_regimes length must match regime count"))
    length(alpha_regimes) == cache.nregimes || throw(ArgumentError("alpha_regimes length must match regime count"))
    length(sigma2_regimes) == cache.nregimes || throw(ArgumentError("sigma2_regimes length must match regime count"))
    bundle = OUParameterBundle(
        theta = Float64.(theta_regimes),
        alpha = Float64.(alpha_regimes),
        sigma2 = Float64.(sigma2_regimes),
        theta0 = theta0,
    )
    tip_variance = _univariate_fixed_tip_variance(nuisance)
    prof = _ou_LL(tree, trait, spec, bundle; cache, tip_variance)
    return _ou_multiregime_result(spec, bundle, prof, cache.nregimes; trait_name, regime_names, nuisance)
end

"""
    fit_oumva(tree, trait, edge_segments; error=:NA, kwargs...)

Fit OUMVA, profiling the regime optima by GLS. Use
`root_mean_mode=:regime` with `root_cov_mode=:fixed`.
Inspect `mean_diagnostics` for identifiability separately from `converged`.

For each start, `rough` limits coarse-search evaluations (default: 800) and
`polish` limits refinement iterations (default: 100).
`n_starts` adds random starts to the built-in candidates (default: zero).
Set `random_seed` to reproduce the random starts.

`upper_bound` optionally sets a shared upper limit for all `alpha` and
`sigma2` values. The default `nothing` leaves them without a finite upper bound.
With a supplied limit or `error=:nuisance`, `polish` counts evaluations of
the bounded optimizer. `error=:nuisance` estimates one common tip
observation-error standard deviation, not one per regime.
"""
function fit_oumva(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    edge_segments::Vector{Vector{SimmapSegment}};
    rough::Integer = 800,
    polish::Integer = 100,
    rel_tol::Float64 = 1e-5,
    n_starts::Integer = 0,
    random_seed = nothing,
    upper_bound::Union{Nothing,Real} = nothing,
    root_mean_mode::Symbol = :regime,
    root_cov_mode::Symbol = :fixed,
    trait_name = nothing,
    regime_names = nothing,
    error = :NA,
)
    spec = _ou_public_spec(:OUMVA; root_mean_mode, root_cov_mode)
    cache = _prepare_oum_edge_cache(tree, edge_segments)
    fit = _ou_fit(
        tree,
        trait,
        spec;
        cache = cache,
        rough = rough,
        polish = polish,
        rel_tol = rel_tol,
        n_starts = n_starts,
        random_seed = random_seed,
        upper_bound = upper_bound,
        error = error,
    )
    return _ou_multiregime_result(spec, fit.bundle, fit.profile, fit.nregimes;
        result = fit.result, trait_name, regime_names, nuisance = fit.nuisance)
end

function fit_oumva(
    tree::CompactTree,
    data::AbstractDataFrame,
    simmap::SimmapSample;
    trait_col = nothing,
    kwargs...,
)
    return _fit_univariate_simmap(fit_oumva, tree, data, simmap; trait_col = trait_col, kwargs...)
end

function fit_oumva(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    simmap::SimmapSample;
    trait_name = nothing,
    kwargs...,
)
    return _fit_univariate_simmap(fit_oumva, tree, trait, simmap; trait_name = trait_name, kwargs...)
end

function oumva_LL(
    tree::CompactTree,
    data::AbstractDataFrame,
    simmap::SimmapSample,
    alpha_regimes::AbstractVector{<:Real},
    sigma2_regimes::AbstractVector{<:Real},
    theta_regimes::AbstractVector{<:Real};
    trait_col = nothing,
    kwargs...,
)
    return _LL_univariate_simmap(oumva_LL, tree, data, simmap, alpha_regimes, sigma2_regimes, theta_regimes; trait_col = trait_col, kwargs...)
end

function oumva_LL(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    simmap::SimmapSample,
    alpha_regimes::AbstractVector{<:Real},
    sigma2_regimes::AbstractVector{<:Real},
    theta_regimes::AbstractVector{<:Real};
    trait_name = nothing,
    kwargs...,
)
    return _LL_univariate_simmap(oumva_LL, tree, trait, simmap, alpha_regimes, sigma2_regimes, theta_regimes; trait_name = trait_name, kwargs...)
end
