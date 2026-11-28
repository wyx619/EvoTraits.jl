function _bm_pruning_profile_from_edge_variances(tree::CompactTree, trait::AbstractVector{<:Real},
    edge_variances::AbstractVector{<:Real}; tip_variance::Float64 = 0.0)
    _validate_binary_tree(tree)
    y = _validate_univariate_trait_allow_missing(tree, trait)
    length(edge_variances) == tree.nedges || throw(ArgumentError("Expected $(tree.nedges) edge variances, got $(length(edge_variances))"))
    isfinite(tip_variance) && tip_variance >= 0 || return (success = false, loglik = -Inf, root_state = NaN, root_var = NaN)
    any(v -> !isfinite(v) || v < 0.0, edge_variances) && return (success = false, loglik = -Inf, root_state = NaN, root_var = NaN)
    if any(isnan, y)
        prof = _linear_gaussian_loglik(
            tree,
            y,
            ones(Float64, tree.nedges),
            zeros(Float64, tree.nedges),
            Float64.(edge_variances);
            tip_variance,
        )
        return (success = prof.success, loglik = prof.loglik, root_state = prof.root_state, root_var = NaN)
    end
    edge_var = Float64.(edge_variances)

    means = zeros(Float64, tree.nnodes)
    spreads = zeros(Float64, tree.nnodes)
    loglik = 0.0

    for (i, node) in enumerate(tree.tip_ids)
        means[node] = y[i]
        spreads[node] = tip_variance
    end

    for node in tree.postorder_internal
        child1 = tree.children[node][1]
        child2 = tree.children[node][2]

        v1 = spreads[child1] + edge_var[tree.first_child_edge[node]]
        v2 = spreads[child2] + edge_var[tree.last_child_edge[node]]

        denom = v1 + v2
        denom > 0.0 || return (success = false, loglik = -Inf, root_state = NaN, root_var = NaN)

        contrast = means[child1] - means[child2]
        loglik += -0.5 * (log(2 * pi * denom) + (contrast * contrast) / denom)

        invsum = 1.0 / denom
        means[node] = (means[child1] * v2 + means[child2] * v1) * invsum
        spreads[node] = (v1 * v2) * invsum
    end

    root = tree.root
    root_var = spreads[root]
    root_var > 0.0 || return (success = false, loglik = -Inf, root_state = NaN, root_var = NaN)
    loglik += -0.5 * log(2 * pi * root_var)

    return (success = isfinite(loglik), loglik = loglik, root_state = means[root], root_var = root_var)
end

function _bm1_profile(tree::CompactTree, trait::AbstractVector{<:Real}, sigma2::Float64; tip_variance::Float64 = 0.0)
    sigma2 > 0.0 || return (success = false, loglik = -Inf, root_state = NaN, root_var = NaN)
    return _bm_pruning_profile_from_edge_variances(tree, trait, sigma2 .* tree.edge_length; tip_variance)
end

"""
    bm1_LL(tree, trait, sigma2; nuisance=nothing)

Evaluate the single-trait Brownian-motion (`BM1`) log-likelihood on a
tree. The returned `ContinuousFitResult` profiles the root state and reports
the corresponding AIC with two free parameters (`sigma2` and root), plus one
when a fixed nuisance standard deviation is supplied to replay a noisy fit.
"""
function bm1_LL(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    sigma2::Real;
    trait_name = nothing,
    nuisance::Union{Nothing,Real} = nothing,
)
    tip_variance = _univariate_fixed_tip_variance(nuisance)
    profile = _bm1_profile(tree, trait, Float64(sigma2); tip_variance)
    nparams = 2 + (nuisance !== nothing)
    return ContinuousFitResult(
        model = :BM1,
        success = profile.success,
        loglik = profile.loglik,
        aic = profile.success ? compute_aic(profile.loglik, nparams) : Inf,
        nparams = nparams,
        trait_name = _continuous_checked_trait_name(trait_name),
        sigma2 = Float64(sigma2),
        theta = profile.root_state,
        root_state = profile.root_state,
        nuisance = nuisance,
    )
end

"""
    fit_bm1(tree, trait; error=:NA, kwargs...)

Fit the single-trait Brownian-motion (`BM1`) model by maximum likelihood using
the pruning kernel. Keyword arguments control iteration limits, tolerance, and
optional trait naming.
Use `error=:nuisance` to estimate one independent observation-error variance
shared by all tips. The default `:NA` disables it.
"""
function fit_bm1(
    tree::CompactTree,
    trait::AbstractVector{<:Real};
    max_iterations::Integer = 500,
    rel_tol::Float64 = 1e-5,
    trait_name = nothing,
    error = :NA,
)
    tr = _validate_univariate_trait_allow_missing(tree, trait)
    _validate_binary_tree(tree)
    scale = _univariate_nuisance_scale(error, tr)

    observed = filter(!isnan, tr)
    var_guess = max(var(observed), 1e-8)
    init = [log(var_guess)]
    lower, upper = scale === nothing ? (nothing, nothing) : _univariate_nuisance_bounds(nothing, nothing, length(init))
    scale === nothing || push!(init, _UNIVARIATE_NUISANCE_START)

    objective = function (logsigma)
        sigma2 = exp(logsigma[1])
        prof = _bm1_profile(tree, tr, sigma2; tip_variance = _univariate_tip_variance(logsigma, scale))
        return prof.success ? -prof.loglik : Inf
    end

    result = _continuous_optimize_objective(
        objective,
        init;
        method = :L_BFGS,
        max_iterations = max_iterations,
        rel_tol = rel_tol,
        lower_bounds = lower,
        upper_bounds = upper,
    )

    fitted = _continuous_result_minimizer(result)
    fitted_sigma2 = exp(fitted[1])
    profile = _bm1_profile(tree, tr, fitted_sigma2; tip_variance = _univariate_tip_variance(fitted, scale))
    nparams = 2 + (scale !== nothing)

    return ContinuousFitResult(
        model = :BM1,
        success = profile.success,
        loglik = profile.loglik,
        aic = profile.success ? compute_aic(profile.loglik, nparams) : Inf,
        nparams = nparams,
        trait_name = _continuous_checked_trait_name(trait_name),
        sigma2 = fitted_sigma2,
        theta = profile.root_state,
        root_state = profile.root_state,
        converged = _continuous_result_converged(result),
        iterations = _continuous_result_iterations(result),
        f_calls = _continuous_result_f_calls(result),
        nuisance = _univariate_fitted_nuisance(fitted, scale),
    )
end

function fit_bm1(
    tree::CompactTree,
    data::AbstractDataFrame;
    trait_col = nothing,
    kwargs...,
)
    trait, trait_name = _continuous_align_dataframe_trait(tree, data; trait_col = trait_col)
    return fit_bm1(tree, trait; trait_name = trait_name, kwargs...)
end

function bm1_LL(
    tree::CompactTree,
    data::AbstractDataFrame,
    sigma2::Real;
    trait_col = nothing,
    kwargs...,
)
    trait, trait_name = _continuous_align_dataframe_trait(tree, data; trait_col = trait_col)
    return bm1_LL(tree, trait, sigma2; trait_name = trait_name, kwargs...)
end

