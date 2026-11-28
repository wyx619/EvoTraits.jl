function _ou_fit(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    spec::OUSpec;
    cache = nothing,
    rough::Integer = 400,
    polish::Integer = spec.model === :OU1 ? 60 : 100,
    rel_tol::Float64 = 1e-6,
    n_starts::Integer = 0,
    random_seed = nothing,
    upper_bound::Union{Nothing,Real} = nothing,
    error = :NA,
)
    _validate_ou_root_mean_mode(spec.root_mean_mode)
    rough > 0 || throw(ArgumentError("rough must be positive"))
    polish > 0 || throw(ArgumentError("polish must be positive"))
    upper = if upper_bound === nothing
        nothing
    else
        limit = Float64(upper_bound)
        floor = spec.model === :OU1 ? exp(_OU1_LOG_PARAMETER_LOWER) : 1e-8
        isfinite(limit) && limit > floor ||
            throw(ArgumentError("upper_bound must be finite and greater than the parameter lower bound ($floor)"))
        limit
    end
    tr = _validate_univariate_trait_allow_missing(tree, trait)
    _validate_binary_tree(tree)
    _validate_ultrametric_tree(tree)
    nuisance_scale = _univariate_nuisance_scale(error, tr)

    nregimes = cache === nothing ? 1 : cache.nregimes

    if spec.model === :OU1
        return _ou1_profiled_fit(
            tree,
            tr;
            rough = rough,
            polish = polish,
            rel_tol = rel_tol,
            root_cov_mode = spec.root_cov_mode,
            root_mean_mode = spec.root_mean_mode,
            n_starts = n_starts,
            random_seed = random_seed,
            upper_bound = upper,
            nuisance_scale = nuisance_scale,
        )
    end

    init = _ou_initial_params(spec, nregimes; tree = tree, trait = tr)
    context = _ou_prepare_context(tree, tr, spec, cache)
    return _ou_profiled_fit(context, init; rough, polish, rel_tol, n_starts, random_seed,
        upper_bound = upper, nuisance_scale)
end

const _OU1_LOG_PARAMETER_LOWER = -500.0
const _OU1_LOG_ALPHA_UPPER = 5.0
const _OU1_LOG_SIGMA2_UPPER = 7.0

function _ou1_profiled_candidates(trait::AbstractVector{<:Real}; n_starts::Integer = 0, random_seed = nothing,
    alpha_log_upper::Float64 = _OU1_LOG_ALPHA_UPPER, sigma_log_upper::Float64 = _OU1_LOG_SIGMA2_UPPER)
    observed = filter(!isnan, Float64.(trait))
    observed_var = max(var(observed), 1e-8)
    alpha_logs = (-8.0, -4.0, -1.0, 0.0, alpha_log_upper)
    sigma_scales = [-1.0, 0.0, 1.0]
    candidates = Vector{Float64}[]
    for alpha_log in alpha_logs
        for sigma_scale in sigma_scales
            sigma_log = log(observed_var) + sigma_scale * log(10.0)
            push!(candidates, [min(alpha_log, alpha_log_upper), clamp(sigma_log, _OU1_LOG_PARAMETER_LOWER, sigma_log_upper)])
        end
    end
    nstructured = length(candidates)
    return _ou_append_random_starts!(candidates, n_starts, random_seed) do rng
        center = candidates[rand(rng, 1:nstructured)]
        [
            clamp(center[1] + 1.5 * randn(rng), _OU1_LOG_PARAMETER_LOWER, alpha_log_upper),
            clamp(center[2] + 1.5 * randn(rng), _OU1_LOG_PARAMETER_LOWER, sigma_log_upper),
        ]
    end
end

function _ou1_profiled_fit(
    tree::CompactTree,
    trait::AbstractVector{<:Real};
    rough::Integer,
    polish::Integer,
    rel_tol::Float64,
    root_cov_mode::Symbol = :fixed,
    root_mean_mode::Symbol = :regime,
    n_starts::Integer = 0,
    random_seed = nothing,
    upper_bound::Union{Nothing,Float64} = nothing,
    nuisance_scale::Union{Nothing,Float64} = nothing,
)
    _validate_ou_root_mean_mode(root_mean_mode)
    log_upper = upper_bound === nothing ? nothing : log(upper_bound)
    alpha_log_upper = something(log_upper, _OU1_LOG_ALPHA_UPPER)
    sigma_log_upper = something(log_upper, _OU1_LOG_SIGMA2_UPPER)
    cap = something(upper_bound, Inf)
    rates(par) = (
        min(exp(clamp(Float64(par[1]), _OU1_LOG_PARAMETER_LOWER, alpha_log_upper)), cap),
        min(exp(clamp(Float64(par[2]), _OU1_LOG_PARAMETER_LOWER, sigma_log_upper)), cap),
    )
    objective = function (par)
        alpha, sigma2 = rates(par)
        tip_variance = _univariate_tip_variance(par, nuisance_scale)
        prof = _ou1_profiled_likelihood(tree, trait, alpha, sigma2; root_cov_mode, tip_variance)
        return prof.success ? -prof.loglik : Inf
    end

    candidates = _ou1_profiled_candidates(trait; n_starts, random_seed, alpha_log_upper, sigma_log_upper)
    lower = [_OU1_LOG_PARAMETER_LOWER, _OU1_LOG_PARAMETER_LOWER]
    upper = log_upper === nothing ? nothing : [log_upper, log_upper]
    if nuisance_scale !== nothing
        lower, upper = _univariate_nuisance_bounds(lower, [alpha_log_upper, sigma_log_upper], 2)
        for candidate in candidates
            push!(candidate, _UNIVARIATE_NUISANCE_START)
        end
    end
    result = _continuous_two_stage_multistart_serial(
        objective,
        candidates;
        max_iterations = rough,
        polish_iterations = polish,
        rel_tol = rel_tol,
        lower_bounds = lower,
        upper_bounds = upper,
    )

    fitted = _continuous_result_minimizer(result)
    alpha, sigma2 = rates(fitted)
    tip_variance = _univariate_tip_variance(fitted, nuisance_scale)
    fixed_profile = _ou1_profiled_likelihood(tree, trait, alpha, sigma2; root_cov_mode, tip_variance)
    fixed_bundle = OUParameterBundle(theta = [fixed_profile.theta], alpha = [alpha], sigma2 = [sigma2])
    return (bundle = fixed_bundle, profile = fixed_profile, result = result, nregimes = 1,
        nuisance = _univariate_fitted_nuisance(fitted, nuisance_scale))
end

function _ou1_profiled_likelihood(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    alpha::Float64,
    sigma2::Float64,
    ;
    root_cov_mode::Symbol = :fixed,
    tip_variance::Float64 = 0.0,
)
    spec = ou_spec(:OU1; root_cov_mode = root_cov_mode)
    observed = filter(!isnan, Float64.(trait))
    center = mean(observed)
    step = max(sqrt(var(observed)), 1.0)
    eval_at = function (theta)
        bundle = OUParameterBundle(theta = [theta], alpha = [alpha], sigma2 = [sigma2])
        return _ou_LL(tree, trait, spec, bundle; tip_variance)
    end

    at_center = eval_at(center)
    at_plus = eval_at(center + step)
    at_minus = eval_at(center - step)
    at_center.success && at_plus.success && at_minus.success ||
        return (success = false, loglik = -Inf, root_state = NaN, theta = NaN)

    curvature = (2.0 * at_center.loglik - at_plus.loglik - at_minus.loglik) / (step * step)
    curvature > 0.0 && isfinite(curvature) || return (success = false, loglik = -Inf, root_state = NaN, theta = NaN)
    slope = (at_plus.loglik - at_minus.loglik) / (2.0 * step)
    theta = center + slope / curvature
    prof = eval_at(theta)
    return (success = prof.success, loglik = prof.loglik, root_state = prof.root_state, theta = theta, mean_precision = curvature)
end

function _ou_fit_with_starts(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    spec::OUSpec;
    cache = nothing,
    method::Symbol = :L_BFGS,
    max_iterations::Integer = 200,
    rel_tol::Float64 = 1e-8,
    start_alpha::Union{Nothing, Real, AbstractVector{<:Real}} = nothing,
    start_sigma2::Union{Nothing, Real, AbstractVector{<:Real}} = nothing,
    start_theta::Union{Nothing, Real} = nothing,
    start_theta_regimes::Union{Nothing, AbstractVector{<:Real}} = nothing,
)
    _validate_ou_root_mean_mode(spec.root_mean_mode)
    tr = _validate_univariate_trait_allow_missing(tree, trait)
    _validate_binary_tree(tree)
    _validate_ultrametric_tree(tree)

    nregimes = cache === nothing ? 1 : cache.nregimes
    init = _ou_initial_params_from_starts(
        spec,
        nregimes;
        tree = tree,
        trait = tr,
        start_alpha = start_alpha,
        start_sigma2 = start_sigma2,
        start_theta = start_theta,
        start_theta_regimes = start_theta_regimes,
    )
    if spec.model !== :OU1
        context = _ou_prepare_context(tree, tr, spec, cache)
        return _ou_profiled_fit(context, init;
            rough = max_iterations, rel_tol = rel_tol, method = method)
    end
    objective = function (par)
        bundle = _ou_unpack_params(spec, par, nregimes)
        prof = _ou_LL(tree, tr, spec, bundle; cache = cache)
        return prof.success ? -prof.loglik : Inf
    end
    lower_bounds = vcat(
        fill(1e-8, spec.alpha_mode === :shared ? 1 : nregimes),
        fill(1e-8, spec.sigma_mode === :shared ? 1 : nregimes),
        fill(-Inf, spec.theta_mode === :shared ? 1 : nregimes),
    )
    result =
        if method in (:SBPLX_L_BFGS, :LN_SBPLX_L_BFGS, :TWO_STAGE)
            _ou_optimize_from_initial(
                objective,
                init,
                spec,
                nregimes,
                tree,
                tr,
                cache;
                max_iterations = max_iterations,
                rel_tol = rel_tol,
                lower_bounds = lower_bounds,
            )
        elseif method === :LN_SBPLX
            _continuous_optimize_objective(
                objective,
                init;
                method = :LN_SBPLX,
                max_iterations = max_iterations,
                rel_tol = rel_tol,
                lower_bounds = lower_bounds,
            )
        else
            method === :L_BFGS || throw(ArgumentError("Unsupported internal method=$method"))
            _continuous_optimize_objective(
                objective,
                init;
                method = :L_BFGS,
                max_iterations = max_iterations,
                rel_tol = rel_tol,
                lower_bounds = lower_bounds,
            )
        end

    minimizer = _continuous_result_minimizer(result)
    bundle = _ou_unpack_params(spec, minimizer, nregimes)
    prof = _ou_LL(tree, tr, spec, bundle; cache = cache)
    return (bundle = bundle, profile = prof, result = result, nregimes = nregimes)
end
