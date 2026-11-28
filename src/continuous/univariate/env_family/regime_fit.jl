const _EnvMappedTree = Union{
    NamedTuple{(:tree,:simmap),Tuple{CompactTree,SimmapSample}},
    NamedTuple{(:tree,:simmap,:newick),<:Tuple{CompactTree,SimmapSample,AbstractString}},
}

_env_mapped_names(simmap::SimmapSample) = _continuous_regime_names_from_simmap(simmap,simmap.nstates)

function _env_regime_result(tree,data,cache,variances,profile,sigma2,beta,model;
    standard_errors=Float64[],kwargs...)
    k = length(cache.regime_names)
    nparams = 2k+1+!isempty(standard_errors)
    fields = _env_result_fields(tree,data,cache,variances,profile,nparams;standard_errors,kwargs...)
    return EnvMultiRegimeFitResult(;model=model === :EnvExp ? :EnvExpM : :EnvLinM,
        nregimes=k,regime_names=cache.regime_names,sigma2,beta_regimes=beta,
        environment_ranges=cache.environment_ranges,fields...)
end

function _env_regime_parameters(x::AbstractVector{<:Real},k,name)
    length(x) == k || throw(ArgumentError("$name must have $k entries in SIMMAP regime order"))
    return Vector{Float64}(x)
end

_env_regime_parameters(x::Real,k,name) = fill(Float64(x),k)

"""
    t_env_LL(mapped_tree, trait, environment, sigma2, beta; model=:EnvExp, kwargs...)

Evaluate an environmental BM likelihood with one rate and coefficient per
regime. Pass the single result of `read_simmap` or `(tree=tree, simmap=sample)`.
Parameter vectors follow the SIMMAP state order. Observation-error and
quadrature options have the same meaning as for a plain tree.
"""
function t_env_LL(mapped::_EnvMappedTree,trait::AbstractVector{<:Real},
    environment,sigma2::AbstractVector{<:Real},beta::AbstractVector{<:Real};
    model::Symbol=:EnvExp,error=nothing,nuisance::Real=0.0,quadrature_order::Integer=16,
    quadrature_breakpoints::AbstractVector{<:Real}=Float64[],trait_name=nothing)
    _env_model(model)
    tree,simmap = mapped.tree,mapped.simmap
    names = _env_mapped_names(simmap)
    sigma = _env_regime_parameters(sigma2,length(names),"sigma2")
    coefficients = _env_regime_parameters(beta,length(names),"beta")
    nu = _env_checked_nuisance(nuisance)
    data = _validate_univariate_trait_allow_missing(tree,trait)
    standard_errors,tip_edges = _env_standard_errors(tree,error === nothing && nu > 0 ? missing : error)
    cache = _env_regime_precalc(tree,environment,simmap.edge_segments;regime_names=names,
        quadrature_order,quadrature_breakpoints,model)
    variances = zeros(tree.nedges)
    profile = _env_profile(tree,data,cache,variances,sigma,coefficients,model;
        tip_edges,error_variances=standard_errors.^2,nuisance_variance=nu*nu)
    return _env_regime_result(tree,data,cache,variances,profile,sigma,coefficients,model;
        trait_name,standard_errors,nuisance=nu)
end

function _env_bmm_start(tree,data,cache,default,max_iterations,rel_tol)
    k = length(cache.regime_names)
    (k == 1 || max_iterations == 1) && return default
    durations = zeros(tree.nedges,k)
    for edge in 1:tree.nedges
        for j in cache.offsets[edge]:cache.offsets[edge+1]-1
            term = cache.term_ids[j]
            durations[edge,cache.regime_of_term[term]] += cache.durations[cache.interval_of_term[term]]
        end
    end
    bmm = fit_bmm(tree,data,durations;max_iterations=min(100,max_iterations),rel_tol)
    return bmm.success && all(x -> isfinite(x) && x > 0,bmm.sigma2) ? bmm.sigma2 : default
end

function _fit_t_env_regimes(tree::CompactTree,trait::AbstractVector{<:Real},environment,edge_segments;
    model::Symbol=:EnvExp,error=nothing,optimization::Symbol=:LN_SBPLX,
    max_iterations::Integer=2000,rel_tol::Real=1e-6,guess_sigma2=nothing,guess_beta=nothing,
    quadrature_order::Integer=16,quadrature_breakpoints::AbstractVector{<:Real}=Float64[],
    trait_name=nothing,regime_names=nothing)
    _env_model(model)
    max_iterations > 0 && isfinite(rel_tol) && rel_tol > 0 ||
        throw(ArgumentError("Invalid optimization budget or tolerance"))
    data = _validate_univariate_trait_allow_missing(tree,trait)
    observed = filter(!isnan,data)
    length(observed) >= 2 || throw(ArgumentError("Fitting requires at least two observed trait values"))
    standard_errors,tip_edges = _env_standard_errors(tree,error)
    error_variances = standard_errors.^2
    estimate_nuisance = !isempty(standard_errors)
    cache = _env_regime_precalc(tree,environment,edge_segments;
        regime_names,quadrature_order,quadrature_breakpoints,model)
    k = length(cache.regime_names)
    for (name,(lo,hi)) in zip(cache.regime_names,cache.environment_ranges)
        hi-lo > 8eps(max(abs(lo),abs(hi))) ||
            throw(ArgumentError("Cannot fit a separate environmental effect for regime $name with a constant environment"))
    end
    sigma = if guess_sigma2 === nothing
        default = fill(max(var(observed)/cache.height,1e-8),k)
        guess_beta === nothing ? _env_bmm_start(tree,data,cache,default,max_iterations,Float64(rel_tol)) : default
    else
        _env_regime_parameters(guess_sigma2,k,"guess_sigma2")
    end
    beta = guess_beta === nothing ? (model === :EnvExp ? zeros(k) : copy(sigma)) :
        _env_regime_parameters(guess_beta,k,"guess_beta")
    all(x -> isfinite(x) && x > 0,sigma) && all(isfinite,beta) &&
        (model !== :EnvLin || all(>(0),beta)) ||
        throw(ArgumentError("Starting rates must be positive and finite; EnvExp beta must be finite"))
    initial = vcat(log.(sigma),model === :EnvExp ? beta : log.(beta))
    estimate_nuisance && push!(initial,0.1)
    variances = zeros(tree.nedges)
    nuisance_at(pars) = estimate_nuisance ? abs(pars[end]) : 0.0
    function profile_at(pars)
        for r in 1:k
            sigma[r] = exp(pars[r])
            beta[r] = model === :EnvExp ? pars[k+r] : exp(pars[k+r])
        end
        nu = nuisance_at(pars)
        return _env_profile(tree,data,cache,variances,sigma,beta,model;
            tip_edges,error_variances,nuisance_variance=nu*nu)
    end
    objective = pars -> begin
        profile = profile_at(pars)
        return profile.success ? -profile.loglik : Inf
    end
    isfinite(objective(initial)) || throw(ArgumentError("Starting parameters yield an invalid environmental likelihood"))
    optimized = _continuous_optimize_objective(objective,initial;
        method=optimization,max_iterations,rel_tol=Float64(rel_tol))
    pars = _continuous_result_minimizer(optimized)
    profile = profile_at(pars)
    return _env_regime_result(tree,data,cache,variances,profile,sigma,beta,model;
        trait_name,optimized,optimization,standard_errors,nuisance=nuisance_at(pars))
end

"""
    fit_t_env(mapped_tree, trait, environment; model=:EnvExp, kwargs...)

Fit one `sigma2` and one `beta_regimes` coefficient per SIMMAP regime.
Pass a single `read_simmap` result or an in-memory `(tree=tree, simmap=sample)`.
The initial guesses may be vectors in map state order or scalars broadcast
across all regimes. All remaining options match the plain-tree method.
"""
function fit_t_env(mapped::_EnvMappedTree,trait::AbstractVector{<:Real},environment;kwargs...)
    return _fit_t_env_regimes(mapped.tree,trait,environment,mapped.simmap.edge_segments;
        regime_names=_env_mapped_names(mapped.simmap),kwargs...)
end

function fit_t_env(mapped::_EnvMappedTree,data::AbstractDataFrame,environment;
    trait_col=nothing,error=nothing,kwargs...)
    input = _env_dataframe_input(mapped.tree,data,trait_col,error)
    return fit_t_env(mapped,input.trait,environment;input.trait_name,input.error,kwargs...)
end
