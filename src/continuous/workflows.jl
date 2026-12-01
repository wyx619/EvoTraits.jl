Base.@kwdef struct WorkflowModelSpec
    fit_fn::Function
    context_kind::Symbol = :none
end

"""
    ContinuousModelCandidate(name, model, kwargs = (;))

Describe one candidate in a continuous model-comparison workflow. `name`
identifies the candidate in result and AIC tables, while `model` selects the
registered fit function. `kwargs` are passed only to that candidate and
override workflow-level fitting controls when keys overlap.
"""
Base.@kwdef struct ContinuousModelCandidate
    name::Symbol
    model::Symbol
    kwargs::NamedTuple = (;)
end

_workflow_candidate(model::Symbol) = ContinuousModelCandidate(name = model, model = model)
_workflow_candidate(candidate::ContinuousModelCandidate) = candidate

function _workflow_candidate(candidate::NamedTuple)
    allowed = (:name, :model, :kwargs)
    issubset(keys(candidate), allowed) || throw(ArgumentError("candidate contains unsupported keys: $(setdiff(keys(candidate), allowed))"))
    haskey(candidate, :name) || throw(ArgumentError("candidate name is required"))
    haskey(candidate, :model) || throw(ArgumentError("candidate model is required"))
    candidate.name isa Symbol || throw(ArgumentError("candidate name must be a Symbol"))
    candidate.model isa Symbol || throw(ArgumentError("candidate model must be a Symbol"))
    kwargs = get(candidate, :kwargs, (;))
    kwargs isa NamedTuple || throw(ArgumentError("candidate kwargs must be a NamedTuple"))
    return ContinuousModelCandidate(name = candidate.name, model = candidate.model, kwargs = kwargs)
end

function _normalize_workflow_candidates(models)
    isempty(models) && throw(ArgumentError("models must not be empty"))
    candidates = ContinuousModelCandidate[_workflow_candidate(model) for model in models]
    names = getfield.(candidates, :name)
    length(unique(names)) == length(names) || throw(ArgumentError("candidate names must be unique"))
    return candidates
end

@inline _workflow_fit_kwargs(max_iterations::Integer, rel_tol::Float64) = (; max_iterations = max_iterations, rel_tol = rel_tol)
@inline _workflow_error_prefix(multivariate::Bool) = multivariate ? "multivariate continuous model" : "continuous model"

@inline _workflow_basic_spec(f::Function) = WorkflowModelSpec(fit_fn = f, context_kind = :none)
@inline _workflow_edge_segments_spec(f::Function) = WorkflowModelSpec(fit_fn = f, context_kind = :edge_segments)
@inline _workflow_regime_map_spec(f::Function) = WorkflowModelSpec(fit_fn = f, context_kind = :regime_map)

function _workflow_regime_env_spec(model)
    return _workflow_edge_segments_spec((tree, trait; edge_segments, environment, kwargs...) ->
        _fit_t_env_regimes(tree, trait, environment, edge_segments; model, kwargs...))
end

@inline _workflow_fit_ou(f, args...; max_iterations, rough = max_iterations, kwargs...) =
    f(args...; rough, kwargs...)

function _edge_segments_to_mapped_edge(tree::CompactTree, edge_segments::Vector{Vector{SimmapSegment}})
    length(edge_segments) == tree.nedges || throw(ArgumentError("edge_segments must have $(tree.nedges) entries"))
    nregimes = maximum(seg.state for segments in edge_segments for seg in segments)
    mapped = zeros(Float64, tree.nedges, nregimes)
    for edge in 1:tree.nedges
        segments = edge_segments[edge]
        isempty(segments) && throw(ArgumentError("edge_segments[$edge] is empty"))
        total = 0.0
        for seg in segments
            seg.state >= 1 || throw(ArgumentError("edge_segments[$edge] contains invalid regime state $(seg.state)"))
            seg.length >= 0.0 || throw(ArgumentError("edge_segments[$edge] contains a negative segment length"))
            mapped[edge, Int(seg.state)] += seg.length
            total += seg.length
        end
        isapprox(total, tree.edge_length[edge]; atol = 1e-8) || throw(ArgumentError("edge_segments[$edge] lengths do not sum to branch length"))
    end
    return mapped
end

function _resolve_mapped_edge_context(tree::CompactTree, mapped_edge, edge_segments)
    edge_segments !== nothing && return _edge_segments_to_mapped_edge(tree, edge_segments)
    mapped_edge !== nothing && return mapped_edge
    throw(ArgumentError("regime-aware BM fitting requires edge_segments"))
end

function _workflow_build_registry(multivariate::Bool)
    if multivariate
        return Dict{Symbol, WorkflowModelSpec}(
            :mvBM1 => _workflow_basic_spec((tree, trait; kwargs...) -> fit_mvbm1(tree, trait; kwargs...)),
            :mvBMM => _workflow_regime_map_spec((tree, trait; mapped_edge = nothing, edge_segments = nothing, kwargs...) ->
                fit_mvbmm(tree, trait, _resolve_mapped_edge_context(tree, mapped_edge, edge_segments); kwargs...)),
            :mvEB => _workflow_basic_spec((tree, trait; kwargs...) -> fit_mveb(tree, trait; kwargs...)),
            :mvOU1 => _workflow_basic_spec((tree, trait; kwargs...) -> _workflow_fit_ou(fit_mvou1, tree, trait; kwargs...)),
            :mvOUM => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> _workflow_fit_ou(fit_mvoum, tree, trait, edge_segments; kwargs...)),
            :mvOUMV => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> _workflow_fit_ou(fit_mvoumv, tree, trait, edge_segments; kwargs...)),
            :mvOUMA => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> _workflow_fit_ou(fit_mvouma, tree, trait, edge_segments; kwargs...)),
            :mvOUMVA => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> _workflow_fit_ou(fit_mvoumva, tree, trait, edge_segments; kwargs...)),
            :mvOUBM => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> _workflow_fit_ou(fit_mvoubm, tree, trait, edge_segments; kwargs...)),
        )
    end

    return Dict{Symbol, WorkflowModelSpec}(
        :BM1 => _workflow_basic_spec((tree, trait; kwargs...) -> fit_bm1(tree, trait; kwargs...)),
        :OU1 => _workflow_basic_spec((tree, trait; kwargs...) -> _workflow_fit_ou(fit_ou1, tree, trait; kwargs...)),
        :EB => _workflow_basic_spec((tree, trait; kwargs...) -> fit_eb(tree, trait; kwargs...)),
        :EnvExp => _workflow_basic_spec((tree, trait; environment, kwargs...) ->
            fit_t_env(tree, trait, environment; model=:EnvExp, kwargs...)),
        :EnvLin => _workflow_basic_spec((tree, trait; environment, kwargs...) ->
            fit_t_env(tree, trait, environment; model=:EnvLin, kwargs...)),
        :EnvExpM => _workflow_regime_env_spec(:EnvExp),
        :EnvLinM => _workflow_regime_env_spec(:EnvLin),
        :BMM => _workflow_regime_map_spec((tree, trait; mapped_edge = nothing, edge_segments = nothing, kwargs...) ->
            fit_bmm(tree, trait, _resolve_mapped_edge_context(tree, mapped_edge, edge_segments); kwargs...)),
        :EBM => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> fit_ebm(tree, trait, edge_segments; kwargs...)),
        :OUM => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> _workflow_fit_ou(fit_oum, tree, trait, edge_segments; kwargs...)),
        :OUMV => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> _workflow_fit_ou(fit_oumv, tree, trait, edge_segments; kwargs...)),
        :OUMA => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> _workflow_fit_ou(fit_ouma, tree, trait, edge_segments; kwargs...)),
        :OUMVA => _workflow_edge_segments_spec((tree, trait; edge_segments, kwargs...) -> _workflow_fit_ou(fit_oumva, tree, trait, edge_segments; kwargs...)),
    )
end

const CONTINUOUS_WORKFLOW_REGISTRY = _workflow_build_registry(false)
const MV_CONTINUOUS_WORKFLOW_REGISTRY = _workflow_build_registry(true)

_continuous_model_registry() = CONTINUOUS_WORKFLOW_REGISTRY
_multivariate_model_registry() = MV_CONTINUOUS_WORKFLOW_REGISTRY
@inline _workflow_registry(multivariate::Bool) = multivariate ? MV_CONTINUOUS_WORKFLOW_REGISTRY : CONTINUOUS_WORKFLOW_REGISTRY

function _lookup_workflow_spec(model_name::Symbol, multivariate::Bool)
    registry = _workflow_registry(multivariate)
    haskey(registry, model_name) || throw(ArgumentError("Unsupported $(_workflow_error_prefix(multivariate)) $model_name"))
    return registry[model_name]
end

function _validate_workflow_context(model_name::Symbol, context_kind::Symbol, mapped_edge, edge_segments)
    if context_kind === :mapped_edge
        mapped_edge === nothing && throw(ArgumentError("$model_name fitting requires mapped_edge"))
    elseif context_kind === :edge_segments
        edge_segments === nothing && throw(ArgumentError("$model_name fitting requires edge_segments"))
    elseif context_kind === :regime_map
        edge_segments === nothing && mapped_edge === nothing && throw(ArgumentError("$model_name fitting requires edge_segments"))
    end
end

function _workflow_dispatch_fit(
    spec::WorkflowModelSpec,
    tree::CompactTree,
    trait,
    mapped_edge,
    edge_segments,
    max_iterations::Integer,
    rel_tol::Float64,
    candidate_kwargs::NamedTuple = (;),
)
    kwargs = merge(_workflow_fit_kwargs(max_iterations, rel_tol), candidate_kwargs)
    if spec.context_kind === :mapped_edge
        return spec.fit_fn(tree, trait; mapped_edge = mapped_edge, kwargs...)
    elseif spec.context_kind === :edge_segments
        return spec.fit_fn(tree, trait; edge_segments = edge_segments, kwargs...)
    elseif spec.context_kind === :regime_map
        return spec.fit_fn(tree, trait; mapped_edge = mapped_edge, edge_segments = edge_segments, kwargs...)
    end
    return spec.fit_fn(tree, trait; kwargs...)
end

function _workflow_estim(tree::CompactTree, trait, fit, context_kind::Symbol, mapped_edge, edge_segments)
    if context_kind === :mapped_edge
        return estim_node(tree, trait, fit; mapped_edge = mapped_edge)
    elseif context_kind === :edge_segments
        return estim_node(tree, trait, fit; edge_segments = edge_segments)
    elseif context_kind === :regime_map
        return estim_node(tree, trait, fit; mapped_edge = mapped_edge, edge_segments = edge_segments)
    end
    return estim_node(tree, trait, fit)
end

function _fit_workflow_models(
    tree::CompactTree,
    trait,
    candidates::AbstractVector{<:ContinuousModelCandidate},
    multivariate::Bool;
    mapped_edge::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    edge_segments::Union{Nothing, Vector{Vector{SimmapSegment}}} = nothing,
    max_iterations::Integer = 400,
    rel_tol::Float64 = 1e-6,
)
    fits =
        multivariate ?
        Dict{Symbol, AbstractMVContinuousFitResult}() :
        Dict{Symbol, AbstractContinuousFitResult}()

    for candidate in candidates
        spec = _lookup_workflow_spec(candidate.model, multivariate)
        _validate_workflow_context(candidate.name, spec.context_kind, mapped_edge, edge_segments)
        fits[candidate.name] = _workflow_dispatch_fit(
            spec,
            tree,
            trait,
            mapped_edge,
            edge_segments,
            max_iterations,
            rel_tol,
            candidate.kwargs,
        )
    end
    return fits
end

function _fit_compare_workflow(
    tree::CompactTree,
    trait,
    models::AbstractVector,
    multivariate::Bool;
    reconstruct::Bool = true,
    mapped_edge::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    edge_segments::Union{Nothing, Vector{Vector{SimmapSegment}}} = nothing,
    max_iterations::Integer = 400,
    rel_tol::Float64 = 1e-6,
)
    candidates = _normalize_workflow_candidates(models)
    reconstruct && any(candidate -> candidate.model in (:EnvExp, :EnvLin, :EnvExpM, :EnvLinM), candidates) &&
        throw(ArgumentError("Environmental models have no ASR interface; use fit_compare instead of fit_compare_estim"))
    fits = _fit_workflow_models(
        tree,
        trait,
        candidates,
        multivariate;
        mapped_edge = mapped_edge,
        edge_segments = edge_segments,
        max_iterations = max_iterations,
        rel_tol = rel_tol,
    )
    rows = aic_table((candidate.name => fits[candidate.name] for candidate in candidates)...)
    best = best_model(rows)
    best_fit = fits[best.name]
    asr = if reconstruct
        best_candidate = only(filter(candidate -> candidate.name === best.name, candidates))
        best_spec = _lookup_workflow_spec(best_candidate.model, multivariate)
        _workflow_estim(tree, trait, best_fit, best_spec.context_kind, mapped_edge, edge_segments)
    else
        nothing
    end

    if multivariate
        return MVContinuousWorkflowResult(
            fits = fits,
            aic_table = rows,
            best_name = best.name,
            best_fit = best_fit,
            asr = asr,
        )
    end

    return ContinuousWorkflowResult(
        fits = fits,
        aic_table = rows,
        best_name = best.name,
        best_fit = best_fit,
        asr = asr,
    )
end

"""
    fit_compare(tree, trait, models; kwargs...)

Fit and compare univariate or multivariate continuous models. By default,
ancestral reconstruction is not performed; set `reconstruct=true` to request it.
Use named
ContinuousModelCandidate objects for EnvExp/EnvLin and their SIMMAP
counterparts EnvExpM/EnvLinM, supplying environment and quadrature controls in
candidate kwargs. For a SIMMAP, pass the single result of read_simmap or
(tree=tree, simmap=sample) as the first argument. All candidates use the same
trait vector; compare environmental histories using explicit candidate names.

Selection follows best_model: successful finite-AIC fits are eligible even
when not converged. Inspect convergence before interpreting the ranking.
Invalid inputs raise errors; they are not silently converted to failed fits.
Environmental models do not support `reconstruct=true`.
"""
function fit_compare(tree::CompactTree, trait::AbstractVector{<:Real}, models::AbstractVector;
    mapped_edge::Union{Nothing, AbstractMatrix{<:Real}}=nothing,
    edge_segments::Union{Nothing, Vector{Vector{SimmapSegment}}}=nothing,
    reconstruct::Bool=false,
    max_iterations::Integer=400, rel_tol::Float64=1e-6)
    return _fit_compare_workflow(tree, trait, models, false;
        mapped_edge, edge_segments, reconstruct, max_iterations, rel_tol)
end

function fit_compare(tree::CompactTree, trait::AbstractMatrix{<:Real}, models::AbstractVector;
    mapped_edge::Union{Nothing, AbstractMatrix{<:Real}}=nothing,
    edge_segments::Union{Nothing, Vector{Vector{SimmapSegment}}}=nothing,
    reconstruct::Bool=false,
    max_iterations::Integer=400, rel_tol::Float64=1e-6)
    return _fit_compare_workflow(tree, trait, models, true;
        mapped_edge, edge_segments, reconstruct, max_iterations, rel_tol)
end

function fit_compare(mapped::_EnvMappedTree, trait::AbstractVector{<:Real}, models::AbstractVector; kwargs...)
    names = _env_mapped_names(mapped.simmap)
    candidates = map(models) do entry
        candidate = _workflow_candidate(entry)
        if candidate.model in (:EnvExpM, :EnvLinM)
            return ContinuousModelCandidate(candidate.name, candidate.model,
                merge(candidate.kwargs, (; regime_names=names)))
        end
        return candidate
    end
    return fit_compare(mapped.tree, trait, candidates; kwargs..., edge_segments=mapped.simmap.edge_segments)
end

"""
    fit_compare_estim(tree, trait, models; kwargs...)

Run the full continuous-model comparison workflow: fit all requested models,
assemble the ranked AIC table, choose the best successful model, and perform
continuous ancestral state reconstruction for that fit.

`models` may contain registered model symbols or `ContinuousModelCandidate`
objects.
"""
function fit_compare_estim(
    tree::CompactTree,
    trait::AbstractVector{<:Real},
    models::AbstractVector;
    mapped_edge::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    edge_segments::Union{Nothing, Vector{Vector{SimmapSegment}}} = nothing,
    max_iterations::Integer = 400,
    rel_tol::Float64 = 1e-6,
)
    return _fit_compare_workflow(
        tree,
        trait,
        models,
        false;
        mapped_edge = mapped_edge,
        edge_segments = edge_segments,
        max_iterations = max_iterations,
        rel_tol = rel_tol,
    )
end

function fit_compare_estim(tree::CompactTree, trait::AbstractMatrix{<:Real}, models::AbstractVector; kwargs...)
    return fit_compare(tree, trait, models; reconstruct = true, kwargs...)
end

"""
    fit_compare_multivariate(tree, trait, models; kwargs...)

Compatibility entry point for multivariate model comparison. Like
`fit_compare`, it defaults to no reconstruction; set `reconstruct=true` to
reconstruct the best model. This differs from its former default.

`models` may contain registered model symbols or `ContinuousModelCandidate`
objects.
"""
function fit_compare_multivariate(
    tree::CompactTree,
    trait::AbstractMatrix{<:Real},
    models::AbstractVector;
    mapped_edge::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    edge_segments::Union{Nothing, Vector{Vector{SimmapSegment}}} = nothing,
    reconstruct::Bool = false,
    max_iterations::Integer = 400,
    rel_tol::Float64 = 1e-6,
)
    return _fit_compare_workflow(
        tree,
        trait,
        models,
        true;
        reconstruct = reconstruct,
        mapped_edge = mapped_edge,
        edge_segments = edge_segments,
        max_iterations = max_iterations,
        rel_tol = rel_tol,
    )
end
