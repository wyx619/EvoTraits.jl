Base.@kwdef struct ContinuousNLoptResult
    minimizer::Vector{Float64} = Float64[]
    minimum::Float64 = Inf
    ret::Any = nothing
    iterations::Int = 0
end

Base.@kwdef struct ContinuousCompositeOptResult
    minimizer::Vector{Float64} = Float64[]
    minimum::Float64 = Inf
    converged::Bool = false
    iterations::Int = 0
    f_calls::Int = 0
end

resultminimizer(result::ContinuousNLoptResult) = result.minimizer
resultminimizer(result::ContinuousCompositeOptResult) = result.minimizer
resultminimizer(result) = Optim.minimizer(result)

resultminimum(result::ContinuousNLoptResult) = result.minimum
resultminimum(result::ContinuousCompositeOptResult) = result.minimum
resultminimum(result) = Optim.minimum(result)

resultconverged(result::ContinuousNLoptResult) =
    result.ret in (NLopt.SUCCESS, NLopt.STOPVAL_REACHED, NLopt.FTOL_REACHED, NLopt.XTOL_REACHED)
resultconverged(result::ContinuousCompositeOptResult) = result.converged
resultconverged(result) = Optim.converged(result)

resultiterations(result::ContinuousNLoptResult) = result.iterations
resultiterations(result::ContinuousCompositeOptResult) = result.iterations
resultiterations(result) = Optim.iterations(result)

resultfcalls(result::ContinuousNLoptResult) = result.iterations
resultfcalls(result::ContinuousCompositeOptResult) = result.f_calls
resultfcalls(result) = Optim.f_calls(result)

function _continuous_bounded_gradient!(gradient, objective, x, value, work, lower, upper)
    fill!(gradient, 0.0)
    isfinite(value) || return
    copyto!(work, x)
    for i in eachindex(x)
        current = x[i]
        step = sqrt(eps(Float64)) * max(abs(current), min(1.0, abs(upper[i])))
        forward = min(current + step, upper[i])
        backward = max(current - step, lower[i])
        points = forward - current >= current - backward ? (forward, backward) : (backward, forward)
        for point in points
            point == current && continue
            work[i] = point
            shifted = objective(work)
            if isfinite(shifted)
                gradient[i] = (shifted - value) / (point - current)
                break
            end
        end
        work[i] = current
    end
    return nothing
end

function optimizeobjective(
    objective,
    p0::AbstractVector{<:Real};
    method::Symbol,
    max_iterations::Integer,
    rel_tol::Float64,
    lower_bounds::Union{Nothing, AbstractVector{<:Real}} = nothing,
    upper_bounds::Union{Nothing, AbstractVector{<:Real}} = nothing,
)
    init = Vector{Float64}(p0)

    bounded_polish = method === :L_BFGS && upper_bounds !== nothing
    if method === :LN_SBPLX || bounded_polish
        opt = NLopt.Opt(bounded_polish ? :LD_LBFGS : :LN_SBPLX, length(init))
        opt.ftol_rel = rel_tol
        opt.xtol_rel = rel_tol
        opt.maxeval = Int(max_iterations)
        lower_bounds !== nothing && (opt.lower_bounds = Vector{Float64}(lower_bounds))
        if upper_bounds !== nothing
            opt.upper_bounds = Vector{Float64}(upper_bounds)
            init .= clamp.(init, something(lower_bounds, -Inf), upper_bounds)
        end
        work = bounded_polish ? similar(init) : nothing
        lower = bounded_polish && lower_bounds === nothing ? fill(-Inf, length(init)) : lower_bounds
        opt.min_objective = (x, grad) -> begin
            value = objective(x)
            if bounded_polish && !isempty(grad)
                _continuous_bounded_gradient!(grad, objective, x, value, work, lower, upper_bounds)
            end
            return isfinite(value) ? value : 1e300
        end
        minf, minx, ret = NLopt.optimize(opt, init)
        return ContinuousNLoptResult(minimizer = minx, minimum = minf, ret = ret, iterations = NLopt.numevals(opt))
    end

    if method === :L_BFGS
        xwork = copy(init)
        function grad!(G, x)
            fx = objective(x)
            if !isfinite(fx)
                fill!(G, 0.0)
                return G
            end
            copyto!(xwork, x)
            @inbounds for i in eachindex(x)
                xi = Float64(x[i])
                h = sqrt(eps(Float64)) * max(abs(xi), 1.0)
                xwork[i] = xi + h
                fplus = objective(xwork)
                if isfinite(fplus)
                    G[i] = (fplus - fx) / h
                else
                    xwork[i] = xi - h
                    if lower_bounds !== nothing && xwork[i] <= lower_bounds[i]
                        G[i] = 0.0
                    else
                        fminus = objective(xwork)
                        G[i] = isfinite(fminus) ? (fx - fminus) / h : 0.0
                    end
                end
                xwork[i] = xi
            end
            return G
        end
        od = Optim.OnceDifferentiable(objective, grad!, init)
        try
            return Optim.optimize(
                od,
                init,
                Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking()),
                Optim.Options(
                    iterations = Int(max_iterations),
                    f_reltol = rel_tol,
                    g_tol = 1e-4,
                    allow_f_increases = false,
                ),
            )
        catch err
            err isa AssertionError || rethrow()
            return optimizeobjective(
                objective,
                p0;
                method = :LN_SBPLX,
                max_iterations = max_iterations,
                rel_tol = rel_tol,
                lower_bounds = lower_bounds,
            )
        end
    end

    throw(ArgumentError("Unsupported internal method=$method"))
end

function twostageresult(
    objective,
    p0::AbstractVector{<:Real};
    rough_iterations::Integer,
    polish_iterations::Integer,
    rel_tol::Float64,
    lower_bounds::Union{Nothing, AbstractVector{<:Real}} = nothing,
    upper_bounds::Union{Nothing, AbstractVector{<:Real}} = nothing,
)
    rough = optimizeobjective(
        objective,
        p0;
        method = :LN_SBPLX,
        max_iterations = rough_iterations,
        rel_tol = rel_tol,
        lower_bounds = lower_bounds,
        upper_bounds = upper_bounds,
    )
    polish = optimizeobjective(
        objective,
        resultminimizer(rough);
        method = :L_BFGS,
        max_iterations = polish_iterations,
        rel_tol = min(rel_tol, 1e-7),
        lower_bounds = lower_bounds,
        upper_bounds = upper_bounds,
    )
    rough_min = Float64(resultminimum(rough))
    polish_min = Float64(resultminimum(polish))
    best = polish_min <= rough_min ? polish : rough
    return ContinuousCompositeOptResult(
        minimizer = Vector{Float64}(resultminimizer(best)),
        minimum = min(rough_min, polish_min),
        converged = resultconverged(rough) && resultconverged(polish),
        iterations = resultiterations(rough) + resultiterations(polish),
        f_calls = resultfcalls(rough) + resultfcalls(polish),
    )
end

function multistartserial(
    objective,
    candidates::Vector{Vector{Float64}};
    max_iterations::Integer,
    polish_iterations::Integer = 100,
    rel_tol::Float64,
    lower_bounds::Union{Nothing, AbstractVector{<:Real}} = nothing,
    upper_bounds::Union{Nothing, AbstractVector{<:Real}} = nothing,
    objective_factory::Union{Nothing,Function} = nothing,
)
    isempty(candidates) && throw(ArgumentError("at least one initial candidate is required"))
    rough_iterations = Int(max_iterations)

    results = Vector{ContinuousCompositeOptResult}(undef, length(candidates))
    for i in eachindex(candidates)
        candidate_objective = objective_factory === nothing ? objective : objective_factory(candidates[i])
        results[i] = twostageresult(
            candidate_objective,
            candidates[i];
            rough_iterations = rough_iterations,
            polish_iterations = polish_iterations,
            rel_tol = rel_tol,
            lower_bounds = lower_bounds,
            upper_bounds = upper_bounds,
        )
    end
    return _continuous_best_multistart_result(results)
end

function _continuous_best_multistart_result(results::Vector{ContinuousCompositeOptResult})
    isempty(results) && throw(ArgumentError("at least one optimization result is required"))
    best = results[1]
    for i in 2:length(results)
        candidate = results[i]
        # Keep the earlier candidate on exact ties so task completion order
        # cannot change the selected optimum.
        candidate.minimum < best.minimum && (best = candidate)
    end
    return best
end

function multistartparallel(
    objective,
    candidates::Vector{Vector{Float64}};
    max_iterations::Integer,
    polish_iterations::Integer = 100,
    rel_tol::Float64,
    lower_bounds::Union{Nothing, AbstractVector{<:Real}} = nothing,
    upper_bounds::Union{Nothing, AbstractVector{<:Real}} = nothing,
    objective_factory::Union{Nothing,Function} = nothing,
)
    isempty(candidates) && throw(ArgumentError("at least one initial candidate is required"))
    workers = min(Threads.nthreads(), length(candidates))
    workers <= 1 && return multistartserial(
        objective,
        candidates;
        max_iterations = max_iterations,
        polish_iterations = polish_iterations,
        rel_tol = rel_tol,
        lower_bounds = lower_bounds,
        upper_bounds = upper_bounds,
        objective_factory = objective_factory,
    )

    rough_iterations = Int(max_iterations)
    results = Vector{ContinuousCompositeOptResult}(undef, length(candidates))
    next_candidate = Threads.Atomic{Int}(1)

    @sync for _ in 1:workers
        Threads.@spawn begin
            while true
                candidate_index = Threads.atomic_add!(next_candidate, 1)
                candidate_index > length(candidates) && break
                candidate_objective = objective_factory === nothing ? objective : objective_factory(candidates[candidate_index])
                results[candidate_index] = twostageresult(
                    candidate_objective,
                    candidates[candidate_index];
                    rough_iterations = rough_iterations,
                    polish_iterations = polish_iterations,
                    rel_tol = rel_tol,
                    lower_bounds = lower_bounds,
                    upper_bounds = upper_bounds,
                )
            end
        end
    end

    return _continuous_best_multistart_result(results)
end

function multistart(
    objective,
    candidates::Vector{Vector{Float64}};
    kwargs...,
)
    return Threads.nthreads() > 1 ?
           multistartparallel(objective, candidates; kwargs...) :
           multistartserial(objective, candidates; kwargs...)
end

_continuous_result_minimizer(args...; kwargs...) = resultminimizer(args...; kwargs...)
_continuous_result_minimum(args...; kwargs...) = resultminimum(args...; kwargs...)
_continuous_result_converged(args...; kwargs...) = resultconverged(args...; kwargs...)
_continuous_result_iterations(args...; kwargs...) = resultiterations(args...; kwargs...)
_continuous_result_f_calls(args...; kwargs...) = resultfcalls(args...; kwargs...)
_continuous_optimize_objective(args...; kwargs...) = optimizeobjective(args...; kwargs...)
_continuous_two_stage_result(args...; kwargs...) = twostageresult(args...; kwargs...)
_continuous_two_stage_multistart_serial(args...; kwargs...) = multistartserial(args...; kwargs...)
_continuous_two_stage_multistart(args...; kwargs...) = multistart(args...; kwargs...)
