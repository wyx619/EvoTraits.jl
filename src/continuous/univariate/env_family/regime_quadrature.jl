struct EnvRegimePrecalc{F}
    environment::F
    height::Float64
    order::Int
    breakpoints::Vector{Float64}
    regime_names::Vector{String}
    environment_ranges::Vector{Tuple{Float64,Float64}}
    offsets::Vector{Int}
    term_ids::Vector{Int}
    interval_of_term::Vector{Int}
    regime_of_term::Vector{Int}
    term_variances::Vector{Float64}
    durations::Vector{Float64}
    means::Vector{Float64}
    values::Vector{Float64}
    weights::Vector{Float64}
end

function _env_regime_terms(tree, edge_segments, height, cuts)
    offsets = Vector{Int}(undef,tree.nedges+1)
    offsets[1] = 1
    bounds = Tuple{Float64,Float64}[]
    term_ids = Int[]
    interval_of_term,regime_of_term = Int[],Int[]
    intervals = Dict{Tuple{Float64,Float64},Int}()
    terms = Dict{Tuple{Int,Int},Int}()
    for edge in 1:tree.nedges
        offsets[edge+1] = length(term_ids)+1
        tree.edge_length[edge] == 0 && continue
        young = max(height-tree.dist_from_root[tree.child_of_edge[edge]],0.0)
        old = max(height-tree.dist_from_root[tree.parent_of_edge[edge]],young)
        segs = edge_segments[edge]
        total = 0.0
        for seg in Iterators.reverse(segs)
            total += seg.length
        end
        old > young && total > 0 ||
            throw(ArgumentError("Cannot resolve positive-length SIMMAP edge $edge into age intervals"))

        # SIMMAP stores parent-to-child order. Anchor ages at the tree endpoints
        # so accepted duration roundoff does not create gaps or extrapolation.
        elapsed,lo = 0.0,young
        for j in reverse(eachindex(segs))
            seg = segs[j]
            seg.length == 0 && continue
            elapsed += seg.length
            hi = elapsed >= total ? old : clamp(young+(old-young)*(elapsed/total),lo,old)
            for k in searchsortedlast(cuts,lo)+1:searchsortedfirst(cuts,hi)
                stop = k <= length(cuts) ? min(hi,cuts[k]) : hi
                stop > lo || continue
                interval = get!(intervals,(lo,stop)) do
                    push!(bounds,(lo,stop))
                    length(bounds)
                end
                regime = Int(seg.state)
                term = get!(terms,(interval,regime)) do
                    push!(interval_of_term,interval)
                    push!(regime_of_term,regime)
                    length(interval_of_term)
                end
                push!(term_ids,term)
                lo = stop
            end
        end
        offsets[edge+1] = length(term_ids)+1
    end
    return (; offsets,bounds,term_ids,interval_of_term,regime_of_term)
end

function _env_regime_precalc(tree,environment,edge_segments;regime_names=nothing,
    quadrature_order=16,quadrature_breakpoints=Float64[],model=:EnvExp)
    (; height,order,breaks,known_curve,cuts) =
        _env_quadrature_settings(tree,environment,quadrature_order,quadrature_breakpoints)
    max_state = _validate_edge_segments(tree,edge_segments)
    nregimes = regime_names === nothing ? max_state : length(regime_names)
    max_state <= nregimes || throw(ArgumentError("SIMMAP segment refers to an undeclared regime"))
    names = _continuous_checked_regime_names(regime_names,nregimes)
    (; offsets,bounds,term_ids,interval_of_term,regime_of_term) =
        _env_regime_terms(tree,edge_segments,height,cuts)
    isempty(bounds) && throw(ArgumentError("Tree has no positive-length branches"))
    durations = [hi-lo for (lo,hi) in bounds]
    analytic = model === :EnvLin && known_curve
    values,weights = analytic ? (Float64[],Float64[]) : _env_quadrature_nodes(environment,bounds,order)
    means = analytic ? zeros(length(bounds)) : Float64[]
    interval_ranges = Vector{Tuple{Float64,Float64}}(undef,length(bounds))
    for (i,(lo,hi)) in enumerate(bounds)
        range = if environment isa EnvCurve
            minmax(environment(lo),environment(hi))
        elseif environment isa SmoothEnvCurve
            _env_smooth_range(environment,lo,hi)
        else
            extrema(@view values[(i-1)*order+1:i*order])
        end
        all(isfinite,range) || throw(ArgumentError("Environmental range is non-finite"))
        interval_ranges[i] = range
        if analytic
            value = _env_interval_integral(environment,lo,hi)/durations[i]
            isfinite(value) || throw(ArgumentError("Environmental mean is non-finite"))
            means[i] = clamp(value,range...)
        end
    end
    ranges = fill((Inf,-Inf),nregimes)
    for (i,r) in zip(interval_of_term,regime_of_term)
        lo,hi = interval_ranges[i]
        lower,upper = ranges[r]
        ranges[r] = (min(lo,lower),max(hi,upper))
    end
    for (r,(lo,hi)) in enumerate(ranges)
        lo <= hi || throw(ArgumentError("Regime $(names[r]) has no positive-length SIMMAP segments"))
    end
    return EnvRegimePrecalc(environment,height,order,breaks,names,ranges,offsets,term_ids,
        interval_of_term,regime_of_term,zeros(length(interval_of_term)),durations,means,values,weights)
end

@inline _env_linear_rate(sigma,beta,x) = sigma*(1-x)+beta*x

function _env_edge_variances!(variances,cache::EnvRegimePrecalc,sigma2,beta,model)
    all(x -> isfinite(x) && x > 0,sigma2) && all(isfinite,beta) || return false
    if model === :EnvLin
        for (s,b,range) in zip(sigma2,beta,cache.environment_ranges)
            b > 0 || return false
            b == s && continue
            for x in range
                rate = _env_linear_rate(s,b,x)
                isfinite(rate) && rate > 0 || return false
            end
        end
    end
    @inbounds for term in eachindex(cache.term_variances)
        i,r = cache.interval_of_term[term],cache.regime_of_term[term]
        s,b = sigma2[r],beta[r]
        duration = cache.durations[i]
        v = if model === :EnvExp && b == 0 || model === :EnvLin && b == s
            s*duration
        elseif !isempty(cache.means)
            duration*_env_linear_rate(s,b,cache.means[i])
        else
            total = 0.0
            logs = log(s)
            for k in (i-1)*cache.order+1:i*cache.order
                x = cache.values[k]
                rate = model === :EnvExp ? exp(muladd(b,x,logs)) : _env_linear_rate(s,b,x)
                isfinite(rate) && rate > 0 || return false
                total += cache.weights[k]*rate
            end
            total
        end
        isfinite(v) && v > 0 || return false
        cache.term_variances[term] = v
    end
    @inbounds for edge in eachindex(variances)
        v = 0.0
        for j in cache.offsets[edge]:cache.offsets[edge+1]-1
            v += cache.term_variances[cache.term_ids[j]]
        end
        isfinite(v) || return false
        variances[edge] = v
    end
    return true
end
