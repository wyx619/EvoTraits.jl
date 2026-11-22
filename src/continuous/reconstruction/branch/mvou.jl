function _mvou_segment_eval_mean(kernel, start_mean, theta, state, duration, Phi)
    iszero(duration) && return start_mean
    increment = _mvou_mean_increment!(copy(Phi), _mvou_regime_factor(kernel, state), duration)
    return Phi * start_mean + increment * (@view theta[:, state])
end

function _mvou_asr_bundle(fit::MVContinuousOUResult)
    _validate_ou_theta0(fit.root_mean_mode, fit.theta0)
    if fit.model === :mvOU1 || fit.model === :mvOUM
        return MVOUParameterBundle(theta = vec(fit.theta'), A = fit.A[:, :, 1], Sigma = fit.Sigma[:, :, 1], theta0 = fit.theta0)
    elseif fit.model === :mvOUMV
        return MVOUParameterBundle(
            theta0 = fit.theta0,
            theta = vec(fit.theta'),
            A = fit.A[:, :, 1],
            Sigma = fit.Sigma[:, :, 1],
            Sigma_regimes = fit.Sigma,
        )
    elseif fit.model === :mvOUMA
        return MVOUParameterBundle(
            theta0 = fit.theta0,
            theta = vec(fit.theta'),
            A = fit.A[:, :, 1],
            A_regimes = fit.A,
            Sigma = fit.Sigma[:, :, 1],
        )
    elseif fit.model === :mvOUMVA
        return MVOUParameterBundle(
            theta0 = fit.theta0,
            theta = vec(fit.theta'),
            A = fit.A[:, :, 1],
            A_regimes = fit.A,
            Sigma = fit.Sigma[:, :, 1],
            Sigma_regimes = fit.Sigma,
        )
    end
    throw(ArgumentError("Unsupported multivariate OU ASR model $(fit.model)"))
end

function _mvou_single_segment_kernel(kernel, state, duration, work, rotated)
    p = size(work, 1)
    iszero(duration) && return _mvou_empty_kernel(p)
    factor = _mvou_regime_factor(kernel, state)
    Phi, Q = zeros(p, p), zeros(p, p)
    _mvou_transition_from_factor!(Phi, factor, kernel.decomp, duration)
    diffusion = kernel.diffusion[kernel.shared_A && kernel.shared_Sigma ? 1 : state]
    _mvou_segment_cov!(Q, factor, diffusion, Phi, duration, work, rotated)
    return (Phi = Phi, Q = (Q + Q') / 2)
end

function _mvou_edge_kernel_cache(kernel, segments, start_mean, theta, work, rotated)
    p = length(start_mean)
    nseg = length(segments)
    empty_kernel = _mvou_empty_kernel(p)
    segment_kernel = Vector{typeof(empty_kernel)}(undef, nseg)
    prefix = Vector{typeof(empty_kernel)}(undef, nseg + 1)
    suffix = similar(prefix)
    means = Vector{Vector{Float64}}(undef, nseg + 1)
    prefix[1], means[1] = empty_kernel, start_mean
    for (i, seg) in enumerate(segments)
        segment_kernel[i] = _mvou_single_segment_kernel(kernel, seg.state, seg.length, work, rotated)
        prefix[i + 1] = _mv_kernel_compose(prefix[i], segment_kernel[i])
        means[i + 1] = _mvou_segment_eval_mean(kernel, means[i], theta, seg.state, seg.length, segment_kernel[i].Phi)
    end
    suffix[nseg + 1] = empty_kernel
    for i in nseg:-1:1
        suffix[i] = _mv_kernel_compose(segment_kernel[i], suffix[i + 1])
    end
    return (; segment_kernel, prefix, suffix, means)
end

function _mvou_branch_posterior(
    tree::CompactTree,
    trait::AbstractMatrix{<:Real},
    fit::MVContinuousOUResult;
    edge_segments::Vector{Vector{SimmapSegment}},
)
    prep = _mvou_tree_posterior(tree, trait, fit; edge_segments, keep_context = true)
    prep.success || return prep
    raw_means = if fit.root_mean_mode === :stationary
        raw = MVOUPrecalc(edge_segments = prep.precalc.edge_segments, nregimes = fit.nregimes,
            root_regime = prep.precalc.root_regime, A_decomp = fit.A_decomp, root_mean_mode = :stationary_design)
        _mvou_node_means(tree, prep.bundle, raw)
    else
        prep.node_means
    end
    return merge(prep, (; raw_means))
end
