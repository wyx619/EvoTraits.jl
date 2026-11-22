function _mvoum_family_tree_pruning_asr(
    tree::CompactTree,
    trait::AbstractMatrix{<:Real},
    fit::MVContinuousOUResult,
    edge_segments::Vector{Vector{SimmapSegment}},
)
    fit.success || throw(ArgumentError("$(fit.model) ASR requires a successful fit"))
    fit.model in (:mvOUM, :mvOUMV, :mvOUMA, :mvOUMVA) ||
        throw(ArgumentError("OUM-family ASR supports mvOUM, mvOUMV, mvOUMA, and mvOUMVA"))
    prep = _mvou_tree_posterior(tree, trait, fit; edge_segments, keep_context = false)
    return _mv_asr_result(tree, prep.centered, prep.post, fit.model, zeros(prep.p);
        node_means = prep.node_means)
end
