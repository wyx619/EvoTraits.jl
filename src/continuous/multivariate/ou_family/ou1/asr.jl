function _mvou1_tree_pruning_profile(
    tree::CompactTree,
    trait::AbstractMatrix{<:Real},
    bundle::MVOUParameterBundle,
    precalc::MVOUPrecalc,
    workspace::Union{Nothing, MVProfileWorkspace} = nothing,
)
    data = _validate_multivariate_trait(tree, trait)
    _validate_binary_tree(tree)
    _validate_ultrametric_tree(tree)
    p = size(data, 2)
    size(bundle.A, 1) == size(bundle.A, 2) == p || throw(ArgumentError("A dimensions must match trait dimension"))
    size(bundle.Sigma, 1) == size(bundle.Sigma, 2) == p || throw(ArgumentError("Sigma dimensions must match trait dimension"))
    length(bundle.theta) == p || throw(ArgumentError("theta length must match trait dimension"))

    try
        if precalc.A_decomp === :cholesky
            cholesky(Symmetric(bundle.A))
        else
            vals = eigvals(Matrix{Float64}(bundle.A))
            all(z -> real(z) > 0.0, vals) || throw(ArgumentError("A must have eigenvalues with positive real parts"))
        end
        cholesky(Symmetric(bundle.Sigma))
    catch
        return (success = false, loglik = -Inf)
    end

    means = _mvou_node_means(tree, bundle, precalc)
    centered = copy(data)
    for (i, tip) in enumerate(tree.tip_ids)
        @views centered[i, :] .-= means[tip]
    end
    branch = _mvou_branch_cache(precalc, bundle.A, bundle.Sigma)
    return _mv_recursive_profile(
        tree,
        centered,
        branch.Phi,
        branch.Q;
        root_mean = zeros(Float64, p),
        root_cov = _mvou_root_covariance(precalc, bundle),
        workspace = workspace,
        edge_Qinv = branch.Qinv,
        edge_logdet_Q = branch.logdet_Q,
    )
end


function _mvou1_tree_pruning_asr(
    tree::CompactTree,
    trait::AbstractMatrix{<:Real},
    fit::MVContinuousOUResult,
)
    fit.success || throw(ArgumentError("mvOU1 ASR requires a successful fit"))
    prep = _mvou_tree_posterior(tree, trait, fit; keep_context = false)
    return _mv_asr_result(tree, prep.centered, prep.post, fit.model, zeros(prep.p);
        node_means = prep.node_means)
end

