function _mvou_node_rows(ws::MVOUWhiteningWorkspace, node)
    r, k = ws.node_nrows[node], ws.node_nexact[node]
    return (R = @view(ws.node_factor[node][1:r, :]), z = @view(ws.node_values[node][1:r, 1]),
        exact = @view(ws.node_exact[1:k, node]))
end

function _mvou_rows_to_parent(rows, Phi, Q, deterministic::Bool)
    (isempty(rows.z) || deterministic) && return rows
    R, z = rows.R * Phi, copy(rows.z)
    r = length(z)
    covariance = _mvou_row_covariance!(zeros(r, r), zeros(size(rows.R)), rows.R, Q, length(rows.exact))
    L = cholesky!(Symmetric(covariance)).L
    ldiv!(L, R)
    ldiv!(L, z)
    return (; R, z, exact = Int[])
end

function _mvou_condition_rows(mean, covariance, rows)
    (isempty(rows.z) || (isempty(rows.exact) && iszero(covariance))) &&
        return (mean = mean, cov = covariance)
    R, z, k = rows.R, rows.z, length(rows.exact)
    cross = R * covariance
    innovation = cross * R'
    for i in k+1:length(z)
        innovation[i, i] += 1.0
    end
    gain = (cholesky!(Symmetric(innovation)) \ cross)'
    m = mean + gain * (z - R * mean)
    # Joseph form avoids subtracting nearly equal covariance matrices.
    M = I - gain * R
    K = @view gain[:, k+1:end]
    C = M * covariance * M' + K * K'
    for (i, j) in enumerate(rows.exact)
        m[j] = z[i]
        @views fill!(C[j, :], 0.0)
        @views fill!(C[:, j], 0.0)
    end
    return (mean = m, cov = (C + C') / 2)
end

function _mvou_whitened_posterior(tree, centered, branch, precalc, root_cov; keep_context::Bool)
    p = size(centered, 2)
    ws = _mvou_whitening_workspace(tree, p, 0)
    full_mean = Vector{Vector{Float64}}(undef, tree.nnodes)
    full_cov = Vector{Matrix{Float64}}(undef, tree.nnodes)
    outside_mean = similar(full_mean)
    outside_cov = similar(full_cov)
    edge_context_mean = Vector{Vector{Float64}}(undef, keep_context ? tree.nedges : 0)
    edge_context_cov = Vector{Matrix{Float64}}(undef, keep_context ? tree.nedges : 0)
    outside_mean[tree.root] = zeros(p)
    outside_cov[tree.root] = root_cov
    try
        _mvou_whiten_fixed_mean!(ws, tree, centered, branch, precalc, root_cov)
        for node in tree.preorder
            outside = (mean = outside_mean[node], cov = outside_cov[node])
            post = _mvou_condition_rows(outside.mean, outside.cov, _mvou_node_rows(ws, node))
            full_mean[node], full_cov[node] = post.mean, post.cov
            tree.is_tip[node] && continue
            left, right = tree.first_child_edge[node], tree.last_child_edge[node]
            for (edge, sibling) in ((left, right), (right, left))
                sibling_rows = _mvou_rows_to_parent(_mvou_node_rows(ws, tree.child_of_edge[sibling]),
                    @view(branch.Phi[:, :, sibling]), @view(branch.Q[:, :, sibling]),
                    iszero(precalc.branch_lengths[sibling]))
                context = _mvou_condition_rows(outside.mean, outside.cov, sibling_rows)
                if keep_context
                    edge_context_mean[edge], edge_context_cov[edge] = context.mean, context.cov
                end
                pred = _mvou_edge_predict_to_child(context.mean, context.cov,
                    @view(branch.Phi[:, :, edge]), @view(branch.Q[:, :, edge]))
                child = tree.child_of_edge[edge]
                outside_mean[child], outside_cov[child] = pred.mean, pred.cov
            end
        end
    catch err
        err isa PosDefException || rethrow()
        return (success = false,)
    end
    return (; success = true, full_mean, full_cov, edge_context_mean, edge_context_cov, whitening = ws)
end

function _mvou_tree_posterior(tree, trait, fit; edge_segments = nothing, keep_context::Bool)
    data = _validate_multivariate_trait(tree, trait)
    p = size(data, 2)
    p == fit.ntraits || throw(ArgumentError("Trait dimension does not match fit"))
    spec = _mvou_spec_with_root(fit.model; A_decomp = fit.A_decomp,
        root_mean_mode = fit.root_mean_mode, root_cov_mode = fit.root_cov_mode)
    precalc = _mvou_precalc(tree, spec; edge_segments)
    _mvou_validate_exact_observations(tree, data, precalc)
    bundle = _mvou_asr_bundle(fit)
    node_means = _mvou_node_means(tree, bundle, precalc)
    centered = copy(data)
    for (i, tip) in enumerate(tree.tip_ids)
        @views centered[i, :] .-= node_means[tip]
    end
    branch = _mvou_kernel_cache(precalc, _mvou_kernel_blocks(bundle)...)
    post = _mvou_whitened_posterior(tree, centered, branch, precalc,
        _mvou_root_covariance(precalc, bundle); keep_context)
    return (; success = post.success, post, bundle, node_means, precalc, p, centered)
end
