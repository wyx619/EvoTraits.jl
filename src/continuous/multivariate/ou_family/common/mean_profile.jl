struct MVOUWhiteningWorkspace
    node_factor::Vector{Matrix{Float64}}
    node_values::Vector{Matrix{Float64}}
    node_nrows::Vector{Int}
    node_nexact::Vector{Int}
    node_exact::Matrix{Int}
    stack_factor::Matrix{Float64}
    stack_values::Matrix{Float64}
    stack_exact::Vector{Int}
    free_columns::Vector{Int}
    covariance::Matrix{Float64}
    product::Matrix{Float64}
    design::Matrix{Float64}
    response::Vector{Float64}
end

function _mvou_whitening_workspace(tree::CompactTree, p::Integer, q::Integer)
    return MVOUWhiteningWorkspace(
        [zeros(p, p) for _ in 1:tree.nnodes],
        [zeros(p, q + 1) for _ in 1:tree.nnodes],
        zeros(Int, tree.nnodes), zeros(Int, tree.nnodes), zeros(Int, p, tree.nnodes),
        zeros(2p, p), zeros(2p, q + 1), zeros(Int, 2p), zeros(Int, p),
        zeros(p, p), zeros(p, p), zeros(tree.ntips * p, q), zeros(tree.ntips * p),
    )
end

mutable struct MVOUFixedMeanWorkspace
    designs::Vector{Matrix{Float64}}
    design_work::Matrix{Float64}
    transition_work::Matrix{Float64}
    cached_A::Matrix{Float64}
    cached_A_regimes::Array{Float64,3}
    design_valid::Bool
    edge_Phi::Array{Float64,3}
    edge_Q::Array{Float64,3}
    whitening::MVOUWhiteningWorkspace
    transition_caches::Union{Nothing,Vector{MVOUTransitionCache}}
end

function _mvou_fixed_mean_workspace(tree::CompactTree, p::Integer, q::Integer;
    nregimes::Integer, transition_caches = nothing)
    return MVOUFixedMeanWorkspace(
        [zeros(p, q) for _ in 1:tree.nnodes], zeros(p, q), zeros(p, p),
        zeros(p, p), zeros(p, p, nregimes), false,
        zeros(p, p, tree.nedges), zeros(p, p, tree.nedges),
        _mvou_whitening_workspace(tree, p, q),
        transition_caches,
    )
end

@inline function _mvou_design_matches(ws::MVOUFixedMeanWorkspace, bundle)
    return ws.design_valid && isequal(ws.cached_A, bundle.A) &&
        (isempty(bundle.A_regimes) || isequal(ws.cached_A_regimes, bundle.A_regimes))
end

function _mvou_fixed_mean_designs!(ws::MVOUFixedMeanWorkspace, tree, bundle, precalc)
    _mvou_design_matches(ws, bundle) && return ws.designs
    _mvou_mean_designs!(ws.designs, ws.design_work, ws.transition_work, tree, bundle, precalc;
        transition_caches = ws.transition_caches)
    if !isempty(bundle.A_regimes)
        copyto!(ws.cached_A_regimes, bundle.A_regimes)
    end
    copyto!(ws.cached_A, bundle.A)
    ws.design_valid = true
    return ws.designs
end

function _mvou_validate_exact_observations(tree, data, precalc)
    any(iszero, precalc.branch_lengths) || return nothing
    component = collect(1:tree.nnodes)
    for parent in tree.preorder
        tree.is_tip[parent] && continue
        for edge in tree.first_child_edge[parent]:tree.last_child_edge[parent]
            if iszero(precalc.branch_lengths[edge])
                component[tree.child_of_edge[edge]] = component[parent]
            end
        end
    end
    seen = falses(size(data, 2), tree.nnodes)
    for (i, tip) in enumerate(tree.tip_ids), j in axes(data, 2)
        isnan(data[i, j]) && continue
        node = component[tip]
        node == tree.root && precalc.root_cov_mode === :fixed &&
            throw(ArgumentError("A tip observes trait $j at the fixed root through zero-length branches; the joint likelihood is singular"))
        seen[j, node] &&
            throw(ArgumentError("Zero-length branches give repeated exact observations of trait $j at node $node; the joint likelihood is singular"))
        seen[j, node] = true
    end
    return nothing
end

function _mvou_mean_emit_rows!(ws::MVOUWhiteningWorkspace, values, first_row::Int)
    for row in axes(values, 1)
        target = first_row + row
        ws.response[target] = values[row, 1]
        @views ws.design[target, :] .= values[row, 2:end]
    end
    return first_row + size(values, 1)
end

# The first exact rows have no independent measurement noise.
function _mvou_row_covariance!(cov, work, R, Q, exact)
    mul!(work, R, Q)
    mul!(cov, work, R')
    for i in exact+1:size(R, 1)
        cov[i, i] += 1.0
    end
    return cov
end

function _mvou_stage_tip_rows!(ws, tree, data, designs)
    for (i, tip) in enumerate(tree.tip_ids)
        R, values = ws.node_factor[tip], ws.node_values[tip]
        r = 0
        for j in axes(data, 2)
            y = data[i, j]
            isnan(y) && continue
            r += 1
            ws.node_exact[r, tip] = j
            @views fill!(R[r, :], 0.0)
            R[r, j] = 1.0
            values[r, 1] = y
            if designs !== nothing
                @views values[r, 2:end] .= designs[tip][j, :]
            end
        end
        ws.node_nrows[tip] = ws.node_nexact[tip] = r
    end
end

function _mvou_compress_rows!(ws, node, count, nrows)
    R, values = ws.node_factor[node], ws.node_values[node]
    F = @view ws.stack_factor[1:count, :]
    z = @view ws.stack_values[1:count, :]
    exact = @view ws.stack_exact[1:count]
    p, k = size(R, 2), 0
    # Move exact coordinates to the front before orthogonal elimination.
    if any(!iszero, exact)
        for row in eachindex(exact)
            iszero(exact[row]) && continue
            k += 1
            exact[k], exact[row] = exact[row], exact[k]
            if k != row
                for j in axes(z, 2)
                    z[k, j], z[row, j] = z[row, j], z[k, j]
                end
                for j in axes(F, 2)
                    F[k, j], F[row, j] = F[row, j], F[k, j]
                end
            end
        end
    end
    ws.node_nexact[node] = k
    @views ws.node_exact[1:k, node] .= exact[1:k]
    @views copyto!(values[1:k, :], z[1:k, :])
    @views copyto!(R[1:k, :], F[1:k, :])
    for j in 1:k, row in k+1:count
        weight = F[row, exact[j]]
        for col in axes(z, 2)
            z[row, col] = muladd(-weight, z[j, col], z[row, col])
        end
    end
    nfree = 0
    for j in 1:p
        j in @view(exact[1:k]) && continue
        nfree += 1
        ws.free_columns[nfree] = j
        if nfree != j
            for i in k+1:count
                F[i, nfree] = F[i, j]
            end
        end
    end
    retained = min(count - k, nfree)
    if retained > 0
        qrf = qr!(@view F[k+1:count, 1:nfree])
        lmul!(qrf.Q', @view z[k+1:count, :])
        rows = k+1:k+retained
        @views values[rows, :] .= z[rows, :]
        @views fill!(R[rows, :], 0.0)
        upper = qrf.R
        for j in 1:nfree, i in 1:retained
            R[k+i, ws.free_columns[j]] = upper[i, j]
        end
    end
    ws.node_nrows[node] = k + retained
    return _mvou_mean_emit_rows!(ws, @view(z[k+retained+1:count, :]), nrows)
end

# Orthogonal contrasts whiten observations and their mean columns together.
# Each node passes at most p rows: exact coordinates and noisy residual rows.
function _mvou_whiten_fixed_mean!(ws::MVOUWhiteningWorkspace, tree, data, branch, precalc, root_cov; designs = nothing)
    _mvou_stage_tip_rows!(ws, tree, data, designs)
    nrows, logdet = 0, 0.0
    for node in tree.postorder_internal
        count = 0
        for edge in tree.first_child_edge[node]:tree.last_child_edge[node]
            child = Int(tree.child_of_edge[edge])
            r, k = ws.node_nrows[child], ws.node_nexact[child]
            r == 0 && continue
            R = @view ws.node_factor[child][1:r, :]
            rows = count+1:count+r
            F, z = @view(ws.stack_factor[rows, :]), @view(ws.stack_values[rows, :])
            @views copyto!(z, ws.node_values[child][1:r, :])
            @views fill!(ws.stack_exact[rows], 0)
            if iszero(precalc.branch_lengths[edge])
                copyto!(F, R)
                @views ws.stack_exact[count+1:count+k] .= ws.node_exact[1:k, child]
            else
                Phi, Q = @view(branch.Phi[:, :, edge]), @view(branch.Q[:, :, edge])
                mul!(F, R, Phi)
                C = @view ws.covariance[1:r, 1:r]
                _mvou_row_covariance!(C, @view(ws.product[1:r, :]), R, Q, k)
                factor = cholesky!(Symmetric(C))
                logdet += _mvou_logdet_chol(factor)
                ldiv!(factor.L, F)
                ldiv!(factor.L, z)
            end
            count += r
        end
        nrows = _mvou_compress_rows!(ws, node, count, nrows)
    end
    root = Int(tree.root)
    r, k = ws.node_nrows[root], ws.node_nexact[root]
    z = @view ws.stack_values[1:r, :]
    @views copyto!(z, ws.node_values[root][1:r, :])
    if r > 0 && !iszero(root_cov)
        R = @view ws.node_factor[root][1:r, :]
        C = @view ws.covariance[1:r, 1:r]
        _mvou_row_covariance!(C, @view(ws.product[1:r, :]), R, root_cov, k)
        factor = cholesky!(Symmetric(C))
        logdet += _mvou_logdet_chol(factor)
        ldiv!(factor.L, z)
    elseif k > 0
        throw(ArgumentError("Exact observations at a fixed root give a singular joint likelihood"))
    end
    return (nrows = _mvou_mean_emit_rows!(ws, z, nrows), logdet = logdet)
end

function _mvou_profile_fixed_mean(tree, data, bundle, precalc, spec,
    workspace::Union{Nothing,MVOUFixedMeanWorkspace} = nothing; diagnostics::Bool = false)
    p = size(data, 2)
    q = _mvou_mean_ncoefficients(spec, p, precalc.nregimes)
    ws = workspace === nothing ? _mvou_fixed_mean_workspace(tree, p, q; nregimes = precalc.nregimes) : workspace
    caches = ws.transition_caches
    reuse_phi = caches !== nothing && _mvou_design_matches(ws, bundle)
    if caches !== nothing && !reuse_phi
        check_regimes = ws.design_valid && !isempty(bundle.A_regimes)
        for (r, cache) in enumerate(caches)
            if check_regimes && isequal(view(ws.cached_A_regimes, :, :, r), view(bundle.A_regimes, :, :, r))
                continue
            end
            fill!(cache.phi_valid, false)
            fill!(cache.increment_valid, false)
        end
        # Invalidate the old A before overwriting the kernels, including on failure.
        ws.design_valid = false
    end
    branch = _mvou_fill_kernels!(ws.edge_Phi, ws.edge_Q, precalc, _mvou_kernel_blocks(bundle)...;
        reuse_phi, transition_caches = caches)
    designs = _mvou_fixed_mean_designs!(ws, tree, bundle, precalc)
    root_cov = _mvou_root_covariance(precalc, bundle)
    white = ws.whitening
    nrows, logdet = _mvou_whiten_fixed_mean!(white, tree, data, branch, precalc, root_cov; designs)
    design, response = @view(white.design[1:nrows, :]), @view(white.response[1:nrows])
    factor = qr!(design)
    lmul!(factor.Q', response)
    decomposition = svd(Matrix(factor.R); full = false)
    spectrum = decomposition.S
    threshold = isempty(spectrum) ? 0.0 : sqrt(eps(Float64)) * first(spectrum)
    rank = count(>(threshold), spectrum)
    coefficients = zeros(q)
    leading = @view response[1:size(decomposition.U, 1)]
    U = @view decomposition.U[:, 1:rank]
    projection = U' * leading
    coefficients .= (@view decomposition.Vt[1:rank, :])' * (projection ./ spectrum[1:rank])
    mul!(leading, U, projection, -1.0, 1.0)
    loglik = -0.5 * (sum(abs2, response) + logdet + nrows * log(2pi))
    info = diagnostics ? OUMeanDiagnostics(rank = rank, ncoefficients = q,
        singular_values = copy(spectrum),
        identifiable = [sum(abs2, @view(decomposition.Vt[1:rank, j])) >= 1.0 - 1e-8 for j in 1:q],
        condition_number = rank == q ? first(spectrum) / last(spectrum) : Inf) : nothing
    return (success = isfinite(loglik), loglik = loglik, theta = coefficients, theta0 = nothing,
        mean_diagnostics = info)
end
