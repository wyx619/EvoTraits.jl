function tip_error_reference_affine(tree, simmap, fit, edge, duration=tree.edge_length[edge])
    single = fit isa ContinuousFitResult
    segments = single ? (SimmapSegment(state=1, length=tree.edge_length[edge]),) : simmap.edge_segments[edge]
    start = tree.dist_from_root[tree.parent_of_edge[edge]]
    a, b, v = 1.0, 0.0, 0.0
    for seg in segments
        dt = min(duration, seg.length)
        dt <= 0 && break
        r = seg.state
        sigma = single ? fit.sigma2 : fit.sigma2[min(r, length(fit.sigma2))]
        alpha = single || isempty(fit.alpha_regimes) ? fit.alpha : fit.alpha_regimes[r]
        if isfinite(alpha)
            optimum = single ? fit.theta : fit.theta_regimes[r]
            phi = exp(-alpha * dt)
            b = phi * b + (1 - phi) * optimum
            v = phi^2 * v + sigma * (-expm1(-2alpha * dt)) / (2alpha)
            a *= phi
        else
            beta = fit.model === :EB ? fit.beta : fit.model === :EBM ? fit.beta_regimes[r] : 0.0
            v += sigma * (beta == 0 ? dt : exp(beta * start) * expm1(beta * dt) / beta)
        end
        duration -= dt
        start += dt
    end
    return (; a, b, v)
end

function tip_error_dense_reference(tree, y, simmap, fit)
    # Build covariance directly from independent innovations at the nodes.
    independent = zeros(tree.nnodes, tree.nnodes)
    means = zeros(tree.nnodes)
    root = tree.root
    profile_root = fit.model in (:BM1, :BMM, :EB, :EBM)
    if !profile_root
        means[root] = fit isa ContinuousFitResult ? fit.theta : fit.theta_regimes[simmap.root_state]
        if fit.root_cov_mode === :random
            sigma = fit isa ContinuousFitResult ? fit.sigma2 : only(fit.sigma2)
            independent[root, root] = sqrt(sigma / (2fit.alpha))
        end
    end
    for parent in tree.preorder
        tree.is_tip[parent] && continue
        for edge in tree.first_child_edge[parent]:tree.last_child_edge[parent]
            child = tree.child_of_edge[edge]
            p = tip_error_reference_affine(tree, simmap, fit, edge)
            means[child] = p.a * means[parent] + p.b
            independent[child, :] .= p.a .* independent[parent, :]
            independent[child, child] = sqrt(p.v)
        end
    end
    covariance = independent * independent'
    selected = findall(!isnan, y)
    observed = tree.tip_ids[selected]
    factor = cholesky(Symmetric(covariance[observed, observed] + fit.nuisance_variance * I))
    weights = factor \ ones(length(observed))
    intercept_precision = sum(weights)
    root_offset = profile_root ? dot(weights, y[selected]) / intercept_precision : 0.0
    residual = y[selected] .- means[observed] .- root_offset
    cross = covariance[:, observed]
    loglik = -(dot(residual, factor \ residual) + logdet(factor) + length(observed) * log(2pi)) / 2
    estimates = means .+ root_offset .+ cross * (factor \ residual)
    variances = diag(covariance - cross * (factor \ cross'))
    if profile_root
        variances .+= (1 .- cross * weights).^2 ./ intercept_precision
    end
    return (; loglik, estimates, variances, covariance, means, observed, factor, residual,
        profile_root, root_offset, weights, intercept_precision)
end

@testset "Univariate observation-error likelihood and reconstruction" begin
    mapped = read_simmap(
        "((a:{open,0.25:closed,0.75},b:{open,1}):{open,2},(c:{closed,2},d:{closed,2}):{open,0.5:closed,0.5});";
        rev_order=false, state_order=["open", "closed"])
    tree, simmap = mapped.tree, mapped.simmap
    sigmas, alphas, betas, theta = [0.7, 1.3], [0.4, 0.9], [-0.3, -0.15], [0.25, -0.4]
    evaluations = (
        (bm1_LL, (0.7,), (;)),
        (bmm_LL, (simmap, sigmas), (;)),
        (eb_LL, (0.7, -0.3), (;)),
        (ebm_LL, (simmap, sigmas, betas), (;)),
        (ou1_LL, (0.4, 0.7, 0.25), (; root_cov_mode=:fixed)),
        (ou1_LL, (0.4, 0.7, 0.25), (; root_cov_mode=:random)),
        (oum_LL, (simmap, 0.4, 0.7, theta), (; root_cov_mode=:random)),
        (oumv_LL, (simmap, 0.4, sigmas, theta), (;)),
        (ouma_LL, (simmap, alphas, 0.7, theta), (;)),
        (oumva_LL, (simmap, alphas, sigmas, theta), (;)),
    )
    y = [0.4, -0.7, 1.2, 0.1]
    for (likelihood, args, options) in evaluations, values in (y, [0.4, NaN, 1.2, 0.1])
        fit = likelihood(tree, values, args...; options..., nuisance=0.55)
        reference = tip_error_dense_reference(tree, values, simmap, fit)
        plain = likelihood(tree, values, args...; options...)
        zero = likelihood(tree, values, args...; options..., nuisance=0.0)
        @test fit.success && fit.nuisance == 0.55
        @test fit.nuisance_variance == abs2(fit.nuisance)
        @test fit.loglik ≈ reference.loglik atol=1e-11
        @test fit.root_state ≈ reference.estimates[tree.root] atol=1e-11
        @test fit.nparams == plain.nparams + 1
        @test fit.aic ≈ 2fit.nparams - 2fit.loglik
        @test plain.nuisance === nothing && plain.nuisance_variance == 0.0
        @test zero.loglik == plain.loglik && zero.nparams == fit.nparams

        node = estim_node(tree, values, fit; edge_segments=simmap.edge_segments)
        @test node.success
        @test node.all_node_estimates ≈ reference.estimates atol=1e-11
        @test node.all_node_variances ≈ reference.variances atol=1e-11
        @test node.tip_observed == .!isnan.(values)
        @test all(>(0), node.tip_variances)
        if fit.model in (:EBM, :OUMVA)
            branch = estim_branch_for_simmap(tree, values, fit, simmap)
            @test branch.success
            tip = tree.tip_ids[findfirst(==("a"), tree.tip_labels)]
            edge = findfirst(==(tip), tree.child_of_edge)
            first_row, last_row = findfirst(==(edge), branch.edge_ids), findlast(==(edge), branch.edge_ids)
            @test branch.end_estimates[last_row] ≈ node.all_node_estimates[tip]
            @test branch.end_variances[last_row] ≈ node.all_node_variances[tip]

            # Conditional moments at an interior point of a terminal edge.
            parent = tree.parent_of_edge[edge]
            p = tip_error_reference_affine(tree, simmap, fit, edge, branch.branch_midpoint[first_row])
            whole = tip_error_reference_affine(tree, simmap, fit, edge)
            cross = p.a .* reference.covariance[parent, reference.observed]
            tip_pos = findfirst(==(tip), reference.observed)
            tip_pos === nothing || (cross[tip_pos] += p.v * whole.a / p.a)
            m = p.a * reference.means[parent] + p.b + reference.root_offset + dot(cross, reference.factor \ reference.residual)
            v = p.a^2 * reference.covariance[parent, parent] + p.v - dot(cross, reference.factor \ cross)
            if reference.profile_root
                v += abs2(1 - dot(cross, reference.weights)) / reference.intercept_precision
            end
            @test branch.midpoint_estimates[first_row] ≈ m atol=1e-11
            @test branch.midpoint_variances[first_row] ≈ v atol=1e-11
        end
    end

    # Nesting with the environmental alternative uses the same error assumption.
    env = EnvCurve([0., 3.], [0., 1.])
    @test t_env_LL(mapped, y, env, sigmas, zeros(2); nuisance=0.55).loglik ≈
        bmm_LL(tree, y, simmap, sigmas; nuisance=0.55).loglik atol=1e-11
    @test ebm_LL(tree, y, simmap.edge_segments, sigmas, -0.2; nuisance=0.55).loglik ==
        ebm_LL(tree, y, simmap, sigmas, [-0.2, -0.2]; nuisance=0.55).loglik

    # Verify that OU mean profiling uses the noisy covariance, too.
    spec = EvoTraits.ou_spec(:OUMVA)
    cache = EvoTraits._prepare_oum_edge_cache(tree, simmap.edge_segments)
    context = EvoTraits._ou_prepare_context(tree, y, spec, cache)
    fit = EvoTraits._ou_profile_parameters(context, vcat(alphas, sigmas), EvoTraits.OUMeanWorkspace(context);
        tip_variance=0.55^2)
    theta_columns = [tip_error_dense_reference(tree, y, simmap,
        oumva_LL(tree, y, simmap, alphas, sigmas, basis; nuisance=0.55)) for basis in ([1., 0.], [0., 1.])]
    design = hcat((column.means[tree.tip_ids] for column in theta_columns)...)
    factor = first(theta_columns).factor
    @test fit.profile.success
    @test fit.bundle.theta ≈ (design' * (factor \ design)) \ (design' * (factor \ y)) atol=1e-11

    fits = (
        (fit_bm1, (), (; max_iterations=60), bm1_LL, f -> (f.sigma2,)),
        (fit_bmm, (simmap,), (; max_iterations=60), bmm_LL, f -> (simmap, f.sigma2)),
        (fit_eb, (), (; max_iterations=60), eb_LL, f -> (f.sigma2, f.beta)),
        (fit_ebm, (simmap,), (; max_iterations=20), ebm_LL, f -> (simmap, f.sigma2, f.beta_regimes)),
        (fit_ou1, (), (; rough=20, polish=20), ou1_LL, f -> (f.alpha, f.sigma2, f.theta)),
        (fit_oum, (simmap,), (; rough=20, polish=20), oum_LL, f -> (simmap, f.alpha, only(f.sigma2), f.theta_regimes)),
        (fit_oumv, (simmap,), (; rough=20, polish=20), oumv_LL, f -> (simmap, f.alpha, f.sigma2, f.theta_regimes)),
        (fit_ouma, (simmap,), (; rough=20, polish=20), ouma_LL, f -> (simmap, f.alpha_regimes, only(f.sigma2), f.theta_regimes)),
        (fit_oumva, (simmap,), (; rough=20, polish=20, upper_bound=4.0), oumva_LL,
            f -> (simmap, f.alpha_regimes, f.sigma2, f.theta_regimes)),
    )
    for (method, args, options, likelihood, parameters) in fits
        fit = method(tree, y, args...; options..., error=:nuisance)
        @test fit.success && isfinite(fit.nuisance) && fit.nuisance >= 0
        stored = likelihood(tree, y, parameters(fit)...; nuisance=fit.nuisance)
        @test fit.loglik ≈ stored.loglik atol=1e-9
        @test fit.nparams == stored.nparams
        @test_throws ArgumentError method(tree, y, args...; options..., error=:invalid)
        if fit.model === :OUMVA
            @test maximum(fit.alpha_regimes) <= 4.0 && maximum(fit.sigma2) <= 4.0
        end
    end
    for value in (-0.1, Inf, NaN, floatmax(Float64))
        @test_throws ArgumentError bm1_LL(tree, y, 0.7; nuisance=value)
    end
    @test_throws ArgumentError fit_bm1(tree, [0.4, NaN, NaN, NaN]; error=:nuisance)
end

@testset "Nuisance parameter estimates and comparison" begin
    tree = EvoTraits._parse_load_tree_text("((a:0.001,b:0.001):1,(c:0.001,d:0.001):1);")
    y = [-1.0, 1.0, 3.0, 5.0]
    fit = fit_bm1(tree, y; error=:nuisance, rel_tol=1e-9)
    @test fit.success && fit.converged
    # The two independent contrast scales are 2 (within) and 8 (between).
    @test fit.sigma2 ≈ 3.0 atol=1e-3
    @test fit.nuisance_variance ≈ 1.997 atol=1e-3
    @test fit.nparams == 3
    @test occursin("nuisance:", sprint(show, MIME"text/plain"(), fit))
    zero = fit_bm1(tree, [-0.001, 0.001, 3.999, 4.001]; error=:nuisance)
    @test zero.success && zero.nuisance == 0.0

    plain = fit_bm1(tree, y)
    explicit_default = fit_bm1(tree, y; error=:NA)
    @test explicit_default.loglik == plain.loglik
    @test explicit_default.sigma2 == plain.sigma2
    @test explicit_default.nuisance === nothing && explicit_default.nparams == 2

    data = DataFrame(taxon=reverse(tree.tip_labels), height=reverse(y))
    from_table = fit_bm1(tree, data; error=:nuisance, rel_tol=1e-9, trait_col=:height)
    @test from_table.loglik == fit.loglik
    @test from_table.nuisance == fit.nuisance

    candidates = [
        ContinuousModelCandidate(name=:plain, model=:BM1),
        ContinuousModelCandidate(name=:noisy, model=:BM1, kwargs=(error=:nuisance, rel_tol=1e-9)),
    ]
    comparison = fit_compare(tree, y, candidates; reconstruct=true)
    @test comparison.best_name === :noisy
    @test comparison.best_fit.nuisance == fit.nuisance
    @test comparison.asr.success && all(>(0), comparison.asr.tip_variances)
end
