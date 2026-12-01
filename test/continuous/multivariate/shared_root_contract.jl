using Test, EvoTraits, LinearAlgebra, Random

function _shared_root_fixture(p = 2)
    tree = sim_yule_tree(12; tree_height = 1.0, rng = MersenneTwister(2911))
    segments = [[SimmapSegment(state = 2, length = 0.3t),
        SimmapSegment(state = 1 + e % 2, length = 0.25t),
        SimmapSegment(state = 1 + (e + 1) % 2, length = 0.45t)]
        for (e, t) in enumerate(tree.edge_length)]
    return tree, segments, randn(MersenneTwister(2912), tree.ntips, p)
end

# Dense propagation and conditioning are confined to these small test trees.
function _shared_root_oracle(tree, data, segments, A, Sigma, mode, covariance_mode; ou1 = false)
    p, k = size(data, 2), ou1 ? 1 : 2
    q = p * k
    block(n) = ((Int(n) - 1) * p + 1):(Int(n) * p)
    W, C = zeros(tree.nnodes * p, q), zeros(tree.nnodes * p, tree.nnodes * p)
    root = block(tree.root)
    columns = (((ou1 ? 0 : 1) * p + 1):(k * p))
    if mode === :regime || ou1
        W[root, columns] .= Matrix{Float64}(I, p, p)
    end
    stationary = reshape((kron(Matrix{Float64}(I, p, p), A) +
        kron(A, Matrix{Float64}(I, p, p))) \ vec(Sigma), p, p)
    covariance_mode === :random && (C[root, root] .= stationary)
    for parent in tree.preorder
        tree.is_tip[parent] && continue
        for edge in tree.first_child_edge[parent]:tree.last_child_edge[parent]
            child, ancestor = block(tree.child_of_edge[edge]), block(parent)
            F, Q, D = Matrix{Float64}(I, p, p), zeros(p, p), zeros(p, q)
            parts = ou1 ? [SimmapSegment(state = 1, length = tree.edge_length[edge])] : segments[edge]
            for seg in parts
                E = exp(seg.length * [-A Sigma; zeros(p, p) A'])
                Phi = E[1:p, 1:p]
                Q = Phi * Q * Phi' + E[1:p, (p + 1):end] * Phi'
                F = Phi * F
                D = Phi * D
                cols = ((Int(seg.state) - 1) * p + 1):(Int(seg.state) * p)
                D[:, cols] .+= Matrix{Float64}(I, p, p) - Phi
            end
            W[child, :] .= F * W[ancestor, :] + D
            C[child, :] .= F * C[ancestor, :]
            C[:, child] .= C[child, :]'
            C[child, child] .= F * C[ancestor, ancestor] * F' + Q
        end
    end
    if mode === :stationary && !ou1
        W[root, ((k - 1) * p + 1):(k * p)] .= A
        for row in axes(W, 1)
            @views W[row, :] ./= sum(W[row, :])
        end
    end
    observed, response = Int[], Float64[]
    for (i, tip) in enumerate(tree.tip_ids), j in 1:p
        isnan(data[i, j]) && continue
        push!(observed, first(block(tip)) + j - 1)
        push!(response, data[i, j])
    end
    factor = cholesky(Symmetric(C[observed, observed]))
    X, y = factor.L \ W[observed, :], factor.L \ response
    coefficients = pinv(X; rtol = sqrt(eps())) * y
    return (; W, C, observed, response, factor, X, y, coefficients, p, k, block)
end

function _shared_root_fixed(tree, data, segments, A, Sigma, mode, covariance_mode, coefficients; ou1 = false, A_decomp = :cholesky)
    p, k = size(data, 2), ou1 ? 1 : 2
    theta = permutedims(reshape(coefficients[1:(k * p)], p, k))
    kwargs = (; root_mean_mode = mode, root_cov_mode = covariance_mode, A_decomp)
    return ou1 ? mvou1_LL(tree, data, A, Sigma, vec(theta); kwargs...) :
        mvoum_LL(tree, data, segments, A, Sigma, theta; kwargs...)
end

@testset "Shared OU root likelihood, GLS and Gaussian ASR" begin
    for p in (1, 2, 3), ou1 in (false, true), mode in (:regime, :stationary),
        covariance_mode in (:fixed, :random), missing in (false, true),
        decomposition in (p == 2 ? (:cholesky, :decomposable_positive, :upper, :lower) : (:cholesky,))
        tree, segments, data = _shared_root_fixture(p)
        missing && (data[1, 1] = NaN; data[3, :] .= NaN)
        A = Matrix(Diagonal(collect(range(0.45, 1.15; length = p + 1))[1:p])) .+ 0.07
        if decomposition in (:decomposable_positive, :upper)
            A = [0.45 0.12; 0.0 0.8]
        elseif decomposition === :lower
            A = [0.45 0.0; -0.12 0.8]
        end
        Sigma = Matrix{Float64}(I, p, p) .* 0.5 .+ 0.06
        oracle = _shared_root_oracle(tree, data, segments, A, Sigma, mode, covariance_mode; ou1)
        spec = EvoTraits._mvou_public_spec(ou1 ? :mvOU1 : :mvOUM;
            root_mean_mode = mode, root_cov_mode = covariance_mode, A_decomp = decomposition)
        precalc = EvoTraits._mvou_precalc(tree, spec; edge_segments = ou1 ? nothing : segments)
        bundle = EvoTraits.MVOUParameterBundle(theta = zeros(p * oracle.k), A = A, Sigma = Sigma)
        prof = EvoTraits._mvou_profile_theta_tree_pruning_profile(tree, data, bundle, precalc, spec; diagnostics = true)
        @test prof.success
        coefficients = prof.theta
        @test isapprox(oracle.X * coefficients, oracle.X * oracle.coefficients; atol = 2e-9)
        @test prof.mean_diagnostics.rank == rank(oracle.X; rtol = sqrt(eps()))
        fixed = _shared_root_fixed(tree, data, segments, A, Sigma, mode, covariance_mode, coefficients; ou1, A_decomp = decomposition)
        @test fixed.success
        residual = oracle.response - oracle.W[oracle.observed, :] * coefficients
        ll = -(dot(residual, oracle.factor \ residual) + logdet(oracle.factor) + length(residual) * log(2pi)) / 2
        @test isapprox(fixed.loglik, ll; atol = 2e-9)
        @test isapprox(prof.loglik, ll; atol = 2e-9)
        @test fixed.nparams == (decomposition === :decomposable_positive ? p^2 : div(p * (p + 1), 2)) +
            div(p * (p + 1), 2) + length(coefficients)
        means = oracle.W * coefficients
        conditional = means + oracle.C[:, oracle.observed] * (oracle.factor \ residual)
        covariance = oracle.C - oracle.C[:, oracle.observed] * (oracle.factor \ oracle.C[oracle.observed, :])
        node = ou1 ? estim_node(tree, data, fixed) : estim_node(tree, data, fixed; edge_segments = segments)
        @test node.success
        @test isapprox(node.all_node_estimates, permutedims(reshape(conditional, p, :)); atol = 2e-8)
        for n in 1:tree.nnodes
            @test isapprox(node.all_node_covariances[n, :, :], covariance[oracle.block(n), oracle.block(n)]; atol = 2e-8)
        end
        if !ou1
            branch = estim_branch_for_simmap(tree, data, fixed; edge_segments = segments)
            @test branch.success
            for i in eachindex(branch.edge_ids)
                e = branch.edge_ids[i]
                parent, child = tree.parent_of_edge[e], tree.child_of_edge[e]
                branch.segment_indices[i] == 1 && @test isapprox(branch.start_estimates[i, :], node.all_node_estimates[parent, :]; atol = 2e-8)
                branch.segment_indices[i] == length(segments[e]) && @test isapprox(branch.end_estimates[i, :], node.all_node_estimates[child, :]; atol = 2e-8)
                t = branch.absolute_midpoint[i]
                prefix = SimmapSegment[]
                remaining = branch.branch_midpoint[i]
                for seg in segments[e]
                    duration = min(remaining, seg.length)
                    duration > 0 && push!(prefix, SimmapSegment(state = seg.state, length = duration))
                    remaining -= duration
                end
                D = mode === :stationary ? zeros(p, length(coefficients)) : copy(oracle.W[oracle.block(parent), :])
                if mode === :stationary
                    # Recover the unnormalized parent's root-to-node design independently.
                    raw = _shared_root_oracle(tree, data, segments, A, Sigma, :stationary_design, covariance_mode)
                    D .= raw.W[oracle.block(parent), :]
                end
                for seg in prefix
                    Phi = exp(-A * seg.length)
                    D = Phi * D
                    D[:, ((Int(seg.state) - 1) * p + 1):(Int(seg.state) * p)] .+= Matrix{Float64}(I, p, p) - Phi
                end
                if mode === :stationary
                    for row in axes(D, 1)
                        @views D[row, :] ./= sum(D[row, :])
                    end
                end
                duration = branch.branch_midpoint[i]
                Phi = exp(-A * duration)
                stationary = reshape((kron(Matrix{Float64}(I, p, p), A) + kron(A, Matrix{Float64}(I, p, p))) \ vec(Sigma), p, p)
                Q = stationary - Phi * stationary * Phi'
                cross = Phi * oracle.C[oracle.block(parent), oracle.observed]
                for (col, idx) in enumerate(oracle.observed)
                    tipnode = div(idx - 1, p) + 1
                    ancestor = tipnode
                    while ancestor != tree.root && ancestor != child
                        ancestor = tree.parent_of_node[ancestor]
                    end
                    if ancestor == child
                        suffix = exp(-A * (tree.dist_from_root[tipnode] - t))
                        trait = mod(idx - 1, p) + 1
                        cross[:, col] .+= (Q * suffix')[:, trait]
                    end
                end
                expected = D * coefficients + cross * (oracle.factor \ residual)
                @test isapprox(branch.midpoint_estimates[i, :], expected; atol = 3e-8)
                point_cov = Phi * oracle.C[oracle.block(parent), oracle.block(parent)] * Phi' + Q
                expected_cov = point_cov - cross * (oracle.factor \ cross')
                @test isapprox(branch.midpoint_covariances[i, :, :], expected_cov; atol = 3e-8)
            end
        end
        if p == 1
            uni = ou1 ? ou1_LL(tree, data[:, 1], A[1], Sigma[1], coefficients[1];
                root_mean_mode = mode, root_cov_mode = covariance_mode) :
                oum_LL(tree, data[:, 1], segments, A[1], Sigma[1], coefficients[1:2];
                    root_mean_mode = mode, root_cov_mode = covariance_mode)
            @test isapprox(uni.loglik, fixed.loglik; atol = 2e-9)
            unode = ou1 ? estim_node(tree, data[:, 1], uni) : estim_node(tree, data[:, 1], uni; edge_segments = segments)
            @test isapprox(unode.all_node_estimates, node.all_node_estimates[:, 1]; atol = 2e-8)
            @test isapprox(uni.root_state, unode.all_node_estimates[tree.root]; atol = 2e-8)
            if !ou1
                ubranch = estim_branch_for_simmap(tree, data[:, 1], uni; edge_segments = segments)
                @test isapprox(ubranch.midpoint_estimates, branch.midpoint_estimates[:, 1]; atol = 2e-8)
            end
        end
    end
end

@testset "mvOUM Schur transition reuse" begin
    tree, segments, data = _shared_root_fixture()
    for (e, t) in enumerate(tree.edge_length)
        segments[e] = iseven(e) ? [SimmapSegment(state = 2, length = t)] :
            [SimmapSegment(state = 2, length = 0.5t),
                SimmapSegment(state = 1, length = 0.0),
                SimmapSegment(state = 1, length = 0.5t)]
    end
    data[1, 1] = NaN
    A1, A2 = [0.6 0.28; -0.13 0.7], [1.1 0.4; 0.0 0.65]
    S1, S2 = [0.5 0.06; 0.06 0.8], [0.8 -0.12; -0.12 0.6]
    for mean in (:regime, :stationary), cov in (:fixed, :random)
        spec = EvoTraits._mvou_public_spec(:mvOUM;
            A_decomp = :schur, root_mean_mode = mean, root_cov_mode = cov)
        precalc = EvoTraits._mvou_precalc(tree, spec; edge_segments = segments)
        caches = EvoTraits._mvou_transition_caches(precalc, 2; shared_A = true, shared_Sigma = true)
        cached = EvoTraits._mvou_fixed_mean_workspace(tree, 2, 4; nregimes = 2, transition_caches = caches)
        uncached = EvoTraits._mvou_fixed_mean_workspace(tree, 2, 4; nregimes = 2)
        A = copy(A1)
        for (drift, sigma) in ((A1, S1), (A1, S2), (A2, S2), (A1, S1))
            copyto!(A, drift)
            bundle = EvoTraits.MVOUParameterBundle(; A, Sigma = sigma)
            expected = EvoTraits._mvou_profile_fixed_mean(tree, data, bundle, precalc, spec, uncached)
            actual = EvoTraits._mvou_profile_fixed_mean(tree, data, bundle, precalc, spec, cached)
            @test expected.success && actual.success
            @test actual.loglik ≈ expected.loglik atol = 1e-11 rtol = 0
            @test actual.theta ≈ expected.theta atol = 1e-11 rtol = 0
            @test cached.edge_Phi == uncached.edge_Phi
        end
    end

    spec = EvoTraits._mvou_public_spec(:mvOUM;
        A_decomp = :schur, root_mean_mode = :regime, root_cov_mode = :fixed)
    precalc = EvoTraits._mvou_precalc(tree, spec; edge_segments = segments)
    built = EvoTraits._mvou_build_objective(tree, data, spec, precalc)
    candidates = [vcat([0.15 + 0.05 * (i % 3), 0.36, 0.17, -0.23],
        EvoTraits._mvou_pack_spd((0.2 + 0.05i) .* S1)) for i in 1:24]
    expected = [built.objective(candidate) for candidate in candidates]
    actual = EvoTraits._mvou_candidate_objective_values(tree, data, spec, precalc, candidates, built.objective)
    @test all(isfinite, actual)
    @test actual == expected
    @test EvoTraits._mvou_best_candidate_indices(actual, 10) ==
        EvoTraits._mvou_best_candidate_indices(expected, 10)

    for (model, shared_A, shared_Sigma) in ((:mvOUMV, true, false),
        (:mvOUMA, false, true), (:mvOUMVA, false, false))
        @testset "$model" begin
            spec = EvoTraits._mvou_public_spec(model;
                A_decomp = :schur, root_mean_mode = :regime, root_cov_mode = :fixed)
            for nregimes in (1, 2)
                mapped = nregimes == 2 ? segments :
                    [[SimmapSegment(state = 1, length = t)] for t in tree.edge_length]
                precalc = EvoTraits._mvou_precalc(tree, spec; edge_segments = mapped)
                caches = EvoTraits._mvou_transition_caches(precalc, 2; shared_A, shared_Sigma)
                cached = EvoTraits._mvou_fixed_mean_workspace(tree, 2, 2nregimes;
                    nregimes, transition_caches = caches)
                uncached = EvoTraits._mvou_fixed_mean_workspace(tree, 2, 2nregimes; nregimes)
                A, Sigma = copy(A1), copy(S1)
                As = shared_A ? zeros(0, 0, 0) : repeat(A1, 1, 1, nregimes)
                Ss = shared_Sigma ? zeros(0, 0, 0) : repeat(S1, 1, 1, nregimes)
                bundle = EvoTraits.MVOUParameterBundle(; A, Sigma, A_regimes = As, Sigma_regimes = Ss)
                for (drift, sigma) in ((A2, S2), (A2, S1), (A1, S1), (A2, S2))
                    (shared_A || nregimes == 1) && copyto!(A, drift)
                    (shared_Sigma || nregimes == 1) && copyto!(Sigma, sigma)
                    shared_A || copyto!(view(As, :, :, nregimes), drift)
                    shared_Sigma || copyto!(view(Ss, :, :, nregimes), sigma)
                    expected = EvoTraits._mvou_profile_fixed_mean(tree, data, bundle, precalc, spec, uncached)
                    actual = EvoTraits._mvou_profile_fixed_mean(tree, data, bundle, precalc, spec, cached)
                    @test expected.success && actual.success
                    @test actual.loglik ≈ expected.loglik atol = 1e-11 rtol = 0
                    @test actual.theta ≈ expected.theta atol = 1e-11 rtol = 0
                    @test cached.edge_Phi == uncached.edge_Phi
                    @test cached.edge_Q == uncached.edge_Q
                end
            end

            precalc = EvoTraits._mvou_precalc(tree, spec; edge_segments = segments)
            built = EvoTraits._mvou_build_objective(tree, data, spec, precalc)
            candidates = map(1:24) do i
                A = [0.4 + 0.05 * (i % 3) 0.15; 0.0 0.7]
                As = shared_A ? A : cat(A2, A; dims = 3)
                Sigma = (0.2 + 0.05i) .* S1
                Ss = shared_Sigma ? Sigma : cat(S2, Sigma; dims = 3)
                EvoTraits._mvou_pack_initial_cov_params(spec, 2, 2, As, Ss)
            end
            groups = EvoTraits._mvou_drift_candidate_groups(candidates, shared_A ? 4 : 8)
            @test length(groups) == 3 && all(==(8), length.(groups))
            expected = [built.objective(candidate) for candidate in candidates]
            actual = EvoTraits._mvou_candidate_objective_values(tree, data, spec, precalc, candidates, built.objective)
            @test all(isfinite, actual)
            @test actual == expected
        end
    end
end

@testset "Shared OU inputs, fitted likelihood replay and saved results" begin
    tree, segments, data = _shared_root_fixture()
    removed = EvoTraits.OUSpec(model = :OU1, root_mean_mode = :free_theta0, root_cov_mode = :fixed)
    @test_throws ArgumentError EvoTraits._ou_fit(tree, data[:, 1], removed)
    @test_throws ArgumentError EvoTraits._ou_fit_with_starts(tree, data[:, 1], removed)
    removed_mv = EvoTraits.MVOUSpec(model = :mvOU1, root_mean_mode = :free_theta0, root_cov_mode = :fixed)
    @test_throws ArgumentError EvoTraits._mvou_precalc(tree, removed_mv)
    removed_precalc = EvoTraits.MVOUPrecalc(branch_lengths = tree.edge_length, root_mean_mode = :free_theta0)
    bundle = EvoTraits.MVOUParameterBundle(A = Matrix{Float64}(I, 2, 2), Sigma = Matrix{Float64}(I, 2, 2))
    @test_throws ArgumentError EvoTraits._mvou_profile_theta_tree_pruning_profile(tree, data, bundle, removed_precalc, removed_mv)
    for model in (:mvOU1, :mvOUM), mode in (:regime, :stationary), cov in (:fixed, :random)
        ou1 = model === :mvOU1
        fitter = ou1 ? fit_mvou1 : fit_mvoum
        args = ou1 ? (tree, data) : (tree, data, segments)
        fit = fitter(args...; rough = 30, optimization = :L_BFGS,
            root_mean_mode = mode, root_cov_mode = cov)
        @test fit.success
        @test fit.mean_diagnostics !== nothing
        coefficients = vec(fit.theta')
        @test fit.theta0 === nothing
        replay = _shared_root_fixed(tree, data, segments, fit.A[:, :, 1], fit.Sigma[:, :, 1], mode, cov, coefficients; ou1)
        @test isapprox(fit.loglik, replay.loglik; atol = 1e-7)
        @test isapprox(fit.aic, replay.aic; atol = 1e-7)
    end
    for mode in (:regime, :stationary), cov in (:fixed, :random)
        fit = fit_ou1(tree, data[:, 1]; rough = 20, root_mean_mode = mode, root_cov_mode = cov)
        @test fit.success
        replay = ou1_LL(tree, data[:, 1], fit.alpha, fit.sigma2, fit.theta;
            root_mean_mode = mode, root_cov_mode = cov, theta0 = fit.theta0)
        @test isapprox(fit.loglik, replay.loglik; atol = 1e-7)
        @test fit.nparams == 3
        @test fit.theta0 === nothing
        oum = fit_oum(tree, data[:, 1], segments; rough = 20,
            root_mean_mode = mode, root_cov_mode = cov)
        @test oum.success
        replay_oum = oum_LL(tree, data[:, 1], segments, oum.alpha, oum.sigma2[1], oum.theta_regimes;
            root_mean_mode = mode, root_cov_mode = cov, theta0 = oum.theta0)
        @test isapprox(oum.loglik, replay_oum.loglik; atol = 1e-7)
        @test isapprox(oum.aic, replay_oum.aic; atol = 1e-7)
        @test oum.mean_diagnostics.ncoefficients == 2
        @test oum.theta0 === nothing
    end
    for model in (:OU1, :OUM, :mvOU1, :mvOUM), mode in (:theta, :stationary_design, :free_theta0, :invalid, :root_regime_theta, :normalized_design), cov in (:fixed, :random, :free, :nonstationary)
        @test_throws ArgumentError EvoTraits._validate_shared_ou_root(model, mode, cov)
    end
    for model in (:OU1, :OUM, :mvOU1, :mvOUM), mode in (:regime, :stationary), cov in (:free, :nonstationary, :stationary)
        @test_throws ArgumentError EvoTraits._validate_shared_ou_root(model, mode, cov)
    end
    for ou1 in (false, true)
        ul = ou1 ? ou1_LL : oum_LL
        uf = ou1 ? fit_ou1 : fit_oum
        ml = ou1 ? mvou1_LL : mvoum_LL
        mf = ou1 ? fit_mvou1 : fit_mvoum
        ua = ou1 ? (tree, data[:, 1]) : (tree, data[:, 1], segments)
        ma = ou1 ? (tree, data) : (tree, data, segments)
        up = ou1 ? (0.5, 0.4, 0.7) : (0.5, 0.4, [0.7, 0.8])
        mp = ou1 ? (Matrix{Float64}(I, 2, 2), Matrix{Float64}(I, 2, 2), [0.7, 0.8]) :
            (Matrix{Float64}(I, 2, 2), Matrix{Float64}(I, 2, 2), [0.7 0.8; 0.2 0.5])
        @test_throws ArgumentError ul(ua..., up...; root_mean_mode = :free_theta0)
        @test_throws ArgumentError ul(ua..., up...; theta0 = 1.0)
        @test_throws ArgumentError ul(ua..., up...; root_mean_mode = :free_theta0, theta0 = NaN)
        @test_throws ArgumentError ml(ma..., mp...; root_mean_mode = :free_theta0)
        @test_throws ArgumentError ml(ma..., mp...; theta0 = ones(2))
        @test_throws ArgumentError ml(ma..., mp...; root_mean_mode = :free_theta0, theta0 = ones(1))
        @test_throws ArgumentError ml(ma..., mp...; root_mean_mode = :free_theta0, theta0 = [NaN, 0.0])
        for cov in (:fixed, :random)
            @test_throws ArgumentError uf(ua...; root_mean_mode = :free_theta0, root_cov_mode = cov)
            @test_throws ArgumentError mf(ma...; root_mean_mode = :free_theta0, root_cov_mode = cov)
            @test_throws ArgumentError ul(ua..., up...; root_mean_mode = :free_theta0, root_cov_mode = cov, theta0 = 1.0)
            @test_throws ArgumentError ml(ma..., mp...; root_mean_mode = :free_theta0, root_cov_mode = cov, theta0 = ones(2))
        end
        @test_throws ArgumentError uf(ua...; root_mean_mode = :stationary_design)
        @test_throws ArgumentError mf(ma...; root_mean_mode = :theta)
        @test_throws ArgumentError uf(ua...; root_cov_mode = :free)
        @test_throws ArgumentError mf(ma...; root_cov_mode = :nonstationary)
    end
    @test_throws DomainError mvoum_LL(tree, data, segments, [1.0 -1.0; -1.0 2.0],
        Matrix{Float64}(I, 2, 2), [0.2 0.3; 0.4 0.5]; root_mean_mode = :stationary)
    for theta0 in (nothing, 1.0)
        unsupported = ContinuousFitResult(model = :OU1, success = true, alpha = 0.5, sigma2 = 0.4,
            theta = 0.7, root_mean_mode = :free_theta0, root_cov_mode = :fixed, theta0 = theta0)
        @test_throws ArgumentError estim_node(tree, data[:, 1], unsupported)
        unsupported_mv = MVContinuousOUResult(model = :mvOU1, success = true, ntraits = 2, theta = [0.7 0.8],
            A = reshape(Matrix{Float64}(I, 2, 2), 2, 2, 1), Sigma = reshape(Matrix{Float64}(I, 2, 2), 2, 2, 1),
            root_mean_mode = :free_theta0, root_cov_mode = :fixed, theta0 = theta0 === nothing ? nothing : ones(2))
        @test_throws ArgumentError estim_node(tree, data, unsupported_mv)
    end
end
