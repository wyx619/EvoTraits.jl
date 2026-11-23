using Test, EvoTraits, DataFrames

@testset "Univariate OU random starts" begin
    tree = mktemp() do path, io
        write(io, "(((A:1,B:1):1,C:2):1,(D:1,(E:0.5,F:0.5):0.5):2);")
        close(io)
        load_tree(path)
    end
    trait = [0.2, 1.4, 0.9, -0.7, 0.3, 1.1]
    segments = [[SimmapSegment(state = 1, length = t / 2),
        SimmapSegment(state = isodd(edge) ? 1 : 2, length = t / 2)]
        for (edge, t) in enumerate(tree.edge_length)]
    simmap = SimmapSample(success = true, nstates = 2, root_state = Int32(1),
        state_labels = ["first", "second"], edge_segments = segments)
    data = DataFrame(taxon = tree.tip_labels, y = trait)
    budgets = (; rough = 8, polish = 5)
    extra = (; n_starts = 3, random_seed = 42, budgets...)

    built_in = EvoTraits._ou1_profiled_candidates(trait)
    starts = EvoTraits._ou1_profiled_candidates(trait; n_starts = 3, random_seed = 42)
    @test length(starts) == length(built_in) + 3
    @test starts[1:length(built_in)] == built_in
    @test starts == EvoTraits._ou1_profiled_candidates(trait; n_starts = 3, random_seed = 42)
    @test starts != EvoTraits._ou1_profiled_candidates(trait; n_starts = 3, random_seed = 43)
    @test_throws ArgumentError fit_ou1(tree, trait; n_starts = -1)
    @test_throws ArgumentError fit_ou1(tree, trait; rough = 0)
    @test_throws ArgumentError fit_ou1(tree, trait; polish = 0)

    baseline = fit_ou1(tree, trait; budgets...)
    @test fit_ou1(tree, trait; n_starts = 0, budgets...).loglik == baseline.loglik
    fit = fit_ou1(tree, trait; extra...)
    @test fit.success && fit.loglik >= baseline.loglik
    @test 0 < fit.iterations <= budgets.rough + budgets.polish
    @test fit_ou1(tree, trait; extra...).loglik == fit.loglik

    for fitter in (fit_oum, fit_oumv, fit_ouma, fit_oumva)
        baseline = fitter(tree, trait, segments; budgets...)
        @test fitter(tree, trait, segments; n_starts = 0, budgets...).loglik == baseline.loglik
        fit = fitter(tree, trait, segments; extra...)
        @test fit.success && fit.loglik >= baseline.loglik
        @test 0 < fit.iterations <= budgets.rough + budgets.polish
        @test fitter(tree, data, simmap; extra...).loglik == fit.loglik
        @test_throws ArgumentError fitter(tree, trait, segments; n_starts = -1)
    end

    @testset "Shared upper bound" begin
        cap = 0.01
        shifted = trait .+ 10.0
        bounded = (; upper_bound = cap, rough = 30, polish = 30, n_starts = 2, random_seed = 42)
        ou1 = fit_ou1(tree, DataFrame(taxon = tree.tip_labels, y = shifted); bounded...)
        @test ou1.success
        @test 0 < ou1.alpha <= cap
        @test ou1.sigma2 == cap
        @test ou1.theta > cap
        @test ou1_LL(tree, shifted, ou1.alpha, ou1.sigma2, ou1.theta).loglik ≈ ou1.loglik

        for (fitter, likelihood) in ((fit_oum, oum_LL), (fit_oumv, oumv_LL),
                                    (fit_ouma, ouma_LL), (fit_oumva, oumva_LL))
            fit = fitter(tree, shifted, simmap; bounded...)
            @test fit.success
            alphas = isempty(fit.alpha_regimes) ? [fit.alpha] : fit.alpha_regimes
            @test all(alpha -> 0 < alpha <= cap, alphas)
            @test all(sigma2 -> 0 < sigma2 <= cap, fit.sigma2)
            @test maximum(fit.theta_regimes) > cap
            alpha = isempty(fit.alpha_regimes) ? fit.alpha : fit.alpha_regimes
            sigma2 = fitter in (fit_oum, fit_ouma) ? only(fit.sigma2) : fit.sigma2
            @test likelihood(tree, shifted, segments, alpha, sigma2, fit.theta_regimes).loglik ≈ fit.loglik
        end
        @test_throws ArgumentError fit_ou1(tree, shifted; upper_bound = 0)
        @test_throws ArgumentError fit_ou1(tree, shifted; upper_bound = Inf)
        @test_throws ArgumentError fit_oumva(tree, shifted, segments; upper_bound = 1e-8)
        @test_throws ArgumentError fit_oumva(tree, shifted, segments; upper_bound = NaN)
    end
end

@testset "Bounded OU optimization respects active bounds" begin
    function objective(parameters)
        all(value -> 0.1 <= value <= 1.0, parameters) || error("Evaluated outside the bounds")
        return (parameters[1] - 2.0)^2 + (parameters[2] - 0.4)^2
    end
    result = EvoTraits._continuous_two_stage_result(objective, [2.0, 0.8];
        rough_iterations = 1, polish_iterations = 20, rel_tol = 1e-7,
        lower_bounds = [0.1, 0.1], upper_bounds = [1.0, 1.0])
    @test result.minimizer ≈ [1.0, 0.4] atol = 1e-7
    @test result.minimum ≈ 1.0
    @test !result.converged
end
