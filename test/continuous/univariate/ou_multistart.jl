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
end
