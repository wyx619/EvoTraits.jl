@testset "Multivariate OU public budgets and triangular fits" begin
    tree = EvoTraits._parse_load_tree_text("(((a:1,b:1):1,c:2):1,((d:1,e:1):1,f:2):1);")
    data = [0.2 1.4 -0.1; 0.8 0.5 0.3; 0.4 -0.2 0.8; -0.3 0.2 1.1; 0.3 -0.4 -0.2; 1.1 -0.3 0.5]
    segments = [[SimmapSegment(state=1, length=t/3),
        SimmapSegment(state=1+e%2, length=2t/3)] for (e,t) in enumerate(tree.edge_length)]
    settings = (; rough=3, polish=2)
    for (fitter, args, decomp, extra) in (
        (fit_mvou1, (), :upper, (; optimization=:TWO_STAGE)),
        (fit_mvoum, (segments,), :lower, (;)),
        (fit_mvoumv, (segments,), :upper, (;)),
        (fit_mvouma, (segments,), :lower, (;)),
        (fit_mvoumva, (segments,), :upper, (; n_starts=2, random_seed=99)),
        (fit_mvoubm, (segments,), :diagonal, (; kY=1)),
    )
        fit = fitter(tree, data, args...; A_decomp=decomp, settings..., extra...)
        @test fit.success
        @test fit.A_decomp === decomp
        @test 0 < fit.iterations <= settings.rough + settings.polish
        for A in eachslice(fit.A; dims=3)
            @test (decomp === :upper ? istriu(A) : decomp === :lower ? istril(A) : isdiag(A))
            @test all(>(0), diag(A))
        end
        @test_throws ArgumentError fitter(tree, data, args...; rough=0, polish=2)
        @test_throws ArgumentError fitter(tree, data, args...; rough=3, polish=0)
    end

    sigma = [0.6 0.08 0.03; 0.08 0.9 0.12; 0.03 0.12 0.8]
    A = [0.6 -0.2 0.0; 0.0 0.8 0.12; 0.0 0.0 0.5]
    @test_throws ArgumentError mvou1_LL(tree, data, A, sigma, zeros(3); A_decomp=:lower)
    @test_throws ArgumentError mvou1_LL(tree, data, A - I, sigma, zeros(3); A_decomp=:upper)

    for (decomp, alias, drift) in (
        (:upper, :upper_triangular, [0.6 0.17; 0.0 0.9]),
        (:lower, :lower_triangular, [0.6 0.0; -0.17 0.9]),
    )
        args = (tree, data, segments, drift, [0.1; -0.2;;], sigma[1:2, 1:2], [0.5;;], zeros(2, 2))
        fit = mvoubm_LL(args...; A_decomp=decomp)
        legacy = mvoubm_LL(args...; A_decomp=alias)
        @test fit.success && legacy.success
        @test fit.loglik == legacy.loglik && fit.nparams == legacy.nparams
    end

    for options in ((; polish=2), settings)
        candidate = ContinuousModelCandidate(name=:directional, model=:mvOUM,
            kwargs=(; A_decomp=:upper, options...))
        comparison = fit_compare(tree, data, [candidate]; edge_segments=segments, max_iterations=4)
        direct = fit_mvoum(tree, data, segments; A_decomp=:upper,
            rough=get(options, :rough, 4), polish=options.polish, rel_tol=1e-6)
        @test comparison.best_fit.loglik == direct.loglik
        @test comparison.best_fit.iterations == direct.iterations
    end
end

@testset "Triangular OU covariance with slow attraction" begin
    A = [2e-8 1.0; 0.0 2e-8]
    Sigma = [1.0 0.12; 0.12 0.8]
    for (decomp, drift) in ((:upper, A), (:lower, Matrix(A')))
        kernel = EvoTraits._mvou_prepare_kernels([drift], [Sigma], decomp)
        result = EvoTraits._mvou_single_segment_kernel(kernel, 1, 1.0, zeros(2, 2), zeros(2, 2))
        E = exp([-drift Sigma; zeros(2, 2) drift'])
        Phi = E[1:2, 1:2]
        @test result.Phi ≈ Phi
        @test result.Q ≈ E[1:2, 3:4] * Phi' atol=1e-12
        @test isposdef(Symmetric(result.Q))
    end
end
