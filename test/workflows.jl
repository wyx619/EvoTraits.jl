@testset "Continuous model registries" begin
    continuous_models = Set([
        :BM1,
        :OU1,
        :EB,
        :EnvExp,
        :EnvLin,
        :EnvExpM,
        :EnvLinM,
        :BMM,
        :OUM,
        :OUMV,
        :OUMA,
        :OUMVA,
        :EBM,
    ])
    mv_models = Set([
        :mvBM1,
        :mvBMM,
        :mvEB,
        :mvOU1,
        :mvOUM,
        :mvOUMV,
        :mvOUMA,
        :mvOUMVA,
        :mvOUBM,
    ])

    c_registry = EvoTraits._continuous_model_registry()
    mv_registry = EvoTraits._multivariate_model_registry()

    @test Set(keys(c_registry)) == continuous_models
    @test Set(keys(mv_registry)) == mv_models
    @test c_registry[:BMM].context_kind == :regime_map
    @test c_registry[:OUMA].context_kind == :edge_segments
    @test c_registry[:EnvExpM].context_kind == :edge_segments
    @test c_registry[:EnvLinM].context_kind == :edge_segments
    @test mv_registry[:mvBMM].context_kind == :regime_map
    @test mv_registry[:mvOUM].context_kind == :edge_segments
    @test mv_registry[:mvOUBM].context_kind == :edge_segments
end

@testset "AIC model comparison helpers" begin
    tree_path = joinpath(mktempdir(), "toy_aic_tree.tre")
    write(tree_path, "((A:1,B:1):1,(C:1,D:1):1);")
    toy_tree = serialize_tree(read_tree(tree_path))
    trait = [1.0, 1.1, 2.0, 2.1]

    fit_bm = fit_bm1(toy_tree, trait; max_iterations = 30)
    fit_ou = fit_ou1(toy_tree, trait; rough = 30)
    eb_fit = fit_eb(toy_tree, trait; max_iterations = 30)

    table = aic_table(:BM1 => fit_bm, :OU1 => fit_ou, :EB => eb_fit)

    @test length(table) == 3
    @test table[1].delta_aic == 0.0
    @test issorted(getfield.(table, :aic))
    @test aic(fit_bm) == fit_bm.aic
    @test loglik(fit_ou) == fit_ou.loglik
    @test nparams(eb_fit) == eb_fit.nparams
    @test model(fit_bm) == :BM1
    @test best_model(table).name == table[1].name

    failed = ContinuousFitResult(model = :FAIL, success = false, aic = NaN, loglik = -Inf, nparams = 0)
    mixed = aic_table(:FAIL => failed, :BM1 => fit_bm)
    @test best_model(mixed).name == :BM1
end

@testset "Continuous workflow wrappers" begin
    tree_path = joinpath(mktempdir(), "toy_workflow_tree.tre")
    write(tree_path, "((A:1,B:1):1,(C:1,D:1):1);")
    toy_tree = serialize_tree(read_tree(tree_path))
    trait = [1.0, 1.1, 2.0, 2.1]

    edge_segments = [
        [SimmapSegment(state = 1, length = 1.0)],
        [SimmapSegment(state = 1, length = 1.0)],
        [SimmapSegment(state = 2, length = 1.0)],
        [SimmapSegment(state = 2, length = 1.0)],
        [SimmapSegment(state = 1, length = 1.0)],
        [SimmapSegment(state = 2, length = 1.0)],
    ]

    workflow = fit_compare_estim(toy_tree, trait, [:BM1, :OU1, :EB]; max_iterations = 30)
    @test !isempty(workflow.aic_table)
    @test workflow.best_fit !== nothing
    @test workflow.asr !== nothing
    @test workflow.asr.success
    explicit = fit_compare(toy_tree, trait, [:BM1]; reconstruct = true, max_iterations = 30)
    @test explicit.asr !== nothing
    @test explicit.asr.success

    workflow_bmm = fit_compare_estim(toy_tree, trait, [:BM1, :BMM]; edge_segments = edge_segments, max_iterations = 30)
    @test workflow_bmm.asr !== nothing
    @test workflow_bmm.asr.success

    workflow_oum = fit_compare_estim(toy_tree, trait, [:OU1, :OUM, :OUMV, :OUMA, :OUMVA, :EBM]; edge_segments = edge_segments, max_iterations = 30)
    @test workflow_oum.asr !== nothing
    @test workflow_oum.asr.success

    default_budget = fit_oum(toy_tree, trait, edge_segments; rough = 30, rel_tol = 1e-6)
    @test workflow_oum.fits[:OUM].loglik == default_budget.loglik
    candidate = ContinuousModelCandidate(name = :limited_oum, model = :OUM, kwargs = (rough = 5, polish = 2))
    override = fit_compare(toy_tree, trait, [candidate]; edge_segments = edge_segments, max_iterations = 30)
    limited = fit_oum(toy_tree, trait, edge_segments; rough = 5, polish = 2, rel_tol = 1e-6)
    @test override.fits[:limited_oum].loglik == limited.loglik
    @test override.fits[:limited_oum].iterations == limited.iterations

    @test_throws ArgumentError fit_compare_estim(toy_tree, trait, [:BM1, :BM1]; max_iterations = 10)
    @test_throws ArgumentError fit_compare_estim(toy_tree, trait, [:BM1, :OUM]; max_iterations = 10)
end

@testset "Multivariate workflow wrappers" begin
    tree = serialize_tree(sim_yule_simtree(16; tree_height = 1.0, rng = MersenneTwister(500)))
    Sigma = [
        0.7 0.15;
        0.15 0.5;
    ]
    bm_data = sim_mvbm1(tree, Sigma; rng = MersenneTwister(501))

    bm_workflow = fit_compare_multivariate(tree, bm_data, [:mvBM1, :mvEB]; max_iterations = 40, rel_tol = 1e-6)
    @test bm_workflow.best_fit !== nothing
    @test bm_workflow.asr === nothing
    @test bm_workflow.best_name in (:mvBM1, :mvEB)

    ou_simtree = sim_yule_simtree(16; tree_height = 1.0, rng = MersenneTwister(502))
    ou_tree = serialize_tree(ou_simtree)
    ou_root = ou_tree.root
    edge_segments = [
        [SimmapSegment(
            state = Int32(ou_tree.parent_of_edge[e] == ou_root ? 1 : (iseven(e) ? 2 : 1)),
            length = ou_tree.edge_length[e],
        )]
        for e in 1:ou_tree.nedges
    ]
    A = [
        0.9 0.1;
        0.1 1.0;
    ]
    theta_regimes = [[0.0, 0.2], [0.8, -0.1]]
    ou_data = sim_mvoum(ou_tree, edge_segments, A, Sigma, theta_regimes; rng = MersenneTwister(503))

    ou_workflow = fit_compare_multivariate(
        ou_tree,
        ou_data,
        [:mvBM1, :mvBMM, :mvOUM];
        reconstruct = true,
        edge_segments = edge_segments,
        max_iterations = 40,
        rel_tol = 1e-6,
    )
    @test ou_workflow.best_name in (:mvBM1, :mvBMM, :mvOUM)
    @test ou_workflow.asr !== nothing

    candidates = [
        ContinuousModelCandidate(
            name = :mvOUM_full,
            model = :mvOUM,
            kwargs = (A_decomp = :cholesky,),
        ),
        (
            name = :mvOUM_diag,
            model = :mvOUM,
            kwargs = (A_decomp = :diagonal,),
        ),
    ]
    candidate_workflow = fit_compare_multivariate(
        ou_tree,
        ou_data,
        candidates;
        reconstruct = true,
        edge_segments = edge_segments,
        max_iterations = 30,
        rel_tol = 1e-6,
    )
    @test Set(keys(candidate_workflow.fits)) == Set((:mvOUM_full, :mvOUM_diag))
    @test candidate_workflow.fits[:mvOUM_full].A_decomp == :cholesky
    @test candidate_workflow.fits[:mvOUM_diag].A_decomp == :diagonal
    @test length(candidate_workflow.aic_table) == 2
    @test candidate_workflow.best_name in (:mvOUM_full, :mvOUM_diag)
    @test candidate_workflow.asr !== nothing

    unified = fit_compare(tree, bm_data, [:mvBM1]; max_iterations = 40)
    @test unified isa MVContinuousWorkflowResult
    @test unified.asr === nothing
    reconstructed = fit_compare_estim(tree, bm_data, [:mvBM1]; max_iterations = 40)
    @test reconstructed.asr !== nothing
    @test reconstructed.asr.success
end

@testset "Environment comparison without ASR" begin
    tree = EvoTraits._parse_load_tree_text("((a:1,b:1):2,(c:2,d:2):1);")
    y = [0.4,-0.7,1.2,0.1]
    env = EnvCurve([0.,3.],[0.,1.])
    candidates = [
        ContinuousModelCandidate(name=:BM1,model=:BM1),
        ContinuousModelCandidate(name=:EB,model=:EB),
        ContinuousModelCandidate(name=:exp,model=:EnvExp,
            kwargs=(environment=env,quadrature_order=32,quadrature_breakpoints=[0.5,1.5],max_iterations=80)),
        ContinuousModelCandidate(name=:linear,model=:EnvLin,
            kwargs=(environment=env,quadrature_order=16,max_iterations=80)),
    ]
    workflow = fit_compare(tree,y,candidates;max_iterations=30)
    @test workflow.asr === nothing
    @test length(workflow.fits) == 4
    @test issorted(getfield.(workflow.aic_table,:aic))
    @test workflow.best_name == best_model(workflow.aic_table).name
    @test workflow.best_fit === workflow.fits[workflow.best_name]
    @test workflow.fits[:exp].quadrature_order == 32
    @test workflow.fits[:exp].quadrature_breakpoints == [0.5,1.5]
    @test workflow.fits[:linear].model == :EnvLin
    error_candidates = [
        ContinuousModelCandidate(name=:exp_error,model=:EnvExp,
            kwargs=(environment=env,error=missing,max_iterations=80)),
        ContinuousModelCandidate(name=:lin_error,model=:EnvLin,
            kwargs=(environment=env,error=[0.1,0.2,0.3,0.4],max_iterations=80)),
    ]
    with_errors = fit_compare(tree,y,error_candidates)
    @test with_errors.asr === nothing
    for candidate in error_candidates
        fitted = with_errors.fits[candidate.name]
        direct = fit_t_env(tree,y,env;model=candidate.model,
            error=candidate.kwargs.error,max_iterations=80)
        @test fitted.nparams == 4
        @test fitted.loglik == direct.loglik
        @test fitted.nuisance == direct.nuisance
        @test fitted.aic == 8-2fitted.loglik
    end
    for (name,model,order,breaks) in ((:exp,:EnvExp,32,[0.5,1.5]),(:linear,:EnvLin,16,Float64[]))
        direct = fit_t_env(tree,y,env;model,quadrature_order=order,
            quadrature_breakpoints=breaks,max_iterations=80)
        @test workflow.fits[name].loglik == direct.loglik
        @test workflow.fits[name].sigma2 == direct.sigma2
    end
    limited = fit_compare(tree,y,[ContinuousModelCandidate(name=:limited,model=:EnvExp,
        kwargs=(environment=env,max_iterations=1))])
    @test limited.fits[:limited].success
    @test !limited.fits[:limited].converged
    @test limited.asr === nothing
    @test_throws ArgumentError fit_compare_estim(tree,y,candidates)
    @test_throws ArgumentError fit_compare(tree,y,candidates; reconstruct=true)
    @test_throws ArgumentError fit_compare(tree,y,[:BM1,:BM1])
    @test_throws ArgumentError fit_compare(tree,y,[ContinuousModelCandidate(name=:bad,model=:EnvExp,
        kwargs=(environment=env,guess_sigma2=-1.,))])
    plain = fit_compare(tree,y,[:BM1,:EB];max_iterations=30)
    @test plain.asr === nothing
end
