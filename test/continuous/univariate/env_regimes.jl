@testset "Environmental BM with SIMMAP" begin
    mapped = read_simmap(
        "((a:{cold,0.2:warm,0.5:cold,0.3},b:{cold,0.3:warm,0.5:cold,0.2}):{cold,2},(c:{cold,2},d:{cold,2}):{cold,1});";
        rev_order=false,state_order=["cold","warm"])
    tree,simmap = mapped.tree,mapped.simmap
    in_memory = (;tree,simmap)
    env = EnvCurve([0.,1.5,3.],[0.,0.5,1.])
    sigma = [0.7,1.4]
    y = [0.4,-0.7,1.2,0.1]
    edge_for(label) = findfirst(==(tree.tip_ids[findfirst(==(label),tree.tip_labels)]),tree.child_of_edge)
    a,b = edge_for("a"),edge_for("b")
    @test simmap.mapped_edge[a,:] == simmap.mapped_edge[b,:]

    paths = zeros(tree.ntips,tree.nedges)
    for (i,tip) in enumerate(tree.tip_ids)
        node = tip
        while node != tree.root
            edge = findfirst(==(node),tree.child_of_edge)
            paths[i,edge] = 1.0
            node = tree.parent_of_edge[edge]
        end
    end
    for model in (:EnvExp,:EnvLin)
        beta = model === :EnvExp ? [-0.4,0.9] : [0.4,2.2]
        function integral(r,lo,hi)
            s,p = sigma[r],beta[r]
            return model === :EnvExp ? s*exp(p*lo/3)*expm1(p*(hi-lo)/3)/(p/3) :
                s*(hi-lo)+(p-s)*(hi^2-lo^2)/6
        end
        expected = [integral(1,3-tree.dist_from_root[tree.child_of_edge[e]],
            3-tree.dist_from_root[tree.parent_of_edge[e]]) for e in 1:tree.nedges]
        expected[a] += integral(2,0.3,0.8)-integral(1,0.3,0.8)
        expected[b] += integral(2,0.2,0.7)-integral(1,0.2,0.7)
        fitted = t_env_LL(mapped,y,env,sigma,beta;model,quadrature_breakpoints=[0.35,0.85])
        @test fitted isa EnvMultiRegimeFitResult
        @test fitted.success
        @test !fitted.converged
        @test fitted.regime_names == ["cold","warm"]
        @test fitted.sigma2 == sigma && fitted.beta_regimes == beta
        @test fitted.nparams == 5
        @test fitted.edge_variances ≈ expected atol=1e-12
        @test fitted.edge_variances[a] > fitted.edge_variances[b]
        @test fitted.environment_ranges[1] == (0.,1.)
        @test collect(fitted.environment_ranges[2]) ≈ [0.2/3,0.8/3]
        for values in (y,[NaN,-0.7,1.2,0.1])
            errors = [0.0,0.2,0.1,0.3]
            nuisance = 0.2
            profile = t_env_LL(in_memory,values,env,sigma,beta;model,error=errors,nuisance)
            observed = findall(!isnan,values)
            covariance = paths*Diagonal(expected)*paths' + Diagonal(errors.^2 .+ nuisance^2)
            F = cholesky(Symmetric(covariance[observed,observed]))
            one = ones(length(observed))
            root = dot(one,F\values[observed])/dot(one,F\one)
            residual = values[observed] .- root
            ll = -0.5*(dot(residual,F\residual)+logdet(F)+length(observed)*log(2pi))
            @test profile.loglik ≈ ll atol=1e-11
            @test profile.theta ≈ root atol=1e-12
            @test profile.nparams == 6
            @test profile.nobs == length(observed)
        end
        bmm = bmm_LL(tree,y,simmap,sigma)
        no_env = t_env_LL(in_memory,y,env,sigma,model === :EnvExp ? zeros(2) : sigma;model)
        @test no_env.loglik ≈ bmm.loglik atol=1e-12
        @test no_env.edge_variances ≈ simmap.mapped_edge*sigma atol=1e-12
        homogeneous = t_env_LL(in_memory,y,env,fill(first(sigma),2),fill(first(beta),2);model)
        plain = t_env_LL(tree,y,env,first(sigma),first(beta);model)
        @test homogeneous.loglik ≈ plain.loglik atol=1e-12
        @test homogeneous.edge_variances ≈ plain.edge_variances atol=1e-12
        for history in (t -> t/3,smooth_env(0.:0.25:3.,(0.:0.25:3.)./3;df=6))
            alternate = t_env_LL(in_memory,y,history,sigma,beta;model)
            @test alternate.edge_variances ≈ expected atol=1e-12
            @test alternate.loglik ≈ fitted.loglik atol=1e-11
        end
        opt = fit_t_env(in_memory,y,env;model,max_iterations=120)
        replay = t_env_LL(mapped,y,env,opt.sigma2,opt.beta_regimes;model)
        @test opt.success
        @test opt.loglik == replay.loglik
        @test opt.edge_variances == replay.edge_variances
        @test opt.loglik >= no_env.loglik-1e-10
    end
    # The second regime never occupies ages with E >= 1 in the first curve.
    @test t_env_LL(mapped,y,t -> t,sigma,[0.7,0.05];model=:EnvLin).success
    @test !t_env_LL(mapped,y,EnvCurve([0.,3.],[0.,6.]),sigma,[0.7,0.05];model=:EnvLin).success
    # An interior spline extremum can invalidate the rate even when the
    # endpoints of the occupied intervals have positive rates.
    peak = SmoothEnvCurve([0.,3.],[-3.5,-123.5],ones(2),[-3.5,-123.5],
        2.,2.,0.,false,[20.,-100.],[-20.,-20.],zeros(2))
    @test !t_env_LL(mapped,y,peak,sigma,[0.7,0.05];model=:EnvLin).success
    @test !t_env_LL(mapped,y,env,[-0.7,1.4],[0.,0.]).success
    @test_throws ArgumentError t_env_LL(mapped,y,env,sigma,[0.])
    @test_throws ArgumentError fit_t_env(mapped,y,env;guess_beta=[0.])
    @test_throws ArgumentError fit_t_env(mapped,y,t -> 0.5)
    @test_throws ArgumentError fit_t_env(mapped,y,EnvCurve([0.,2.],[0.,1.]))
    @test_throws ArgumentError fit_t_env(mapped,y,env;max_iterations=0)

    limited = fit_t_env(mapped,y,env;max_iterations=1,guess_sigma2=sigma,guess_beta=[-0.4,0.9])
    @test limited.success && !limited.converged
    @test limited.f_calls == 1
    @test limited.beta_regimes == [-0.4,0.9]
    @test limited.sigma2 ≈ sigma
    errors = [0.0,0.1,0.2,0.3]
    frame = DataFrame(taxon=reverse(tree.tip_labels),height=reverse(y),se=reverse(errors))
    from_frame = fit_t_env(mapped,frame,env;trait_col=:height,error=:se,max_iterations=1)
    from_vector = fit_t_env(in_memory,y,env;error=errors,max_iterations=1)
    @test from_frame.loglik == from_vector.loglik
    @test from_frame.trait_name == "height"
    @test from_frame.standard_errors == errors
    @test from_frame.nparams == 6

    calls = Ref(0)
    counted(t) = (calls[] += 1; t/3)
    t_env_LL(mapped,y,counted,sigma,[0.,0.])
    expected_calls = calls[]
    calls[] = 0
    @test fit_t_env(mapped,y,counted;max_iterations=40).success
    @test calls[] == expected_calls

    candidates = [
        ContinuousModelCandidate(name=:bmm,model=:BMM),
        ContinuousModelCandidate(name=:global_exp,model=:EnvExp,kwargs=(environment=env,)),
        ContinuousModelCandidate(name=:mapped_exp,model=:EnvExpM,kwargs=(environment=env,)),
        ContinuousModelCandidate(name=:mapped_lin,model=:EnvLinM,kwargs=(environment=env,)),
    ]
    comparison = fit_compare(mapped,y,candidates;max_iterations=80)
    @test comparison.asr === nothing
    @test length(comparison.fits) == 4
    @test issorted(getfield.(comparison.aic_table,:aic))
    @test comparison.fits[:bmm].nparams == 3
    @test comparison.fits[:global_exp] isa EnvFitResult
    for (name,model) in ((:mapped_exp,:EnvExp),(:mapped_lin,:EnvLin))
        from_comparison = comparison.fits[name]
        direct = fit_t_env(in_memory,y,env;model,max_iterations=80)
        @test from_comparison.regime_names == direct.regime_names == ["cold","warm"]
        @test from_comparison.loglik == direct.loglik
        @test from_comparison.beta_regimes == direct.beta_regimes
    end
    @test_throws ArgumentError fit_compare(in_memory,y,candidates;reconstruct=true)
    @test_throws ArgumentError fit_compare(tree,y,candidates[3:4])
end
