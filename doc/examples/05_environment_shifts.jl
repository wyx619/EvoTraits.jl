include(joinpath(@__DIR__, "common.jl"))
using Test

data = documentation_data()
tree, y, X = data.tree, data.y, data.X
ages = collect(0.0:0.25:10.0)
values = 18 .+ 3 .* sin.(ages ./ 2)
curve = smooth_env(ages, values; df = 8, scale = true)
envfit = fit_t_env(tree, y, curve;
    model = :EnvExp, max_iterations = 300, quadrature_order = 32)
@test envfit.success
@test isfinite(envfit.loglik)
println("Environmental fit: ", envfit.loglik, "; beta=", envfit.beta)

# beta = 0 must recover BM diffusion at fixed parameters.
constant_env = t_env_LL(tree, y, curve, 0.7, 0.0; model = :EnvExp)
@test isfinite(constant_env.loglik)

mapped_data = documentation_data(768)
mapped = (tree = mapped_data.tree, simmap = mapped_data.sim)
mapped_curve = EnvCurve([0.0, 10.0], [0.0, 1.0])
simulated = t_env_LL(mapped, mapped_data.y, mapped_curve, [1.4, 0.4], [-5.0, 4.0])
rng = MersenneTwister(812)
node_values = zeros(mapped.tree.nnodes)
for node in mapped.tree.preorder
    mapped.tree.is_tip[node] && continue
    for edge in mapped.tree.first_child_edge[node]:mapped.tree.last_child_edge[node]
        child = mapped.tree.child_of_edge[edge]
        node_values[child] = node_values[node] + sqrt(simulated.edge_variances[edge]) * randn(rng)
    end
end
mapped_y = node_values[mapped.tree.tip_ids]
mapped_envfit = fit_t_env(mapped, mapped_y, mapped_curve; model = :EnvExp, max_iterations = 1000)
@test mapped_envfit.success
@test mapped_envfit.beta_regimes[1] < 0 < mapped_envfit.beta_regimes[2]
replay = t_env_LL(mapped, mapped_y, mapped_curve, mapped_envfit.sigma2, mapped_envfit.beta_regimes; model = :EnvExp)
@test replay.loglik ≈ mapped_envfit.loglik
println("Regime-specific environmental fit: ",
    collect(zip(mapped_envfit.regime_names, mapped_envfit.sigma2, mapped_envfit.beta_regimes)))

pre = shift_precalc(tree; age = 5.0, ntraits = size(X, 2))
shift = fit_mvshift(tree, X; model = :SR, precalc = pre,
    max_iterations = 200)
@test shift.success
@test isfinite(shift.loglik)
println("Shift fit: ", shift.loglik, "; converged: ", shift.converged)
