"""
Numerical rank of the whitened OU mean design. Coefficients follow regime order.
Rank-deficient estimates use the minimum-norm
GLS convention; `identifiable` flags individually estimable coefficients.
"""
Base.@kwdef struct OUMeanDiagnostics
    rank::Int = 0
    ncoefficients::Int = 0
    singular_values::Vector{Float64} = Float64[]
    identifiable::Vector{Bool} = Bool[]
    condition_number::Float64 = Inf
end

"""
    ContinuousFitResult

Result type returned by single-trait continuous model fits such as `BM1`,
`OU1`, and `EB`.

`nuisance` is the common tip observation-error standard deviation, or
`nothing` when disabled. `nuisance_variance` is its variance (zero when disabled).
"""
Base.@kwdef struct ContinuousFitResult <: AbstractContinuousFitResult
    model::Symbol = :unknown
    success::Bool = false
    loglik::Float64 = NaN
    aic::Float64 = NaN
    nparams::Int = 0
    trait_name::String = "trait"
    root_treatment::Symbol = :unknown
    root_mean_mode::Symbol = :unknown
    root_cov_mode::Symbol = :unknown
    sigma2::Float64 = NaN
    alpha::Float64 = NaN
    beta::Float64 = NaN
    theta::Float64 = NaN
    root_state::Float64 = NaN
    converged::Bool = false
    iterations::Int = 0
    f_calls::Int = 0
    theta0::Union{Nothing,Float64} = nothing
    mean_diagnostics::Union{Nothing,OUMeanDiagnostics} = nothing
    nuisance::Union{Nothing,Float64} = nothing
    nuisance_variance::Float64 = nuisance === nothing ? 0.0 : abs2(Float64(nuisance))
end

"""
    ContinuousMultiRegimeResult

Result type returned by multi-regime continuous model fits such as `BMM`,
`OUM`, `OUMV`, `OUMA`, `OUMVA`.

For OU fits, `root_state` stores the conditional root estimate. The `theta0`
field is retained only for reading historical results and is `nothing` in new
fits. `mean_diagnostics` describes
mean identifiability separately from numerical success and optimizer convergence.

`nuisance` and `nuisance_variance` have the same meaning as in
`ContinuousFitResult` and do not vary by regime.
"""
Base.@kwdef struct ContinuousMultiRegimeResult <: AbstractContinuousFitResult
    model::Symbol = :unknown
    success::Bool = false
    loglik::Float64 = NaN
    aic::Float64 = NaN
    nparams::Int = 0
    trait_name::String = "trait"
    regime_names::Vector{String} = String[]
    root_treatment::Symbol = :unknown
    root_mean_mode::Symbol = :unknown
    root_cov_mode::Symbol = :unknown
    sigma2::Vector{Float64} = Float64[]
    alpha::Float64 = NaN
    alpha_regimes::Vector{Float64} = Float64[]
    beta::Float64 = NaN
    beta_regimes::Vector{Float64} = Float64[]
    theta::Float64 = NaN
    theta_regimes::Vector{Float64} = Float64[]
    root_state::Float64 = NaN
    nregimes::Int = 0
    converged::Bool = false
    iterations::Int = 0
    f_calls::Int = 0
    theta0::Union{Nothing,Float64} = nothing
    mean_diagnostics::Union{Nothing,OUMeanDiagnostics} = nothing
    nuisance::Union{Nothing,Float64} = nothing
    nuisance_variance::Float64 = nuisance === nothing ? 0.0 : abs2(Float64(nuisance))
end

"""
    MVContinuousBMResult

Result type returned by multivariate Brownian-motion fits such as `mvBM1`.
"""
Base.@kwdef struct MVContinuousBMResult <: AbstractMVContinuousFitResult
    model::Symbol = :unknown
    backend::Symbol = :unknown
    success::Bool = false
    loglik::Float64 = NaN
    aic::Float64 = NaN
    nparams::Int = 0
    nobs::Int = 0
    ntraits::Int = 0
    trait_names::Vector{String} = String[]
    sigma::Matrix{Float64} = zeros(0, 0)
    theta::Vector{Float64} = Float64[]
    beta::Float64 = NaN
    converged::Bool = false
    iterations::Int = 0
    f_calls::Int = 0
end

"""
    MVContinuousMultiBMResult

Result type returned by multi-regime multivariate Brownian-motion fits such as
`mvBMM`.
"""
Base.@kwdef struct MVContinuousMultiBMResult <: AbstractMVContinuousFitResult
    model::Symbol = :unknown
    backend::Symbol = :unknown
    success::Bool = false
    loglik::Float64 = NaN
    aic::Float64 = NaN
    nparams::Int = 0
    nobs::Int = 0
    ntraits::Int = 0
    nregimes::Int = 0
    trait_names::Vector{String} = String[]
    regime_names::Vector{String} = String[]
    sigma::Array{Float64, 3} = zeros(0, 0, 0)
    theta::Matrix{Float64} = zeros(0, 0)
    converged::Bool = false
    iterations::Int = 0
    f_calls::Int = 0
end
