function _univariate_nuisance_scale(error, trait)
    error === :NA && return nothing
    error === :nuisance || throw(ArgumentError("error must be :NA or :nuisance"))
    observed = filter(!isnan, trait)
    length(observed) >= 2 || throw(ArgumentError("Estimating nuisance requires at least two observations"))
    scale = var(observed)
    isfinite(scale) || throw(ArgumentError("Trait variance must be finite to estimate nuisance"))
    return max(scale, 1e-8)
end

function _univariate_nuisance_bounds(lower, upper, n)
    return (vcat(lower === nothing ? fill(-Inf, n) : lower, 0.0),
            vcat(upper === nothing ? fill(Inf, n) : upper, Inf))
end

# Optimize the variance as a nonnegative fraction of the observed trait variance.
const _UNIVARIATE_NUISANCE_START = 0.1
@inline _univariate_tip_variance(pars, ::Nothing) = 0.0
@inline _univariate_tip_variance(pars, scale::Float64) = scale * pars[end]
@inline _univariate_fitted_nuisance(pars, scale) =
    scale === nothing ? nothing : sqrt(_univariate_tip_variance(pars, scale))

function _univariate_fixed_tip_variance(nuisance::Union{Nothing,Real})
    nuisance === nothing && return 0.0
    sd = Float64(nuisance)
    variance = abs2(sd)
    sd >= 0.0 && isfinite(variance) ||
        throw(ArgumentError("nuisance must be a finite, nonnegative standard deviation with finite variance"))
    return variance
end
