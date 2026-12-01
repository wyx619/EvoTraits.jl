@inline function _mvou_transition(A::AbstractMatrix{<:Real}, t::Real)
    return exp(-Matrix{Float64}(A) * Float64(t))
end

@inline function _mvou_transition_eigen(A::AbstractMatrix{<:Real})
    return eigen(Symmetric(Matrix{Float64}(A)))
end

@inline function _mvou_transition_factor(A::AbstractMatrix{<:Real}, A_decomp::Symbol)
    if A_decomp === :cholesky
        return _mvou_transition_eigen(A)
    elseif A_decomp === :diagonal
        return Diagonal(Float64.(diag(A)))
    elseif _mvou_is_triangular(A_decomp)
        _mvou_validate_triangular_A(A, A_decomp)
        # Orthogonal Schur factors do not require an invertible eigenbasis.
        return schur(Matrix{Float64}(A))
    elseif A_decomp === :schur || A_decomp === :decomposable_positive
        return schur(Matrix{Float64}(A))
    end
    throw(ArgumentError("Unsupported multivariate OU A_decomp=$A_decomp"))
end

function _mvou_transition_from_eigen(eigA, t::Real)
    vals = exp.(-eigA.values .* Float64(t))
    return eigA.vectors * Diagonal(vals) * eigA.vectors'
end

function _mvou_transition_from_eigen!(out::AbstractMatrix{Float64}, eigA, t::Real; increment::Bool = false)
    p = size(out, 1)
    size(out, 2) == p || throw(ArgumentError("transition output must be square"))
    fill!(out, 0.0)
    @inbounds for k in 1:p
        decay = -eigA.values[k] * Float64(t)
        scale = increment ? -expm1(decay) : exp(decay)
        for j in 1:p
            right = eigA.vectors[j, k]
            for i in 1:p
                out[i, j] += eigA.vectors[i, k] * scale * right
            end
        end
    end
    return out
end

# Overwrite the transition with I - Phi without cancelling short-time increments.
function _mvou_mean_increment!(Phi, factor::LinearAlgebra.Eigen, t)
    return _mvou_transition_from_eigen!(Phi, factor, t; increment = true)
end

function _mvou_mean_increment!(Phi, A::Diagonal, t)
    for i in axes(Phi, 1)
        Phi[i, i] = -expm1(-A[i, i] * t)
    end
    return Phi
end

function _mvou_mean_increment!(Phi, factor::LinearAlgebra.Schur, t)
    p = size(Phi, 1)
    T, Z = factor.T, factor.Z
    if t * opnorm(T, Inf) <= 0.5
        E = exp(t * [-T T; zeros(p, 2p)])
        mul!(Phi, Z * (@view E[1:p, p+1:2p]), Z')
    else
        @inbounds for j in 1:p, i in 1:p
            Phi[i, j] = (i == j ? 1.0 : 0.0) - Phi[i, j]
        end
    end
    return Phi
end

@inline function _mvou_logdet_chol(chol)
    s = 0.0
    @inbounds for i in axes(chol.L, 1)
        s += log(chol.L[i, i])
    end
    return 2.0 * s
end

@inline _mvou_cholesky_fast!(M::AbstractMatrix{Float64}) = cholesky!(Symmetric(M))


function _mvou_qinv_logdet(Q::AbstractMatrix{<:Real})
    p = size(Q, 1)
    cholQ = _mvou_cholesky_psd(Q)
    Qinv = Matrix{Float64}(I, p, p)
    ldiv!(Qinv, cholQ, Qinv)
    return Qinv, _mvou_logdet_chol(cholQ)
end

function _mvou_qinv_logdet!(Qinv::AbstractMatrix{Float64}, Q::AbstractMatrix{<:Real})
    p = size(Q, 1)
    size(Qinv) == (p, p) || throw(ArgumentError("Qinv workspace has incompatible dimensions"))
    cholQ = _mvou_cholesky_psd(Q)
    fill!(Qinv, 0.0)
    @inbounds for i in 1:p
        Qinv[i, i] = 1.0
    end
    ldiv!(Qinv, cholQ, Qinv)
    return _mvou_logdet_chol(cholQ)
end

function _mvou_qinv_logdet!(
    Qinv::AbstractMatrix{Float64},
    Q::AbstractMatrix{<:Real},
    work::AbstractMatrix{Float64},
)
    p = size(Q, 1)
    size(Qinv) == (p, p) || throw(ArgumentError("Qinv workspace has incompatible dimensions"))
    size(work) == (p, p) || throw(ArgumentError("Cholesky workspace has incompatible dimensions"))
    copyto!(work, Q)
    try
        cholQ = _mvou_cholesky_fast!(work)
        fill!(Qinv, 0.0)
        @inbounds for i in 1:p
            Qinv[i, i] = 1.0
        end
        ldiv!(Qinv, cholQ, Qinv)
        return _mvou_logdet_chol(cholQ)
    catch err
        err isa PosDefException || rethrow()
        return _mvou_qinv_logdet!(Qinv, Q)
    end
end

function _mvou_qinv_logdet_small!(
    Qinv::AbstractMatrix{Float64},
    Q::AbstractMatrix{<:Real},
    work::AbstractMatrix{Float64},
)
    p = size(Q, 1)
    size(Qinv) == (p, p) || throw(ArgumentError("Qinv workspace has incompatible dimensions"))
    size(work) == (p, p) || throw(ArgumentError("Cholesky workspace has incompatible dimensions"))
    fill!(work, 0.0)
    logdet = 0.0
    @inbounds for j in 1:p
        s = Float64(Q[j, j])
        for k in 1:(j - 1)
            s -= work[j, k] * work[j, k]
        end
        if !(s > 0.0) || !isfinite(s)
            return _mvou_qinv_logdet!(Qinv, Q, work)
        end
        ljj = sqrt(s)
        work[j, j] = ljj
        logdet += 2.0 * log(ljj)
        for i in (j + 1):p
            v = Float64(Q[i, j])
            for k in 1:(j - 1)
                v -= work[i, k] * work[j, k]
            end
            work[i, j] = v / ljj
        end
    end

    fill!(Qinv, 0.0)
    @inbounds for col in 1:p
        for i in 1:p
            v = (i == col ? 1.0 : 0.0)
            for k in 1:(i - 1)
                v -= work[i, k] * Qinv[k, col]
            end
            Qinv[i, col] = v / work[i, i]
        end
        for i in p:-1:1
            v = Qinv[i, col]
            for k in (i + 1):p
                v -= work[k, i] * Qinv[k, col]
            end
            Qinv[i, col] = v / work[i, i]
        end
    end
    @inbounds for j in 1:p
        for i in (j + 1):p
            v = 0.5 * (Qinv[i, j] + Qinv[j, i])
            Qinv[i, j] = v
            Qinv[j, i] = v
        end
    end
    return logdet
end

function _mvou_cholesky_lower_logdet_small!(A::AbstractMatrix{Float64})
    p = size(A, 1)
    size(A, 2) == p || throw(ArgumentError("small Cholesky matrix must be square"))
    logdet = 0.0
    @inbounds for j in 1:p
        s = A[j, j]
        for k in 1:(j - 1)
            s -= A[j, k] * A[j, k]
        end
        s > 0.0 && isfinite(s) || throw(PosDefException(j))
        ljj = sqrt(s)
        A[j, j] = ljj
        logdet += 2.0 * log(ljj)
        for i in (j + 1):p
            v = A[i, j]
            for k in 1:(j - 1)
                v -= A[i, k] * A[j, k]
            end
            A[i, j] = v / ljj
        end
    end
    return logdet
end

function _mvou_cholesky_solve_matrix_small!(
    X::AbstractMatrix{Float64},
    L::AbstractMatrix{Float64},
    nrows::Integer,
    ncols::Integer,
)
    nrows = Int(nrows)
    ncols = Int(ncols)
    @inbounds for col in 1:ncols
        for i in 1:nrows
            v = X[i, col]
            for k in 1:(i - 1)
                v -= L[i, k] * X[k, col]
            end
            X[i, col] = v / L[i, i]
        end
        for i in nrows:-1:1
            v = X[i, col]
            for k in (i + 1):nrows
                v -= L[k, i] * X[k, col]
            end
            X[i, col] = v / L[i, i]
        end
    end
    return X
end

function _mvou_cholesky_solve_vector_small!(
    x::AbstractVector{Float64},
    L::AbstractMatrix{Float64},
    nrows::Integer,
)
    nrows = Int(nrows)
    @inbounds begin
        for i in 1:nrows
            v = x[i]
            for k in 1:(i - 1)
                v -= L[i, k] * x[k]
            end
            x[i] = v / L[i, i]
        end
        for i in nrows:-1:1
            v = x[i]
            for k in (i + 1):nrows
                v -= L[k, i] * x[k]
            end
            x[i] = v / L[i, i]
        end
    end
    return x
end

function _mvou_stationary_covariance(A::AbstractMatrix{<:Real}, Sigma::AbstractMatrix{<:Real})
    p = size(A, 1)
    size(A, 2) == p || throw(ArgumentError("A must be square"))
    size(Sigma, 1) == size(Sigma, 2) == p || throw(ArgumentError("Sigma dimensions must match A"))
    return _mvou_stationary_covariance(_mvou_transition_eigen(A), Sigma)
end

function _mvou_stationary_covariance(
    A::AbstractMatrix{<:Real},
    Sigma::AbstractMatrix{<:Real},
    A_decomp::Symbol,
)
    p = size(A, 1)
    size(A, 2) == p || throw(ArgumentError("A must be square"))
    size(Sigma, 1) == size(Sigma, 2) == p || throw(ArgumentError("Sigma dimensions must match A"))
    if A_decomp === :cholesky
        return _mvou_stationary_covariance(_mvou_transition_eigen(A), Sigma)
    elseif A_decomp === :diagonal
        alpha = Float64.(diag(A))
        S = zeros(Float64, p, p)
        for j in 1:p, i in 1:p
            S[i, j] = Float64(Sigma[i, j]) / (alpha[i] + alpha[j])
        end
        return (S + S') / 2
    elseif A_decomp === :schur || A_decomp === :decomposable_positive || _mvou_is_triangular(A_decomp)
        _mvou_is_triangular(A_decomp) && _mvou_validate_triangular_A(A, A_decomp)
        K = kron(I(p), Matrix{Float64}(A)) + kron(Matrix{Float64}(A), I(p))
        vecS = K \ vec(Matrix{Float64}(Sigma))
        S = reshape(vecS, p, p)
        return (S + S') / 2
    end
    throw(ArgumentError("Unsupported multivariate OU A_decomp=$A_decomp"))
end

function _mvou_transition_from_schur(F::LinearAlgebra.Schur, t::Real)
    Texp = exp(-Matrix{Float64}(F.T) * Float64(t))
    Z = Matrix{Float64}(F.Z)
    return Z * Texp * transpose(Z)
end

function _mvou_transition_from_schur!(out::AbstractMatrix{Float64}, F::LinearAlgebra.Schur, t::Real)
    p = size(out, 1)
    size(out, 2) == p || throw(ArgumentError("transition output must be square"))
    Z = Matrix{Float64}(F.Z)
    Texp = exp(-Matrix{Float64}(F.T) * Float64(t))
    tmp = Z * Texp
    out .= tmp * transpose(Z)
    return out
end

@inline function _mvou_transition_from_factor(factor, A_decomp::Symbol, t::Real)
    if A_decomp === :cholesky
        return _mvou_transition_from_eigen(factor, t)
    elseif A_decomp === :diagonal
        return Diagonal(exp.(-Float64.(diag(factor)) .* Float64(t)))
    elseif A_decomp === :schur || A_decomp === :decomposable_positive || _mvou_is_triangular(A_decomp)
        return _mvou_transition_from_schur(factor, t)
    end
    throw(ArgumentError("Unsupported multivariate OU A_decomp=$A_decomp"))
end

@inline function _mvou_transition_from_factor!(out::AbstractMatrix{Float64}, factor, A_decomp::Symbol, t::Real)
    if iszero(t)
        fill!(out, 0.0)
        for i in axes(out, 1)
            out[i, i] = 1.0
        end
        return out
    elseif A_decomp === :cholesky
        return _mvou_transition_from_eigen!(out, factor, t)
    elseif A_decomp === :diagonal
        fill!(out, 0.0)
        for i in axes(out, 1)
            out[i, i] = exp(-Float64(factor[i, i]) * Float64(t))
        end
        return out
    elseif A_decomp === :schur || A_decomp === :decomposable_positive || _mvou_is_triangular(A_decomp)
        return _mvou_transition_from_schur!(out, factor, t)
    end
    throw(ArgumentError("Unsupported multivariate OU A_decomp=$A_decomp"))
end

struct MVOUTransitionCache
    time_index::Dict{Float64,Int}
    phi::Array{Float64,3}
    increment::Array{Float64,3}
    phi_valid::BitVector
    increment_valid::BitVector
end

function _mvou_transition_caches(precalc, p; shared_A::Bool, shared_Sigma::Bool)
    indices = [Dict{Float64,Int}() for _ in 1:(shared_A ? 1 : precalc.nregimes)]
    if precalc.nregimes == 1 || (shared_A && shared_Sigma)
        time_index = only(indices)
        for t in precalc.branch_lengths
            iszero(t) || get!(() -> length(time_index) + 1, time_index, t)
        end
    end
    for segments in precalc.edge_segments, seg in segments
        time_index = indices[shared_A ? 1 : Int(seg.state)]
        iszero(seg.length) || get!(() -> length(time_index) + 1, time_index, seg.length)
    end
    return map(indices) do time_index
        n = length(time_index)
        MVOUTransitionCache(time_index, Array{Float64}(undef, p, p, n),
            Array{Float64}(undef, p, p, n), falses(n), falses(n))
    end
end

@inline function _mvou_cached_transition!(cache::MVOUTransitionCache, factor, decomp, t, i)
    phi = @view cache.phi[:, :, i]
    if !cache.phi_valid[i]
        _mvou_transition_from_factor!(phi, factor, decomp, t)
        cache.phi_valid[i] = true
    end
    return phi
end

@inline function _mvou_cached_increment!(cache::MVOUTransitionCache, phi, factor, t, i)
    increment = @view cache.increment[:, :, i]
    if !cache.increment_valid[i]
        copyto!(increment, phi)
        _mvou_mean_increment!(increment, factor, t)
        cache.increment_valid[i] = true
    end
    return increment
end

function _mvou_stationary_covariance(eigA, Sigma::AbstractMatrix{<:Real})
    p = length(eigA.values)
    size(Sigma, 1) == size(Sigma, 2) == p || throw(ArgumentError("Sigma dimensions must match A"))
    rotated = transpose(eigA.vectors) * Matrix{Float64}(Sigma) * eigA.vectors
    @inbounds for j in 1:p, i in 1:p
        rotated[i, j] /= eigA.values[i] + eigA.values[j]
    end
    S = eigA.vectors * rotated * transpose(eigA.vectors)
    return (S + S') / 2
end

function _mvou_root_covariance(precalc::MVOUPrecalc, bundle::MVOUParameterBundle)
    p = isempty(bundle.A) ? size(bundle.A_regimes, 1) : size(bundle.A, 1)
    precalc.root_cov_mode === :fixed && return zeros(Float64, p, p)
    precalc.root_cov_mode === :random ||
        throw(ArgumentError("Unsupported multivariate OU root_cov_mode=$(precalc.root_cov_mode)"))

    r = precalc.root_regime
    A = isempty(bundle.A_regimes) ? bundle.A : @view(bundle.A_regimes[:, :, r])
    Sigma = isempty(bundle.Sigma_regimes) ? bundle.Sigma : @view(bundle.Sigma_regimes[:, :, r])
    return _mvou_stationary_covariance(A, Sigma, precalc.A_decomp)
end



function _mvou_prepare_diffusion(factor::LinearAlgebra.Eigen, Sigma, decomp)
    return factor.vectors' * Sigma * factor.vectors
end

_mvou_prepare_diffusion(::Diagonal, Sigma, decomp) = Sigma

function _mvou_prepare_diffusion(factor::LinearAlgebra.Schur, Sigma, decomp)
    T, Z = factor.T, factor.Z
    p = size(T, 1)
    scale = maximum(abs, Sigma)
    rotated = Z' * (Sigma / scale) * Z
    stationary = if _mvou_is_triangular(decomp)
        nothing
    else
        S = reshape((kron(I(p), T) + kron(T, I(p))) \ vec(rotated), p, p)
        scale * (Z * S * Z')
    end
    return (; stationary,
        block = [-T rotated; zeros(p, p) T'], scale, rate = opnorm(T, Inf))
end

@inline function _mvou_decay_integral(rate, t)
    return iszero(rate) ? t : -expm1(-rate * t) / rate
end

function _mvou_segment_cov!(out, factor::LinearAlgebra.Eigen, diffusion, Phi, t, work, rotated)
    U, rates = factor.vectors, factor.values
    @inbounds for j in axes(out, 2), i in axes(out, 1)
        rotated[i, j] = diffusion[i, j] * _mvou_decay_integral(rates[i] + rates[j], t)
    end
    mul!(work, U, rotated)
    mul!(out, work, U')
    return out
end

function _mvou_segment_cov!(out, A::Diagonal, Sigma, Phi, t, work, rotated)
    @inbounds for j in axes(out, 2), i in axes(out, 1)
        out[i, j] = Sigma[i, j] * _mvou_decay_integral(A[i, i] + A[j, j], t)
    end
    return out
end

function _mvou_segment_cov!(out, factor::LinearAlgebra.Schur, diffusion, Phi, t, work, rotated)
    short = t * diffusion.rate <= 0.5
    if short || diffusion.stationary === nothing
        # A triangular A can have strong coupling and tiny eigenvalues. Compose
        # short Van Loan increments to avoid subtracting huge stationary covariances.
        halvings = if short
            0
        else
            isfinite(t) && isfinite(diffusion.rate) || throw(PosDefException(0))
            max(0, ceil(Int, log2(t) + log2(diffusion.rate) + 1))
        end
        p = size(out, 1)
        E = exp(ldexp(t, -halvings) * diffusion.block)
        F = @view E[1:p, 1:p]
        V = (@view E[1:p, p+1:2p]) * F'
        for _ in 1:halvings
            V = V + F * V * F'
            F = F * F
        end
        Z = factor.Z
        mul!(out, Z * V, Z', diffusion.scale, 0.0)
    else
        mul!(work, Phi, diffusion.stationary)
        copyto!(out, diffusion.stationary)
        mul!(out, work, Phi', -1.0, 1.0)
    end
    return out
end

function _mvou_prepare_kernels(As, Sigmas, decomp)
    shared_A, shared_Sigma = length(As) == 1, length(Sigmas) == 1
    factors = [_mvou_transition_factor(A, decomp) for A in As]
    diffusion = [_mvou_prepare_diffusion(factors[shared_A ? 1 : r], Sigmas[shared_Sigma ? 1 : r], decomp)
        for r in 1:max(length(As), length(Sigmas))]
    return (; factors, diffusion, decomp, shared_A, shared_Sigma)
end

@inline _mvou_regime_factor(kernel, r) = kernel.factors[kernel.shared_A ? 1 : r]

function _mvou_fill_kernels!(Phi, Q, precalc, As, Sigmas; reuse_phi::Bool = false,
    transition_caches::Union{Nothing,Vector{MVOUTransitionCache}} = nothing)
    p = size(first(As), 1)
    decomp = precalc.A_decomp
    kernel = _mvou_prepare_kernels(As, Sigmas, decomp)
    F, V, tmp, rotated = (zeros(p, p) for _ in 1:4)
    for (edge, t) in enumerate(precalc.branch_lengths)
        P, C = @view(Phi[:, :, edge]), @view(Q[:, :, edge])
        if iszero(t)
            fill!(P, 0.0)
            fill!(C, 0.0)
            for j in 1:p
                P[j, j] = 1.0
            end
        elseif kernel.shared_A && kernel.shared_Sigma
            factor = kernel.factors[1]
            if !reuse_phi
                if transition_caches === nothing
                    _mvou_transition_from_factor!(P, factor, decomp, t)
                else
                    cache = transition_caches[1]
                    copyto!(P, _mvou_cached_transition!(cache, factor, decomp, t, cache.time_index[t]))
                end
            end
            _mvou_segment_cov!(C, factor, kernel.diffusion[1], P, t, tmp, rotated)
        else
            fill!(C, 0.0)
            if !reuse_phi
                fill!(P, 0.0)
                for j in 1:p
                    P[j, j] = 1.0
                end
            end
            for seg in precalc.edge_segments[edge]
                iszero(seg.length) && continue
                r = Int(seg.state)
                factor = _mvou_regime_factor(kernel, r)
                if transition_caches === nothing
                    _mvou_transition_from_factor!(F, factor, decomp, seg.length)
                else
                    cache = transition_caches[kernel.shared_A ? 1 : r]
                    copyto!(F, _mvou_cached_transition!(cache, factor, decomp, seg.length, cache.time_index[seg.length]))
                end
                _mvou_segment_cov!(V, factor, kernel.diffusion[r], F, seg.length, tmp, rotated)
                mul!(tmp, F, C)
                copyto!(C, V)
                mul!(C, tmp, F', 1.0, 1.0)
                if !reuse_phi
                    mul!(tmp, F, P)
                    copyto!(P, tmp)
                end
            end
        end
        @inbounds for j in 1:p, i in j+1:p
            C[i, j] = C[j, i] = (C[i, j] + C[j, i]) / 2
        end
    end
    return (; Phi, Q)
end

function _mvou_kernel_cache(precalc, As, Sigmas)
    p, n = size(first(As), 1), length(precalc.branch_lengths)
    return _mvou_fill_kernels!(Array{Float64}(undef, p, p, n),
        Array{Float64}(undef, p, p, n), precalc, As, Sigmas)
end

function _mvou_kernel_blocks(bundle::MVOUParameterBundle)
    As = isempty(bundle.A_regimes) ? (bundle.A,) : eachslice(bundle.A_regimes; dims = 3)
    Sigmas = isempty(bundle.Sigma_regimes) ? (bundle.Sigma,) : eachslice(bundle.Sigma_regimes; dims = 3)
    return As, Sigmas
end

function _mvou_cache_inverses!(branch, Qinv, logdet_Q, chol_work)
    p = size(branch.Q, 1)
    work = chol_work === nothing ? zeros(p, p) : chol_work
    for edge in axes(branch.Q, 3)
        Q = @view branch.Q[:, :, edge]
        inverse = @view Qinv[:, :, edge]
        logdet_Q[edge] = if iszero(Q)
            fill!(inverse, 0.0)
            NaN
        else
            _mvou_qinv_logdet_small!(inverse, Q, work)
        end
    end
    return merge(branch, (; Qinv, logdet_Q))
end

function _mvou_cache_inverses(branch)
    return _mvou_cache_inverses!(branch, similar(branch.Q), zeros(size(branch.Q, 3)), nothing)
end

function _mvou_branch_cache(precalc, A, Sigma)
    return _mvou_cache_inverses(_mvou_kernel_cache(precalc, (A,), (Sigma,)))
end

function _mvou_branch_cache!(Phi, Q, Qinv, logdet_Q, precalc, A, Sigma;
    chol_work = nothing, reuse_phi::Bool = false)
    branch = _mvou_fill_kernels!(Phi, Q, precalc, (A,), (Sigma,); reuse_phi)
    return _mvou_cache_inverses!(branch, Qinv, logdet_Q, chol_work)
end

function _mvoumv_branch_cache(precalc, A, Sigma_regimes)
    return _mvou_cache_inverses(_mvou_kernel_cache(precalc, (A,), eachslice(Sigma_regimes; dims = 3)))
end

function _mvoumv_branch_cache!(Phi, Q, Qinv, logdet_Q, precalc, A, Sigma_regimes;
    chol_work = nothing)
    branch = _mvou_fill_kernels!(Phi, Q, precalc, (A,), eachslice(Sigma_regimes; dims = 3))
    return _mvou_cache_inverses!(branch, Qinv, logdet_Q, chol_work)
end

function _mvouma_branch_cache(precalc, A_regimes, Sigma)
    return _mvou_cache_inverses(_mvou_kernel_cache(precalc, eachslice(A_regimes; dims = 3), (Sigma,)))
end

function _mvouma_branch_cache!(Phi, Q, Qinv, logdet_Q, precalc, A_regimes, Sigma;
    chol_work = nothing)
    branch = _mvou_fill_kernels!(Phi, Q, precalc, eachslice(A_regimes; dims = 3), (Sigma,))
    return _mvou_cache_inverses!(branch, Qinv, logdet_Q, chol_work)
end

function _mvoumva_branch_cache(precalc, A_regimes, Sigma_regimes)
    return _mvou_cache_inverses(_mvou_kernel_cache(precalc, eachslice(A_regimes; dims = 3), eachslice(Sigma_regimes; dims = 3)))
end

function _mvoumva_branch_cache!(Phi, Q, Qinv, logdet_Q, precalc, A_regimes, Sigma_regimes;
    chol_work = nothing)
    branch = _mvou_fill_kernels!(Phi, Q, precalc, eachslice(A_regimes; dims = 3), eachslice(Sigma_regimes; dims = 3))
    return _mvou_cache_inverses!(branch, Qinv, logdet_Q, chol_work)
end

function _mvou_normalize_design!(W::AbstractMatrix{Float64})
    for row in axes(W, 1)
        denominator = sum(@view W[row, :])
        isfinite(denominator) && !iszero(denominator) ||
            throw(DomainError(denominator, "OU normalized mean design has an undefined row sum"))
        @views W[row, :] ./= denominator
    end
    return W
end

function _mvou_mean_designs!(designs, work, transition, tree, bundle, precalc;
    transition_caches::Union{Nothing,Vector{MVOUTransitionCache}} = nothing)
    _validate_ou_theta0(precalc.root_mean_mode, bundle.theta0)
    p = size(bundle.A, 1)
    if isempty(precalc.edge_segments)
        for node in 1:tree.nnodes
            W = designs[node]
            fill!(W, 0.0)
            for j in 1:p
                W[j, j] += 1.0
            end
        end
        return designs
    end
    root_regime = precalc.root_mean_mode === :regime ? precalc.root_regime : 0
    if isempty(bundle.A_regimes)
        transition_cache = transition_caches === nothing ? nothing : only(transition_caches)
        _mvou_node_design_matrices!(designs, work, transition, tree, bundle.A,
            precalc.edge_segments, precalc.nregimes, precalc.A_decomp; root_regime, transition_cache)
    else
        _mvouma_node_design_matrices!(designs, work, transition, tree, bundle.A_regimes,
            precalc.edge_segments, precalc.nregimes, precalc.A_decomp; root_regime, transition_caches)
    end
    if precalc.root_mean_mode === :stationary
        for node in 1:tree.nnodes
            if tree.dist_from_root[node] == 0.0
                # Continuous t -> 0+ extension of the row-normalized design.
                columns = ((precalc.root_regime - 1) * p + 1):(precalc.root_regime * p)
                designs[node][:, columns] .= bundle.A
            end
            _mvou_normalize_design!(designs[node])
        end
    end
    return designs
end

function _mvou_node_means(
    tree::CompactTree,
    bundle::MVOUParameterBundle,
    precalc::MVOUPrecalc,
)
    p = size(bundle.A, 1)
    q = p * precalc.nregimes
    designs = [zeros(p, q) for _ in 1:tree.nnodes]
    _mvou_mean_designs!(designs, zeros(p, q), zeros(p, p), tree, bundle, precalc)
    means = [W * bundle.theta for W in designs]
    # Preserve the legacy row-standardized design for explicit :theta input.
    if precalc.root_mean_mode === :theta
        for node in 1:tree.nnodes, j in 1:p
            denom = sum(@view designs[node][j, :])
            means[node][j] = abs(denom) <= 1e-12 ? 0.0 : means[node][j] / denom
        end
    end
    return means
end

function _mvou_tip_path_means(
    tree::CompactTree,
    bundle::MVOUParameterBundle,
    precalc::MVOUPrecalc,
    row_standardize::Bool = true,
)
    p = size(bundle.A, 1)
    theta_matrix = reshape(bundle.theta, p, :)
    size(theta_matrix, 2) == precalc.nregimes || throw(ArgumentError("theta regime count must match precalc regime count"))
    if row_standardize
        designs = _mvou_node_design_matrices(tree, bundle.A, precalc.edge_segments, precalc.nregimes, precalc.A_decomp)
        return _mvou_tip_means_from_design(tree, designs, theta_matrix)
    end
    means = _mvou_tip_path_means_from_matrix(tree, bundle.A, theta_matrix, precalc.edge_segments)
    return means
end

function _mvou_node_design_matrices(
    tree::CompactTree,
    A::AbstractMatrix{<:Real},
    edge_segments::Vector{Vector{SimmapSegment}},
    nregimes::Integer,
    A_decomp::Symbol = :cholesky,
    ;
    root_regime::Integer = 0,
)
    p = size(A, 1)
    q = p * nregimes
    designs = [zeros(Float64, p, q) for _ in 1:tree.nnodes]
    return _mvou_node_design_matrices!(designs, zeros(p, q), zeros(p, p),
        tree, A, edge_segments, nregimes, A_decomp; root_regime)
end

function _mvou_node_design_matrices!(
    designs::Vector{Matrix{Float64}},
    work::Matrix{Float64},
    transition_work::Matrix{Float64},
    tree::CompactTree,
    A::AbstractMatrix{<:Real},
    edge_segments::Vector{Vector{SimmapSegment}},
    nregimes::Integer,
    A_decomp::Symbol = :cholesky,
    ;
    root_regime::Integer = 0,
    transition_cache::Union{Nothing,MVOUTransitionCache} = nothing,
)
    p = size(A, 1)
    length(designs) == tree.nnodes || throw(ArgumentError("design workspace node count does not match tree"))
    size(work) == (p, p * nregimes) || throw(ArgumentError("design work matrix has incompatible dimensions"))
    size(transition_work) == (p, p) || throw(ArgumentError("transition work matrix has incompatible dimensions"))
    factor = _mvou_transition_factor(A, A_decomp)
    for W in designs
        fill!(W, 0.0)
    end
    ncols = p * Int(nregimes)
    if root_regime > 0
        cols = ((root_regime - 1) * p + 1):(root_regime * p)
        designs[Int(tree.root)][:, cols] .= Matrix{Float64}(I, p, p)
    end
    for node in tree.preorder
        tree.is_tip[node] && continue
        for edge in tree.first_child_edge[node]:tree.last_child_edge[node]
            edge == 0 && continue
            child = Int(tree.child_of_edge[edge])
            dest = designs[child]
            copyto!(dest, designs[node])
            for seg in edge_segments[Int(edge)]
                iszero(seg.length) && continue
                r = Int(seg.state)
                i_time = transition_cache === nothing ? 0 : transition_cache.time_index[seg.length]
                phi = if transition_cache === nothing
                    _mvou_transition_from_factor!(transition_work, factor, A_decomp, seg.length)
                else
                    _mvou_cached_transition!(transition_cache, factor, A_decomp, seg.length, i_time)
                end
                @inbounds for col in 1:ncols
                    for i in 1:p
                        acc = 0.0
                        for k in 1:p
                            acc += phi[i, k] * dest[k, col]
                        end
                        work[i, col] = acc
                    end
                end
                increment = if transition_cache === nothing
                    _mvou_mean_increment!(transition_work, factor, seg.length)
                else
                    _mvou_cached_increment!(transition_cache, phi, factor, seg.length, i_time)
                end
                offset = (r - 1) * p
                @inbounds for jj in 1:p, ii in 1:p
                    work[ii, offset + jj] += increment[ii, jj]
                end
                copyto!(dest, work)
            end
        end
    end
    return designs
end

function _mvou_tip_means_from_design(
    tree::CompactTree,
    designs::Vector{Matrix{Float64}},
    theta_matrix::AbstractMatrix{<:Real},
)
    p, nregimes = size(theta_matrix)
    theta_vec = vec(Matrix{Float64}(theta_matrix))
    means = Matrix{Float64}(undef, tree.ntips, p)
    for (i, tip) in enumerate(tree.tip_ids)
        W = designs[tip]
        for j in 1:p
            denom = sum(@view W[j, :])
            means[i, j] = abs(denom) <= 1e-12 ? 0.0 : dot(@view(W[j, :]), theta_vec) / denom
        end
    end
    return means
end

function _mvou_tip_path_means_from_matrix(
    tree::CompactTree,
    A::AbstractMatrix{<:Real},
    theta_matrix::AbstractMatrix{<:Real},
    edge_segments::Vector{Vector{SimmapSegment}},
)
    p = size(theta_matrix, 1)
    means = Matrix{Float64}(undef, tree.ntips, p)
    node_means = _mvou_node_path_means_zero(tree, A, theta_matrix, edge_segments)
    for (i, tip) in enumerate(tree.tip_ids)
        means[i, :] .= node_means[tip]
    end
    return means
end

function _mvou_edge_regime_mean(
    start_mean::AbstractVector{<:Real},
    A::AbstractMatrix{<:Real},
    theta_matrix::AbstractMatrix{<:Real},
    segs::Vector{SimmapSegment},
)
    mean_vec = Vector{Float64}(start_mean)
    for seg in segs
        theta_seg = theta_matrix[:, Int(seg.state)]
        Phi_seg = _mvou_transition(A, seg.length)
        mean_vec = theta_seg + Phi_seg * (mean_vec - theta_seg)
    end
    return mean_vec
end

function _mvou_node_path_means(
    tree::CompactTree,
    bundle::MVOUParameterBundle,
    edge_segments::Vector{Vector{SimmapSegment}},
    root_regime::Integer,
)
    p = size(bundle.A, 1)
    theta_matrix = reshape(bundle.theta, p, :)
    means = [zeros(Float64, p) for _ in 1:tree.nnodes]
    means[Int(tree.root)] .= theta_matrix[:, root_regime]
    for node in tree.preorder
        tree.is_tip[node] && continue
        for edge in tree.first_child_edge[node]:tree.last_child_edge[node]
            edge == 0 && continue
            child = Int(tree.child_of_edge[edge])
            means[child] .= _mvou_edge_regime_mean(means[node], bundle.A, theta_matrix, edge_segments[Int(edge)])
        end
    end
    return means
end

function _mvou_node_path_means_zero(
    tree::CompactTree,
    A::AbstractMatrix{<:Real},
    theta_matrix::AbstractMatrix{<:Real},
    edge_segments::Vector{Vector{SimmapSegment}},
)
    p = size(theta_matrix, 1)
    means = [zeros(Float64, p) for _ in 1:tree.nnodes]
    for node in tree.preorder
        tree.is_tip[node] && continue
        for edge in tree.first_child_edge[node]:tree.last_child_edge[node]
            edge == 0 && continue
            child = Int(tree.child_of_edge[edge])
            means[child] .= _mvou_edge_regime_mean(means[node], A, theta_matrix, edge_segments[Int(edge)])
        end
    end
    return means
end

function _mvouma_tip_path_means(
    tree::CompactTree,
    bundle::MVOUParameterBundle,
    precalc::MVOUPrecalc,
    row_standardize::Bool = true,
)
    p = size(bundle.A, 1)
    theta_matrix = reshape(bundle.theta, p, :)
    size(theta_matrix, 2) == precalc.nregimes || throw(ArgumentError("theta regime count must match precalc regime count"))
    size(bundle.A_regimes, 3) == precalc.nregimes || throw(ArgumentError("A_regimes regime count must match precalc"))
    if row_standardize
        designs = _mvouma_node_design_matrices(tree, bundle.A_regimes, precalc.edge_segments, precalc.nregimes, precalc.A_decomp)
        return _mvou_tip_means_from_design(tree, designs, theta_matrix)
    end
    means = _mvouma_tip_path_means_from_matrix(tree, bundle.A_regimes, theta_matrix, precalc.edge_segments)
    return means
end

function _mvouma_node_design_matrices(
    tree::CompactTree,
    A_regimes::Array{Float64, 3},
    edge_segments::Vector{Vector{SimmapSegment}},
    nregimes::Integer,
    A_decomp::Symbol = :cholesky,
    ;
    root_regime::Integer = 0,
)
    p = size(A_regimes, 1)
    q = p * nregimes
    designs = [zeros(Float64, p, q) for _ in 1:tree.nnodes]
    return _mvouma_node_design_matrices!(designs, zeros(p, q), zeros(p, p),
        tree, A_regimes, edge_segments, nregimes, A_decomp; root_regime)
end

function _mvouma_node_design_matrices!(
    designs::Vector{Matrix{Float64}},
    work::AbstractMatrix{Float64},
    transition_work::AbstractMatrix{Float64},
    tree::CompactTree,
    A_regimes::Array{Float64, 3},
    edge_segments::Vector{Vector{SimmapSegment}},
    nregimes::Integer,
    A_decomp::Symbol = :cholesky,
    ;
    root_regime::Integer = 0,
    transition_caches::Union{Nothing,Vector{MVOUTransitionCache}} = nothing,
)
    p = size(A_regimes, 1)
    q = p * Int(nregimes)
    length(designs) == tree.nnodes || throw(ArgumentError("design workspace node count does not match tree"))
    size(work) == (p, q) || throw(ArgumentError("design work matrix has incompatible dimensions"))
    size(transition_work) == (p, p) || throw(ArgumentError("transition work matrix has incompatible dimensions"))
    factors = [_mvou_transition_factor(A_regimes[:, :, r], A_decomp) for r in 1:nregimes]
    for W in designs
        size(W) == (p, q) || throw(ArgumentError("design workspace has incompatible dimensions"))
        fill!(W, 0.0)
    end
    if root_regime > 0
        cols = ((root_regime - 1) * p + 1):(root_regime * p)
        designs[Int(tree.root)][:, cols] .= Matrix{Float64}(I, p, p)
    end
    for node in tree.preorder
        tree.is_tip[node] && continue
        for edge in tree.first_child_edge[node]:tree.last_child_edge[node]
            edge == 0 && continue
            child = Int(tree.child_of_edge[edge])
            copyto!(designs[child], designs[node])
            for seg in edge_segments[Int(edge)]
                iszero(seg.length) && continue
                r = Int(seg.state)
                factor = factors[r]
                increment = if transition_caches === nothing
                    _mvou_transition_from_factor!(transition_work, factor, A_decomp, seg.length)
                    mul!(work, transition_work, designs[child])
                    _mvou_mean_increment!(transition_work, factor, seg.length)
                else
                    cache = transition_caches[r]
                    i_time = cache.time_index[seg.length]
                    phi = _mvou_cached_transition!(cache, factor, A_decomp, seg.length, i_time)
                    copyto!(transition_work, phi)
                    mul!(work, transition_work, designs[child])
                    _mvou_cached_increment!(cache, phi, factor, seg.length, i_time)
                end
                offset = (r - 1) * p
                @inbounds for j in 1:p, i in 1:p
                    work[i, offset + j] += increment[i, j]
                end
                copyto!(designs[child], work)
            end
        end
    end
    return designs
end

function _mvouma_tip_path_means_from_matrix(
    tree::CompactTree,
    A_regimes::Array{Float64, 3},
    theta_matrix::AbstractMatrix{<:Real},
    edge_segments::Vector{Vector{SimmapSegment}},
)
    p = size(theta_matrix, 1)
    means = Matrix{Float64}(undef, tree.ntips, p)
    node_means = _mvouma_node_path_means_zero(tree, A_regimes, theta_matrix, edge_segments)
    for (i, tip) in enumerate(tree.tip_ids)
        means[i, :] .= node_means[tip]
    end
    return means
end

function _mvouma_edge_regime_mean(
    start_mean::AbstractVector{<:Real},
    A_regimes::Array{Float64, 3},
    theta_matrix::AbstractMatrix{<:Real},
    segs::Vector{SimmapSegment},
)
    mean_vec = Vector{Float64}(start_mean)
    for seg in segs
        r = Int(seg.state)
        theta_seg = theta_matrix[:, r]
        Phi_seg = _mvou_transition(A_regimes[:, :, r], seg.length)
        mean_vec = theta_seg + Phi_seg * (mean_vec - theta_seg)
    end
    return mean_vec
end

function _mvouma_node_path_means(
    tree::CompactTree,
    bundle::MVOUParameterBundle,
    edge_segments::Vector{Vector{SimmapSegment}},
    root_regime::Integer,
)
    p = size(bundle.A, 1)
    theta_matrix = reshape(bundle.theta, p, :)
    means = [zeros(Float64, p) for _ in 1:tree.nnodes]
    means[Int(tree.root)] .= theta_matrix[:, root_regime]
    for node in tree.preorder
        tree.is_tip[node] && continue
        for edge in tree.first_child_edge[node]:tree.last_child_edge[node]
            edge == 0 && continue
            child = Int(tree.child_of_edge[edge])
            means[child] .= _mvouma_edge_regime_mean(means[node], bundle.A_regimes, theta_matrix, edge_segments[Int(edge)])
        end
    end
    return means
end

function _mvouma_node_path_means_zero(
    tree::CompactTree,
    A_regimes::Array{Float64, 3},
    theta_matrix::AbstractMatrix{<:Real},
    edge_segments::Vector{Vector{SimmapSegment}},
)
    p = size(theta_matrix, 1)
    means = [zeros(Float64, p) for _ in 1:tree.nnodes]
    for node in tree.preorder
        tree.is_tip[node] && continue
        for edge in tree.first_child_edge[node]:tree.last_child_edge[node]
            edge == 0 && continue
            child = Int(tree.child_of_edge[edge])
            means[child] .= _mvouma_edge_regime_mean(means[node], A_regimes, theta_matrix, edge_segments[Int(edge)])
        end
    end
    return means
end
