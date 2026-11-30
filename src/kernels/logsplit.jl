# Radial kernels with a logarithmic singularity, K(ρ) = A(ρ) log ρ + B(ρ) (A, B smooth, real or complex), as fast
# piecewise-polynomial tables. A callable model kernel costs most of a direct sum and of the near corrections (which
# evaluate it at thousands of polar points per target); a table costs one short polynomial per pair. The split is
# public (`log_split`), so the line quadrature on Γ takes these kernels without a method of the internal `_log_split`.

"""
    LogSplitKernel(A, B, ρmax; tol=DEFAULT_TOL, deg=9, nsplit=4, npan=64)

The radial kernel K(r) = A(ρ) log ρ + B(ρ), ρ = |r|, from callables A(ρ) and B(ρ) smooth on [0, ρmax], with real or
complex values (a complex kernel is a `LogSplitKernel{ComplexF64}`). A and B are tabulated as piecewise polynomials of
degree `deg` on `npan` uniform panels of [0, ρmax], doubled until the sampled error (between the fitting nodes,
relative to max |A| + max |B|) is at most `tol` (`K.err`). Beyond the first `nsplit` panels K itself is smooth (its
singularity is at least `nsplit` panel widths away) and is tabulated directly, so evaluating it there takes one
polynomial and no logarithm.
- `K(r)` (a scalar kernel for `Evaluator`, `ComplexEvaluator`, line sources), `kernel_value(K, ρ)`;
- `log_split(K, ρ)` -> (A(ρ), B(ρ)): line sources with targets on Γ use it (log product rule);
- `real(K)`, `imag(K)`: the tables of Re K and Im K (exact: the fit is linear in the values).
Valid on [0, ρmax]: beyond, the last panel is extrapolated (inaccurate); choose ρmax ≥ the largest distance used.
"""
struct LogSplitKernel{T<:Union{Float64,ComplexF64}}
    ρmax::Float64; h::Float64; npan::Int; deg::Int; nsplit::Int
    cA::Matrix{T}; cB::Matrix{T}           # (deg + 1) × npan, monomials in the local t ∈ [-1, 1], constant first
    cK::Matrix{T}                          # K itself on panels nsplit + 1 … npan (columns 1:nsplit unused)
    err::Float64
end

function _logsplit_fit(::Type{T}, A, B, ρmax, npan, deg, nsplit) where {T}
    h = ρmax / npan
    x = [cos((2k - 1) * π / (2(deg + 1))) for k in 1:deg+1]
    Vi = inv([xi^j for xi in x, j in 0:deg])
    cA = zeros(T, deg + 1, npan); cB = zeros(T, deg + 1, npan); cK = zeros(T, deg + 1, npan)
    Threads.@threads for i in 1:npan
        ρ = (i - 1) * h .+ h .* (x .+ 1) ./ 2
        a = T.(A.(ρ)); b = T.(B.(ρ))
        cA[:, i] = Vi * a; cB[:, i] = Vi * b
        i > nsplit && (cK[:, i] = Vi * (a .* log.(ρ) .+ b))
    end
    LogSplitKernel{T}(Float64(ρmax), h, npan, deg, nsplit, cA, cB, cK, NaN)
end

function LogSplitKernel(A, B, ρmax::Real; tol::Real=DEFAULT_TOL, deg::Int=9, nsplit::Int=4, npan::Int=64)
    ρmax > 0 || throw(ArgumentError("LogSplitKernel: ρmax must be positive"))
    T = all(v -> v isa Real, (A(0.37ρmax), B(0.37ρmax))) ? Float64 : ComplexF64
    npan = max(npan, nsplit + 1)
    while true
        K = _logsplit_fit(T, A, B, ρmax, npan, deg, nsplit)
        # sampled error: three points per panel between the fitting nodes
        ρs = [(i - 1 + f) * K.h for i in 1:npan for f in (0.137, 0.5, 0.861)]
        sc = maximum(abs ∘ A, ρs) + maximum(abs ∘ B, ρs)
        e = 0.0
        for ρ in ρs
            a, b = log_split(K, ρ)
            e = max(e, abs(a - A(ρ)), abs(b - B(ρ)))
            ρ >= nsplit * K.h && (e = max(e, abs(kernel_value(K, ρ) - (A(ρ) * log(ρ) + B(ρ))) / max(1, abs(log(ρ)))))
        end
        e /= max(sc, floatmin())
        K = LogSplitKernel{T}(K.ρmax, K.h, K.npan, K.deg, K.nsplit, K.cA, K.cB, K.cK, e)
        (e <= tol || npan >= 2^16) && return K
        npan *= 2
    end
end

@inline function _logsplit_panel(K::LogSplitKernel, ρ)
    s = ρ / K.h; i = min(floor(Int, s), K.npan - 1)
    i, 2(s - i) - 1
end
@inline function _horner(c::Matrix, col, t)
    v = c[end, col]
    @inbounds for j in size(c, 1)-1:-1:1
        v = v * t + c[j, col]
    end
    v
end

"""    log_split(K::LogSplitKernel, ρ) -> (A(ρ), B(ρ))"""
@inline function log_split(K::LogSplitKernel, ρ)
    i, t = _logsplit_panel(K, ρ)
    _horner(K.cA, i + 1, t), _horner(K.cB, i + 1, t)
end

"""    kernel_value(K::LogSplitKernel, ρ) -> A(ρ) log ρ + B(ρ)   (ρ > 0)"""
@inline function kernel_value(K::LogSplitKernel, ρ)
    i, t = _logsplit_panel(K, ρ)
    i >= K.nsplit && return _horner(K.cK, i + 1, t)
    _horner(K.cA, i + 1, t) * log(ρ) + _horner(K.cB, i + 1, t)
end
@inline (K::LogSplitKernel)(r::Vec2) = kernel_value(K, norm(r))

# a panel's polynomial and its t-derivative at t
@inline function _horner_d(c::Matrix, col, t)
    v = c[end, col]; d = zero(v)
    @inbounds for j in size(c, 1)-1:-1:1
        d = d * t + v
        v = v * t + c[j, col]
    end
    v, d
end

"""    kernel_derivative(K::LogSplitKernel, ρ) -> K′(ρ) = A′ log ρ + A/ρ + B′   (ρ > 0; the derivative of the tables)"""
@inline function kernel_derivative(K::LogSplitKernel, ρ)
    i, t = _logsplit_panel(K, ρ); s = 2 / K.h            # dt/dρ
    i >= K.nsplit && return _horner_d(K.cK, i + 1, t)[2] * s
    a, da = _horner_d(K.cA, i + 1, t); _, db = _horner_d(K.cB, i + 1, t)
    da * s * log(ρ) + a / ρ + db * s
end

Base.real(K::LogSplitKernel{Float64}) = K
Base.real(K::LogSplitKernel{ComplexF64}) =
    LogSplitKernel{Float64}(K.ρmax, K.h, K.npan, K.deg, K.nsplit, real.(K.cA), real.(K.cB), real.(K.cK), K.err)
Base.imag(K::LogSplitKernel{ComplexF64}) =
    LogSplitKernel{Float64}(K.ρmax, K.h, K.npan, K.deg, K.nsplit, imag.(K.cA), imag.(K.cB), imag.(K.cK), K.err)

# line sources with targets on Γ (log product rule): a real table's split, as for ModHelmholtz2D
function _log_split(K::LogSplitKernel{Float64}, r, τ)
    a, b = log_split(K, norm(r))
    (Mat2(a, 0, 0, 0), Mat2(b, 0, 0, 0))
end
