# The evaluator's far field (evaluator.jl): the fast sum chosen per kernel family (`_area_far`), its application
# (`_far_apply`), the direct and local sums, and the decay radii of remainders.

# `fast = :auto` with few targets: the direct sum. An Ewald apply costs about a·N_src whatever the targets (its grid
# grows with the sources), the direct sum b·N_src·N_trg, so the crossover is a number of targets, and it grows with
# the accuracy (the grid's points per σ). Measured on 13.9k sources, 16 threads (WORKLOG 2026-11-14), for the 3D
# Laplace kernel, Stokeslet3D, StokesKernel and a scalar SymbolKernel: 1000–2000 targets at eps 1e-6, 8000–20000 at
# 1e-10.
_direct_targets(eps) = 2000 * (log10(1 / eps) / 6)^3.5
_few_targets(trg, eps) = sum(length, trg) < _direct_targets(eps)

# the fast sum of area sources, by kernel
function _area_far(K::Stokeslet3D, R, fast, plan, src, trg, self, C, eps)
    length(trg) == 1 || throw(ArgumentError("Evaluator: one target set for Stokeslet3D"))
    fast === :auto && plan === nothing && _few_targets(trg, eps) && (fast = :direct)
    if fast === :direct                  # with a remainder: the direct sum of G3 + R/μ (`_far_apply(::_DirectFar)`)
        R === nothing || R.decay !== :algebraic ||
            throw(ArgumentError("Evaluator: Stokeslet3D's corrections are the Stokeslet's, which an algebraically " *
                                "decaying remainder needs too; use the SymbolKernel itself as the kernel"))
        return _DirectFar()
    end
    fast === :fmm && (R === nothing || throw(ArgumentError("Evaluator: a remainder needs fast = :ewald"));
                      return _FMM3DStokesFar(self))
    plan !== nothing && return _EwaldFar(plan)
    _EwaldFar(self ? EwaldStokes3D(src; μ_3D=K.μ, remainder=R, tol=eps) :
                     EwaldStokes3D(src, trg[1]; μ_3D=K.μ, remainder=R, tol=eps))
end
function _area_far(K::Union{LaplaceKernel3D,BiharmonicGradient2D}, R, fast, plan, src, trg, self, C, eps)
    if R !== nothing && K isa BiharmonicGradient2D && R.far !== nothing
        # Ewald of the whole kernel (the long range samples deep part + remainder, which cancel to a decaying kernel)
        fast in (:auto, :ewald, :direct) ||
            throw(ArgumentError("Evaluator: fast = :auto, :ewald or :direct for BiharmonicGradient2D with a remainder"))
        if fast === :ewald || (fast === :auto && !_few_targets(trg, eps))
            X = reduce(vcat, trg)
            kw = (; out=:bgrad, remainder=R, c0=K.c0, tol=eps)
            return _RadialEwaldFar(length(trg) == 1 && X == src ? RadialEwald2D(:log, src; kw...) :
                                                                RadialEwald2D(:log, src, X; kw...), :bgrad_whole)
        end
    end
    if R !== nothing
        R.far === nothing || K isa BiharmonicGradient2D ||
            throw(ArgumentError("Evaluator: a LaplaceKernel3D remainder with a far field: use the SymbolKernel " *
                                "itself as the kernel (Ewald of the whole kernel)"))
        sc = K isa LaplaceKernel3D
        dmax = maximum(_max_pair_distance(c, X, src; interleaved=!sc) for (c, X) in zip(C, trg))
        dmax < table_range(R) ||
            error("Evaluator: near corrections reach $(dmax / R.scale) × scale, beyond the remainder's table " *
                  "($(table_range(R) / R.scale) × scale)")
        return _LocalFar(max(sc ? _tail_cutoff(R, eps) : _gradient_cutoff(R, K.c0, eps), 1.01dmax),
                         R.decay === :algebraic)
    end
    fast === :direct && return _DirectFar()
    K isa BiharmonicGradient2D && return fast === :ewald ? _radial_far(:log, :bgrad, src, trg, 0.0, eps) : _RFMM2DFar(:bgrad)
    fast === :auto && plan === nothing && _few_targets(trg, eps) && return _DirectFar()
    fast in (:auto, :ewald, :fmm) || throw(ArgumentError("Evaluator: fast = :auto, :ewald, :fmm or :direct for LaplaceKernel3D"))
    fast === :fmm && plan === nothing && return _FMM3DLaplaceFar()
    plan === nothing || plan isa EwaldLaplace3D ||
        throw(ArgumentError("Evaluator: the plan of a LaplaceKernel3D is an EwaldLaplace3D"))
    plan !== nothing && return _EwaldLaplaceFar(plan)
    X = reduce(vcat, trg)
    _EwaldLaplaceFar(length(trg) == 1 && X == src ? EwaldLaplace3D(src; tol=eps) : EwaldLaplace3D(src, X; tol=eps))
end
function _area_far(K::Union{LaplaceKernel2D,LaplaceGradient2D,MHKernel,MHNormalKernel}, R, fast, plan, src, trg, self, C, eps)
    R === nothing || throw(ArgumentError("Evaluator: no remainder for $(typeof(K))"))
    fast === :direct && return _DirectFar()
    fast in (:auto, :ewald, :fmm) || throw(ArgumentError("Evaluator: fast = :auto, :ewald, :fmm or :direct for $(typeof(K))"))
    if fast === :ewald                   # :auto: FMM2D, faster than Ewald at the same accuracy (studies/laplace_ewald)
        return K isa LaplaceKernel2D ? _radial_far(:log, :value, src, trg, 0.0, eps) :
               K isa LaplaceGradient2D ? _radial_far(:log, :gradient, src, trg, 0.0, eps) :
               K isa MHKernel ? _radial_far(:mh, :value, src, trg, K.k, eps) : _radial_far(:mh, :normal, src, trg, K.k, eps)
    end
    K isa LaplaceKernel2D ? _RFMM2DFar(:value) : K isa LaplaceGradient2D ? _RFMM2DFar(:gradient) :
        K isa MHKernel ? _HFMM2DFar(:value) : _HFMM2DFar(:normal)
end
function _radial_far(kind, out, src, trg, k, eps)
    X = reduce(vcat, trg)
    kw = (; k, out=out in (:gradient, :normal) ? :gradient : :value, nd=out === :bgrad ? 3 : 1, tol=eps)
    _RadialEwaldFar(length(trg) == 1 && X == src ? RadialEwald2D(kind, src; kw...) : RadialEwald2D(kind, src, X; kw...), out)
end
# a SymbolKernel as the kernel itself (base Stokeslet3D or LaplaceKernel3D): Ewald of the whole kernel, its remainder
# split by weight (any decay; src/kernels/ewald.jl), coincident pairs skipped as by the direct sum
function _area_far(K::SymbolKernel, R, fast, plan, src, trg, self, C, eps)
    R === nothing || throw(ArgumentError("Evaluator: no remainder for $(typeof(K))"))
    fast in (:auto, :ewald, :direct) ||
        throw(ArgumentError("Evaluator: fast = :auto, :ewald or :direct for a SymbolKernel"))
    ok = K.base isa Stokeslet3D ? K.tensor : K.base isa LaplaceKernel3D && !K.tensor && :value in K.outputs
    if fast === :direct || !ok || (fast === :auto && _few_targets(trg, eps))
        fast === :ewald && throw(ArgumentError("Evaluator: Ewald sums a SymbolKernel with base Stokeslet3D (tensor) " *
                                               "or LaplaceKernel3D (scalar, with :value)"))
        return _DirectFar()
    end
    X = reduce(vcat, trg)
    if K.base isa Stokeslet3D
        length(trg) == 1 || throw(ArgumentError("Evaluator: one target set for a Stokes SymbolKernel under Ewald"))
        return _EwaldFar(self ? EwaldStokes3D(src; μ_3D=K.base.μ, remainder=K, whole=true, tol=eps) :
                                EwaldStokes3D(src, X; μ_3D=K.base.μ, remainder=K, whole=true, tol=eps))
    end
    _EwaldLaplaceFar(length(trg) == 1 && X == src ? EwaldLaplace3D(src; remainder=K, tol=eps) :
                                                  EwaldLaplace3D(src, X; remainder=K, tol=eps))
end
# StokesKernel(μ_2D, μ_3D) = G2 + G3: one Ewald plan of both (Hasimoto's split of G2, the erf split of G3)
function _area_far(K::StokesKernel, R, fast, plan, src, trg, self, C, eps)
    R === nothing || throw(ArgumentError("Evaluator: no remainder for StokesKernel (use Stokeslet3D with a remainder)"))
    fast in (:auto, :ewald, :direct) || throw(ArgumentError("Evaluator: fast = :auto, :ewald or :direct for StokesKernel"))
    (fast === :direct || !(isfinite(K.μ_2D) || isfinite(K.μ_3D)) || (fast === :auto && _few_targets(trg, eps))) &&
        return _DirectFar()
    length(trg) == 1 || throw(ArgumentError("Evaluator: one target set for StokesKernel under Ewald"))
    _EwaldFar(self ? EwaldStokes3D(src; μ_3D=K.μ_3D, μ_2D=K.μ_2D, tol=eps) :
                     EwaldStokes3D(src, trg[1]; μ_3D=K.μ_3D, μ_2D=K.μ_2D, tol=eps))
end
# the gradient of LaplaceKernel3D or of a scalar SymbolKernel (base LaplaceKernel3D): Ewald with out = :gradient (the
# SymbolKernel as the plan's remainder); a given plan (several densities: `nd`) must be such a plan
function _area_far(K::GradientKernel, R, fast, plan, src, trg, self, C, eps)
    R === nothing || throw(ArgumentError("Evaluator: no remainder for a GradientKernel (pass the SymbolKernel to it)"))
    fast in (:auto, :ewald, :direct) ||
        throw(ArgumentError("Evaluator: fast = :auto, :ewald or :direct for a GradientKernel"))
    if plan !== nothing
        plan isa EwaldLaplace3D && plan.out === :gradient ||
            throw(ArgumentError("Evaluator: the plan of a GradientKernel is an EwaldLaplace3D with out = :gradient"))
        return _EwaldLaplaceFar(plan)
    end
    (fast === :direct || (fast === :auto && _few_targets(trg, eps))) && return _DirectFar()
    X = reduce(vcat, trg)
    _EwaldLaplaceFar(length(trg) == 1 && X == src ? EwaldLaplace3D(src; remainder=K.rem, out=:gradient, tol=eps) :
                                                  EwaldLaplace3D(src, X; remainder=K.rem, out=:gradient, tol=eps))
end
function _area_far(K, R, fast, plan, src, trg, self, C, eps)
    R === nothing || throw(ArgumentError("Evaluator: no remainder for $(typeof(K))"))
    _DirectFar()
end

_split(v::AbstractVector, trg) = (o = cumsum([0; length.(trg)]); [v[o[s]+1:o[s+1]] for s in eachindex(trg)])
_split(m::AbstractMatrix, trg) = (o = cumsum([0; length.(trg)]); [m[:, o[s]+1:o[s+1]] for s in eachindex(trg)])

_far_apply(F::_EwaldFar, E, q, eps) = [ewald_apply(F.plan, q)]
_far_apply(F::_EwaldLaplaceFar, E, q, eps) = _split(ewald_apply(F.plan, q), E.trg)
function _far_apply(F::_RadialEwaldFar, E, q, eps)
    F.kind in (:value, :gradient, :bgrad_whole) && return _split(ewald_apply(F.plan, q), E.trg)
    X = reduce(vcat, E.trg)
    if F.kind === :normal
        g = ewald_apply(F.plan, q); n = E.kernel.n
        return _split([dot(g[i], n[i]) for i in eachindex(X)], E.trg)
    end
    # :bgrad, as the FMM path: (x − y)(2 log ρ + c0) = 2(x P₀ − P_y) + c0 (x Q − Q_y), P = Σ q {1, y} log ρ
    y1 = first.(E.src); y2 = last.(E.src)
    p = 2π .* ewald_apply(F.plan, [q q .* y1 q .* y2])
    c0 = E.kernel.c0
    Q = sum(q); Qy = Vec2(sum(q .* y1), sum(q .* y2))
    _split([(2 * (X[i] * p[i, 1] - Vec2(p[i, 2], p[i, 3])) + c0 * (X[i] * Q - Qy)) / 8π for i in eachindex(X)], E.trg)
end
_far_apply(F::_FMM3DStokesFar, E, q, eps) =
    [F.self ? stokes3d_plane_apply(E.src, q; μ_3D=E.kernel.μ, eps=eps).u :
              stokes3d_plane_apply(E.src, q, E.trg[1]; μ_3D=E.kernel.μ, eps=eps).u]

function _far_apply(::_FMM3DLaplaceFar, E, q, eps)
    X = reduce(vcat, E.trg)
    src = zeros(3, length(E.src)); trg = zeros(3, length(X))
    for (i, x) in enumerate(E.src); src[1, i] = x[1]; src[2, i] = x[2]; end
    for (i, x) in enumerate(X); trg[1, i] = x[1]; trg[2, i] = x[2]; end
    v = FMM3D.lfmm3d(eps, src; charges=q, targets=trg, pgt=1)
    v.ier == 0 || error("lfmm3d returned ier = $(v.ier)")
    _split(v.pottarg, E.trg)                                  # FMM3D Laplace returns Σ q/(4π|r|)
end

function _far_apply(F::_RFMM2DFar, E, q, eps)
    X = reduce(vcat, E.trg)
    if F.kind === :bgrad
        # (x − y)(2 log ρ + c0) summed as 2(x P₀ − P_y) + c0 (x Q − Q_y), P = Σ q {1, y} log ρ
        y1 = first.(E.src); y2 = last.(E.src)
        v = FMM2D.rfmm2d(eps=eps, sources=points2xN(E.src), charges=Matrix([q q .* y1 q .* y2]'), targets=points2xN(X), pgt=1, nd=3)
        v.ier == 0 || error("rfmm2d returned ier = $(v.ier)")
        c0 = E.kernel.c0
        Q = sum(q); Qy = Vec2(sum(q .* y1), sum(q .* y2))
        far(x, P) = (2 * (x * P[1] - Vec2(P[2], P[3])) + c0 * (x * Q - Qy)) / 8π
        p = real.(v.pottarg)
        return _split([far(X[i], view(p, :, i)) for i in eachindex(X)], E.trg)
    end
    v = FMM2D.rfmm2d(eps=eps, sources=points2xN(E.src), charges=q, targets=points2xN(X), pgt=2)
    v.ier == 0 || error("rfmm2d returned ier = $(v.ier)")
    F.kind === :value ? _split(real.(v.pottarg) ./ 2π, E.trg) : _split(vec2s(real.(v.gradtarg) ./ 2π), E.trg)
end

function _far_apply(F::_HFMM2DFar, E, q, eps)
    X = reduce(vcat, E.trg)
    v = FMM2D.hfmm2d(eps=eps, zk=complex(0.0, E.kernel.k), sources=points2xN(E.src), charges=complex.(q), targets=points2xN(X),
                     pgt=F.kind === :value ? 1 : 2)
    v.ier == 0 || error("hfmm2d returned ier = $(v.ier)")
    F.kind === :value && return _split(real.(v.pottarg), E.trg)
    g = real.(v.gradtarg); n = E.kernel.n
    _split([g[1, i] * n[i][1] + g[2, i] * n[i][2] for i in eachindex(X)], E.trg)
end

function _far_apply(::_DirectFar, E, q, eps)
    K = E.kernel; nout, nin = E.shape
    tdep = hasmethod(K, Tuple{Int,Vec2})
    E.remainder === nothing && return [_direct_sum(K, Val(tdep), Val(nout), Val(nin), E.src, q, X) for X in E.trg]
    # Stokeslet3D + remainder (a tensor SymbolKernel at μ = 1): as in Ewald, the remainder over all pairs, R(0) = α(0) I
    # at the coincident ones
    KR = _PlusRemainder(K.μ, E.remainder); α0 = E.remainder.table(0.0)[1] / K.μ
    map(E.trg) do X
        u = _direct_sum(KR, Val(false), Val(2), Val(2), E.src, q, X)
        for (i, j) in _coincident_pairs(E.src, X, false)
            u[i] += α0 * q[j]
        end
        u
    end
end

"""G3(r; μ) + R(r)/μ, R a tensor `SymbolKernel` remainder at μ = 1."""
struct _PlusRemainder{R}
    μ::Float64
    R::R
end
@inline (W::_PlusRemainder)(r::Vec2) = ((R11, R12, R22) = remainder_tensor(W.R, r);
                                         G3(r; μ_3D=W.μ) + Mat2(R11, R12, R12, R22) / W.μ)
# Σ_j K(x_i − y_j) q_j, coincident pairs skipped (a function barrier on the kernel and its slots)
function _direct_sum(K, ::Val{tdep}, ::Val{nout}, ::Val{nin}, src, q, X) where {tdep,nout,nin}
    out = zeros(nout == 1 ? Float64 : Vec2, length(X))
    Threads.@threads for i in eachindex(X)
        x = X[i]; acc = zero(eltype(out))
        @inbounds for j in eachindex(src)
            r = x - src[j]
            r[1] == 0 && r[2] == 0 && continue
            M = tdep ? K(i, r) : K(r)
            acc += nout == 1 ? M[1, 1] * q[j] : nin == 1 ? Vec2(M[1, 1], M[2, 1]) * q[j] : Mat2(M) * q[j]
        end
        out[i] = acc
    end
    out
end

function _far_apply(F::_LocalFar, E, q, eps)
    K = E.kernel; R = E.remainder; src = E.src; ρc = F.ρc
    cells, cell = _cell_list(src, ρc)
    map(E.trg) do T
        _local_sum(K, R, q, src, T, cells, cell, ρc, !F.whole)
    end
end

"""Σ_{|x−y| < ρc} (1/(4πρ) + ℓ(ρ)) q at the targets T; with `self`, a target on a source node takes its smooth part
ℓ(0) there (ℓ smooth, integrated by the smooth rule; without it, the corrections hold the whole kernel there)."""
function _local_sum(::LaplaceKernel3D, R::SymbolKernel, q, src, T, cells, cell, ρc, self::Bool=true)
    l0 = R.table(0.0)[1]
    out = zeros(length(T))
    _chunked_foreach(length(T)) do b, i
        _neighbors!(b, T[i], src, cells, cell, ρc^2, 0)
        acc = self && i <= length(src) && T[i] == src[i] ? l0 * q[i] : 0.0   # the self pair (dropped by _neighbors!)
        @inbounds for j in b
            ρ = norm(T[i] - src[j])
            acc += q[j] * (1 / (4π * ρ) + R.table(ρ)[1])              # table clamped: ρc ≤ 1.01 × its range
        end
        out[i] = acc
    end
    out
end
"""Σ_{|x−y| < ρc} ((2 log ρ + c0)/8π + q(ρ)) r q at the targets T (no self term: r = 0)."""
function _local_sum(K::BiharmonicGradient2D, R::SymbolKernel, q, src, T, cells, cell, ρc, self::Bool=true)
    out = zeros(Vec2, length(T))
    _chunked_foreach(length(T)) do b, i
        _neighbors!(b, T[i], src, cells, cell, ρc^2, 0)
        acc = zero(Vec2)
        @inbounds for j in b
            r = T[i] - src[j]; ρ = norm(r)
            acc += (q[j] * ((2log(ρ) + K.c0) / 8π + R.table(ρ)[1])) * r     # table clamped: ρc ≤ 1.01 × its range
        end
        out[i] = acc
    end
    out
end

"""Largest target–source distance among the nonzeros of a correction matrix (rows interleaved by target, or one
row per target with `interleaved=false`)."""
function _max_pair_distance(C::SparseMatrixCSC, T, src; interleaved::Bool=true)
    d = 0.0; rv = rowvals(C)
    for j in axes(C, 2), k in nzrange(C, j)
        d = max(d, norm(T[interleaved ? (rv[k] + 1) ÷ 2 : rv[k]] - src[j]))
    end
    d
end

"""Distance beyond which ρ|∇K| (the bilaplacian gradient (2 log ρ + c0)/8π plus the remainder's q) stays below eps of
its maximum (eps raised to the table's floor): 3000 samples on the table range."""
function _gradient_cutoff(K::SymbolKernel, c0, eps)
    ρs = collect(range(0, table_range(K); length=3001))[2:end]
    g = [ρ * abs((2log(ρ) + c0) / 8π + K.table(ρ)[1]) for ρ in ρs]
    env = reverse(accumulate(max, reverse(g))) ./ maximum(g)
    ρs[findfirst(<=(max(eps, 2minimum(env))), env)]
end

"""Distance beyond which the kernel base + remainder carries less than eps of its integral ∫ K dA (eps raised to the
table's floor): 6000 samples on the table range."""
function _tail_cutoff(K::SymbolKernel, eps)
    ρs = collect(range(0, table_range(K); length=6001))[2:end]; dρ = ρs[2] - ρs[1]
    f = [2π * ρ * abs(K.base(Vec2(ρ, 0)) + K.table(ρ)[1]) for ρ in ρs]       # |K| times the ring length
    tail = reverse(cumsum(reverse(f))) .* dρ ./ kernel_integral(K)
    ρs[findfirst(<=(max(eps, 2minimum(tail))), tail)]
end
