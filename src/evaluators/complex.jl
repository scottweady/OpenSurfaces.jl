# Complex scalar kernels on area sources, as a matrix-free operator on complex densities.
#
# The near corrections are those of the real kernels Re K and Im K (one `area_correction` pass for both, as
# `Evaluator((K1, K2), ad)`), combined into one complex sparse correction; the smooth rule is a direct sum of the
# complex kernel, evaluated once per (target, source) pair. No N × N matrix is formed.

"""Re (`part = 1`) or Im (`part = 2`) of a complex scalar kernel K(r), as a real scalar kernel."""
struct _ComplexPart{K}
    K::K
    part::Int
end
@inline (P::_ComplexPart)(r::Vec2) = (v = P.K(r); P.part == 1 ? real(v) : imag(v))
# the real kernels of the correction pass (a complex LogSplitKernel: its own real tables, no complex evaluation)
_complex_parts(K) = (_ComplexPart(K, 1), _ComplexPart(K, 2))
_complex_parts(K::LogSplitKernel{ComplexF64}) = (real(K), imag(K))

"""
    ComplexEvaluator(K, ad::AreaDisc; targets=:area, bd=nothing, density=:stored, tol=DEFAULT_TOL,
                     near_factor=nothing, opts=nothing)

The potential of a complex scalar kernel `K` (a callable `K(r)::Complex`, `r = x − y`, singular at most like
log ρ at r = 0; coincident points are excluded) from area sources, for complex densities: `E(f)` or `mul!(y, E, f)`,
`f` at the source nodes (`density` as for `Evaluator`). `targets` is `:area`, `:boundary` (with `bd`) or a vector of
points (one target set).
- Near corrections: those of the real kernels Re K and Im K, from one correction pass (`tol`, `near_factor`, `opts`
  as for `area_correction`).
- Far field: the direct sum of K over all non-coincident pairs, threaded over targets (cost ∝ N_trg × N_src per
  apply). A fast kernel helps directly: K is evaluated once per pair.
As an operator: `size(E)`, `eltype(E) = ComplexF64`, `mul!`, `*`; `evaluator_matrix(E)` (dense, for small problems
and checks) and `local_blocks(E, groups)` (dense diagonal blocks on panel groups, `targets = :area`).
"""
struct ComplexEvaluator{K}
    kernel::K
    X::Vector{Vec2}                                    # targets
    src::Vector{Vec2}; w::Vector{Float64}              # sources of the smooth rule and their weights
    C::SparseMatrixCSC{ComplexF64,Int}                 # near corrections, targets × sources
    T::Union{Nothing,SparseMatrixCSC{Float64,Int}}     # density at the nodes → sources (`density = :smooth`)
    ad::AreaDisc
    self::Bool                                         # targets are the mesh nodes
end

function ComplexEvaluator(K, ad::AreaDisc; targets=:area, bd=nothing, density::Symbol=:stored, tol::Real=DEFAULT_TOL,
                          near_factor=nothing, opts=nothing)
    targets isa Tuple && throw(ArgumentError("ComplexEvaluator: one target set"))
    v = K(Vec2(0.31, 0.27))
    v isa Number || throw(ArgumentError("ComplexEvaluator: a scalar kernel (got $(typeof(v)))"))
    Er, Ei = Evaluator(_complex_parts(K), ad; targets, bd, density, fast=:direct, tol,
                       near_factor, opts)
    C = SparseMatrixCSC{ComplexF64,Int}(Er.C[1]) + im * SparseMatrixCSC{ComplexF64,Int}(Ei.C[1])
    ComplexEvaluator(K, Er.trg[1], Er.src, Er.w, C, _source_map(Er), ad, targets === :area)
end

Base.size(E::ComplexEvaluator) = (length(E.X), length(E.ad.x))
Base.size(E::ComplexEvaluator, d::Integer) = size(E)[d]
Base.eltype(::ComplexEvaluator) = ComplexF64

function LinearAlgebra.mul!(y::AbstractVector, E::ComplexEvaluator, x::AbstractVector)
    length(x) == size(E, 2) && length(y) == size(E, 1) || throw(DimensionMismatch("ComplexEvaluator: sizes"))
    u = E.T === nothing ? x : E.T * x
    wu = E.w .* u
    X = E.X; src = E.src; K = E.kernel
    Threads.@threads :static for i in eachindex(X)
        xi = X[i]; s = zero(ComplexF64)
        @inbounds for j in eachindex(src)
            r = xi - src[j]
            (r[1] == 0 && r[2] == 0) && continue
            s += K(r) * wu[j]
        end
        y[i] = s
    end
    mul!(y, E.C, u, true, true)
    y
end
Base.:*(E::ComplexEvaluator, x::AbstractVector) = mul!(zeros(ComplexF64, size(E, 1)), E, x)
(E::ComplexEvaluator)(x::AbstractVector) = E * x

function evaluator_matrix(E::ComplexEvaluator)
    X = E.X; src = E.src; K = E.kernel
    S = zeros(ComplexF64, length(X), length(src))
    Threads.@threads for j in eachindex(src)
        y = src[j]; wj = E.w[j]
        @inbounds for i in eachindex(X)
            r = X[i] - y
            (r[1] == 0 && r[2] == 0) || (S[i, j] = K(r) * wj)
        end
    end
    S .+= E.C
    E.T === nothing ? S : S * E.T
end

"""
    local_blocks(E::ComplexEvaluator, groups) -> (idx, blocks)

The dense diagonal blocks of `evaluator_matrix(E)` on groups of area panels (e.g. `panel_groups(ad)`), for
`targets = :area`: `idx[g]` the nodes of group g and `blocks[g]` the block. The source map of a smooth density mixes
nodes only within a panel, so each block is (smooth rule + corrections) on the group times the map's own block.
"""
function local_blocks(E::ComplexEvaluator, groups)
    E.self || throw(ArgumentError("local_blocks: a ComplexEvaluator with targets = :area"))
    ad = E.ad; p2 = ad.p^2; K = E.kernel
    idx = Vector{Vector{Int}}(undef, length(groups)); blocks = Vector{Matrix{ComplexF64}}(undef, length(groups))
    Threads.@threads :dynamic for g in eachindex(groups)
        nodes = reduce(vcat, [collect((k - 1) * p2 + 1:k * p2) for k in groups[g]])
        B = zeros(ComplexF64, length(nodes), length(nodes))
        @inbounds for (b, j) in enumerate(nodes), (a, i) in enumerate(nodes)
            r = E.X[i] - E.src[j]
            (r[1] == 0 && r[2] == 0) || (B[a, b] = K(r) * E.w[j])
        end
        B .+= E.C[nodes, nodes]
        E.T === nothing || (B = B * Matrix(E.T[nodes, nodes]))
        idx[g] = nodes; blocks[g] = B
    end
    idx, blocks
end
