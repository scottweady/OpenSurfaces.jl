# The evaluator as a matrix (evaluator.jl): dense, its blocks, and the linear-operator interface.

"""
The pair kernel of the smooth sum, as the dense matrix sees it: `(K, self)`, with K(r) (or K(i, r)) the kernel of the
pairs at distinct points (zero beyond the cutoff of a local sum) and `self` the 2×2 value at coincident pairs
(`nothing`: none). As the apply: Stokeslet3D + remainder over all pairs, R(0) at coincident ones; a local sum of base +
remainder within ρc, ℓ(0) at coincident pairs unless the corrections hold the whole kernel.
"""
function _pair_kernel(E::Evaluator)
    F = E.far; K = E.kernel; R = E.remainder
    if F isa _LocalFar
        W = _WholeKernel(K, R)
        cut = r -> (norm(r) < F.ρc ? W(r) : zero(Mat2))
        self = K isa LaplaceKernel3D && !F.whole ? (l = R.table(0.0)[1]; Mat2(l, 0, 0, l)) : nothing
        return cut, self
    end
    R === nothing && return K, nothing
    K isa BiharmonicGradient2D && return _WholeKernel(K, R), nothing     # Ewald of the whole kernel: all pairs
    α0 = R.table(0.0)[1] / K.μ
    _PlusRemainder(K.μ, R), Mat2(α0, 0, 0, α0)
end

_as_mat(v::Number) = Mat2(v, 0, 0, v)
_as_mat(v) = Mat2(v)

# Σ_j K(x_i − y_j) w_j in the layout of the shape (columns: the source rule's points; `ti`: the global index of each
# target, for a K(i, r)); a function barrier
function _smooth_fill!(M, K, ::Val{tdep}, ::Val{nout}, ::Val{nin}, X, src, w, self, ti=eachindex(X)) where {tdep,nout,nin}
    Threads.@threads for j in eachindex(src)
        y = src[j]; wj = w[j]
        @inbounds for i in eachindex(X)
            r = X[i] - y
            B = r[1] == 0 && r[2] == 0 ? (self === nothing ? continue : self) : _as_mat(tdep ? K(ti[i], r) : K(r))
            B = B * wj
            if nout == 1
                M[i, j] = B[1, 1]
            elseif nin == 1
                M[2i-1, j] = B[1, 1]; M[2i, j] = B[2, 1]
            else
                M[2i-1, 2j-1] = B[1, 1]; M[2i, 2j-1] = B[2, 1]; M[2i-1, 2j] = B[1, 2]; M[2i, 2j] = B[2, 2]
            end
        end
    end
    M
end

# the source weights of the smooth sum: E.w, or the 2×2 weights `source_weight` on a tangentially weighted disc
# (stored density, no upsampling: the sources are its nodes; the corrections refuse other kernels than the 2×2 form)
_fill_weights(E::Evaluator) =
    (E.ad === nothing || E.ad.tw === nothing || E.smooth !== nothing || E.up !== nothing) ? E.w :
    [source_weight(E.ad, j) for j in eachindex(E.w)]

# M += C over C's nonzeros (dense + sparse without a dense copy of C)
function _add_sparse!(M::Matrix{Float64}, C::SparseMatrixCSC)
    rv = rowvals(C); nz = nonzeros(C)
    @inbounds for j in axes(C, 2), k in nzrange(C, j)
        M[rv[k], j] += nz[k]
    end
    M
end

# the map from the nodal density to the values at the source rule's points: identity (`nothing`), the unweighted
# copy's interpolation (:smooth) or the upsampling (both sparse, per panel), interleaved for vector densities
function _source_map(E::Evaluator)
    nin = E.shape[2]
    if E.smooth !== nothing
        ad, Iw = E.smooth; p = ad.p
        T = _panel_blockdiag(ad, Matrix(1.0I, p^2, p^2), kron(Iw, Matrix(1.0I, p, p)))
    elseif E.up !== nothing
        up, ad = E.up
        T = _panel_blockdiag(ad, up.Iu, up.Iw)
    else
        return nothing
    end
    nin == 1 ? T : kron(T, sparse(1.0I, 2, 2))
end

# block diagonal over the panels: `Bu` on plain panels, `Bw` on weighted ones (same size)
function _panel_blockdiag(ad::AreaDisc, Bu::AbstractMatrix, Bw::AbstractMatrix)
    m, n = size(Bu); I_ = Int[]; J_ = Int[]; V_ = Float64[]
    for (k, P) in enumerate(ad.panels)
        B = P.weighted ? Bw : Bu
        for b in 1:n, a in 1:m
            B[a, b] == 0 && continue
            push!(I_, (k - 1) * m + a); push!(J_, (k - 1) * n + b); push!(V_, B[a, b])
        end
    end
    sparse(I_, J_, V_, m * npanels(ad), n * npanels(ad))
end

"""
    evaluator_matrix(E) -> Matrix

The dense matrix of an `Evaluator` with one target set, acting on the density at the source nodes: the smooth rule
(coincident pairs skipped; a remainder over all pairs, with R(0) at coincident ones; a local sum within its cutoff),
plus the corrections. Its layout is the kernel's shape: Nt × N (scalar), 2Nt × N (vector kernel), 2Nt × 2N
(tensor), interleaved, so `M * interleave(f) ≈ interleave(E(f))` (scalar: `M * f ≈ E(f)`); for a fast sum, to its
`eps`. With `density = :smooth` or `upsampling`, the interpolation from the nodes is included.
"""
function evaluator_matrix(E::Evaluator)
    E.nl == 0 || throw(ArgumentError("evaluator_matrix: not for an evaluator with `lines`"))
    length(E.trg) == 1 || throw(ArgumentError("evaluator_matrix: one target set"))
    X = E.trg[1]; nout, nin = E.shape
    K, self = _pair_kernel(E); tdep = hasmethod(K, Tuple{Int,Vec2})
    S = _smooth_fill!(zeros(nout * length(X), nin * length(E.src)), K, Val(tdep), Val(nout), Val(nin), X, E.src,
                      _fill_weights(E), self)
    T = _source_map(E)
    T === nothing && return _add_sparse!(S, E.C[1])
    E.up === nothing ? _add_sparse!(S, E.C[1]) * T : _add_sparse!(S * T, E.C[1])
end

"""
    panel_groups(ad; group=true) -> Vector{Vector{Int}}

Groups of area panels for block preconditioners: the panels over each boundary panel (its edge quad) and each interior
panel alone; `group = false`: one group per panel.
"""
function panel_groups(ad::AreaDisc; group::Bool=true)
    group || return [[k] for k in 1:npanels(ad)]
    cols = Dict{Int,Vector{Int}}(); out = Vector{Vector{Int}}()
    for (k, P) in enumerate(ad.panels)
        if P.bpanel > 0
            push!(get!(cols, P.bpanel, Int[]), k)
        else
            push!(out, [k])
        end
    end
    [[cols[b] for b in sort!(collect(keys(cols)))]; out]
end

"""
    local_blocks(E, groups) -> (idx, blocks)

The diagonal blocks of `evaluator_matrix(E)` on groups of area panels (e.g. `panel_groups(ad)`): for each group, the
indices `idx[g]` of its unknowns in the evaluator's layout (interleaved for a tensor kernel) and the dense block
`blocks[g]` (the smooth rule within the group plus the corrections, from the nodal density). For an evaluator whose
targets are its source mesh's nodes (`targets = :area`, a scalar or tensor kernel, no upsampling); e.g. a
block-Jacobi preconditioner applies `blocks[g] \\ y[idx[g]]` on each group.
"""
function local_blocks(E::Evaluator, groups)
    ok = E.nl == 0 && E.ad !== nothing && length(E.trg) == 1 && E.trg[1] === E.ad.x && E.up === nothing && E.shape[1] == E.shape[2]
    ok || throw(ArgumentError("local_blocks: an evaluator of area sources at their own nodes (targets = :area), a " *
                              "scalar or tensor kernel, no upsampling"))
    ad = E.ad; p2 = ad.p^2; X = E.trg[1]; d = E.shape[1]
    K, self = _pair_kernel(E); tdep = hasmethod(K, Tuple{Int,Vec2})
    T = _source_map(E); w = _fill_weights(E)
    idx = Vector{Vector{Int}}(undef, length(groups)); blocks = Vector{Matrix{Float64}}(undef, length(groups))
    Threads.@threads :dynamic for g in eachindex(groups)
        nodes = reduce(vcat, [collect((k - 1) * p2 + 1:k * p2) for k in groups[g]])
        I_ = d == 1 ? nodes : reduce(vcat, [[2i - 1, 2i] for i in nodes])
        B = zeros(length(I_), length(I_))
        _smooth_fill!(B, K, Val(tdep), Val(d), Val(d), X[nodes], E.src[nodes], w[nodes], self, nodes)
        _add_sparse!(B, E.C[1][I_, I_])
        idx[g] = I_; blocks[g] = T === nothing ? B : B * Matrix(T[I_, I_])
    end
    idx, blocks
end

_ndensity(E::Evaluator) = E.up === nothing ? length(E.src) : length(E.up[2].x)

function Base.size(E::Evaluator)
    E.nl == 0 || throw(ArgumentError("an Evaluator with `lines` has no operator interface"))
    length(E.trg) == 1 || throw(ArgumentError("an Evaluator with several target sets has no single size"))
    (E.shape[1] * length(E.trg[1]), E.shape[2] * _ndensity(E))
end
Base.size(E::Evaluator, d::Integer) = size(E)[d]
Base.eltype(::Evaluator) = Float64

# the apply on a flat vector: interleaved for vector densities and outputs
function _flat_apply(E::Evaluator, x::AbstractVector{<:Real})
    length(x) == size(E, 2) || throw(DimensionMismatch("Evaluator of size $(size(E)) applied to a vector of length $(length(x))"))
    f = E.shape[2] == 1 ? x : [Vec2(x[2j-1], x[2j]) for j in 1:length(x) ÷ 2]
    u = E(f)
    E.shape[1] == 1 ? u : interleave(u)
end

"""
    mul!(y, E::Evaluator, x[, α, β])

y = E x (or α E x + β y) on flat `Float64` vectors: interleaved (x₁, y₁, x₂, y₂, …) for vector densities and
outputs, plain for scalar ones, so that an `Evaluator` is a linear operator for Krylov solvers.
"""
function LinearAlgebra.mul!(y::AbstractVector, E::Evaluator, x::AbstractVector)
    length(y) == size(E, 1) || throw(DimensionMismatch("output of length $(length(y)), Evaluator of size $(size(E))"))
    copyto!(y, _flat_apply(E, x))
end
function LinearAlgebra.mul!(y::AbstractVector, E::Evaluator, x::AbstractVector, α::Number, β::Number)
    length(y) == size(E, 1) || throw(DimensionMismatch("output of length $(length(y)), Evaluator of size $(size(E))"))
    u = _flat_apply(E, x)
    iszero(β) ? (y .= α .* u) : (y .= α .* u .+ β .* y)
end
Base.:*(E::Evaluator, x::AbstractVector{<:Real}) = mul!(zeros(size(E, 1)), E, x)
