# The common evaluator of a potential: S_K[f](x) = ∫ K(x − y) f(y) at a set
# of targets, from sources on an area mesh (`AreaDisc`) or on its boundary (`BoundaryDisc`), as
#   E(f) = far(f) + C f,
# the smooth rule summed by a fast method chosen by the kernel's type, plus sparse local corrections
# (`area_correction`, `line_correction`). It holds the four pieces every potential assembled by hand:
#   1. the fast sum: Ewald (or FMM3D) for `Stokeslet3D` and `LaplaceKernel3D`, FMM2D (or Ewald) for the 2D Laplace and
#      biharmonic kernels and (at wavenumber ik) for the modified Helmholtz ones, Ewald for `StokesKernel` (G2 + G3)
#      and for a `SymbolKernel` of base Stokeslet3D or LaplaceKernel3D (the whole kernel), direct sums for any other
#      callable;
#   2. the local corrections, built once;
#   3. the bookkeeping: target sets (:area, :boundary, or points; several at once share one fast sum), the unweighted
#      copy of the mesh for smooth densities given as physical values (`density = :smooth`; `:stored` takes the
#      mesh's own, edge-weighted, values), and the slots of the 2×2 kernel form that the potential uses;
#   4. a `remainder` (`SymbolKernel`) added to its base kernel: with a far field, in the fast sum (Ewald's long-range
#      multiplier: Stokeslet3D, and BiharmonicGradient2D, whose whole kernel is sampled there); without one, the whole
#      kernel (base + remainder, which decays) is summed directly over the pairs closer than ρc, checked to lie inside
#      the table. That local sum is all-pairs when ρc exceeds the film (a finite depth comparable to its size).

# fast sums (one per kernel family); `_far_apply(F, E, q, eps)` returns one output vector per target set
struct _EwaldFar
    plan::EwaldStokes3D
end
struct _FMM3DStokesFar
    self::Bool
end
struct _FMM3DLaplaceFar end
struct _EwaldLaplaceFar
    plan::EwaldLaplace3D                 # targets: all the sets, concatenated
end
struct _RadialEwaldFar
    plan::RadialEwald2D                  # targets: all the sets, concatenated
    kind::Symbol                         # :value, :gradient, :normal, :bgrad (deep, by moments), :bgrad_whole
end
struct _RFMM2DFar
    kind::Symbol                         # :value, :gradient, :bgrad
end
struct _HFMM2DFar
    kind::Symbol                         # :value, :normal
end
struct _DirectFar end
struct _LocalFar
    ρc::Float64
    whole::Bool                          # corrections of base + remainder (an algebraic remainder): no self term
end

"""
    Evaluator(K, ad::AreaDisc; targets=:area, bd=nothing, density=:stored, fast=:auto, remainder=nothing,
              plan=nothing, tol=DEFAULT_TOL, eps=tol, near_factor=nothing, opts=nothing, upsampling=nothing,
              lines=nothing)
    Evaluator(K, bd::BoundaryDisc; targets, fast=:auto, tol=DEFAULT_TOL, eps=tol)

The potential of kernel `K` from area (or boundary) sources at `targets`: `:area` (the area nodes), `:boundary` (the
nodes of `bd`), a vector of points, or a tuple of these (one fast sum, an output per set). `E(f)` gives the potential
for the density `f` at the source nodes (scalars or `Vec2`, by `kernel_shape(K)`); `evaluator_matrix(E)` the dense
matrix of a direct-sum evaluator.
- `density`: `:stored` takes the mesh's own values (edge-weighted on its weighted panels); `:smooth` physical nodal
  values of a smooth density, integrated on the unweighted copy of the mesh.
- `fast`: `:auto` (by the kernel's type: Ewald for `Stokeslet3D`, `LaplaceKernel3D`, `StokesKernel` and a
  `SymbolKernel` of either 3D base, but the direct sum below about 2000 targets at eps 1e-6, 12000 at 1e-10;
  FMM2D for the 2D kernels; direct sums for other callables), `:ewald`, `:fmm`, `:direct`.
- `remainder`: a `SymbolKernel` added to `K` (head of src/evaluators/evaluator.jl); for `Stokeslet3D` at
  μ = 1 (scaled with `K`), into Ewald's multiplier; for `BiharmonicGradient2D` with a far field, Ewald of the whole
  kernel (`RadialEwald2D(:log; out = :bgrad)`; the local sum under `fast = :direct` or, with `:auto`, few targets);
  for `LaplaceKernel3D` and `BiharmonicGradient2D` without a far field, a local sum over the pairs closer than ρc
  (where the kernel's tail falls below `eps`), all-pairs when ρc exceeds the film.
- `plan`: an existing `EwaldStokes3D` (`EwaldLaplace3D`: targets = all the sets, concatenated) plan of the same
  sources and targets to reuse.
- `near_factor`, `opts`, `upsampling`: passed to `area_correction`. With an `AreaUpsampling` of `ad` (stored
  densities, no remainder) the fast sum runs over its points, the density interpolated to them (`upsample`).
- `tol`: the local corrections; `eps`: the fast sum (fixed here for Ewald and the local sum of a remainder; per call
  `E(f; eps)` for the FMMs).
- `lines`: a `PanelSides` of `ad`: line sources on the panel sides as well, in the same fast sum (their nodes appended
  to the sources) with their own near corrections (`line_correction`); `E(f; line = g)` adds the potential of the line
  density g (values at `lines.bd`'s nodes). Scalar densities, no upsampling; `evaluator_matrix` and the operator
  interface are not available then.

As a linear operator (one target set) on interleaved `Float64` vectors (plain ones for a scalar kernel):
`size(E)`, `mul!(y, E, x)`, `E * x`; `evaluator_matrix(E)` is its dense matrix and `local_blocks(E, groups)` the
diagonal blocks of panel groups (`panel_groups`).
"""
struct Evaluator{K,R,F}
    kernel::K
    remainder::R
    shape::NTuple{2,Int}
    src::Vector{Vec2}
    w::Vector{Float64}
    smooth::Union{Nothing,Tuple{AreaDisc,Matrix{Float64}}}    # :smooth: the mesh and its weighted-rule → Legendre map
    up::Union{Nothing,Tuple{AreaUpsampling,AreaDisc}}          # the far sum on an upsampled rule of the mesh
    ad::Union{Nothing,AreaDisc}                                # the source mesh (area sources)
    trg::Vector{Vector{Vec2}}
    C::Vector{SparseMatrixCSC{Float64,Int}}
    far::F
    eps::Float64
    nl::Int                                                    # line sources (`lines`): the last nl of src and w
    Cl::Vector{SparseMatrixCSC{Float64,Int}}                   # their near corrections, per target set
end

function Evaluator(K, ad::AreaDisc; targets=:area, bd=nothing, density::Symbol=:stored, fast::Symbol=:auto,
                   remainder=nothing, plan=nothing, tol::Real=DEFAULT_TOL, eps::Real=tol, near_factor=nothing,
                   opts=nothing, upsampling=nothing, lines=nothing)
    _check_area_args(ad, density, remainder, upsampling)
    ckw = (; tol, near_factor, opts, upsampling)
    sets = targets isa Tuple ? collect(targets) : [targets]
    srcd, ainfo, smooth = _source_mesh(ad, density)
    sh, Kc = _correction_setup(K, remainder, ad)
    C = [_slots(c, sh) for c in _set_corrections(srcd, ad, Kc, sets, bd, density, ainfo, ckw)]
    Cl = SparseMatrixCSC{Float64,Int}[]
    if lines !== nothing
        lines isa PanelSides || throw(ArgumentError("Evaluator: `lines` is a PanelSides (panel_sides(ad))"))
        upsampling === nothing && sh[2] == 1 ||
            throw(ArgumentError("Evaluator: `lines` takes scalar densities and no upsampling"))
        lq = LineQuad(lines.bd; tol)
        Cl = [_slots(line_correction(Kc, lq, t === :area ? ad.x : t === :boundary ? bd.x : collect(Vec2, t)), sh)
              for t in sets]
    end
    _area_evaluator(K, remainder, sh, C, ad, srcd, smooth, sets, bd, density, fast, plan, upsampling, eps, lines, Cl)
end

"""
    Evaluator((K1, K2, …), ad::AreaDisc; remainder=nothing, kw...) -> (E1, E2, …)

Evaluators of several kernels on the same mesh, targets and `density`, their near corrections from one pass of
`area_correction` (`ncomp`: the rules are built once for all the kernels' slots, see `kernel_shape`). Each is the same
as `Evaluator(Kk, ad; remainder = remainder[k], kw...)`; `remainder` is `nothing` or a tuple with one entry
(`nothing` or a `SymbolKernel`) per kernel. The other keywords are shared, except `plan` (not taken here).
"""
function Evaluator(Ks::Tuple, ad::AreaDisc; targets=:area, bd=nothing, density::Symbol=:stored, fast::Symbol=:auto,
                   remainder=nothing, plan=nothing, tol::Real=DEFAULT_TOL, eps::Real=tol, near_factor=nothing,
                   opts=nothing, upsampling=nothing)
    n = length(Ks)
    n >= 1 || throw(ArgumentError("Evaluator: no kernels"))
    plan === nothing || throw(ArgumentError("Evaluator: `plan` is for one kernel"))
    any(_is_pv, Ks) && throw(ArgumentError("Evaluator: a GradientKernel (principal value) is not taken in a tuple of " *
                                           "kernels; build its own Evaluator"))
    Rs = remainder === nothing ? ntuple(_ -> nothing, n) : remainder
    Rs isa Tuple && length(Rs) == n ||
        throw(ArgumentError("Evaluator: with several kernels, `remainder` is a tuple of one entry per kernel"))
    for R in Rs
        _check_area_args(ad, density, R, upsampling)
    end
    ckw = (; tol, near_factor, opts, upsampling)
    sets = targets isa Tuple ? collect(targets) : [targets]
    srcd, ainfo, smooth = _source_mesh(ad, density)
    setups = [_correction_setup(Ks[k], Rs[k], ad) for k in 1:n]
    # the slots each kernel's potential uses, as column-major entries of its 2×2 form
    lins = Tuple(sh == (1, 1) ? (1,) : sh == (2, 1) ? (1, 2) : (1, 2, 3, 4) for (sh, _) in setups)
    M = sum(length, lins)
    stk = _Stacked{M}(Tuple(_wrap_kernel(Kc) for (_, Kc) in setups), lins)
    Cm = _set_corrections(srcd, ad, stk, sets, bd, density, ainfo, ckw; ncomp=M, transposed=true)
    o = 0
    out = map(1:n) do k
        sh = setups[k][1]; l = lins[k]
        C = [_slots(copy(transpose(_interleave(Cs[o+1:o+length(l)], l))), sh) for Cs in Cm]
        o += length(l)
        _area_evaluator(Ks[k], Rs[k], sh, C, ad, srcd, smooth, sets, bd, density, fast, nothing, upsampling, eps)
    end
    Tuple(out)
end

function _check_area_args(ad, density, remainder, upsampling)
    density in (:stored, :smooth) || throw(ArgumentError("Evaluator: density is :stored or :smooth"))
    if upsampling !== nothing
        density === :stored && remainder === nothing ||
            throw(ArgumentError("Evaluator: upsampling needs density = :stored and no remainder"))
        length(upsampling.x) == npanels(ad) * upsampling.q^2 ||
            throw(ArgumentError("Evaluator: the AreaUpsampling is not of this mesh"))
    end
    nothing
end

# the mesh the sources live on (the unweighted copy for smooth densities), the area targets' panels on it
function _source_mesh(ad, density)
    if density === :smooth
        srcd, Iw, ainfo = unweighted_copy(ad)
        return srcd, ainfo, (ad, Iw)
    end
    ad, nothing, nothing
end

# the kernel's shape and the 2×2 form its corrections take
function _correction_setup(K, remainder, ad)
    sh = kernel_shape(K); Kc = _correction_kernel(K, _probe_kernel(K, sh, ad.x))
    _whole_corrections(K, remainder) && (Kc = _WholeKernel(K, remainder))
    sh, Kc
end

# the corrections of every target set (`kw`: `ncomp`, `transposed` for several kernels at once)
function _set_corrections(srcd, ad, Kc, sets, bd, density, ainfo, ckw; kw...)
    map(sets) do t
        if t === :area
            density === :stored ? area_correction(srcd, Kc; ckw..., kw...) :
                                  area_correction(srcd, Kc; targets=ad.x, target_info=ainfo, ckw..., kw...)
        elseif t === :boundary
            bd === nothing && throw(ArgumentError("Evaluator: targets = :boundary needs `bd`"))
            area_correction(srcd, Kc; targets=bd.x, target_info=boundary_target_info(srcd, bd), ckw..., kw...)
        else
            area_correction(srcd, Kc; targets=collect(Vec2, t), ckw..., kw...)
        end
    end
end

function _area_evaluator(K, remainder, sh, C, ad, srcd, smooth, sets, bd, density, fast, plan, upsampling, eps,
                         lines=nothing, Cl=SparseMatrixCSC{Float64,Int}[])
    trg = Vector{Vec2}[t === :area ? ad.x : t === :boundary ? bd.x : collect(Vec2, t) for t in sets]
    src, w = upsampling === nothing ? (srcd.x, srcd.w) : (upsampling.x, upsampling.w)
    nl = lines === nothing ? 0 : length(lines.bd.x)
    nl > 0 && (src = vcat(src, lines.bd.x); w = vcat(w, lines.bd.w))
    self = density === :stored && sets == [:area] && upsampling === nothing && nl == 0
    far = _area_far(K, remainder, fast, plan, src, trg, self, C, eps)
    Evaluator(K, remainder, sh, src, w, smooth, upsampling === nothing ? nothing : (upsampling, ad), ad, trg,
              Vector{SparseMatrixCSC{Float64,Int}}(C), far, Float64(eps), nl, Vector{SparseMatrixCSC{Float64,Int}}(Cl))
end

function Evaluator(K, bd::BoundaryDisc; targets, fast::Symbol=:auto, tol::Real=DEFAULT_TOL, eps::Real=tol)
    sets = targets isa Tuple ? collect(targets) : [targets]
    trg = [collect(Vec2, t) for t in sets]
    lq = LineQuad(bd; tol=tol); sh = kernel_shape(K)
    Kc = _correction_kernel(K, _probe_kernel(K, sh, bd.x))
    C = [_slots(line_correction(Kc, lq, X), sh) for X in trg]
    far = fast === :direct || !(K isa MHKernel) ? _DirectFar() : _HFMM2DFar(:value)
    Evaluator(K, nothing, sh, bd.x, bd.w, nothing, nothing, nothing, trg, C, far, Float64(eps), 0,
              SparseMatrixCSC{Float64,Int}[])
end

"""
    E(f; eps=E.eps)

The potential of `f` (values at the source nodes) at the targets: a vector, or a tuple of them (several sets). `eps`
sets the fast sum's accuracy per call for the FMM paths only; the Ewald plan and the local sum of a remainder fix
theirs at construction, so there a different `eps` is an `ArgumentError` (build another evaluator instead).
"""
function (E::Evaluator)(f::AbstractVector; eps::Real=E.eps, line=nothing)
    eps == E.eps || !(E.far isa Union{_EwaldFar,_EwaldLaplaceFar,_RadialEwaldFar,_LocalFar}) ||
        throw(ArgumentError("Evaluator: eps = $eps differs from the $(E.eps) this evaluator's " *
                            "$(E.far isa _LocalFar ? "local sum" : "Ewald plan") was built for; it cannot change per call"))
    line === nothing || E.nl > 0 || throw(ArgumentError("Evaluator: a line density needs `lines`"))
    na = length(E.w) - E.nl; wa = E.nl == 0 ? E.w : E.w[1:na]
    f̃ = E.smooth === nothing ? f : to_unweighted(E.smooth[1], E.smooth[2], f)
    src = E.up !== nothing ? upsample(E.up[1], E.up[2], f̃) .* wa :
          (E.smooth === nothing && E.ad !== nothing && E.ad.tw !== nothing) ? source_strengths(E.ad, f̃) : f̃ .* wa
    g = E.nl == 0 ? nothing : line === nothing ? zeros(E.nl) : Vector{Float64}(line)
    g === nothing || length(g) == E.nl || throw(DimensionMismatch("Evaluator: $(length(g)) line values for $(E.nl) nodes"))
    E.nl > 0 && (src = vcat(src, g .* E.w[na+1:end]))
    U = _far_apply(E.far, E, src, Float64(eps))
    nout, nin = E.shape
    out = map(eachindex(E.trg)) do s
        u = nout == 1 ? U[s] .+ E.C[s] * f̃ : nin == 1 ? U[s] .+ deinterleave(E.C[s] * f̃) :
                        U[s] .+ deinterleave(E.C[s] * interleave(f̃))
        E.nl == 0 ? u : nout == 1 ? u .+ E.Cl[s] * g : u .+ deinterleave(E.Cl[s] * g)
    end
    length(out) == 1 ? out[1] : Tuple(out)
end

"""
    E(F::AbstractMatrix; eps=E.eps)

Several scalar densities at once (the columns of F; scalar-density kernels, `kernel_shape` (·, 1)): a matrix with a
column per density (of `Vec2` for a vector kernel), or a tuple of them (several sets). An `EwaldLaplace3D` plan of
`nd = size(F, 2)` (given as `plan`) sums them in one pass; other far fields go column by column.
"""
function (E::Evaluator)(F::AbstractMatrix; eps::Real=E.eps, line=nothing)
    E.shape[2] == 1 || throw(ArgumentError("Evaluator: E(F) with a matrix takes scalar densities"))
    nd = size(F, 2)
    line === nothing || E.nl > 0 || throw(ArgumentError("Evaluator: a line density needs `lines`"))
    line === nothing || size(line) == (E.nl, nd) ||
        throw(DimensionMismatch("Evaluator: the line densities are $(E.nl) × $nd"))
    na = length(E.w) - E.nl; wa = E.nl == 0 ? E.w : E.w[1:na]
    if E.far isa _EwaldLaplaceFar && E.far.plan.nd > 1
        E.far.plan.nd == nd || throw(DimensionMismatch("Evaluator: $nd densities for a plan of $(E.far.plan.nd)"))
        eps == E.eps || throw(ArgumentError("Evaluator: eps cannot change per call for an Ewald plan"))
        F̃ = E.smooth === nothing ? Matrix{Float64}(F) : reduce(hcat, [to_unweighted(E.smooth[1], E.smooth[2], f) for f in eachcol(F)])
        S = E.up !== nothing ? reduce(hcat, [upsample(E.up[1], E.up[2], f) .* wa for f in eachcol(F̃)]) : F̃ .* wa
        Gl = E.nl == 0 ? nothing : line === nothing ? zeros(E.nl, nd) : Matrix{Float64}(line)
        E.nl > 0 && (S = vcat(S, Gl .* E.w[na+1:end]))
        U = ewald_apply(E.far.plan, S)
        o = cumsum([0; length.(E.trg)])
        out = map(eachindex(E.trg)) do s
            Us = U[o[s]+1:o[s+1], :]
            CF = E.C[s] * F̃
            E.nl > 0 && (CF = CF .+ E.Cl[s] * Gl)
            E.shape[1] == 1 ? Us .+ CF : Us .+ reduce(hcat, [deinterleave(c) for c in eachcol(CF)])
        end
        return length(out) == 1 ? out[1] : Tuple(out)
    end
    cols = [E(f; eps, line=line === nothing ? nothing : line[:, d]) for (d, f) in enumerate(eachcol(F))]
    cols[1] isa Tuple ? Tuple(reduce(hcat, [c[s] for c in cols]) for s in eachindex(cols[1])) : reduce(hcat, cols)
end
