# Kernel forms for the evaluator (evaluator.jl): the slots a kernel's 2×2 form uses, scalar kernels as 2×2 forms, the
# kernels the corrections use, and several kernels stacked into one (one correction pass for all).

"""
    kernel_shape(K) -> (nout, nin)

The slots of a kernel's 2×2 form that its potential uses: (1, 1) a scalar kernel (slot [1, 1]; the default), (2, 1) a
vector kernel (the first column), (2, 2) a tensor kernel. A kernel of your own that is not scalar declares it,
`OpenSurfaces.kernel_shape(::MyKernel) = (2, 2)`; `Evaluator` probes the kernel once and throws if a kernel taken as
scalar returns a 2×2 form with entries outside slot [1, 1]; a plain closure cannot declare a shape (wrap it in a
type).
"""
kernel_shape(::Stokeslet3D) = (2, 2)
kernel_shape(::StokesKernel) = (2, 2)
kernel_shape(::TractionKernel) = (2, 2)
kernel_shape(::LaplaceGradient2D) = (2, 1)
kernel_shape(::BiharmonicGradient2D) = (2, 1)
kernel_shape(::GradientKernel) = (2, 1)
kernel_shape(K::SymbolKernel) = K.tensor ? (2, 2) : (1, 1)
kernel_shape(K) = (1, 1)                 # scalar kernels, in slot [1, 1]

"""A scalar kernel g(r) (or g(i, r)) as g · I, the 2×2 form of the near corrections."""
struct _ScalarAsMat{K}
    k::K
end
@inline (W::_ScalarAsMat)(r::Vec2) = (g = W.k(r); Mat2(g, 0, 0, g))
@inline (W::_ScalarAsMat)(i::Int, r::Vec2) = (g = hasmethod(W.k, Tuple{Int,Vec2}) ? W.k(i, r) : W.k(r); Mat2(g, 0, 0, g))
_log_split(K::_ScalarAsMat, r, τ) = _log_split(K.k, r, τ)

"""
Probe the kernel at two separations of the source points (target 1 for a K(i, r)): it returns a scalar (shape (1, 1)
only) or a 2×2 form; a (1, 1) kernel's 2×2 form may hold only slot [1, 1] (and [2, 2] equal to it or zero, as
g · I or diag(g, 0)). Returns whether the kernel is scalar.
"""
function _probe_kernel(K, sh, pts)
    n = length(pts); scalar = false
    tdep = hasmethod(K, Tuple{Int,Vec2})
    for r in (n >= 2 ? (pts[1] - pts[cld(n, 2)], pts[cld(n, 3)] - pts[n]) : (Vec2(0.31, 0.27),))
        r[1] == 0 && r[2] == 0 && continue
        v = tdep ? K(1, r) : K(r)
        if v isa Number
            sh == (1, 1) || throw(ArgumentError("Evaluator: the kernel $(typeof(K)) returns a scalar, but its " *
                                                "kernel_shape is $sh"))
            scalar = true; continue
        end
        size(v) == (2, 2) || throw(ArgumentError("Evaluator: a kernel returns a scalar or a 2×2 form (got " *
                                                 "$(typeof(v)) from $(typeof(K)))"))
        sh == (1, 1) || continue
        m = maximum(abs, v); tolm = 1e-14 * m
        ok = abs(v[1, 2]) <= tolm && abs(v[2, 1]) <= tolm && (abs(v[2, 2]) <= tolm || abs(v[2, 2] - v[1, 1]) <= tolm)
        ok || throw(ArgumentError("Evaluator: the kernel $(typeof(K)) returns a 2×2 form with entries outside slot " *
                                  "[1, 1], but its kernel_shape is (1, 1), so the potential would keep the xx " *
                                  "component only. Declare `OpenSurfaces.kernel_shape(::YourKernel) = (2, 2)` (or " *
                                  "(2, 1) for a vector kernel in the first column); a closure: wrap it in a type"))
    end
    scalar
end

"""3D Laplace kernel as 1/(4πρ) · I (the form of the near corrections)."""
struct _Laplace3DMat end
@inline (::_Laplace3DMat)(r::Vec2) = (1 / (4π * norm(r))) * Mat2(1, 0, 0, 1)

# A remainder that decays algebraically has a cone or a log at ρ = 0, which the smooth rule does not integrate to tol
# (Debye: 4e-5 whatever tol): the near corrections then take the whole kernel, base + remainder (`_local_sum` drops
# the self term). One that decays exponentially is smooth: the corrections of the base alone, as before.
_whole_corrections(K, R) = R isa SymbolKernel && R.decay === :algebraic && K isa Union{LaplaceKernel3D,BiharmonicGradient2D}

"""Base + remainder in the 2×2 form of the corrections: (1/(4πρ) + ℓ(ρ)) I, or ((2 log ρ + c0)/8π + q(ρ)) r."""
struct _WholeKernel{K,R}
    base::K
    R::R
end
@inline function (W::_WholeKernel{LaplaceKernel3D})(r::Vec2)
    ρ = norm(r); g = 1 / (4π * ρ) + W.R.table(ρ)[1]
    Mat2(g, 0, 0, g)
end
@inline function (W::_WholeKernel{BiharmonicGradient2D})(r::Vec2)
    ρ = norm(r)
    q = ρ < W.R.table.ρc || W.R.far === nothing ? W.R.table(ρ)[1] : W.R.far(ρ)[1]
    f = ((ρ == 0 ? 0.0 : 2log(ρ)) + W.base.c0) / 8π + q
    Mat2(r[1] * f, r[2] * f, 0, 0)
end

_correction_kernel(K::Stokeslet3D, scalar) = StokesKernel(Inf, K.μ)
_correction_kernel(::LaplaceKernel3D, scalar) = _Laplace3DMat()
_correction_kernel(K, scalar) = scalar ? _ScalarAsMat(K) : K      # kernels that return their 2×2 form, or g · I

_slots(C, (nout, nin)) = nout == 1 ? C[1:2:end, 1:2:end] : nin == 1 ? C[:, 1:2:end] : C

"""Several kernels' 2×2 forms as one K(i, r)::SVector{M}: the entries `lins[k]` (column-major) of kernel k, in order."""
struct _Stacked{M,T,L}
    ks::T
    lins::L
end
_Stacked{M}(ks::T, lins::L) where {M,T,L} = _Stacked{M,T,L}(ks, lins)
@inline (S::_Stacked{M})(i::Int, r::Vec2) where {M} = SVector{M,Float64}(_stack(S.ks, S.lins, i, r))
@inline _stack(::Tuple{}, ::Tuple{}, i, r) = ()
@inline function _stack(ks::Tuple, ls::Tuple, i, r)
    v = SMatrix{2,2,Float64,4}(first(ks)(i, r))
    (map(l -> v[l], first(ls))..., _stack(Base.tail(ks), Base.tail(ls), i, r)...)
end

# The transposed 2×2-form correction (2N × 2Nt, interleaved, the layout `area_correction` assembles) from the scalar
# transposed corrections of its entries `lins` (one pattern; absent entries are zeros, which `_slots` drops)
function _interleave(Cs, lins)
    C1 = Cs[1]; N, Nt = size(C1)
    has = [l in lins for l in 1:4]
    ent = Vector{Float64}[has[l] ? Cs[findfirst(==(l), lins)].nzval : Float64[] for l in 1:4]
    val(l, q) = has[l] ? ent[l][q] : 0.0
    nn = nnz(C1)
    colptr = Vector{Int}(undef, 2Nt + 1); colptr[1] = 1
    rowval = Vector{Int}(undef, 4nn); nzval = Vector{Float64}(undef, 4nn)
    for i in 1:Nt
        len = 2 * (C1.colptr[i+1] - C1.colptr[i])
        colptr[2i] = colptr[2i-1] + len; colptr[2i+1] = colptr[2i] + len
        p1 = colptr[2i-1]; p2 = colptr[2i]
        for (m, q) in enumerate(C1.colptr[i]:C1.colptr[i+1]-1)
            j = C1.rowval[q]; off = 2(m - 1)
            # column 2i-1: W[1,1], W[1,2] (entries 1, 3); column 2i: W[2,1], W[2,2] (entries 2, 4)
            rowval[p1+off] = 2j - 1; nzval[p1+off] = val(1, q)
            rowval[p1+off+1] = 2j; nzval[p1+off+1] = val(3, q)
            rowval[p2+off] = 2j - 1; nzval[p2+off] = val(2, q)
            rowval[p2+off+1] = 2j; nzval[p2+off+1] = val(4, q)
        end
    end
    SparseMatrixCSC(2N, 2Nt, colptr, rowval, nzval)
end
