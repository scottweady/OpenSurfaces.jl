# Local (singular / nearly singular) quadrature for area potentials over ruled quad panels.
#
#   ∫_panel K(x − y) μ(y) dA_y ≈ Σ_k W[k] μ̃_k ,   μ = μ̃ (1+t)^{-1/2} on weighted panels.
#
# W[k] (2×2) = Σ_q K(x − y_q) ℓ_k(s_q,t_q) ω_q J(s_q,t_q) over a target-adapted rule in
# parameter space; ℓ_k is the tensor Lagrange basis of the panel's nodes (μ̃ interpolant).
# The kernel is a black box K(i, r)::SMatrix{2,2} (i = target index, r = x − y) or K(r).
#
# Rules (all built in parameter space, kernel-agnostic, adapted to the panel geometry):
#  * target ON the panel (self, side, corner): polar/Duffy rule on the whole square with apex
#    at the target. Each of the (up to) 4 triangles apex→side is mapped (u,v) ∈ [0,1]²,
#    y = A + u (P1 + v (P2 − P1) − A), Jacobian u·|det|. The Jacobian u cancels 1/ρ.
#      - u: composite rule [0,u1] (u = u1 w⁴, handles u log u for log kernels) ∪ [u1,1] (GL).
#      - v: composite GL, refined adaptively (Bernstein-ellipse criterion) toward the complex
#        singularities of the kernel along the base, found by linearisation at the apex (u→0)
#        and by complex Newton on the u = 1 slice. Handles apexes arbitrarily close to sides.
#    Weighted panels, apex with t0 > −1: coordinates (s, τ), t = −1 + 2τ², which removes the
#    (1+t)^{-1/2} weight exactly (dt (1+t)^{-1/2} = 2√2 dτ).
#    Weighted panels, apex on the bottom edge t0 = −1 (targets on Γ): coordinates (s,t), three
#    triangles; the weight factorises as (1+t)^{-1/2} = (2uv)^{-1/2} (side triangles) or
#    (2u)^{-1/2} (top triangle); u^{-1/2} is absorbed in the radial rule (u = u1 w⁴) and
#    v^{-1/2} by v = z².
#  * target OFF the panel: adaptive quadtree in (s,t); a box is accepted with a q×q tensor
#    rule (q from a Bernstein estimate of the physical distance, ≤ qmax_box), boxes touching
#    t = −1 on weighted panels use Gauss–Jacobi in t.
#
# Assembly (`area_correction`): sparse matrix of (local weights − smooth-rule weights) over
# all near (target, panel) pairs, interleaved 2×2 layout.

using LinearAlgebra, SparseArrays, StaticArrays

# ---------------------------------------------------------------------------------------
# Options / rules
# ---------------------------------------------------------------------------------------

struct _QRule
    x::Vector{Float64}
    w::Vector{Float64}
end

"""
    AreaQuadOpts(p; tol=DEFAULT_TOL, near_factor=nothing, ...)

Parameters of the local area quadrature. `tol` is the target accuracy (relative to the size
of a panel's contribution). `near_factor`: a (target, panel) pair is corrected when
|x − c_k| < near_factor · R_k (c_k panel center, R_k its circumradius); by default it is
derived from `p` and `tol` such that the p×p smooth rule is accurate to ≈ tol outside, and at least 1.2 (targets
near a neighboring panel's corner).

The polar rule's sizes also have floors set by the Lagrange basis: its
degree along a line is p − 1 in s and t on plain panels, but 2(p − 1) in σ or z on weighted panels
(t = −1 + 2σ², v = z²), up to 3(p − 1) along a radial line. The floors integrate the basis to ≈ tol/10: each is
its p = 10 size for ≈ 1e-10 plus the measured extra points per digit (2.2 digits per
side point, 0.9 per inner radial point). The adaptive side rule adds ⌈d/2⌉ points to the kernel's estimate
`_qneed(ρ, qtol)`, d the basis degree along the side: Gauss–Legendre is exact to degree 2q − 1, so the basis factor
spends d/2 of the ρ^{−2q} rate (without it the weights miss by up to 24 × tol at tol 1e-6 and 240 × tol at 1e-8).
With the shift the side rule meets ≈ tol/10 at its own `qtol_v` = tol/2
(10 × `qtol`, which the off-panel boxes keep). `floors = false` restores the tol-only sizes, without either.
"""
struct AreaQuadOpts
    p::Int
    tol::Float64
    qtol::Float64           # tolerance used in the ρ^{-2q} estimates
    qmin_v::Int             # side rule floor: plain panels, horizontal sides of weighted panels
    qmin_v2::Int            # side rule floor: vertical sides of weighted panels (degree 2(p − 1) in σ or z)
    qmax_v::Int
    qmin_box::Int
    qmax_box::Int
    maxdepth::Int
    maxpanels_v::Int
    gl::Vector{_QRule}      # Gauss–Legendre on [-1,1], indexed by q
    gj::Vector{_QRule}      # Gauss–Jacobi (0,-1/2) on [-1,1], indexed by q
    ulog::_QRule            # radial rule on [0,1] for analytic + u log u integrands (plain panels)
    utau::_QRule            # same, weighted panels with the apex inside (degree 3(p − 1) along a ray)
    uhalf::_QRule           # same, weight u^{-1/2} included (weighted panels, apex on Γ)
    near_factor::Float64
    slice_us::Vector{Float64}  # u values of the slices used for singularity detection
    basis_shift::Bool       # side rule: add ⌈d/2⌉ for the basis degree d along the side
    qtol_v::Float64         # side rule's ρ^{-2q} estimate (on-panel targets)
end

function AreaQuadOpts(p::Int; tol::Real=DEFAULT_TOL, near_factor=nothing, qmax_v::Int=16,
                      qmax_box::Int=18, maxdepth::Int=48, qradial=nothing,
                      slice_us=(0.5, 1.0), log_kernel::Bool=true,
                      radial_power=nothing, floors::Bool=true)
    tol = Float64(tol)
    qtol = tol / 20
    nd = log10(1 / tol)
    # radial rule sizes from tol (for the kernel), raised to the degree floors (for the basis); `qradial` overrides both
    q1, q2 = log_kernel ? (clamp(ceil(Int, 1.4nd), 6, 24), clamp(ceil(Int, 1.2nd), 8, 20)) :
                          (clamp(ceil(Int, 0.6nd), 4, 12), clamp(ceil(Int, 1.1nd), 6, 20))
    # degree floors for a basis error ≈ tol/10, i.e. D digits: (size at the reference digits Dref) + points per digit
    D = nd + 1
    fl(base, Dref, slope) = floors ? base + ceil(Int, (D - Dref) / slope) : 0
    o2 = !floors ? -typemax(Int) ÷ 2 : D <= 7.5 ? -2 : 0      # the outer radial part: 2 points fewer up to ~1e-7
    qr = qradial === nothing ? (max(q1, fl(2p - 2, 10.2, 0.92)), max(q2, p + 4 + o2)) : qradial
    qt = qradial === nothing ? (max(q1, fl(2p, 10.6, 0.92)), max(q2, p + 6 + o2)) : qradial
    kpow = radial_power === nothing ? (log_kernel ? (4, 4) : (1, 2)) : radial_power
    ulog = _radial_rule(qr..., 0.25, kpow[1], 0.0)
    utau = _radial_rule(qt..., 0.25, kpow[1], 0.0)
    uhalf = _radial_rule(qr..., 0.25, kpow[2], -0.5)
    qmx = max(qmax_v, qmax_box, p + 2)
    gl = [_QRule(gausslegendre(q)...) for q in 1:qmx]
    gj = [_QRule(gauss_jacobi_half(q)...) for q in 1:qmx]
    if near_factor === nothing
        ρ = (1 / tol)^(1 / (2p))
        d = (ρ - 1 / ρ) / 2              # needed distance (half-lengths, parallel direction)
        near_factor = _near_floor((1 + d) / sqrt(2))
    end
    qmin_v = max(4, (p + 3) ÷ 2, fl(p - 1, 10.5, 2.2))
    qmin_v2 = clamp(fl(p + 2, 10.6, 2.4), qmin_v, qmax_v)
    qmin_box = max(4, (p + 3) ÷ 2)
    AreaQuadOpts(p, tol, qtol, qmin_v, qmin_v2, qmax_v, qmin_box, qmax_box, maxdepth, 400,
                 gl, gj, ulog, utau, uhalf, Float64(near_factor), collect(Float64, slice_us), floors,
                 floors ? 10qtol : qtol)
end

"""
Composite radial rule for ∫_0^1 g(u) u^α du: [0,u1] with u = u1 w^k (GL in w), [u1,1] GL.
k = 4 makes u^α (1 + u log u) smooth enough for log kernels; k = 1 (α = 0) / 2 (α = −1/2)
keeps polynomial exactness for kernels without a logarithm.
"""
function _radial_rule(q1::Int, q2::Int, u1::Float64, k::Int, α::Float64)
    x, w = gausslegendre(q1); wv = (x .+ 1) ./ 2; ww = w ./ 2
    ua = u1 .* wv .^ k
    wa = u1^(1 + α) * k .* wv .^ (k * (1 + α) - 1) .* ww
    x2, w2 = gausslegendre(q2)
    ub = u1 .+ (1 - u1) .* (x2 .+ 1) ./ 2
    wb = (1 - u1) .* w2 ./ 2 .* ub .^ α
    _QRule(vcat(ua, ub), vcat(wa, wb))
end

# The near zone's floor: at loose tol or high p the estimate falls below 1, and targets at a neighbor's shared corner
# (within its circumradius of its center, but at distance ≈ 0 from it) got the smooth rule (errors up to 81 × tol).
# 1.2 keeps p = 10, tol 1e-6 (1.235) as it was.
_near_floor(f) = max(f, 1.2)

@inline _qneed(ρ::Float64, qtol::Float64) = ρ <= 1 ? typemax(Int) : ceil(Int, log(1 / qtol) / (2log(ρ)))

"Bernstein-ellipse parameter of the complex point z relative to the interval [a,b]."
@inline function _bernstein(z::ComplexF64, a::Float64, b::Float64)
    x = (2z - (a + b)) / (b - a)
    r = abs(x + sqrt(x - 1) * sqrt(x + 1))
    return r < 1 ? 1 / r : r
end

# ---------------------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------------------

# V: the accumulated kernel values, SVector{4,Float64} for the 2×2 form (column-major entries) or SVector{M,Float64}
# for M scalar components (`area_correction(...; ncomp = M)`)
mutable struct _AQWork{V}
    p::Int
    W::Matrix{V}                 # p × p (i_s, j_t): the kernel's entries
    acc::Vector{V}               # p
    ls::Vector{Float64}
    lt::Vector{Float64}
    vx::Vector{Float64}          # current 1D (v) rule
    vw::Vector{Float64}
    lx::Vector{Float64}          # current line: varying coordinate, weights
    lw::Vector{Float64}
    ld::Vector{Float64}          # current line: varying coordinate minus apex coordinate
    stk::Vector{NTuple{2,Float64}}
    sings::Vector{ComplexF64}
    bstk::Vector{NTuple{5,Float64}}
    LS::Matrix{Float64}          # box s-Lagrange values, stored q × p (column i = ℓ_i at the q s-nodes)
    kb::Vector{V}                # qmax: weighted kernel values along one box row
    tb::Vector{V}                # p × qmax: s-contracted rows of a box (i fastest)
    LT::Vector{Float64}          # box t-Lagrange values, stored q × p
    lk::Vector{V}                # polar lines: weighted kernel values (grown as needed)
    lL::Vector{Float64}          # polar lines: Lagrange values, stored n × p (grown as needed)
    bB::Vector{NTuple{4,Vec2}}   # box s-node geometry (B, B', T, T')
    bsw::Vector{Float64}
    npts::Int                    # statistics: number of kernel evaluations
    # polar rule: B and T of the panel expanded in powers of Δ = s − s0 at the apex (`_taylor_apex!`), and the
    # coefficients of one t-line (`_tline!`); tn: the number of coefficients
    tB::Vector{Vec2}
    tT::Vector{Vec2}
    tC::Vector{Vec2}
    tdC::Vector{Vec2}
    tE::Vector{Vec2}
    tq::Vector{Float64}          # 3 × n: Legendre polynomials in Δ (recurrence buffers)
    tn::Int
    lpre::Vector{Float64}        # polar lines: prefix/suffix products of `_lag_cols!` (grown as needed)
    twon::Bool                   # current panel carries the edge weight (edge_weight.jl)
    tw::EdgeWeight
    # principal value (area_pv.jl): while `pv`, the polar lines also accumulate in pvS the rule's sum of the kernel
    # with the unweighted measure, Σ K J w √(1 + t) on weighted panels (Σ K J w on plain ones)
    pv::Bool
    pvS::V
end
const _NO_TW = TangentialEdgeWeight(1.0, 1.0, [0.0, 1.0], zeros(2, 1); c1=0, c2=0, cinf=1, αinf=0)

_AQWork(p::Int, qmax::Int) = _AQWork{SVector{4,Float64}}(p, qmax)
function _AQWork{V}(p::Int, qmax::Int) where {V}
    _AQWork{V}(p, zeros(V, p, p), zeros(V, p), zeros(p), zeros(p), Float64[], Float64[],
               Float64[], Float64[], Float64[], NTuple{2,Float64}[], ComplexF64[], NTuple{5,Float64}[],
               zeros(p, qmax), zeros(V, qmax), zeros(V, p * qmax), zeros(qmax * p),
               V[], Float64[], Vector{NTuple{4,Vec2}}(undef, qmax), zeros(qmax), 0,
               Vec2[], Vec2[], Vec2[], Vec2[], Vec2[], Float64[], 0, Float64[], false, _NO_TW, false, zero(V))
end

# A kernel value times the weight c, as the accumulated type V: the 2×2 form's column-major entries (the kernel
# returns anything an SMatrix{2,2} takes), or M components (the kernel wrapped by `_Components`, an SVector{M}).
@inline function _kv(::Type{SVector{4,Float64}}, K, c::Float64)
    Kw = SMatrix{2,2,Float64,4}(K) * c
    SVector{4,Float64}(Kw[1], Kw[2], Kw[3], Kw[4])
end
@inline _kv(::Type{SVector{M,Float64}}, K::SVector{M,Float64}, c::Float64) where {M} = K * c
@inline _kv(::Type{SVector{4,Float64}}, K::SVector{4,Float64}, c::Float64) = K * c

# The kernel times the edge weight at a point of a weighted panel: c K (I + (ψ − 1) τ τᵀ) (tangential) or c ψ K
# (scalar), with τ, h from B′(s) and T(s) − B(s) and ψ = ψ((1 + t) h / (2ℓ)) (edge_weight.jl). The 2×2 form only.
@inline function _kvψ(::Type{SVector{4,Float64}}, K, c::Float64, tw::EdgeWeight, dB::Vec2, TmB::Vec2,
                      t::Float64)
    e, h = edge_frame(dB, TmB)
    if tw.scalar
        Kw = SMatrix{2,2,Float64,4}(K) * (c * edge_psi(tw, (1 + t) / 2 * h / tw.ℓ))
        return SVector{4,Float64}(Kw[1], Kw[2], Kw[3], Kw[4])
    end
    ψm1 = edge_psi(tw, (1 + t) / 2 * h / tw.ℓ) - 1
    M = SMatrix{2,2,Float64,4}(1 + ψm1 * e[1]^2, ψm1 * e[1] * e[2], ψm1 * e[1] * e[2], 1 + ψm1 * e[2]^2)
    Kw = SMatrix{2,2,Float64,4}(K) * M * c
    SVector{4,Float64}(Kw[1], Kw[2], Kw[3], Kw[4])
end

"""A kernel of M scalar components (scalar, tuple or vector of length M) as K(i, r)::SVector{M,Float64}."""
struct _Components{M,F}
    k::F
end
@inline (C::_Components{M})(i::Int, r::Vec2) where {M} = SVector{M,Float64}(C.k(i, r))

"""
Lagrange basis values of rule `r` at x (first barycentric form, no divisions):
ℓ_k(x) = bw_k Π_{j≠k} (x − x_j), via prefix/suffix products.
"""
@inline function _lag!(out::Vector{Float64}, r::Rule1D, x::Float64)
    n = length(r.x)
    xs = r.x; bw = r.bw
    pre = 1.0
    @inbounds for k in 1:n
        out[k] = pre
        pre *= x - xs[k]
    end
    suf = 1.0
    @inbounds for k in n:-1:1
        out[k] *= suf * bw[k]
        suf *= x - xs[k]
    end
    out
end
# a SqrtRule1D interpolates in σ = √((1+t)/2)
@inline _lag!(out::Vector{Float64}, r::SqrtRule1D, t::Float64) = _lag!(out, r.σr, _sigma(t))

"Copy of a panel with negligible trailing Legendre coefficients removed (cheaper evaluation)."
function _trim_panel(P::Panel)
    function trim(c)
        m = maximum(norm, c)
        n = length(c)
        while n > 2 && norm(c[n]) <= 1e-17 * m
            n -= 1
        end
        c[1:n]
    end
    Panel(trim(P.B), trim(P.T), P.weighted, P.bpanel)
end
