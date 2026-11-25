# Edge weights.
#
# Tangential (`TangentialEdgeWeight`): on weighted panels the stored density μ̃ gives
#     μ = (1+t)^{-1/2} [ (μ̃·n) n + ψ(d/ℓ) (μ̃·τ) τ ],
# τ the unit tangent of the panel's bottom curve B(s) (on Γ), n ⟂ τ, and d = (1+t)/2 · h(s) the distance to Γ to first
# order (h(s) = |τ × (T(s) − B(s))|, the column's height normal to Γ). ψ is a bounded profile with ψ(0) = 1; it
# carries the non-polynomial part of the tangential edge behaviour (for the viscous film ψ(x) = √x Φ_S(x), with the
# d^{1/2} log d term tied to the edge amplitude).
# Scalar (`ScalarEdgeWeight`): on weighted panels every component carries the profile,
#     μ = (1+t)^{-1/2} ψ(d/ℓ) μ̃,
# for scalar densities (or vector densities whose components all have the same edge behaviour). A profile with a
# √x head, ψ = √x w(x), gives μ = √(h/2ℓ) w(d/ℓ) μ̃: a bounded density w times a smooth one, on the weighted rules
# (for a rigid particle in a viscous surface film w = 1 − P/π, FloatingFilms' studies/edgeinner).
# With no weight (`tw === nothing`) both components carry the plain (1+t)^{-1/2}. `build_mesh(…; tw)` builds the disc
# with it.

"""
    TangentialEdgeWeight(ℓ, x0, t, vals; c1, c2, cinf, αinf)
    ScalarEdgeWeight(ℓ, x0, t, vals; β=0, c1, c2, cinf, αinf)

A profile ψ(x), x = d/ℓ, tabulated on the geometric panels [x0·2^{k−1}, x0·2^k], k = 1…npan: `vals[:, k]` its values
at the nodes `t` (on [−1, 1]) of panel k. Below x0, ψ ≈ x^β (1 + c1 x log x + c2 x) (β = 0 for a tangential weight);
above x0·2^npan, ψ ≈ cinf x^{−αinf} (αinf < 0: a growing tail). The scale ℓ must be positive and finite
(`with_scale` sets it). A tangential weight multiplies the tangential component of a vector density, a scalar weight
every component (both `EdgeWeight`s; header of src/geometry/edge_weight.jl).
"""
struct EdgeWeight
    ℓ::Float64
    x0::Float64
    t::Vector{Float64}
    bw::Vector{Float64}           # barycentric weights of t
    vals::Matrix{Float64}         # length(t) × npan
    c1::Float64
    c2::Float64
    cinf::Float64
    αinf::Float64
    β::Float64                    # head power: ψ ≈ x^β (1 + c1 x log x + c2 x) below x0
    scalar::Bool                  # true: ψ on every component; false: on the tangential component only
end
function EdgeWeight(ℓ::Real, x0::Real, t::AbstractVector, vals::AbstractMatrix; c1::Real, c2::Real, cinf::Real,
                    αinf::Real, β::Real=0.0, scalar::Bool=false)
    _check_scale(ℓ)
    (β >= 0) || throw(ArgumentError("EdgeWeight: the head power β must be ≥ 0 (got β = $β)"))
    n = length(t)
    bw = [1 / prod(t[j] - t[m] for m in 1:n if m != j) for j in 1:n]
    EdgeWeight(Float64(ℓ), Float64(x0), collect(Float64, t), bw, Matrix{Float64}(vals), Float64(c1),
               Float64(c2), Float64(cinf), Float64(αinf), Float64(β), scalar)
end
TangentialEdgeWeight(ℓ::Real, x0::Real, t::AbstractVector, vals::AbstractMatrix; c1::Real, c2::Real, cinf::Real,
                     αinf::Real) = EdgeWeight(ℓ, x0, t, vals; c1, c2, cinf, αinf)
ScalarEdgeWeight(ℓ::Real, x0::Real, t::AbstractVector, vals::AbstractMatrix; β::Real=0.0, c1::Real, c2::Real,
                 cinf::Real, αinf::Real) = EdgeWeight(ℓ, x0, t, vals; c1, c2, cinf, αinf, β, scalar=true)
"The same profile with another scale ℓ (positive and finite)."
with_scale(tw::EdgeWeight, ℓ::Real) =
    (_check_scale(ℓ); EdgeWeight(Float64(ℓ), tw.x0, tw.t, tw.bw, tw.vals, tw.c1, tw.c2, tw.cinf, tw.αinf, tw.β, tw.scalar))
# ℓ = 0 would make x = d/ℓ infinite and ψ = 0: the tangential density would vanish silently
_check_scale(ℓ) = (0 < ℓ < Inf) ||
    throw(ArgumentError("EdgeWeight: the scale ℓ must be positive and finite (got ℓ = \$ℓ)"))

"""ψ(x) of the profile."""
@inline function edge_psi(tw::EdgeWeight, x::Float64)
    if x <= tw.x0
        x <= 0 && return tw.β == 0 ? 1.0 : 0.0
        h = 1 + tw.c1 * x * log(x) + tw.c2 * x
        return tw.β == 0 ? h : x^tw.β * h
    end
    k = exponent(x / tw.x0) + 1
    npan = size(tw.vals, 2)
    k > npan && return tw.cinf * x^(-tw.αinf)
    a = tw.x0 * 2.0^(k - 1)
    τ = 2 * (x - a) / a - 1
    t = tw.t; bw = tw.bw; v = tw.vals
    num = 0.0; den = 0.0
    @inbounds for j in eachindex(t)
        δ = τ - t[j]
        δ == 0 && return v[j, k]
        c = bw[j] / δ
        num += c * v[j, k]; den += c
    end
    num / den
end

"""Unit tangent τ of B at s and the column height h (normal to Γ), from B′(s) and T(s) − B(s)."""
@inline function _edge_frame(dB::Vec2, TmB::Vec2)
    e = dB / sqrt(dB[1]^2 + dB[2]^2)
    e, abs(e[1] * TmB[2] - e[2] * TmB[1])
end

"""Smooth t-weights of one column with the profile: ω_j = ∫ (1+t)^{-1/2} ψ((1+t)h/(2ℓ)) ℓ_j(t) dt (ℓ_j: Lagrange basis
of `rtw`), by composite Gauss–Legendre in σ = √((1+t)/2), graded towards σ = 0. With ψ ≡ 1 these are the Gauss–Jacobi
weights. (The tangential weights of a tangential profile, the weights of every component for a scalar one.)"""
function _tangential_tweights(tw::EdgeWeight, rtw::_Rule, h::Float64)
    p = length(rtw.x)
    g = gl_rule(12)
    ω = zeros(p); L = zeros(p)
    br = [0.0; [2.0^(-k) for k in 40:-1:0]]
    for m in 1:length(br)-1
        a, b = br[m], br[m+1]; hh = (b - a) / 2
        for q in eachindex(g.x)
            σ = a + hh * (g.x[q] + 1)
            t = -1 + 2σ^2
            ψ = edge_psi(tw, σ^2 * h / tw.ℓ)
            rtw isa SqrtRule1D ? lagrange_row!(L, rtw.σr, σ) : lagrange_row!(L, rtw, t)
            c = 2sqrt(2.0) * hh * g.w[q] * ψ
            for j in 1:p
                ω[j] += c * L[j]
            end
        end
    end
    ω
end

"""
    source_strengths(ad, μ̃)

The far-field source strengths of an area density: μ̃ .* ad.w, with the smooth weights of the profile on weighted
panels when `ad` carries an `EdgeWeight` (on the tangential component, or on every component of a scalar weight).
"""
function source_strengths(ad, μ̃::AbstractVector{Vec2})
    ad.tw === nothing && return μ̃ .* ad.w
    ad.tw.scalar && return μ̃ .* ad.wt
    out = μ̃ .* ad.w
    @inbounds for i in eachindex(out)
        e = ad.etan[i]
        (e[1] == 0 && e[2] == 0) && continue
        out[i] += (ad.wt[i] - ad.w[i]) * dot(e, μ̃[i]) * e
    end
    out
end

"""
    point_density(ad, μ̃)

The density μ at the nodes from the stored μ̃ (μ̃ .* ad.wfac, with ψ on the tangential component, or on every
component of a scalar weight, when `ad` carries an `EdgeWeight`).
"""
function point_density(ad, μ̃::AbstractVector{Vec2})
    ad.tw === nothing && return μ̃ .* ad.wfac
    ad.tw.scalar && return μ̃ .* ad.wfac .* ad.psi
    μ = μ̃ .* ad.wfac
    @inbounds for i in eachindex(μ)
        e = ad.etan[i]
        (e[1] == 0 && e[2] == 0) && continue
        μ[i] += ad.wfac[i] * (ad.psi[i] - 1) * dot(e, μ̃[i]) * e
    end
    μ
end

"""The 2×2 source weight of node j (w I, w I + (wt − w) τ τᵀ on a tangentially weighted node, wt I with a scalar
weight)."""
@inline function _source_weight(ad, j::Int)
    w = ad.w[j]
    ad.tw === nothing && return SMatrix{2,2,Float64,4}(w, 0, 0, w)
    ad.tw.scalar && return SMatrix{2,2,Float64,4}(ad.wt[j], 0, 0, ad.wt[j])
    e = ad.etan[j]; c = ad.wt[j] - w
    SMatrix{2,2,Float64,4}(w + c * e[1]^2, c * e[1] * e[2], c * e[1] * e[2], w + c * e[2]^2)
end

# Scalar densities: the smooth weights of a scalar weight's profile; a tangential weight has no meaning for them.
function source_strengths(ad, μ̃::AbstractVector{<:Real})
    ad.tw === nothing && return μ̃ .* ad.w
    ad.tw.scalar && return μ̃ .* ad.wt
    throw(ArgumentError("source_strengths: a scalar density on a disc with a tangential edge weight"))
end
function point_density(ad, μ̃::AbstractVector{<:Real})
    ad.tw === nothing && return μ̃ .* ad.wfac
    ad.tw.scalar && return μ̃ .* ad.wfac .* ad.psi
    throw(ArgumentError("point_density: a scalar density on a disc with a tangential edge weight"))
end
