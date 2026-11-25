# Smooth densities on the area mesh: the unweighted copy of a mesh, smooth values moved onto it, and quadrature
# weights for smooth integrands.

"""The film mesh with every panel unweighted (sources for smooth densities), the weighted-rule
→ Gauss–Legendre interpolation matrix in t, and `target_info` placing the film nodes on it."""
function unweighted_copy(ad::AreaDisc)
    ads = AreaDisc([Panel(P.B, P.T, false, P.bpanel) for P in ad.panels], ad.p; pstart=ad.pstart, edge_sqrt=edge_sqrt(ad))
    p2 = ad.p^2
    ainfo = [((i - 1) ÷ p2 + 1, (ad.st[i][1], ad.st[i][2])) for i in eachindex(ad.x)]
    # interpolation in σ for a SqrtRule1D: it holds √d densities exactly, smooth ones to degree (p − 1)/2 in t (in t
    # instead, the disc's single layer of ω ζ^j, ω = √(1 − r²), goes from 2.4e-5 to 5.9e-3; worklog 2026-11-25)
    (ads, interp_matrix(ad.rtw, ad.rt.x), ainfo)
end

"""Values of a smooth density at the unweighted copy's nodes, from physical values at the film nodes."""
function to_unweighted(ad::AreaDisc, Iw::AbstractMatrix, g::AbstractVector{<:Real})
    p = ad.p; p2 = p^2
    out = collect(Float64, g)
    for (k, P) in enumerate(ad.panels)
        P.weighted || continue
        r = (k - 1) * p2 .+ (1:p2)
        out[r] = vec(reshape(g[r], p, p) * transpose(Iw))
    end
    out
end

"""
    smooth_weights(ad::AreaDisc) -> w

Quadrature weights for smooth functions sampled at the area nodes: ∫_Ω f dA ≈ Σᵢ wᵢ f(xᵢ), with the accuracy of the
mesh's tensor rule. `ad.w` is the rule for edge-weighted densities (∫ f μ dA ≈ Σ f μ̃ w). With the √d edge rule
(`SqrtRule1D`) f √(1+t) = √2 σ f is a polynomial in σ for f polynomial in t, so w = ad.w / wfac (exact to degree p − 2
in t). With the Gauss–Jacobi rule, Σ ad.w f / wfac converges only algebraically, and f is instead interpolated in t from
the weighted-rule nodes to Gauss–Legendre nodes (as for `density = :smooth`) and integrated there; on unweighted
panels w = ad.w.
"""
function smooth_weights(ad::AreaDisc)
    ad.rtw isa SqrtRule1D && return ad.w ./ ad.wfac
    ads, Iw, _ = unweighted_copy(ad)
    p = ad.p; p2 = p^2
    w = copy(ads.w)
    for (k, P) in enumerate(ad.panels)
        P.weighted || continue
        r = (k - 1) * p2 .+ (1:p2)
        w[r] = vec(reshape(ads.w[r], p, p) * Iw)          # the transpose of `to_unweighted`'s map, applied to ads.w
    end
    w
end

# vector densities: each component
to_unweighted(ad::AreaDisc, Iw::AbstractMatrix, g::AbstractVector{<:StaticVector{2}}) =
    Vec2.(to_unweighted(ad, Iw, [v[1] for v in g]), to_unweighted(ad, Iw, [v[2] for v in g]))
