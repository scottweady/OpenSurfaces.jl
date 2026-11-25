# Upsampled tensor rules on the area panels (the far field of an evaluator or a correction from more points).

"""
    AreaUpsampling(ad, q)

Upsampled tensor rule on every panel (q×q; Gauss–Legendre in s, Gauss–Legendre or
Gauss–Jacobi (weighted panels) in t). Densities are interpolated from the p×p nodes with the
reference matrices `Iu`/`Iw` (q² × p², s index fastest), so the far field can be evaluated from
the points `x` with weights `w` (Jacobi weight and Jacobian included). With a q-point rule the
smooth quadrature is accurate closer to a panel, so fewer (target, panel) pairs need corrections.
"""
struct AreaUpsampling
    q::Int
    x::Vector{Vec2}
    w::Vector{Float64}
    Iu::Matrix{Float64}
    Iw::Matrix{Float64}
end

function AreaUpsampling(ad::AreaDisc, q::Int)
    rs = gl_rule(q); rt = gl_rule(q); rtw = weighted_rule(ad.rtw, q)
    Is = interp_matrix(ad.rs, rs.x)
    Iu = kron(interp_matrix(ad.rt, rt.x), Is)
    Iw = kron(interp_matrix(ad.rtw, rtw.x), Is)
    q2 = q * q
    x = Vector{Vec2}(undef, npanels(ad) * q2); w = zeros(npanels(ad) * q2)
    Threads.@threads for k in 1:npanels(ad)
        P = ad.panels[k]
        tr = P.weighted ? rtw : rt
        for j in 1:q, i in 1:q
            idx = (k - 1) * q2 + i + (j - 1) * q
            xx, _, _, J = panel_map(P, rs.x[i], tr.x[j])
            x[idx] = xx
            w[idx] = rs.w[i] * tr.w[j] * J
        end
    end
    AreaUpsampling(q, x, w, Iu, Iw)
end

"""Interpolate nodal values (stored μ̃ format) to the upsampled points."""
function upsample(up::AreaUpsampling, ad::AreaDisc, v::AbstractVector{T}) where {T}
    p2 = ad.p^2; q2 = up.q^2
    out = Vector{T}(undef, npanels(ad) * q2)
    Threads.@threads for k in 1:npanels(ad)
        I_ = ad.panels[k].weighted ? up.Iw : up.Iu
        src = (k - 1) * p2
        dst = (k - 1) * q2
        for a in 1:q2
            acc = zero(T)
            @inbounds for b in 1:p2
                acc += I_[a, b] * v[src+b]
            end
            out[dst+a] = acc
        end
    end
    out
end
