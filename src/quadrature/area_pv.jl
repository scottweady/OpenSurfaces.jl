# Area quadrature (area_quad.jl): the principal value of a Calderón–Zygmund kernel ∇ₓK (`GradientKernel`) for a target
# x0 = x(s0, t0) inside the panel P (|s0| < 1, −1 < t0 < 1).
#
# With the density μ = wt μ̃ (wt = (1 + t)^{−1/2} on weighted panels, 1 elsewhere) and μ̃ = Σ_k ℓ_k μ̃_k,
#
#   PV ∫_P ∇ₓK(x0 − y) wt(y) ℓ_k(y) dA = ∫_P ∇ₓK [wt ℓ_k − wt(x0) ℓ_k(x0)] dA + wt(x0) ℓ_k(x0) PV ∫_P ∇ₓK dA.
#
# The first integrand is O(1/ρ), which the polar rule integrates; on its own points it is W_k − wt(x0) ℓ_k(x0) S′,
# W_k the rule's weights and S′ = Σ_q ∇ₓK(r_q) J_q w_q / wt(y_q) the rule's sum of the kernel with the unweighted
# measure (accumulated by `_sline!`/`_tline!` while wk.pv). The second is exact: with ∇ₓK(x0 − y) = −∇_y K(x0 − y)
# and the divergence theorem on P minus a disc of radius ε around x0 (on whose circle K is constant and ∮ n = 0),
#
#   PV ∫_P ∇ₓK(x0 − y) dA_y = −∮_∂P K(|x0 − y|) n(y) ds_y,
#
# a line integral of an analytic integrand (x0 is off ∂P), by Gauss–Legendre refined toward its complex singularity
# (`_vrule!`). So W_k ← W_k + wt(x0) ℓ_k(x0) (PV − S′). The cancellation is per quadrature point: no subtraction of
# large numbers beyond the rule's own 1/u sums.

"""Refuse targets on the panel's sides or on Γ: the principal value over one panel is not defined there."""
function _pv_check(P::Panel, s0::Float64, t0::Float64)
    (abs(s0) < 1 && -1 < t0 < 1) ||
        throw(ArgumentError("area_correction: a GradientKernel (principal value) needs targets inside the panels " *
                            "(got (s, t) = ($s0, $t0) on a panel side or on Γ)"))
    nothing
end

function _pv_fix!(wk::_AQWork{V}, P::Panel, rs::Rule1D, rt::_Rule, kern, x0::Vec2, s0::Float64, t0::Float64,
                  opts::AreaQuadOpts) where {V}
    pv = _pv_boundary(wk, P, x0, kern, opts)
    D = _kv(V, Mat2(pv[1], pv[2], 0, 0), 1.0) - wk.pvS
    wt0 = P.weighted ? 1 / sqrt(1 + t0) : 1.0
    _lag!(wk.ls, rs, s0); _lag!(wk.lt, rt, t0)
    W = wk.W; ls = wk.ls; lt = wk.lt; p = wk.p
    @inbounds for j in 1:p, i in 1:p
        W[i, j] += (wt0 * ls[i] * lt[j]) * D
    end
    nothing
end

# along the side (s, t) = (sa + a u, ta + b u) at complex u: z = (y − x0)₁ + i (y − x0)₂ and dz/du
@inline function _side_z(P::Panel, sa, ta, a, b, u, x0::Vec2)
    s = sa + a * u; t = ta + b * u
    B, dB = legendre_eval(P.B, s); T, dT = legendre_eval(P.T, s)
    y = 0.5 * (1 - t) * B + 0.5 * (1 + t) * T - x0
    dy = a * (0.5 * (1 - t) * dB + 0.5 * (1 + t) * dT) + b * 0.5 * (T - B)
    y[1] + im * y[2], dy[1] + im * dy[2]
end

"""
−∮_∂P K(|x0 − y|) n ds (`K` the radial value of the gradient kernel), the sides counterclockwise in (s, t) and n ds
= ±(dy₂, −dy₁) by the sign of the panel's Jacobian (outward either way).
"""
function _pv_boundary(wk::_AQWork, P::Panel, x0::Vec2, kern, opts::AreaQuadOpts)
    _, xs, xt, _ = panel_map(P, 0.0, 0.0)
    sg = sign(xs[1] * xt[2] - xs[2] * xt[1])
    acc = zero(Vec2)
    # side m: (s, t) = (s₀ + a u, t₀ + b u), u ∈ [−1, 1]
    for (sa, ta, a, b) in ((0.0, -1.0, 1.0, 0.0), (1.0, 0.0, 0.0, 1.0), (0.0, 1.0, -1.0, 0.0), (-1.0, 0.0, 0.0, -1.0))
        # the complex root of z (Newton from the nearest of 11 samples), as v = (u + 1)/2 for `_vrule!`
        ubest = 0.0; dbest = Inf
        for k in -5:5
            d = abs(_side_z(P, sa, ta, a, b, complex(k / 5), x0)[1]); d < dbest && (dbest = d; ubest = k / 5)
        end
        u = complex(ubest); ok = true
        for _ in 1:30
            zz, dz = _side_z(P, sa, ta, a, b, u, x0)
            dz == 0 && (ok = false; break)
            Δ = zz / dz; u -= Δ
            (abs(u) > 20 || !isfinite(u)) && (ok = false; break)
            abs(Δ) < 1e-12 * (1 + abs(u)) && break
        end
        empty!(wk.sings)
        ok && push!(wk.sings, (u + 1) / 2)
        _vrule!(wk, opts, opts.qmin_v, 0)
        for (v, w) in zip(wk.vx, wk.vw)
            uu = 2v - 1
            y, ys, yt, _ = panel_map(P, sa + a * uu, ta + b * uu)
            dy = a * ys + b * yt
            acc += (2w * _radial_value(kern, norm(x0 - y))) * Vec2(dy[2], -dy[1])
        end
    end
    -sg * acc
end
