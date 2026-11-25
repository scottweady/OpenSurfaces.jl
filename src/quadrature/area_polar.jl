# Area quadrature (area_quad.jl): the adaptive 1D rule towards complex singularities, the complex panel geometry
# that locates them, and the polar (Duffy) rule for targets on the panel.

# ---------------------------------------------------------------------------------------
# Adaptive 1D rule on [0,1] given complex singularities
# ---------------------------------------------------------------------------------------

# `deg`: degree of the basis along the side, which costs ⌈deg/2⌉ points on top of the kernel's estimate
function _vrule!(wk::_AQWork, opts::AreaQuadOpts, qmin::Int=opts.qmin_v, deg::Int=0)
    vx = wk.vx; vw = wk.vw; stk = wk.stk; sings = wk.sings
    empty!(vx); empty!(vw); empty!(stk)
    push!(stk, (0.0, 1.0))
    npan = 0
    shift = opts.basis_shift ? cld(deg, 2) : 0
    while !isempty(stk)
        α, β = pop!(stk)
        ρ = Inf; zw = 0.0im
        for z in sings
            r = _bernstein(z, α, β)
            if r < ρ
                ρ = r; zw = z
            end
        end
        q = ρ == Inf ? qmin : max(qmin, _qneed(ρ, opts.qtol_v) + shift)
        if q <= opts.qmax_v || npan + length(stk) >= opts.maxpanels_v || β - α < 1e-14
            q = min(q, opts.qmax_v)
            r = opts.gl[q]
            h = (β - α) / 2; c = (β + α) / 2
            for m in 1:q
                push!(vx, c + h * r.x[m]); push!(vw, h * r.w[m])
            end
            npan += 1
        else
            L = β - α
            c = clamp(real(zw), α, β)
            δ = abs(zw - c)
            if min(c - α, β - c) > 2δ
                m = c
            elseif c - α <= β - c
                m = α + max(L / 3, min(2δ, L / 2))
                m = min(m, α + L / 2)
            else
                m = β - max(L / 3, min(2δ, L / 2))
                m = max(m, β - L / 2)
            end
            push!(stk, (α, m)); push!(stk, (m, β))
        end
    end
    nothing
end

# ---------------------------------------------------------------------------------------
# Complex panel geometry (for locating near-singularities)
# ---------------------------------------------------------------------------------------

const _PLAIN = 0
const _TAU = 1
const _BOTTOM = 2

# g(v) = (x − x0)₁ + i (x − x0)₂ along the slice y = A + u (P1 + v (P2−P1) − A), and g'(v)
function _slice_g(P::Panel, mode::Int, A::Vec2, P1::Vec2, P2::Vec2, u::Float64, x0::Vec2, v::ComplexF64)
    bs = P1[1] + v * (P2[1] - P1[1]); bσ = P1[2] + v * (P2[2] - P1[2])
    s = A[1] + u * (bs - A[1]); σ = A[2] + u * (bσ - A[2])
    ds = u * (P2[1] - P1[1]); dσ = u * (P2[2] - P1[2])
    if mode == _TAU
        t = -1 + 2σ^2; dt = 4σ * dσ
    else
        t = σ; dt = dσ
    end
    B, dB = legendre_eval(P.B, s)
    T, dT = legendre_eval(P.T, s)
    x = 0.5 * (1 - t) * B + 0.5 * (1 + t) * T
    xs = 0.5 * (1 - t) * dB + 0.5 * (1 + t) * dT
    xt = 0.5 * (T - B)
    c1 = x[1] - x0[1]; c2 = x[2] - x0[2]
    d = xs * ds + xt * dt
    return c1 + im * c2, d[1] + im * d[2], abs2(c1) + abs2(c2)
end

"Complex root (near [0,1]) of the slice distance function, or NaN."
function _slice_root(P::Panel, mode::Int, A::Vec2, P1::Vec2, P2::Vec2, u::Float64, x0::Vec2)
    vbest = 0.0; dbest = Inf
    for k in 0:10
        v = k / 10
        _, _, d2 = _slice_g(P, mode, A, P1, P2, u, x0, complex(v))
        if d2 < dbest
            dbest = d2; vbest = v
        end
    end
    v = complex(vbest)
    for _ in 1:12
        g, dg, _ = _slice_g(P, mode, A, P1, P2, u, x0, v)
        dg == 0 && return complex(NaN)
        Δ = g / dg
        v -= Δ
        abs(v) > 20 && return complex(NaN)
        abs(Δ) < 1e-9 * (1 + abs(v)) && break
    end
    return v
end

# ---------------------------------------------------------------------------------------
# Polar (Duffy) rule for targets on the panel
# ---------------------------------------------------------------------------------------

"""
Accumulate into wk.W the weights for a target x0 = x(s0,t0) lying on panel P (closed square).
"""
function _polar!(wk::_AQWork, P::Panel, rs::Rule1D, rt::_Rule, kern::F, it::Int, x0::Vec2,
                 s0::Float64, t0::Float64, opts::AreaQuadOpts) where {F}
    if !P.weighted
        mode = _PLAIN; A = Vec2(s0, t0); σlo = -1.0
    elseif t0 <= -1.0
        mode = _BOTTOM; A = Vec2(s0, -1.0); σlo = -1.0
    else
        mode = _TAU; A = Vec2(s0, sqrt((1 + t0) / 2)); σlo = 0.0
    end
    σhi = 1.0
    _, xs0, xt0, _ = panel_map(P, s0, max(t0, -1.0))
    ap = _Apex(s0, mode == _BOTTOM ? -1.0 : t0, legendre_eval(P.B, s0)[1], legendre_eval(P.T, s0)[1])
    _taylor_apex!(wk, P, s0)
    X = mode == _TAU ? hcat(xs0, 4 * A[2] * xt0) : hcat(xs0, xt0)
    X = SMatrix{2,2,Float64,4}(X)
    # sides: (P1, P2, vertical?)
    sides = ((Vec2(-1.0, σlo), Vec2(1.0, σlo), false),   # bottom
             (Vec2(1.0, σlo), Vec2(1.0, σhi), true),     # right
             (Vec2(-1.0, σhi), Vec2(1.0, σhi), false),   # top
             (Vec2(-1.0, σlo), Vec2(-1.0, σhi), true))   # left
    for (P1, P2, vert) in sides
        h = vert ? abs(P1[1] - A[1]) : abs(P1[2] - A[2])
        h <= 1e-14 && continue
        detA = h * norm(P2 - P1)
        zsub = (mode == _BOTTOM) && vert          # v = z², weight v^{-1/2}
        # --- singularities along the base
        sings = wk.sings; empty!(sings)
        e = X * (P1 - A); f = X * (P2 - P1)
        ff = dot(f, f)
        v0 = complex(-dot(e, f) / ff, abs(e[1] * f[2] - e[2] * f[1]) / ff)
        push!(sings, v0)
        for us in opts.slice_us
            vr = _slice_root(P, mode, A, P1, P2, us, x0)
            if isfinite(vr)
                push!(sings, vr)
                if mode == _TAU && vert
                    # t depends on σ²: mirror image σ → −σ of the root
                    σr = A[2] + us * (vr - A[2])
                    push!(sings, (-σr - A[2]) / us + A[2])
                end
            end
        end
        if zsub
            nz = length(sings)
            for k in 1:nz
                z = sqrt(sings[k])
                sings[k] = z
                push!(sings, -z)
            end
        end
        dbl = mode != _PLAIN && vert                  # the side runs in σ or z: basis degree 2(p − 1)
        _vrule!(wk, opts, dbl ? opts.qmin_v2 : opts.qmin_v, dbl ? 2(wk.p - 1) : wk.p - 1)
        nv = length(wk.vx)
        # --- radial lines
        ur = mode == _BOTTOM ? opts.uhalf : mode == _TAU ? opts.utau : opts.ulog
        fac = mode == _TAU ? 2sqrt(2.0) : (mode == _BOTTOM ? 1 / sqrt(2.0) : 1.0)
        resize!(wk.lx, nv); resize!(wk.lw, nv); resize!(wk.ld, nv)
        for (u, wu) in zip(ur.x, ur.w)
            wbase = wu * u * detA * fac
            if vert
                Δs = u * (P1[1] - A[1])
                sfix = A[1] + Δs
                for m in 1:nv
                    v = wk.vx[m]; wv = wk.vw[m]
                    if zsub
                        wv *= 2; v = v^2
                    end
                    Δσ = u * (P1[2] + v * (P2[2] - P1[2]) - A[2])
                    σ = A[2] + Δσ
                    if mode == _TAU
                        wk.lx[m] = -1 + 2σ^2; wk.ld[m] = 2Δσ * (σ + A[2])
                    else
                        wk.lx[m] = σ; wk.ld[m] = Δσ
                    end
                    wk.lw[m] = wbase * wv
                end
                _sline!(wk, P, rs, rt, kern, it, ap, sfix, Δs, nv)
            else
                Δσ = u * (P1[2] - A[2])
                σfix = A[2] + Δσ
                if mode == _TAU
                    tfix = -1 + 2σfix^2; Δt = 2Δσ * (σfix + A[2])
                else
                    tfix = σfix; Δt = Δσ
                end
                for m in 1:nv
                    v = wk.vx[m]
                    Δs = u * (P1[1] + v * (P2[1] - P1[1]) - A[1])
                    wk.lx[m] = A[1] + Δs; wk.ld[m] = Δs
                    wk.lw[m] = wbase * wk.vw[m]
                end
                _tline!(wk, P, rs, rt, kern, it, ap, tfix, Δt, nv)
            end
        end
    end
    nothing
end
