# Area quadrature (area_quad.jl): accumulation of the local weights along lines in s or t, the panel geometry
# expanded at the target, and the apex data of the polar rules.

# ---------------------------------------------------------------------------------------
# Line accumulation:  W[i,j] += Σ_points vec(K) ω J ℓ_i(s) ℓ_j(t)
# ---------------------------------------------------------------------------------------

"""Line buffers for n points (grown on demand)."""
@inline function _line_bufs!(wk, n::Int)
    length(wk.lk) < n && resize!(wk.lk, n)
    length(wk.lL) < n * wk.p && resize!(wk.lL, n * wk.p)
    length(wk.lpre) < n && resize!(wk.lpre, n)
    wk.lk, wk.lL
end

"""
L[(k − 1) n + m] = ℓ_k(x[m]) for m ≤ n: `_lag!` at n points at once, the same operations per point (bitwise the
same values), with the points in the inner loop (SIMD; one point at a time waits on the products' latency).
"""
@inline function _lag_cols!(L::Vector{Float64}, r::Rule1D, x::Vector{Float64}, n::Int, pre::Vector{Float64})
    xs = r.x; bw = r.bw; p = length(xs)
    @inbounds begin
        for m in 1:n
            pre[m] = 1.0
        end
        for k in 1:p
            o = (k - 1) * n; xk = xs[k]
            @simd for m in 1:n
                L[o+m] = pre[m]
                pre[m] *= x[m] - xk
            end
        end
        for m in 1:n
            pre[m] = 1.0
        end
        for k in p:-1:1
            o = (k - 1) * n; xk = xs[k]; b = bw[k]
            @simd for m in 1:n
                L[o+m] *= pre[m] * b
                pre[m] *= x[m] - xk
            end
        end
    end
    L
end
# a SqrtRule1D: the points x (values of t) are replaced by σ = √((1+t)/2) in place (the callers refill x per line)
@inline function _lag_cols!(L::Vector{Float64}, r::SqrtRule1D, x::Vector{Float64}, n::Int, pre::Vector{Float64})
    @inbounds for m in 1:n
        x[m] = _sigma(x[m])
    end
    _lag_cols!(L, r.σr, x, n, pre)
end

"""
acc[i] = Σ_{m ≤ n} kb[m] L[m,i] (i = 1..p; L stored n × p, column-major in a vector).
Accumulators stay in registers, two coefficients and two partial sums at a time (independent
FMA chains); much faster than a load/store of acc per quadrature point.
"""
@inline function _contract!(acc::Vector{V}, kb::Vector{V}, L::Vector{Float64}, n::Int, p::Int) where {V}
    i = 1
    @inbounds while i < p
        oi = (i - 1) * n; oj = oi + n
        c1 = zero(V); c2 = c1; d1 = c1; d2 = c1
        m = 1
        while m < n
            k1 = kb[m]; k2 = kb[m+1]
            c1 = muladd(k1, L[oi+m], c1); d1 = muladd(k2, L[oi+m+1], d1)
            c2 = muladd(k1, L[oj+m], c2); d2 = muladd(k2, L[oj+m+1], d2)
            m += 2
        end
        if m == n
            c1 = muladd(kb[m], L[oi+m], c1); c2 = muladd(kb[m], L[oj+m], c2)
        end
        acc[i] = c1 + d1; acc[i+1] = c2 + d2
        i += 2
    end
    @inbounds if i == p
        c1 = zero(V); oi = (i - 1) * n
        for m in 1:n
            c1 = muladd(kb[m], L[oi+m], c1)
        end
        acc[i] = c1
    end
    acc
end

# Legendre recurrence constants (2k+1)/(k+1), k/(k+1), 2k+1: tabulated, since the integer
# divisions were a large part of _geom_dd (bitwise the same values).
const _NLEG = 64
const _LEG_A = [(2k + 1) / (k + 1) for k in 1:_NLEG]
const _LEG_C = [k / (k + 1) for k in 1:_NLEG]
const _LEG_2K1 = [Float64(2k + 1) for k in 1:_NLEG]

"""
Combined evaluation at s = s0 + Δ of B, B', (B(s)−B(s0))/Δ and the same for T (one pass).
"""
@inline function _geom_dd(P::Panel, s0::Float64, Δ::Float64)
    cB = P.B; cT = P.T
    nB = length(cB); nT = length(cT); n = max(nB, nT)
    s = s0 + Δ
    ps0 = 1.0; ps1 = s          # P_k(s)
    dp0 = 0.0; dp1 = 1.0        # P_k'(s)
    q0 = 1.0; q1 = s0           # P_k(s0)
    d0 = 0.0; d1 = 1.0          # divided differences
    b = cB[1]; db = zero(Vec2); DB = zero(Vec2)
    u = cT[1]; du = zero(Vec2); DT = zero(Vec2)
    if nB >= 2
        b += cB[2] * ps1; db += cB[2]; DB += cB[2]
    end
    if nT >= 2
        u += cT[2] * ps1; du += cT[2]; DT += cT[2]
    end
    n - 2 > _NLEG && return _geom_dd_long(P, s0, Δ)
    @inbounds for k in 1:n-2
        a = _LEG_A[k]; c = _LEG_C[k]
        ps2 = a * s * ps1 - c * ps0
        dp2 = dp0 + _LEG_2K1[k] * ps1
        q2 = a * s0 * q1 - c * q0
        d2 = a * (s * d1 + q1) - c * d0
        if k + 2 <= nB
            cc = cB[k+2]; b += cc * ps2; db += cc * dp2; DB += cc * d2
        end
        if k + 2 <= nT
            cc = cT[k+2]; u += cc * ps2; du += cc * dp2; DT += cc * d2
        end
        ps0, ps1 = ps1, ps2; dp0, dp1 = dp1, dp2; q0, q1 = q1, q2; d0, d1 = d1, d2
    end
    return b, db, DB, u, du, DT
end

"""`_geom_dd` for panels with more than _NLEG + 2 coefficients (untabulated constants)."""
@noinline function _geom_dd_long(P::Panel, s0::Float64, Δ::Float64)
    cB = P.B; cT = P.T
    nB = length(cB); nT = length(cT); n = max(nB, nT)
    s = s0 + Δ
    ps0 = 1.0; ps1 = s          # P_k(s)
    dp0 = 0.0; dp1 = 1.0        # P_k'(s)
    q0 = 1.0; q1 = s0           # P_k(s0)
    d0 = 0.0; d1 = 1.0          # divided differences
    b = cB[1]; db = zero(Vec2); DB = zero(Vec2)
    u = cT[1]; du = zero(Vec2); DT = zero(Vec2)
    if nB >= 2
        b += cB[2] * ps1; db += cB[2]; DB += cB[2]
    end
    if nT >= 2
        u += cT[2] * ps1; du += cT[2]; DT += cT[2]
    end
    @inbounds for k in 1:n-2
        a = (2k + 1) / (k + 1); c = k / (k + 1)
        ps2 = a * s * ps1 - c * ps0
        dp2 = dp0 + (2k + 1) * ps1
        q2 = a * s0 * q1 - c * q0
        d2 = a * (s * d1 + q1) - c * d0
        if k + 2 <= nB
            cc = cB[k+2]; b += cc * ps2; db += cc * dp2; DB += cc * d2
        end
        if k + 2 <= nT
            cc = cT[k+2]; u += cc * ps2; du += cc * dp2; DT += cc * d2
        end
        ps0, ps1 = ps1, ps2; dp0, dp1 = dp1, dp2; q0, q1 = q1, q2; d0, d1 = d1, d2
    end
    return b, db, DB, u, du, DT
end

# Apex data for polar rules: target x0 = x(s0,t0); B0 = B(s0), T0 = T(s0).
struct _Apex
    s0::Float64
    t0::Float64
    B0::Vec2
    T0::Vec2
end

"""
Line with s = sfix (Δs = sfix − s0), points t = wk.lx[1:n] with Δt = wk.ld (t − t0),
weights wk.lw (no panel Jacobian). r = x0 − y is computed from differences (no cancellation).
"""
function _sline!(wk::_AQWork{V}, P::Panel, rs::Rule1D, rt::_Rule, kern::F, it::Int, ap::_Apex,
                 sfix::Float64, Δs::Float64, n::Int) where {F,V}
    p = wk.p; acc = wk.acc
    b, db, DB, u, du, DT = _geom_dd(P, ap.s0, Δs)
    xt = 0.5 * (u - b)
    xt0 = 0.5 * (ap.T0 - ap.B0)
    lk, lL = _line_bufs!(wk, n)
    @inbounds for m in 1:n
        t = wk.lx[m]; Δt = wk.ld[m]
        r = -(0.5 * (1 - t) * Δs * DB + 0.5 * (1 + t) * Δs * DT + Δt * xt0)
        xs = 0.5 * (1 - t) * db + 0.5 * (1 + t) * du
        J = xs[1] * xt[2] - xs[2] * xt[1]
        lk[m] = wk.twon ? _kvψ(V, kern(it, r), wk.lw[m] * J, wk.tw, db, u - b, t) : _kv(V, kern(it, r), wk.lw[m] * J)
    end
    if wk.pv                      # (before `_lag_cols!`, which overwrites wk.lx with σ on a SqrtRule1D)
        s = zero(V)
        @inbounds for m in 1:n
            s += P.weighted ? lk[m] * sqrt(1 + wk.lx[m]) : lk[m]
        end
        wk.pvS += s
    end
    _lag_cols!(lL, rt, wk.lx, n, wk.lpre)
    _contract!(acc, lk, lL, n, p)
    wk.npts += n
    _lag!(wk.ls, rs, sfix)
    W = wk.W; ls = wk.ls
    @inbounds for j in 1:p
        aj = acc[j]; oj = (j - 1) * p
        for i in 1:p
            W[oj+i] = muladd(aj, ls[i], W[oj+i])
        end
    end
    nothing
end

"""
B and T of panel P as polynomials in Δ = s − s0: wk.tB[j], wk.tT[j] the coefficients of Δ^(j−1), j ≤ wk.tn (the
Legendre series' length). The Legendre polynomials are expanded in Δ by their recurrence (O(n²), once per apex), so
a t-line of the polar rule evaluates B, B′ and (B(s) − B(s0))/Δ by Horner in Δ instead of the Legendre recurrence at
every point (`_tline!`). The divided difference stays free of cancellation for small Δ, as in `_geom_dd`.
"""
function _taylor_apex!(wk::_AQWork, P::Panel, s0::Float64)
    cB = P.B; cT = P.T; nB = length(cB); nT = length(cT); n = max(nB, nT)
    n - 2 > _NLEG && error("_taylor_apex!: more than $(_NLEG + 2) Legendre coefficients")
    for v in (wk.tB, wk.tT, wk.tC, wk.tdC, wk.tE)
        length(v) < n && resize!(v, n)
    end
    length(wk.tq) < 3n && resize!(wk.tq, 3n)
    tB = wk.tB; tT = wk.tT; q = wk.tq
    @inbounds begin
        for j in 1:n
            tB[j] = zero(Vec2); tT[j] = zero(Vec2)
        end
        # q[(slot − 1) n + j]: coefficient of Δ^(j−1); P_k occupies j ≤ k + 1
        i0 = 0; i1 = n; i2 = 2n
        q[i0+1] = 1.0
        tB[1] = cB[1]; tT[1] = cT[1]
        if n >= 2
            q[i1+1] = s0; q[i1+2] = 1.0
            if nB >= 2
                tB[1] += cB[2] * s0; tB[2] += cB[2]
            end
            if nT >= 2
                tT[1] += cT[2] * s0; tT[2] += cT[2]
            end
        end
        for k in 1:n-2
            # P_{k+1} = a (s0 + Δ) P_k − c P_{k−1}
            a = _LEG_A[k]; c = _LEG_C[k]
            q[i2+k+2] = a * q[i1+k+1]
            q[i2+k+1] = a * (s0 * q[i1+k+1] + q[i1+k])
            for j in k:-1:2
                q[i2+j] = a * (s0 * q[i1+j] + q[i1+j-1]) - c * q[i0+j]
            end
            q[i2+1] = a * s0 * q[i1+1] - c * q[i0+1]
            if k + 2 <= nB
                cc = cB[k+2]
                for j in 1:k+2
                    tB[j] += cc * q[i2+j]
                end
            end
            if k + 2 <= nT
                cc = cT[k+2]
                for j in 1:k+2
                    tT[j] += cc * q[i2+j]
                end
            end
            i0, i1, i2 = i1, i2, i0
        end
    end
    wk.tn = n
    nothing
end

"""
Line with t = tfix (Δt = tfix − t0), points s = wk.lx[1:n] with Δs = wk.ld, weights wk.lw. Needs the apex's
expansion (`_taylor_apex!`).
"""
function _tline!(wk::_AQWork{V}, P::Panel, rs::Rule1D, rt::_Rule, kern::F, it::Int, ap::_Apex,
                 tfix::Float64, Δt::Float64, n::Int) where {F,V}
    p = wk.p; acc = wk.acc
    a1 = 0.5 * (1 - tfix); a2 = 0.5 * (1 + tfix)
    rt0 = Δt * 0.5 * (ap.T0 - ap.B0)
    # along the line: x(s) − x0 = −r, with C = a1 B + a2 T (C(s) − C(s0) = Δs Σ_{j≥2} C_j Δs^(j−2)),
    # x_s = C′(s) and x_t = E(s), E = (T − B)/2
    nc = wk.tn; C = wk.tC; dC = wk.tdC; E = wk.tE
    @inbounds for j in 1:nc
        C[j] = a1 * wk.tB[j] + a2 * wk.tT[j]
        dC[j] = (j - 1) * C[j]
        E[j] = 0.5 * (wk.tT[j] - wk.tB[j])
    end
    lk, lL = _line_bufs!(wk, n)
    @inbounds for m in 1:n
        s = wk.lx[m]; Δs = wk.ld[m]
        DC = C[nc]; xs = dC[nc]; xt = E[nc]
        for j in nc-1:-1:2
            DC = muladd(Δs, DC, C[j]); xs = muladd(Δs, xs, dC[j]); xt = muladd(Δs, xt, E[j])
        end
        xt = muladd(Δs, xt, E[1])
        r = -(Δs * DC + rt0)
        J = xs[1] * xt[2] - xs[2] * xt[1]
        if wk.twon
            dB = (nc - 1) * wk.tB[nc]
            for j in nc-1:-1:2
                dB = muladd(Δs, dB, (j - 1) * wk.tB[j])
            end
            lk[m] = _kvψ(V, kern(it, r), wk.lw[m] * J, wk.tw, dB, 2xt, tfix)
        else
            lk[m] = _kv(V, kern(it, r), wk.lw[m] * J)
        end
    end
    if wk.pv
        s = zero(V)
        @inbounds for m in 1:n
            s += lk[m]
        end
        wk.pvS += P.weighted ? s * sqrt(1 + tfix) : s
    end
    _lag_cols!(lL, rs, wk.lx, n, wk.lpre)
    _contract!(acc, lk, lL, n, p)
    wk.npts += n
    _lag!(wk.lt, rt, tfix)
    W = wk.W; lt = wk.lt
    @inbounds for j in 1:p
        lj = lt[j]; oj = (j - 1) * p
        for i in 1:p
            W[oj+i] = muladd(acc[i], lj, W[oj+i])
        end
    end
    nothing
end
