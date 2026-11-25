# Area quadrature (area_quad.jl): adaptive tensor boxes for targets off the panel.

# ---------------------------------------------------------------------------------------
# Adaptive tensor boxes for targets off the panel
# ---------------------------------------------------------------------------------------

function _box_tensor!(wk::_AQWork{V}, P::Panel, rs::Rule1D, rt::_Rule, kern::F, it::Int, x0::Vec2,
                      s1, s2, t1, t2, q::Int, opts::AreaQuadOpts) where {F,V}
    p = wk.p
    r = opts.gl[q]
    hs = (s2 - s1) / 2; cs = (s2 + s1) / 2
    LS = wk.LS
    @inbounds for a in 1:q
        s = cs + hs * r.x[a]
        b, db = legendre_eval(P.B, s)
        u, du = legendre_eval(P.T, s)
        wk.bB[a] = (b, db, u, du)
        wk.bsw[a] = hs * r.w[a]
        _lag!(wk.ls, rs, s)
        for i in 1:p
            LS[(i-1)*q+a] = wk.ls[i]
        end
    end
    gjb = P.weighted && t1 <= -1.0
    # Gauss–Legendre in σ = √((1+t)/2): with an edge weight (ψ has x log x at t = −1) or a density polynomial in σ
    σb = gjb && (wk.twon || rt isa SqrtRule1D)
    rtq = gjb && !σb ? opts.gj[q] : r
    ht = (t2 - t1) / 2; ct = (t2 + t1) / 2
    σ2 = σb ? sqrt((t2 + 1) / 2) : 0.0
    W = wk.W; kb = wk.kb; tb = wk.tb; LT = wk.LT
    @inbounds for b in 1:q
        y = rtq.x[b]
        if σb
            σ = σ2 * (y + 1) / 2
            t = -1 + 2σ^2
            wt = sqrt(2.0) * σ2 * rtq.w[b]        # (1+t)^{-1/2} dt = 2√2 dσ, dσ = (σ2/2) dy
        else
            t = ct + ht * y
            wt = gjb ? sqrt(ht) * rtq.w[b] : ht * rtq.w[b]
        end
        if P.weighted && !gjb
            wt /= sqrt(1 + t)
        end
        a1 = 0.5 * (1 - t); a2 = 0.5 * (1 + t)
        for a in 1:q
            bb, db, uu, du = wk.bB[a]
            x = a1 * bb + a2 * uu
            xs = a1 * db + a2 * du
            xt = 0.5 * (uu - bb)
            J = xs[1] * xt[2] - xs[2] * xt[1]
            kb[a] = wk.twon ? _kvψ(V, kern(it, x0 - x), wk.bsw[a] * wt * J, wk.tw, db, uu - bb, t) :
                              _kv(V, kern(it, x0 - x), wk.bsw[a] * wt * J)
        end
        # contract over s: accumulators in registers, two coefficients and two partial sums
        # at a time (independent FMA chains)
        i = 1
        while i < p
            oi = (i - 1) * q; oj = oi + q
            c1 = zero(V); c2 = c1; d1 = c1; d2 = c1
            a = 1
            while a < q
                k1 = kb[a]; k2 = kb[a+1]
                c1 = muladd(k1, LS[oi+a], c1); d1 = muladd(k2, LS[oi+a+1], d1)
                c2 = muladd(k1, LS[oj+a], c2); d2 = muladd(k2, LS[oj+a+1], d2)
                a += 2
            end
            if a == q
                c1 = muladd(kb[a], LS[oi+a], c1); c2 = muladd(kb[a], LS[oj+a], c2)
            end
            ob = (b - 1) * p
            tb[ob+i] = c1 + d1; tb[ob+i+1] = c2 + d2
            i += 2
        end
        if i == p
            c1 = zero(V); oi = (i - 1) * q
            for a in 1:q
                c1 = muladd(kb[a], LS[oi+a], c1)
            end
            tb[(b-1)*p+i] = c1
        end
        _lag!(wk.lt, rt, t)
        for j in 1:p
            LT[(j-1)*q+b] = wk.lt[j]
        end
    end
    # contract over t: W[i,j] += Σ_b tb[i,b] LT[b,j]  (registers, two independent chains)
    @inbounds for j in 1:p
        oj = (j - 1) * q; ow = (j - 1) * p
        for i in 1:p
            c1 = zero(V); d1 = c1
            b = 1
            while b < q
                c1 = muladd(tb[(b-1)*p+i], LT[oj+b], c1)
                d1 = muladd(tb[b*p+i], LT[oj+b+1], d1)
                b += 2
            end
            b == q && (c1 = muladd(tb[(b-1)*p+i], LT[oj+b], c1))
            W[ow+i] += c1 + d1
        end
    end
    wk.npts += q * q
    nothing
end

function _boxes!(wk::_AQWork, P::Panel, rs::Rule1D, rt::_Rule, kern::F, it::Int, x0::Vec2,
                 opts::AreaQuadOpts) where {F}
    stk = wk.bstk; empty!(stk)
    push!(stk, (-1.0, 1.0, -1.0, 1.0, 0.0))
    while !isempty(stk)
        s1, s2, t1, t2, dep = pop!(stk)
        sc = (s1 + s2) / 2; tc = (t1 + t2) / 2
        xc = panel_map(P, sc, tc)[1]
        R = 0.0
        for (s, t) in ((s1, t1), (s2, t1), (s2, t2), (s1, t2), (sc, t1), (s2, tc), (sc, t2), (s1, tc))
            R = max(R, norm(panel_map(P, s, t)[1] - xc))
        end
        dist = norm(x0 - xc)
        q = opts.qmin_box
        ok = dist > 1.02R
        if ok
            xr = dist / R - 1
            q = max(q, _qneed(xr + sqrt(xr^2 + 1), opts.qtol))
        end
        if P.weighted && t1 > -1.0
            xw = (tc + 1) / ((t2 - t1) / 2)
            q = max(q, _qneed(xw + sqrt(xw^2 - 1), opts.qtol))
        end
        if (ok && q <= opts.qmax_box) || dep >= opts.maxdepth
            if wk.twon && t1 <= -1.0
                # tangential weight: geometric pieces towards Γ (ratio 4 in 1 + t), the innermost in σ
                K = 4; a = t2 + 1
                for k in K:-1:1
                    lo = -1 + a * 4.0^(-k); hi = -1 + a * 4.0^(1 - k)
                    xw = (lo + hi + 2) / (hi - lo)
                    qk = min(max(q, _qneed(xw + sqrt(xw^2 - 1), opts.qtol)), opts.qmax_box)
                    _box_tensor!(wk, P, rs, rt, kern, it, x0, s1, s2, lo, hi, qk, opts)
                end
                _box_tensor!(wk, P, rs, rt, kern, it, x0, s1, s2, -1.0, -1 + a * 4.0^(-K), min(max(q, 8), opts.qmax_box), opts)
            else
                _box_tensor!(wk, P, rs, rt, kern, it, x0, s1, s2, t1, t2, min(q, opts.qmax_box), opts)
            end
        else
            ws = norm(panel_map(P, s2, tc)[1] - panel_map(P, s1, tc)[1])
            ht = norm(panel_map(P, sc, t2)[1] - panel_map(P, sc, t1)[1])
            if ws > 2ht
                push!(stk, (s1, sc, t1, t2, dep + 1)); push!(stk, (sc, s2, t1, t2, dep + 1))
            elseif ht > 2ws
                push!(stk, (s1, s2, t1, tc, dep + 1)); push!(stk, (s1, s2, tc, t2, dep + 1))
            else
                push!(stk, (s1, sc, t1, tc, dep + 1)); push!(stk, (sc, s2, t1, tc, dep + 1))
                push!(stk, (s1, sc, tc, t2, dep + 1)); push!(stk, (sc, s2, tc, t2, dep + 1))
            end
        end
    end
    nothing
end
