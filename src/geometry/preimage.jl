# Parameter preimage of a point on a ruled panel (Newton), and whether a point lies on a panel.

# ---------------------------------------------------------------------------------------
# Parameter preimage of a point (Newton)
# ---------------------------------------------------------------------------------------

"""
    panel_preimage(P, x0) -> (s, t, resid)

Newton solve of x(s,t) = x0 (iterates are kept in [-2,2]²). `resid` = |x(s,t) − x0|.
"""
function panel_preimage(P::Panel, x0::Vec2)
    s = 0.0; t = 0.0; best = Inf
    for sg in (-0.75, 0.0, 0.75), tg in (-0.75, 0.0, 0.75)
        d = norm(panel_map(P, sg, tg)[1] - x0)
        if d < best
            best = d; s = sg; t = tg
        end
    end
    res = Inf
    for _ in 1:40
        x, xs, xt, J = panel_map(P, s, t)
        r = x0 - x
        res = norm(r)
        abs(J) < 1e-300 && break
        Δs = (r[1] * xt[2] - r[2] * xt[1]) / J
        Δt = (xs[1] * r[2] - xs[2] * r[1]) / J
        s = clamp(s + Δs, -2.0, 2.0); t = clamp(t + Δt, -2.0, 2.0)
        abs(Δs) + abs(Δt) < 1e-15 && (res = norm(x0 - panel_map(P, s, t)[1]); break)
    end
    return s, t, res
end

"""
Return (on, s0, t0): whether x0 lies on panel P (closed square, up to `rtol`·diam), with
parameters snapped to the sides.
"""
function _on_panel(P::Panel, x0::Vec2, diam::Float64; rtol=1e-11)
    s, t, res = panel_preimage(P, x0)
    ptol = 1e-10
    if res <= rtol * diam && abs(s) <= 1 + ptol && abs(t) <= 1 + ptol
        abs(s - 1) <= ptol && (s = 1.0); abs(s + 1) <= ptol && (s = -1.0)
        abs(t - 1) <= ptol && (t = 1.0); abs(t + 1) <= ptol && (t = -1.0)
        return true, clamp(s, -1.0, 1.0), clamp(t, -1.0, 1.0)
    end
    return false, s, t
end
