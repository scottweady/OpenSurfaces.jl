# The interior sides of an area mesh as line sources. A density that is a polynomial on each panel jumps across the
# panel sides; its distributional derivative is the per-panel derivative minus the jump on the sides,
#   ∂ᵈ_j v = Σ_P [χ_P ∂_j v_P − v_P n_P,j δ_∂P],
# so a potential of ∂ᵈ v is an area potential plus line potentials of the jumps (v_P − v_Q) n_P,j on the sides (the
# weighted Calderón preconditioner of FloatingFilms, studies/secondkind/PLAN_calderon_precond.md). Each interior side
# is paired with its neighbour and integrated once, as the jump on one curve: neighbouring edge quads meet with gaps of
# ~1e-9 (p = 6), and two near-coincident integrals leave a dipole layer that targets ~1e-6 from the side amplify. A side
# without a neighbour of the same extent (a T-junction of the non-conforming interior mesh) is integrated on its own.
# Sides on Γ (the bottoms of the weighted panels) are left out.

"""
    PanelSides

The interior sides of an `AreaDisc` as open curve panels (`panel_sides`):
- `bd`: a `BoundaryDisc` of the sides, q Gauss–Legendre nodes per side and their arclength weights (`bd.n` is not
  oriented: use `n`); line sources at its nodes take its `LineQuad` near corrections;
- `n`: at each node, the unit normal pointing out of the side's panel P;
- `T`: sparse (nodes of the sides × area nodes), T v = v_P − v_Q at the nodes, the traces of the nodal interpolants of
  the two panels (stored values, so on weighted panels of μ̃); v_P alone on an unpaired side;
- `kP`, `kQ`: the panels of each side (kQ = 0: unpaired); `st`: P's parameters (s, t) at each node; `mismatch`: the largest distance between a node and its foot
  point on the paired side.
The t-sides of the weighted panels are parametrized by σ = √((1 + t)/2), in which the √d edge densities are smooth.
"""
struct PanelSides
    bd::BoundaryDisc
    n::Vector{Vec2}
    T::SparseMatrixCSC{Float64,Int}
    kP::Vector{Int}
    kQ::Vector{Int}
    st::Vector{Vec2}
    mismatch::Float64
end

Base.length(S::PanelSides) = length(S.kP)

# one side of panel k: `fixed` (:s or :t) at `val`, its curve as Legendre coefficients in v ∈ [−1, 1], and v ↦ (s, t)
struct _Side
    k::Int
    fixed::Symbol
    val::Float64
    σsub::Bool
    c::Vector{Vec2}
end
_side_st(S::_Side, v) = S.fixed === :t ? (v, S.val) : S.σsub ? (S.val, (v + 1)^2 / 2 - 1) : (S.val, v)

function _panel_sides_raw(ad::AreaDisc)
    raw = _Side[]
    for (k, P) in enumerate(ad.panels)
        for (fixed, val) in ((:t, -1.0), (:t, 1.0), (:s, -1.0), (:s, 1.0))
            fixed === :t && val == -1.0 && P.weighted && continue               # on Γ
            if fixed === :t
                push!(raw, _Side(k, :t, val, false, copy(val < 0 ? P.B : P.T)))
            else
                B = legendre_eval(P.B, val)[1]; T = legendre_eval(P.T, val)[1]; D = T - B
                # straight in t; on a weighted panel t = 2σ² − 1, σ = (v + 1)/2: x = B + D (v + 1)²/4 = B + D (P₀/3 + P₁/2 + P₂/6)
                push!(raw, P.weighted ? _Side(k, :s, val, true, [B + D / 3, D / 2, D / 6]) :
                                        _Side(k, :s, val, false, [(B + T) / 2, (T - B) / 2]))
            end
        end
    end
    raw
end

"""
    panel_sides(ad; q = 2ad.p + 4) -> PanelSides

The interior sides of the area mesh `ad`, paired (midpoints within 1e-6 of the side's length), with q nodes per side
(`PanelSides`). A density's trace times a smooth factor (a weight ω, a normal component) has a higher degree than the
trace (p − 1): at q = p + 4 the line potential of a random density times ω was 2e-5 off (disc, p = 8), 4e-8 at 2p + 4,
1e-12 at 4p (FloatingFilms WORKLOG 2026-11-30).
"""
function panel_sides(ad::AreaDisc; q::Int=2ad.p + 4)
    raw = _panel_sides_raw(ad)
    mid = [curve_eval(CurvePanel(S.c), 0.0)[1] for S in raw]
    len = [norm(legendre_eval(S.c, 1.0)[1] - legendre_eval(S.c, -1.0)[1]) for S in raw]
    # pairing by midpoint, through a grid of cells of the median length
    h = max(sort(len)[cld(length(len), 2)], 1e-300)
    cells = Dict{Tuple{Int,Int},Vector{Int}}()
    key(x) = (floor(Int, x[1] / h), floor(Int, x[2] / h))
    for (i, x) in enumerate(mid)
        push!(get!(cells, key(x), Int[]), i)
    end
    partner = zeros(Int, length(raw))
    for i in eachindex(raw)
        partner[i] == 0 || continue
        ki = key(mid[i])
        for di in -1:1, dj in -1:1, j in get(cells, (ki[1] + di, ki[2] + dj), Int[])
            (j == i || partner[j] != 0 || raw[j].k == raw[i].k) && continue
            if norm(mid[j] - mid[i]) < 1e-6 * len[i] && abs(len[j] - len[i]) < 1e-6 * len[i]
                partner[i] = j; partner[j] = i
                break
            end
        end
    end
    p = ad.p; p2 = p^2; r = gl_rule(q)
    panels = CurvePanel[]; nrm = Vec2[]; kP = Int[]; kQ = Int[]; stP = Vec2[]
    Is = Int[]; Js = Int[]; Vs = Float64[]
    worst = 0.0; row = 0
    for i in eachindex(raw)
        j = partner[i]
        (j != 0 && j < i) && continue                   # each pair once, on the side listed first
        S = raw[i]; P = ad.panels[S.k]
        push!(panels, CurvePanel(S.c)); push!(kP, S.k); push!(kQ, j == 0 ? 0 : raw[j].k)
        rtP = trule(ad, S.k)
        if j != 0
            Q = raw[j]; rtQ = trule(ad, Q.k)
            rev = norm(legendre_eval(Q.c, 1.0)[1] - legendre_eval(S.c, -1.0)[1]) <
                  norm(legendre_eval(Q.c, -1.0)[1] - legendre_eval(S.c, -1.0)[1])
        end
        for v in r.x
            row += 1
            y, dy = legendre_eval(S.c, v)
            s, t = _side_st(S, v)
            push!(stP, Vec2(s, t))
            # the normal out of P: along ±∂ₜx (a t-side) or ±∂ₛx (an s-side)
            _, xs, xt, _ = panel_map(P, s, t)
            τ = dy / norm(dy); nv = Vec2(τ[2], -τ[1])
            dot(nv, S.fixed === :t ? xt * S.val : xs * S.val) < 0 && (nv = -nv)
            push!(nrm, nv)
            lP = kron(lagrange_row(rtP, t), lagrange_row(ad.rs, s))
            for (m, val) in enumerate(lP)
                push!(Is, row); push!(Js, (S.k - 1) * p2 + m); push!(Vs, val)
            end
            j == 0 && continue
            # Q's parameter of the same point: Newton for the foot point on Q's side
            u = rev ? -v : v
            for _ in 1:30
                g, dg = legendre_eval(Q.c, u)
                du = dot(y - g, dg) / dot(dg, dg); u = clamp(u + du, -1.0, 1.0)
                abs(du) < 1e-15 && break
            end
            worst = max(worst, norm(legendre_eval(Q.c, u)[1] - y))
            sQ, tQ = _side_st(Q, u)
            lQ = kron(lagrange_row(rtQ, tQ), lagrange_row(ad.rs, sQ))
            for (m, val) in enumerate(lQ)
                push!(Is, row); push!(Js, (Q.k - 1) * p2 + m); push!(Vs, -val)
            end
        end
    end
    bd = BoundaryDisc(panels, q)
    PanelSides(bd, nrm, sparse(Is, Js, Vs, row, length(ad.x)), kP, kQ, stP, worst)
end
