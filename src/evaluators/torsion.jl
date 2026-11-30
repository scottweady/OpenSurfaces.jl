# A weight ω ~ √d for any film (holes and several drops included), vanishing exactly on the discrete edge Γ_h: the
# square root of the torsion function u of the discrete film, −Δu = 1 in Ω_h, u = 0 on Γ_h (on the disc u = (1 − r²)/4,
# on an ellipse ∝ 1 − x²/a² − y²/b²; near a smooth edge u ≈ |∂ₙu| d). Built for the weighted Calderón preconditioner of
# FloatingFilms (studies/secondkind/PLAN_calderon_precond.md, step 3).
#
#   u = h − |x|²/4,  h harmonic in each drop Ω_k, h = |x|²/4 on ∂Ω_k:  h = S[σ] + c_k,  ∫_∂Ωk σ ds = 0,
#
# S the 2D Laplace single layer (1/2π) log ρ on Γ_h (`LaplaceKernel2D`, the log product rule on Γ), a dense solve on
# the boundary nodes. On a weighted (edge) panel the solve's residual on Γ_h is removed along each t-line,
#   ũ(s, t) = u(s, t) − (1 − t)/2 · u(B(s)),
# so ũ vanishes on Γ_h identically, keeps u's relative accuracy as t → −1 (the error of u is smooth, so its correction
# is O(1 + t)), and equals u on the top side of the edge quads (continuous with the interior panels); on the t-sides
# shared by two edge quads the correction uses their common corner B(±1).

"""
    torsion_weight(bd, ad; sides=nothing, tol=1e-10) -> (; area, sides, umax)

The weight ω = √(ũ / max ũ) at the area nodes (`area`) and, given a `PanelSides` of `ad`, at the nodes of the sides
(`sides`; else `nothing`), from the torsion function of the discrete film (head of src/evaluators/torsion.jl): ω ≥ 0,
ω = 0 on Γ_h, ω ~ √d at the edge, smooth on each panel and continuous across the panel sides, max ω = 1 over the area
nodes. `umax`: the maximum of ũ (the scale removed). `tol`: the line quadrature of the boundary solve and of the
evaluations.
"""
function torsion_weight(bd::BoundaryDisc, ad::AreaDisc; sides=nothing, tol::Real=1e-10)
    Nb = length(bd.x); K = ndrops(bd)
    K == ndrops(ad) || throw(ArgumentError("torsion_weight: bd and ad have different numbers of drops"))
    S = evaluator_matrix(Evaluator(LaplaceKernel2D(), bd; targets=bd.x, fast=:direct, tol))
    db = node_drop(bd)
    A = zeros(Nb + K, Nb + K); A[1:Nb, 1:Nb] .= S
    for i in 1:Nb
        A[i, Nb+db[i]] = 1.0; A[Nb+db[i], i] = bd.w[i]
    end
    sol = A \ [[sum(abs2, x) / 4 for x in bd.x]; zeros(K)]
    σ = sol[1:Nb]; c = sol[Nb+1:end]
    # points: the area nodes, the side nodes, and the foot points B(s) of those on weighted panels
    pd = panel_drop(ad)
    pts = Vec2[]; drop = Int[]; pan = Int[]; stv = Vec2[]
    p2 = ad.p^2
    for i in eachindex(ad.x)
        k = (i - 1) ÷ p2 + 1
        push!(pts, ad.x[i]); push!(drop, pd[k]); push!(pan, k); push!(stv, ad.st[i])
    end
    na = length(pts)
    if sides !== nothing
        sides isa PanelSides || throw(ArgumentError("torsion_weight: `sides` is a PanelSides"))
        for (m, x) in enumerate(sides.bd.x)
            k = sides.kP[(m - 1) ÷ (length(sides.bd.x) ÷ length(sides)) + 1]
            push!(pts, x); push!(drop, pd[k]); push!(pan, k); push!(stv, sides.st[m])
        end
    end
    np = length(pts)
    wtd = [ad.panels[pan[m]].weighted for m in 1:np]
    feet = [legendre_eval(ad.panels[pan[m]].B, stv[m][1])[1] for m in 1:np if wtd[m]]
    X = vcat(pts, feet); D = vcat(drop, drop[wtd])
    u = Evaluator(LaplaceKernel2D(), bd; targets=X, fast=:direct, tol)(σ) .+ c[D] .- [sum(abs2, x) / 4 for x in X]
    ũ = u[1:np]
    j = np
    for m in 1:np
        wtd[m] || continue
        j += 1
        ũ[m] -= (1 - stv[m][2]) / 2 * u[j]
    end
    umax = maximum(ũ[1:na])
    ω = sqrt.(max.(ũ, 0.0) ./ umax)
    (; area=ω[1:na], sides=sides === nothing ? nothing : ω[na+1:end], umax)
end
