# The weight from the torsion function (src/evaluators/torsion.jl): ω = √(u / max u), −Δu = 1, u = 0 on Γ_h, against
# the closed forms on the disc ((1 − r²)/4), an ellipse (∝ 1 − x²/a² − y²/b²) and an annulus (−r²/4 + A + B log r),
# at the area nodes (relative, so the edge nodes ~3e-5 from Γ count) and at the nodes of the panel sides.
#   julia -t 8 --project -e 'using Pkg; Pkg.test(test_args=["torsion"])'   (from the package root)
using OpenSurfaces, LinearAlgebra, Printf, Test

@testset "torsion weight" begin
    p = 8
    circ(c, r) = θ -> c + r * Vec2(cos(θ), sin(θ))
    cases = [("disc", circ(Vec2(0, 0), 1.0), [], x -> 1 - sum(abs2, x)),
             ("ellipse", θ -> Vec2(1.5cos(θ), 0.75sin(θ)), [], x -> 1 - x[1]^2 / 2.25 - x[2]^2 / 0.5625),
             ("annulus 2/1", circ(Vec2(0, 0), 2.0), [circ(Vec2(0, 0), 1.0)],
              x -> (r = norm(x); -r^2 / 4 + 1 / 4 + 3 / (4log(2)) * log(r)))]
    for (name, outer, hs, uex) in cases
        op = discretize_curve(outer, p; tol=1e-8)
        hp = [reverse_curve(discretize_curve(h, p; tol=1e-8)) for h in hs]
        bd, ad, _ = isempty(hp) ? build_mesh(op, p) : build_mesh(op, p; holes=hp)
        S = panel_sides(ad)
        W = torsion_weight(bd, ad; sides=S)
        ue = uex.(ad.x); m = maximum(ue)
        ωe = sqrt.(max.(ue, 0) ./ m); ωse = sqrt.(max.(uex.(S.bd.x), 0) ./ m)
        erel = maximum(abs.(W.area .- ωe) ./ ωe); es = maximum(abs.(W.sides .- ωse))
        @printf("    %-12s ω relative %.1e, sides %.1e, min ω %.1e\n", name, erel, es, minimum(W.area))
        @test erel < 1e-8
        @test es < 1e-9
        @test all(>(0), W.area) && maximum(W.area) ≈ 1
    end
end
