# ComplexEvaluator: a complex scalar kernel on area sources, matrix-free, against the real evaluators of Re K and Im K
# (evaluator_matrix(Er) + i evaluator_matrix(Ei)), for stored and smooth densities, area and boundary targets; its dense
# matrix and local blocks against its own apply.
using OpenSurfaces, LinearAlgebra, Random, Test

const OS = OpenSurfaces
Kc(r) = (ρ = norm(r); cis(0.7ρ) * log(ρ) + im * ρ + 0.3)            # log-singular, complex

@testset "ComplexEvaluator against the real evaluators of Re K and Im K, tol 1e-6" begin
    p = 8
    bd, ad, _ = build_mesh(discretize_curve(θ -> Vec2(1.2cos(θ), 0.8sin(θ)), p), p; edge_layers=1)
    rng = Xoshiro(1); x = randn(rng, ComplexF64, length(ad))
    for density in (:stored, :smooth), targets in (:area, :boundary)
        E = ComplexEvaluator(Kc, ad; targets, bd, density)
        Er, Ei = Evaluator((OS._ComplexPart(Kc, 1), OS._ComplexPart(Kc, 2)), ad; targets, bd, density, fast=:direct)
        M = evaluator_matrix(Er) .+ im .* evaluator_matrix(Ei)
        y = E * x
        @test size(E) == size(M)
        @test norm(y - M * x) <= 1e-12 * norm(M * x)
        @test norm(evaluator_matrix(E) * x - y) <= 1e-12 * norm(y)
        if targets === :area
            idx, B = local_blocks(E, panel_groups(ad))
            @test sort(reduce(vcat, idx)) == 1:length(ad)
            @test maximum(norm(B[g] - M[idx[g], idx[g]]) / norm(M[idx[g], idx[g]]) for g in eachindex(idx)) <= 1e-12
        else
            @test_throws ArgumentError local_blocks(E, panel_groups(ad))
        end
    end
    @test_throws ArgumentError ComplexEvaluator(r -> Mat2(1, 0, 0, 1), ad)
end
