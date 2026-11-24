# The tangential edge weight (src/geometry/edge_weight.jl): the table of ψ, the scale guard, a weight ψ ≡ 1 against no
# weight (smooth weights, densities, potentials), several drops, and the dense matrix and local blocks of an evaluator
# on a weighted disc against its apply.
#   julia -t 8 --project -e 'using Pkg; Pkg.test(test_args=["edge_weight"])'   (from the package root)
using OpenSurfaces, LinearAlgebra, Test

# a profile tabulated as FloatingFilms' Φ_S table is: geometric panels [x0 2^{k−1}, x0 2^k], Chebyshev nodes in each
const TC = [cos(π * j / 15) for j in 0:15]
const X0 = 1e-8
const NPAN = 53
xnode(t, k) = X0 * 2.0^(k - 1) * (1.5 + t / 2)
table(ψ; c1, c2, cinf, αinf) = TangentialEdgeWeight(1.0, X0, TC, [ψ(xnode(t, k)) for t in TC, k in 1:NPAN]; c1, c2, cinf, αinf)
# ψ(x) = 1/(1 + x): 1 − x below X0, 1/x above X0 2^NPAN ≈ 9e7
const RATIONAL = table(x -> 1 / (1 + x); c1=0, c2=-1, cinf=1, αinf=1)
const ONE = table(x -> 1.0; c1=0, c2=0, cinf=1, αinf=0)

relmax(u, v) = maximum(norm.(u .- v)) / maximum(norm.(v))

@testset "table and scale" begin
    xs = [10.0^e for e in range(-12, 7.9; length=200)]       # the series below X0, the table up to X0 2^NPAN ≈ 9e7
    @test maximum(abs(edge_psi(RATIONAL, x) - 1 / (1 + x)) * (1 + x) for x in xs) < 1e-11   # the 16-point table
    @test edge_psi(RATIONAL, 1e9) ≈ 1e-9 rtol = 1e-14         # the power tail
    @test edge_psi(RATIONAL, 0.0) == 1
    @test all(edge_psi(ONE, x) ≈ 1 for x in xs)
    @test with_scale(RATIONAL, 0.3).ℓ == 0.3
    for ℓ in (0.0, -1.0, Inf, NaN)
        @test_throws ArgumentError with_scale(RATIONAL, ℓ)
    end
    @test_throws ArgumentError TangentialEdgeWeight(0.0, X0, TC, ones(length(TC), NPAN); c1=0, c2=0, cinf=1, αinf=0)
end

@testset "ψ ≡ 1 against no weight" begin
    p = 8; tol = 1e-8
    pans = discretize_curve(θ -> Vec2(1.2cos(θ), 0.8sin(θ)), p; tol=1e-6)
    bd, ad, _ = build_mesh(pans, p)
    _, adw, _ = build_mesh(pans, p; tw=with_scale(ONE, 0.2))
    @test adw.x == ad.x && adw.w == ad.w && adw.wfac == ad.wfac
    @test adw.tw !== nothing && ad.tw === nothing
    # the tangential smooth weights are the Gauss–Jacobi ones
    @test maximum(abs.(adw.wt .- ad.w) ./ ad.w) < 1e-13
    @test all(adw.psi .== 1)
    F = [Vec2(cos(x[2]), x[1] - x[2]^2) for x in ad.x]
    @test relmax(source_strengths(adw, F), F .* ad.w) < 1e-13
    @test relmax(point_density(adw, F), F .* ad.wfac) < 1e-13
    # potentials: the weighted near rules (σ boxes, larger near zone) give the same to the tolerance
    for targets in (:area, :boundary)
        E = Evaluator(Stokeslet3D(), ad; targets, bd, fast=:direct, tol)
        Ew = Evaluator(Stokeslet3D(), adw; targets, bd, fast=:direct, tol)
        @test relmax(Ew(F), E(F)) < 10tol
    end
end

@testset "several drops" begin
    p = 8
    cs = [discretize_curve(θ -> Vec2(c + 0.8cos(θ), 0.6sin(θ)), p; tol=1e-6) for c in (-1.0, 1.0)]
    tw = with_scale(RATIONAL, 0.1)
    _, ad, _ = build_mesh(cs, p; tw)
    @test ad.tw !== nothing && ndrops(ad) == 2
    for i in 1:2
        _, adi, _ = build_mesh(cs[i], p; tw)
        r = drop_nodes(ad, i)
        @test ad.x[r] == adi.x
        @test ad.wt[r] ≈ adi.wt rtol = 1e-14
        @test ad.psi[r] == adi.psi && ad.etan[r] == adi.etan
    end
end

@testset "evaluator_matrix and local blocks on a weighted disc" begin
    p = 8; tol = 1e-6
    bd, ad, _ = build_mesh(discretize_curve(θ -> Vec2(cos(θ), 0.6sin(θ)), p; tol=1e-4), p; tw=with_scale(RATIONAL, 0.05))
    @test any(ad.psi .< 0.9)                     # ψ is far from 1 on part of the edge quads
    F = [Vec2(x[2] + 1, x[1]^2) for x in ad.x]
    rel(a, b) = norm(a - b) / norm(b)
    E = Evaluator(Stokeslet3D(; μ_3D=1.5), ad; fast=:direct, tol)
    M = evaluator_matrix(E)
    @test rel(M * interleave(F), interleave(E(F))) < 1e-13
    Eb = Evaluator(Stokeslet3D(), ad; targets=:boundary, bd, fast=:direct, tol)
    @test rel(evaluator_matrix(Eb) * interleave(F), interleave(Eb(F))) < 1e-13
    idx, blocks = local_blocks(E, panel_groups(ad))
    @test maximum(norm(blocks[k] - M[idx[k], idx[k]]) / norm(M[idx[k], idx[k]]) for k in eachindex(idx)) < 1e-14
end
