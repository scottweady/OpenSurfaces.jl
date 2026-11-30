# The panel sides as line sources (src/geometry/panel_sides.jl, `Evaluator(…; lines)`): pairing (the jump of a
# constant vanishes on paired sides; the counts on an ellipse whose interior mesh has T-junctions), the line potential
# of a smooth density against adaptive Gauss–Kronrod on each side, the gradient of the line potential of a constant
# jump (only the unpaired sides carry one, and those cancel), and the shared fast sum against the direct sum.
#   julia -t 8 --project -e 'using Pkg; Pkg.test(test_args=["panel_sides"])'   (from the package root)
using OpenSurfaces, LinearAlgebra, Printf, Test, QuadGK

@testset "panel sides" begin
    p = 8
    pans = discretize_curve(θ -> Vec2(1.5cos(θ), 0.75sin(θ)), p; tol=1e-6)
    bd, ad, _ = build_mesh(pans, p)
    S = panel_sides(ad)
    N = length(ad.x); q = length(S.bd.x) ÷ length(S)
    paired = repeat(S.kQ .!= 0, inner=q)
    e = Dict{String,Float64}()
    e["T·1 on paired sides"] = maximum(abs, (S.T*ones(N))[paired])
    e["unpaired sides"] = count(==(0), S.kQ)
    e["mismatch"] = S.mismatch
    # the line potential of g(y) = sin(y₁) + y₂² against quadgk on each side at a few area nodes
    g(y) = sin(y[1]) + y[2]^2
    tol = 1e-10
    E = Evaluator(LaplaceKernel3D(), ad; lines=S, fast=:direct, tol)
    u = E(zeros(N); line=g.(S.bd.x))
    idx = collect(1:211:N)
    function side_integral(x, P)
        h(v) = (yd = curve_eval(P, v); g(yd[1]) * norm(yd[2]) / (4π * norm(x - yd[1])))
        quadgk(h, -1, 0, 1; rtol=1e-13)[1]
    end
    ex = [sum(side_integral(ad.x[i], P) for P in S.bd.panels) for i in idx]
    e["line potential vs quadgk"] = maximum(abs.(u[idx] .- ex)) / maximum(abs.(ex))
    # constants: the jump of 1 times n_j, gradient of its line potential
    G = GradientKernel(LaplaceKernel3D())
    EG = Evaluator(G, ad; lines=S, fast=:direct, tol)
    c = maximum(maximum(norm.(EG(zeros(N); line=(S.T*ones(N)) .* getindex.(S.n, j)))) for j in 1:2)
    sc = maximum(norm.(EG(zeros(N); line=getindex.(S.n, 1))))                  # an unpaired-like density, for scale
    e["∇L[1] / scale"] = c / sc
    # area + line sources in one Ewald sum against the direct sum
    f = [1 + x[1] - x[2]^2 for x in ad.x] ./ ad.wfac; gl = g.(S.bd.x)
    a = EG(f; line=gl); b = Evaluator(G, ad; lines=S, fast=:ewald, tol=1e-8, eps=1e-8)(f; line=gl)
    e["Ewald vs direct, area + line"] = maximum(norm.(b .- a)) / maximum(norm.(a))
    for k in sort(collect(keys(e)))
        @printf("    %-32s %.2e\n", k, e[k])
    end
    @test length(S) == 167 && e["unpaired sides"] == 18
    @test e["T·1 on paired sides"] < 1e-13
    @test e["mismatch"] < 1e-10
    @test e["line potential vs quadgk"] < 1e-9
    @test e["∇L[1] / scale"] < 1e-9
    @test e["Ewald vs direct, area + line"] < 1e-7
    # refused: lines with a vector density kernel, the matrix interface
    @test_throws ArgumentError Evaluator(Stokeslet3D(), ad; lines=S, fast=:direct)
    @test_throws ArgumentError evaluator_matrix(E)
end
