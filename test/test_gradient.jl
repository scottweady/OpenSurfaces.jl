# The gradient kernels (src/kernels/gradient.jl, src/quadrature/area_pv.jl): ∇S[f] of the 3D Laplace kernel on the
# disc against a closed form (a uniform density: ∫ dA/ρ = 4E(r)), the principal value's on-panel rule against the
# same potential differenced at points next to the nodes, Ewald (out = :gradient, several densities, a LogSplitKernel
# remainder) against the direct sum, `kernel_derivative` of a LogSplitKernel, and the refused cases.
#   julia -t 8 --project -e 'using Pkg; Pkg.test(test_args=["gradient"])'   (from the package root)
using OpenSurfaces, LinearAlgebra, Printf, Test
using SpecialFunctions: ellipk, ellipe, besselk, besseli

relmax(u, v) = maximum(norm.(u .- v)) / maximum(norm.(v))

@testset "gradient kernels" begin
    p = 8
    pans = discretize_curve(θ -> Vec2(cos(θ), sin(θ)), p; tol=1e-8)
    bd, ad, _ = build_mesh(pans, p)
    G = GradientKernel(LaplaceKernel3D())
    # uniform density on the unit disc (stored μ̃ = 1/wfac): ∇ (1/4π) ∫ dA/ρ = (E(r) − K(r))/(π r) x̂, modulus r
    ex = [(m = sum(abs2, x); k = sqrt(m); k < 1e-12 ? zero(Vec2) : (ellipe(m) - ellipk(m)) / (π * k) * x / k) for x in ad.x]
    μ̃ = 1.0 ./ ad.wfac
    e = Dict{String,Float64}()
    for tol in (1e-6, 1e-8, 1e-10)
        e["uniform, tol $tol"] = relmax(Evaluator(G, ad; fast=:direct, tol)(μ̃), ex) / tol
    end
    # Ewald against the direct sum; several densities in one pass
    tol = 1e-8
    f = [1 + x[1] - x[2]^2 for x in ad.x] ./ ad.wfac
    D = Evaluator(G, ad; fast=:direct, tol)
    e["Ewald vs direct"] = relmax(Evaluator(G, ad; fast=:ewald, tol, eps=tol)(f), D(f)) / tol
    plan = EwaldLaplace3D(ad.x; out=:gradient, nd=2, tol)
    Gb = Evaluator(G, ad; plan, tol, eps=tol)([f μ̃])
    e["batch vs direct"] = max(relmax(Gb[:, 1], D(f)), relmax(Gb[:, 2], D(μ̃))) / tol
    # a LogSplitKernel remainder: R = K0(ρ/ℓ)/(4πℓ) (A = −I0/(4πℓ), B the rest), Ewald against direct, and its derivative
    ℓ = 0.2
    A(ρ) = -besseli(0, ρ / ℓ) / (4π * ℓ)
    B(ρ) = ρ == 0 ? (log(2ℓ) - Base.MathConstants.eulergamma) / (4π * ℓ) :
                    besselk(0, ρ / ℓ) / (4π * ℓ) - A(ρ) * log(ρ)
    R = LogSplitKernel(A, B, 8.0; tol=1e-13)
    dR(ρ) = -besselk(1, ρ / ℓ) / (4π * ℓ^2)
    # (where K0 is not negligible: at ρ = 3, K0 ~ 1e-8 and the table's relative error there is ~1e-4)
    e["kernel_derivative"] = maximum(abs(kernel_derivative(R, ρ) - dR(ρ)) / abs(dR(ρ)) for ρ in (1e-3, 0.05, 0.3, 1.0))
    GR = GradientKernel(LaplaceKernel3D(), R)
    DR = Evaluator(GR, ad; fast=:direct, tol)
    e["Ewald vs direct, LogSplit remainder"] = relmax(Evaluator(GR, ad; fast=:ewald, tol, eps=tol)(f), DR(f)) / tol
    # the on-panel rule: ∇ of the potential at the nodes against central differences of the potential (direct, with
    # its own near corrections) at points ±h next to them. A density vanishing on Γ, (1 − r²)(1 + x − y²) (a density
    # nonzero on Γ makes ∇S logarithmic there, and the √d rule's first nodes sit ~3e-5 from Γ), at nodes at least 0.1
    # (in the panel's parameters) from its sides; h = 1e-5 (truncation ~h²/d, round-off 1e-12/h ≈ 1e-7)
    fΓ = [(1 - sum(abs2, x)) * (1 + x[1] - x[2]^2) for x in ad.x] ./ ad.wfac
    idx = [i for i in 1:37:length(ad.x) if min(1 - abs(ad.st[i][1]), 1 - abs(ad.st[i][2])) >= 0.1]; h = 1e-5
    fd = map(1:2) do d
        ed = d == 1 ? Vec2(h, 0) : Vec2(0, h)
        Sp = Evaluator(LaplaceKernel3D(), ad; targets=[ad.x[i] + ed for i in idx], fast=:direct, tol=1e-12)
        Sm = Evaluator(LaplaceKernel3D(), ad; targets=[ad.x[i] - ed for i in idx], fast=:direct, tol=1e-12)
        (Sp(fΓ) .- Sm(fΓ)) ./ 2h
    end
    gD = Evaluator(G, ad; fast=:direct, tol=1e-10)(fΓ)[idx]
    e["vs differences of the potential"] = relmax(gD, Vec2.(fd[1], fd[2])) / 1e-6
    for k in sort(collect(keys(e)))
        @printf("    %-40s %.2e\n", k, e[k])
    end
    for tol in (1e-6, 1e-8, 1e-10)
        @test e["uniform, tol $tol"] < 10
    end
    @test e["Ewald vs direct"] < 10
    @test e["batch vs direct"] < 10
    @test e["kernel_derivative"] < 1e-9
    @test e["Ewald vs direct, LogSplit remainder"] < 10
    @test e["vs differences of the potential"] < 1
    # refused: targets on Γ (a panel side), a tuple of kernels, a tangential edge weight
    @test_throws ArgumentError Evaluator(G, ad; targets=:boundary, bd, fast=:direct)
    @test_throws ArgumentError Evaluator((G, LaplaceKernel3D()), ad)
    @test_throws ArgumentError GradientKernel(LaplaceKernel2D())
end
