# LogSplitKernel: tables of K = A log ρ + B against the functions they tabulate; real and imaginary parts; as a line
# kernel with targets on Γ (against ModHelmholtz2D, the same K0/2π through its own split); in ComplexEvaluator (against
# the same kernel as a plain closure).
using OpenSurfaces, LinearAlgebra, Random, Test
import SpecialFunctions: besselk, besseli

const γE = Base.MathConstants.eulergamma
κ = 2.5
A0(ρ) = -besseli(0, κ * ρ) / 2π                                         # K0(κρ)/2π = A0 log ρ + B0
B0(ρ) = ρ == 0 ? (-log(κ / 2) - γE) / 2π : (besselk(0, κ * ρ) + besseli(0, κ * ρ) * log(ρ)) / 2π
Ac(ρ) = cis(0.7ρ) * (1 + ρ^2)                                          # a complex kernel
Bc(ρ) = im * ρ + 0.3 + exp(-ρ)

@testset "LogSplitKernel: values, split, real/imag, tol" begin
    for tol in (1e-6, 1e-10)
        K = LogSplitKernel(A0, B0, 3.0; tol)
        @test K isa LogSplitKernel{Float64}
        @test K.err <= tol
        ρs = 3.0 .* rand(Xoshiro(2), 20_000) .+ 1e-9
        sc = maximum(abs ∘ A0, ρs) + maximum(abs ∘ B0, ρs)
        @test maximum(abs(kernel_value(K, ρ) - besselk(0, κ * ρ) / 2π) / max(1, abs(log(ρ))) for ρ in ρs) <= 10tol * sc
        @test maximum(abs(log_split(K, ρ)[1] - A0(ρ)) for ρ in ρs) <= 10tol * sc
        @test K(Vec2(0.3, 0.4)) ≈ besselk(0, κ * 0.5) / 2π rtol = 10tol
        Kc = LogSplitKernel(Ac, Bc, 2.0; tol)
        @test Kc isa LogSplitKernel{ComplexF64}
        @test Kc.err <= tol
        for ρ in (1e-6, 0.01, 0.37, 1.9)
            @test kernel_value(Kc, ρ) ≈ Ac(ρ) * log(ρ) + Bc(ρ) rtol = 10tol
            @test kernel_value(real(Kc), ρ) ≈ real(kernel_value(Kc, ρ)) rtol = 1e-13
            @test kernel_value(imag(Kc), ρ) ≈ imag(kernel_value(Kc, ρ)) rtol = 1e-13
        end
    end
    @test_throws ArgumentError LogSplitKernel(A0, B0, 0.0)
end

@testset "LogSplitKernel as a line kernel on Γ (against ModHelmholtz2D), and in ComplexEvaluator" begin
    p = 8
    bd, ad, _ = build_mesh(discretize_curve(θ -> Vec2(1.2cos(θ), 0.8sin(θ)), p), p)
    λ = randn(Xoshiro(3), length(bd))
    K = LogSplitKernel(A0, B0, 2.5; tol=1e-10)
    for X in (bd.x, ad.x)
        u = Evaluator(K, bd; targets=X, fast=:direct)(λ)
        v = Evaluator(ModHelmholtz2D(κ), bd; targets=X, fast=:direct)(λ)
        @test norm(u - v) <= 1e-8 * norm(v)
    end
    Kc = LogSplitKernel(Ac, Bc, 2.5; tol=1e-10)
    f(r) = (ρ = norm(r); Ac(ρ) * log(ρ) + Bc(ρ))
    x = randn(Xoshiro(4), ComplexF64, length(ad))
    for targets in (:area, :boundary)
        u = ComplexEvaluator(Kc, ad; targets, bd, density=:smooth) * x
        v = ComplexEvaluator(f, ad; targets, bd, density=:smooth) * x
        @test norm(u - v) <= 1e-8 * norm(v)
    end
end
