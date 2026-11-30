# Sound from a vibrating plate in a rigid baffle (the plane z = 0), oscillating normal to itself with velocity
# v e^{−iωt}. Rayleigh's integral gives the pressure on the plate (ρ₀c = 1, wavenumber k),
#     p(x) = −ik ∫_Ω v(y) G(x − y) dA_y,   G = e^{ikρ}/(2πρ) = 2·1/(4πρ) + (e^{ikρ} − 1)/(2πρ),
# the singular part with the real `Laplace3D` evaluator and the bounded remainder with a `ComplexEvaluator`.
# The force on a circular piston of radius a against its classical radiation impedance,
#     F/(πa² v) = 1 − J₁(2ka)/(ka) − i H₁(2ka)/(ka)    (J₁ Bessel, H₁ Struve),
# then the pressure and the far field of a star-shaped plate. The far field off the plane is a smooth integral,
# D(θ, φ) = ∫ v e^{−ik sin θ (x cos φ + y sin φ)} dA, summed with `smooth_weights`.
#   julia -t 8 --project=. examples/vibrating_plate.jl          (from the package root)
using OpenSurfaces, LinearAlgebra, Printf
using OpenSurfaces: SpecialFunctions

function pressure(ad, k, v; targets=:area)
    S = Evaluator(Laplace3D(), ad; density=:smooth, targets)
    R = ComplexEvaluator(r -> (ρ = norm(r); ρ == 0 ? im * k / 2π : (cis(k * ρ) - 1) / (2π * ρ)), ad; density=:smooth, targets)
    -im * k * (2 .* S(v) .+ R * complex.(v))
end
g = gl_rule(64)                                         # Struve H₁(x) = (2x/π) ∫₀^{π/2} cos²θ sin(x sin θ) dθ
struve1(x) = 2x / π * sum(w * cos(θ)^2 * sin(x * sin(θ)) for (θ, w) in zip(π / 4 .* (g.x .+ 1), π / 4 .* g.w))
Zex(ka) = 1 - SpecialFunctions.besselj1(2ka) / ka - im * struve1(2ka) / ka

p = 8
_, ad, _ = build_mesh(discretize_curve(θ -> Vec2(cos(θ), sin(θ)), p), p; coarse_interior=true)
sw = smooth_weights(ad); v = ones(length(ad))
for k in (0.5, 1.0, 2.0, 4.0, 8.0)
    Z = sum(sw .* pressure(ad, k, v)) / π
    @printf("piston, ka = %3.1f: Z = %.6f %+.6fi, error %.1e\n", k, real(Z), imag(Z), abs(Z - Zex(k)) / abs(Zex(k)))
end

# a five-armed star at k = 8: the pressure on it, the radiated power and the far field
star = θ -> (1 + 0.3cos(5θ)) * Vec2(cos(θ), sin(θ))
_, ads, _ = build_mesh(discretize_curve(star, p; tol=1e-4, lfs_factor=3), p; coarse_interior=true)
k = 8.0; ps = pressure(ads, k, ones(length(ads))); sws = smooth_weights(ads)
D(θ, φ) = sum(sws .* cis.(-k * sin(θ) .* (cos(φ) .* getindex.(ads.x, 1) .+ sin(φ) .* getindex.(ads.x, 2))))
P = real(sum(sws .* ps)) / 2                            # radiated power ½ Re ∫ p v̄ dA
# the same power through the far hemisphere, |p|²/2 at distance r with |p| = k|D|/(2πr): GL in θ, trapezoid in φ
θq, wq = π / 4 .* (g.x .+ 1), π / 4 .* g.w; nφ = 96
Pff = k^2 / (8π^2) * sum(w * sin(θ) * abs2(D(θ, φ)) for (θ, w) in zip(θq, wq), φ in 2π .* (0:nφ-1) ./ nφ) * 2π / nφ
@printf("star, k = %.0f: max |p| %.3f, radiated power %.5f (from the surface pressure), %.5f (from the far field)\n",
        k, maximum(abs, ps), P, Pff)
