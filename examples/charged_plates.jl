# Three conducting plates in the plane z = 0: a disc, an ellipse with a hole, and a rounded square. Holding plate j at
# potential 1 and the others at 0 and solving the first-kind equation S_Ω[σ] = φ (3D Laplace kernel 1/(4πρ)) gives
# column j of the capacitance matrix, C_ij = the charge on plate i. One LU factorization serves the three solves.
# The matrix is symmetric, positive on the diagonal and negative off it; each plate's self-capacitance is reduced
# by its neighbours. A single disc alone has C = 8 (examples/charged_disc.jl).
#   julia -t 8 --project=. examples/charged_plates.jl          (from the package root)
using OpenSurfaces, LinearAlgebra, Printf

p = 8
circ(c, r) = θ -> c + r * Vec2(cos(θ), sin(θ))
square(c, a) = θ -> c + a * Vec2(cos(θ), sin(θ)) / (cos(θ)^8 + sin(θ)^8)^(1 / 8)      # a superellipse
kw = (; tol=1e-4, lfs_factor=3)                         # an illustration: coarse panels suffice
disc = discretize_curve(circ(Vec2(-2.4, 0.3), 1.0), p; kw...)
ell, hole = discretize_curves([θ -> Vec2(0.4 + 1.1cos(θ), -0.2 + 0.7sin(θ)), circ(Vec2(0.55, -0.15), 0.3)], p; kw...)
sq = discretize_curve(square(Vec2(2.9, 0.4), 0.9), p; kw...)
bd, ad, _ = build_mesh([[disc], [ell, reverse_curve(hole)], [sq]], p; coarse_interior=true)
@printf("%d plates, %d area nodes\n", ndrops(ad), length(ad))

E = Evaluator(Laplace3D(), ad; fast=:direct)        # stored (edge-weighted) density
F = lu(evaluator_matrix(E))
C = zeros(3, 3); σ = []
for j in 1:3
    φ = zeros(length(ad)); φ[drop_nodes(ad, j)] .= 1
    σ̃ = F \ φ
    push!(σ, σ̃ .* ad.wfac)                               # the physical charge density
    for i in 1:3
        C[i, j] = sum(ad.w[drop_nodes(ad, i)] .* σ̃[drop_nodes(ad, i)])
    end
end
println("capacitance matrix:"); display(round.(C; digits=4))
@printf("symmetry |C − Cᵀ|/|C| = %.1e\n", norm(C - C') / norm(C))
