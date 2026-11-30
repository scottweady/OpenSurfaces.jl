# Two rigid discs of radius 1 translating side by side with velocity e_x in the free surface of a fluid half-space of
# viscosity 1 (the half-space Stokeslet `Stokeslet3D()`), their centres on the y axis a gap g apart. Solving S[f] = U
# for the traction on both gives the drag on each, against the drag of one disc alone, 16/3: moving together, each
# plate shelters the other, and the drag falls as the gap closes. Then the surface velocity around the pair at one gap.
#   julia -t 8 --project=. examples/free_surface_plates.jl          (from the package root)
using OpenSurfaces, LinearAlgebra, Printf

p = 6
circ(c) = θ -> c + Vec2(cos(θ), sin(θ))
function pair(g)
    c = (1 + g / 2) * Vec2(0, 1)
    discs = discretize_curves([circ(-c), circ(c)], p)
    build_mesh([[discs[1]], [discs[2]]], p)
end
function drag(ad)
    E = Evaluator(Stokeslet3D(), ad; fast=:direct)
    f̃ = deinterleave(evaluator_matrix(E) \ interleave(fill(Vec2(1, 0), length(ad))))
    sum(ad.w[drop_nodes(ad, 1)] .* f̃[drop_nodes(ad, 1)])[1], f̃
end

for g in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
    _, ad, _ = pair(g)
    F, _ = drag(ad)
    @printf("gap %.2f: drag per disc %.5f, %.4f of one disc alone\n", g, F, F / (16 / 3))
end

# the surface velocity around the pair at gap 0.5, on a grid of points off the plates
bd, ad, _ = pair(0.5)
_, f̃ = drag(ad)
grid = [Vec2(x, y) for y in range(-3.5, 3.5, length=57), x in range(-3.5, 3.5, length=57)]
off = filter(x -> min(norm(x - Vec2(0, 1.25)), norm(x + Vec2(0, 1.25))) > 1.02, vec(grid))
u = Evaluator(Stokeslet3D(), ad; targets=off)(f̃)
@printf("surface velocity at %d points off the plates: max |u| %.3f (1 on the plates), at the far corner %.3f\n",
        length(off), maximum(norm, u), norm(u[argmax(norm.(off))]))
