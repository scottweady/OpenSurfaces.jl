# Two rigid discs of radius 1 rotating in the free surface of a fluid half-space of viscosity 1 (the half-space
# Stokeslet `Stokeslet3D()`), each about its own centre with angular velocity 1 in the same sense, their centres on the
# y axis a gap g apart. Solving S[f] = u, u = e_z × (x − cᵢ) on disc i, for the traction on both gives the torque on
# each, against that of one disc alone (16/3, half that of a disc in an unbounded fluid): in the gap the two surfaces
# move in opposite directions, and the torque rises as the gap closes. Then the surface velocity around the pair.
#   julia -t 8 --project=. examples/free_surface_plates.jl          (from the package root)
using OpenSurfaces, LinearAlgebra, Printf

p = 8
circ(c) = θ -> c + Vec2(cos(θ), sin(θ))
spin(x, c) = Vec2(-(x[2] - c[2]), x[1] - c[1])          # e_z × (x − c)
cross2(a, b) = a[1] * b[2] - a[2] * b[1]

# the traction for rotation about the centres `cs`, and the torque on each disc
function torques(ad, cs)
    nd = node_drop(ad)                                  # the disc of each node
    u = [spin(x, cs[nd[i]]) for (i, x) in enumerate(ad.x)]
    f̃ = deinterleave(evaluator_matrix(Evaluator(Stokeslet3D(), ad; fast=:direct)) \ interleave(u))
    T = [sum(ad.w[i] * cross2(ad.x[i] - cs[d], f̃[i]) for i in drop_nodes(ad, d)) for d in eachindex(cs)]
    T, f̃
end

_, ad1, _ = build_mesh(discretize_curve(circ(Vec2(0, 0)), p), p; coarse_interior=true)
T1 = torques(ad1, [Vec2(0, 0)])[1][1]
@printf("one disc alone: torque %.6f (16/3 = %.6f)\n", T1, 16 / 3)

centres(g) = [-(1 + g / 2) * Vec2(0, 1), (1 + g / 2) * Vec2(0, 1)]
function pair(g)
    cs = centres(g)
    discs = discretize_curves([circ(cs[1]), circ(cs[2])], p)
    build_mesh([[discs[1]], [discs[2]]], p; coarse_interior=true)[2], cs
end
for g in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
    ad, cs = pair(g)
    T, _ = torques(ad, cs)
    @printf("gap %.2f: torque per disc %.5f, %.4f of one disc alone\n", g, T[1], T[1] / T1)
end

# the surface velocity around the pair at gap 0.5, on a grid of points off the plates
ad, cs = pair(0.5)
_, f̃ = torques(ad, cs)
grid = vec([Vec2(x, y) for y in range(-3.5, 3.5, length=57), x in range(-3.5, 3.5, length=57)])
off = filter(x -> min(norm(x - cs[1]), norm(x - cs[2])) > 1.02, grid)
u = Evaluator(Stokeslet3D(), ad; targets=off)(f̃)
@printf("surface velocity at %d points off the plates: max |u| %.3f (1 at the rims), at the far corner %.3f\n",
        length(off), maximum(norm, u), norm(u[argmax(norm.(off))]))
