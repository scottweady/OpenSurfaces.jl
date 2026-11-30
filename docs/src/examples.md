# Examples

Three small problems from physics, each a script in `examples/` that runs in about fifteen seconds:

```
julia -t 8 --project examples/charged_plates.jl
```

The meshes are coarse (p = 8, a few thousand nodes): the examples illustrate the API, and the accuracy is checked
under [Validation](@ref validation-solves). The snippets are the core of each script; the numbers are its output.

## Charged plates

Three conducting plates in the plane: a disc, an ellipse with a hole and a rounded square. Holding plate ``j`` at
potential 1 and the others at 0, the first-kind equation

```math
\int_\Omega \frac{\sigma(y)}{4\pi|x - y|}\,dA_y = \phi_j(x), \qquad x \in \Omega,
```

gives column ``j`` of the capacitance matrix, ``C_{ij}`` the charge on plate ``i``. The density has the
``d^{-1/2}`` edge singularity, so it is solved in the stored form; one LU factorization serves the three solves.

```julia
kw = (; tol = 1e-4, lfs_factor = 3)                    # coarse panels suffice here
disc = discretize_curve(circ(Vec2(-2.4, 0.3), 1.0), p; kw...)
ell, hole = discretize_curves([θ -> Vec2(0.4 + 1.1cos(θ), -0.2 + 0.7sin(θ)), circ(Vec2(0.55, -0.15), 0.3)], p; kw...)
sq = discretize_curve(square(Vec2(2.9, 0.4), 0.9), p; kw...)
bd, ad, _ = build_mesh([[disc], [ell, reverse_curve(hole)], [sq]], p; coarse_interior = true)

F = lu(evaluator_matrix(Evaluator(Laplace3D(), ad; fast = :direct)))
for j in 1:3
    φ = zeros(length(ad)); φ[drop_nodes(ad, j)] .= 1
    σ̃ = F \ φ
    C[:, j] = [sum(ad.w[drop_nodes(ad, i)] .* σ̃[drop_nodes(ad, i)]) for i in 1:3]
end
```

```
3 plates, 5952 area nodes
capacitance matrix:
  8.5356  -1.6633  -0.6623
 -1.6633   8.0214  -2.001
 -0.6623  -2.001    8.8671
symmetry |C − Cᵀ|/|C| = 1.0e-09
```

The matrix is symmetric to 1e-9, positive on the diagonal and negative off it. A disc alone has ``C = 8``; with its
neighbours grounded its self-capacitance rises to 8.54.

![The charge density with the middle plate at potential 1, and the capacitance matrix](assets/plates-light.png)
![The charge density with the middle plate at potential 1, and the capacitance matrix](assets/plates-dark.png)

*(a)* The charge density with the ellipse at potential 1: positive on it, negative on the edges of its grounded
neighbours that face it (the color range is clipped; ``\sigma`` grows like ``d^{-1/2}`` at every edge).
*(b)* The capacitance matrix.

## Plates on a free surface

Two rigid discs of radius 1 rotate in the free surface of a fluid half-space of viscosity 1, each about its own
centre ``c_i`` with angular velocity 1 in the same sense, their centres a gap ``g`` apart. The traction ``f`` on the
plates solves

```math
\int_\Omega G(x - y)\,f(y)\,dA_y = e_z \times (x - c_i), \qquad x \in \Omega_i,
```

with ``G`` the in-plane block of the half-space Stokeslet (`Stokeslet3D()`). The torque on disc ``i`` is
``\int_{\Omega_i} (x - c_i) \times f\,dA``; one disc alone has ``16/3``, half that of a disc in an unbounded fluid.

```julia
spin(x, c) = Vec2(-(x[2] - c[2]), x[1] - c[1])          # e_z × (x − c)
nd = node_drop(ad)                                      # the disc of each node
u = [spin(x, cs[nd[i]]) for (i, x) in enumerate(ad.x)]
f̃ = deinterleave(evaluator_matrix(Evaluator(Stokeslet3D(), ad; fast = :direct)) \ interleave(u))
T = [sum(ad.w[i] * cross2(ad.x[i] - cs[d], f̃[i]) for i in drop_nodes(ad, d)) for d in 1:2]
u_off = Evaluator(Stokeslet3D(), ad; targets = off)(f̃)  # the surface velocity at points `off` the plates
```

```
one disc alone: torque 5.333335 (16/3 = 5.333333)
gap 0.10: torque per disc 5.90446, 1.1071 of one disc alone
gap 0.50: torque per disc 5.51418, 1.0339 of one disc alone
gap 4.00: torque per disc 5.33977, 1.0012 of one disc alone
```

![The torque on each disc against the gap, and the surface velocity around the rotating pair](assets/freesurface-light.png)
![The torque on each disc against the gap, and the surface velocity around the rotating pair](assets/freesurface-dark.png)

*(a)* In the gap the two surfaces move in opposite directions, so the torque on each disc rises as the gap closes.
*(b)* The surface velocity around the pair at ``g = 0.5``, with its streamlines; the discs (gray) both turn
counterclockwise. Each drags a vortex, and the two meet at a stagnation point in the gap.

## A vibrating plate

A plate in a rigid baffle (the plane ``z = 0``) vibrates normal to itself with velocity ``v\,e^{-i\omega t}``.
Rayleigh's integral gives the pressure on it (``\rho_0 c = 1``, wavenumber ``k``),

```math
p(x) = -ik \int_\Omega G(x - y)\,v(y)\,dA_y,
```

```math
G(r) = \frac{e^{ik\rho}}{2\pi\rho} = \frac{2}{4\pi\rho} + \frac{e^{ik\rho} - 1}{2\pi\rho},
```

the singular part summed by the real `Laplace3D` evaluator and the bounded remainder by a `ComplexEvaluator`. The
velocity is smooth, so both take `density = :smooth`. For a circular piston of radius ``a`` the force is checked
against the classical radiation impedance,

```math
\frac{F}{\pi a^2 v} = 1 - \frac{J_1(2ka)}{ka} - i\,\frac{H_1(2ka)}{ka},
```

with ``J_1`` the Bessel and ``H_1`` the Struve function.

```julia
function pressure(ad, k, v)
    S = Evaluator(Laplace3D(), ad; density = :smooth)
    R = ComplexEvaluator(r -> (ρ = norm(r); ρ == 0 ? im * k / 2π : (cis(k * ρ) - 1) / (2π * ρ)), ad;
                         density = :smooth)
    -im * k * (2 .* S(v) .+ R * complex.(v))
end
Z = sum(smooth_weights(ad) .* pressure(ad, k, ones(length(ad)))) / π
```

```
piston, ka = 0.5: Z = 0.119899 -0.396915i, error 4.5e-09
piston, ka = 2.0: Z = 1.033022 -0.534863i, error 6.4e-09
piston, ka = 8.0: Z = 0.988700 -0.102132i, error 3.0e-08
star, k = 8: max |p| 1.860, radiated power 1.69654 (from the surface pressure), 1.69654 (from the far field)
```

The script then takes a five-armed star at ``k = 8``. Its radiated power,
``\tfrac12\mathrm{Re}\int_\Omega p\,\bar v\,dA``, agrees with the power through the far hemisphere, computed from the
far field ``D(\theta, \phi) = \int_\Omega v\,e^{-ik\sin\theta\,(x\cos\phi + y\sin\phi)}\,dA``.

![The piston's impedance against the closed form, the pressure on a star, and its far field](assets/piston-light.png)
![The piston's impedance against the closed form, the pressure on a star, and its far field](assets/piston-dark.png)

*(a)* The piston's impedance against the closed form (dashed). *(b)* The pressure on the star at ``k = 8``.
*(c)* Its far field over the hemisphere seen from above (radius ``\sin\theta``), in dB: a main lobe along the normal
and side lobes with the star's five-fold symmetry.
