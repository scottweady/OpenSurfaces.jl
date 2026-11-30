# [Solves and potentials](@id validation-solves)

Each script below solves or evaluates a problem with an exact solution, using the whole pipeline: mesh, corrections,
fast sums and, for the solves, a dense or iterative solver. Each prints its errors:

```
julia -t 8 --project examples/charged_disc.jl
```

The snippets are the core of each script; the numbers are its output.

![Solved edge-singular densities, their errors, convergence in p, and a kernel table](../assets/examples-light.png)
![Solved edge-singular densities, their errors, convergence in p, and a kernel table](../assets/examples-dark.png)

*(a)* The charged-disc and rigid-disc densities at p = 10 against the exact ones (dashed). *(b)* Relative error at
every node against the distance to the edge. *(c)* Convergence in p of the densities, the total charge and the drag.
*(d)* The table error of the screened kernel's remainder.

## First-kind solves

### The charged disc

`charged_disc.jl`: a conducting disc at potential 1, ``\int_\Omega \sigma(y)/(4\pi|x - y|)\,dA_y = 1``. Exact:
``\sigma = 4/(\pi\sqrt{1 - r^2})`` and capacitance ``Q = 8``.

```julia
_, ad, _ = build_mesh(discretize_curve(θ -> Vec2(cos(θ), sin(θ)), p), p)
E = Evaluator(Laplace3D(), ad; fast=:direct, tol=1e-8)     # stored (edge-weighted) density
σ̃ = evaluator_matrix(E) \ ones(length(ad))                      # dense first-kind solve
σ = σ̃ .* ad.wfac                                                 # physical density
Q = sum(ad.w .* σ̃)                                               # total charge
```

The density is within 4.8e-5, 6.8e-6 and 9.6e-7 at p = 8, 10, 12, and the charge within 1.9e-8, 8.5e-10 and 5.5e-11.

### The rigid disc

`rigid_disc.jl`: a disc translating with velocity ``e_x`` in the free surface of a fluid half-space. Exact:
``f = 8/(3\pi\sqrt{1 - r^2})\,e_x`` and drag ``16/3``.

```julia
E = Evaluator(Stokeslet3D(), ad; fast=:direct, tol=1e-8)        # a 2N × 2N operator
f̃ = deinterleave(evaluator_matrix(E) \ interleave(fill(Vec2(1, 0), N)))
F = sum(ad.w .* f̃)                                              # drag
```

The traction is within 5.4e-5, 7.4e-6 and 1.1e-6 at p = 8, 10, 12, and the drag within 1.2e-8, 5.7e-10 and 3.6e-11.

## Potentials

### Pointwise errors on an ellipse

![Pointwise errors of the single layer on an ellipse: a map, against the distance to the edge, and against tol](../assets/pointwise-light.png)
![Pointwise errors of the single layer on an ellipse: a map, against the distance to the edge, and against tol](../assets/pointwise-dark.png)

`ellipse_single_layer.jl`: the single layer of the charge density of a conducting elliptic disc (``a = 2``,
``b = 1``), whose potential is the constant ``V = b\,K(e)/2``. One evaluator covers three target sets in one fast
sum: the area nodes, ``\Gamma``, and 160 points down to 1e-6 from the edge.

```julia
σ̃ = 1 ./ ω.(ad.x) ./ ad.wfac                       # stored density, smooth up to Γ
E = Evaluator(Laplace3D(), ad; targets=(:area, :boundary, pts), bd, tol)
uA, uΓ, uP = E(σ̃)
```

The error drops with tol until it reaches a floor set by p, the resolution of the density on the panels: about
3e-6, 3e-7 and 4e-8 at p = 8, 10, 12 (1e-7 to 1e-9 on ``\Gamma``). Below that floor only a higher p helps. *(a)* The error map at p = 10: set panel by panel, largest on the interior panels next to the
edge layer. *(b)* Error against the distance to the edge. *(c)* Error against tol.

### The single layer on the disc

`single_layer_disc.jl`: the 3D Laplace single layer (an `Evaluator` of `Laplace3D`) of a unit density on the unit disc against ``E(r^2)/\pi``, at the area nodes
and on ``\Gamma`` (where it is ``1/\pi``).

```julia
S = Evaluator(Laplace3D(), ad; density=:smooth, tol)
u = S(ones(length(ad)))
EΓ = Evaluator(Laplace3D(), ad; density=:smooth, targets=bd.x, tol)
```

The error is 7.8e-9 at the area nodes and 3.2e-10 on ``\Gamma`` at the default tol, and 6e-12 at tol 1e-8.

### The 2D Stokes single layer

`stokes2d_curve.jl`: the 2D Stokes single layer on a five-armed star, where ``S[n] = 0`` on ``\Gamma`` and inside and
the interior traction of ``S[n]`` is ``n``; and on circles, where a constant density gives a known constant.

```julia
bd = BoundaryDisc(discretize_curve(θ -> (1 + 0.3cos(5θ)) * Vec2(cos(θ), sin(θ)), p; tol), p)
A = stokes2d_slp_velocity_matrix(bd; tol)                           # S on Γ
T = traction_self_matrix(bd)                                        # its interior traction on Γ
uX = Evaluator(FilmStokeslet(1.0, Inf), bd; targets=X, tol)(bd.n)   # S[n] inside
```

On the star (1020 nodes), ``S[n]`` is within 2.1e-13 on ``\Gamma`` and 6.8e-13 inside, and its traction within
6e-15 of ``n``. On the circles the error is about 5e-15.

## Kernels and geometry

### A kernel from its symbol

`screened_kernel.jl`: ``e^{-\kappa\rho}/(4\pi\rho)`` from its symbol ``1/(2\sqrt{k^2 + \kappa^2})`` on the base
`Laplace3D()`.

```julia
Δ(k) = (s = sqrt(k^2 + κ^2); -κ^2 / (2k * s * (k + s)))         # the remainder, written stably
K = SymbolKernel(k -> 1 / (2sqrt(k^2 + κ^2)); base=Laplace3D(), scale=1/κ, outputs=(:value,), remainder=Δ)
u = Evaluator(Laplace3D(), ad; density=:smooth, tol, remainder=K)(ones(length(ad)))
```

The remainder decays algebraically, so the constructor warns. The table is within 1.8e-5 of ``|\ell(0)|`` at
``\rho = 0`` and 9.4e-8 for ``\rho \ge 0.1``. ``S_\kappa[1]`` on the disc is within 6.4e-9 of a polar-ray reference
at tol 1e-6.

### Holes and several drops

`holes_and_drops.jl`: an ellipse with two holes plus a disc, discretized together and meshed.

```julia
outer, hole1, hole2 = discretize_curves([θ -> Vec2(a * cos(θ), b * sin(θ)), circ(h1, r1), circ(h2, r2)], p)
drop2 = discretize_curve(circ(c2, R), p)
bd, ad, _ = build_mesh([[outer, reverse_curve(hole1), reverse_curve(hole2)], [drop2]], p)
q = mesh_quality(ad)
```

21,800 nodes on 218 panels. The total area is exact to 3.8e-14 and the second moment of the disc to 1e-15.
