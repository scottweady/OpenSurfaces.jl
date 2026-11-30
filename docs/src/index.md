# OpenSurfaces.jl

![A domain with a hole: its mesh, the edge panels, and a potential on it](assets/gallery-light.png)
![A domain with a hole: its mesh, the edge panels, and a potential on it](assets/gallery-dark.png)

OpenSurfaces computes integrals of singular kernels over a flat open surface ``\Omega \subset \mathbb{R}^2``
(possibly with holes and several components) and over its edge ``\Gamma = \partial\Omega``,

```math
u(x) = \int_\Omega K(x - y)\,\mu(y)\,dA_y, \qquad v(x) = \int_\Gamma K(x - y)\,\nu(y)\,ds_y,
```

at mesh nodes or any points of the plane, to a set tolerance. It

- **meshes the domain** with high-order panels and a layer of edge panels whose weights carry the density's behaviour
  at the edge (``d`` the distance to ``\Gamma``): by default ``d^{-1/2}`` times a series in ``d^{1/2}``, the edge
  expansion of a first-kind solution; any other known profile ``\psi(d/\ell)`` passed as an `EdgeWeight`
  ([An edge profile](@ref)); or none, for a smooth density;
- **corrects the quadrature** near singular targets: on a panel, on its side, on ``\Gamma``, or just off it;
- **sums the rest fast** with FMM or Ewald + NUFFT;
- **builds kernels from Fourier symbols** as a standard kernel plus a tabulated smooth remainder.

The kernels are passed in, so it knows nothing of the physics behind them.

## In one call

```julia
using OpenSurfaces

# the unit disc at p = 10: boundary panels, then the boundary nodes and the area mesh
pans = discretize_curve(θ -> Vec2(cos(θ), sin(θ)), 10)
bd, ad, _ = build_mesh(pans, 10)

# the 3D Laplace single layer of a unit density on the disc: S[1] = E(r²)/π (complete elliptic integral)
S = Evaluator(Laplace3D(), ad; density=:smooth)
u = S(ones(length(ad)))    # within 8e-9 of E(r²)/π at the default tol
```

## Where to go next

- Getting started: [installation](@ref start-install), [meshes](@ref start-meshes), [evaluators and solves](@ref start-evaluators), [kernels](@ref start-kernels).
- [Method](@ref "Method overview"): how the geometry, quadrature and fast sums work, and their limits.
- Validation: the [building blocks](@ref validation-blocks), and [solves and potentials](@ref validation-solves) against exact solutions.
- [Examples](@ref): charged plates, plates on a free surface, a vibrating plate.
- [API reference](@ref) and [Code layout](@ref).
