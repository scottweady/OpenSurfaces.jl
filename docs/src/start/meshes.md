# [Meshes](@id start-meshes)

## A domain and its mesh

A domain is given by its boundary, a 2π-periodic counterclockwise parametrization. `discretize_curve` cuts it into
panels of degree ``p - 1``, and `build_mesh` meshes the inside:

```julia
using OpenSurfaces

p = 10
pans = discretize_curve(θ -> Vec2(cos(θ), sin(θ)), p)       # Vector{CurvePanel}
bd, ad, info = build_mesh(pans, p)                          # BoundaryDisc, AreaDisc, details

npanels(bd), length(bd)            # 16 boundary panels, 160 nodes on Γ
npanels(ad), length(ad)            # 40 area panels, 4000 nodes
```

A hole is a clockwise curve, and several components ("drops") are a list:

```julia
outer = discretize_curve(θ -> Vec2(2cos(θ), 1.2sin(θ)), p)
hole  = reverse_curve(discretize_curve(θ -> Vec2(0.6, 0.2) + 0.5Vec2(cos(θ), sin(θ)), p))
bd, ad, _ = build_mesh(outer, p; holes = [hole])            # one drop, two curves

other = discretize_curve(θ -> Vec2(5 + cos(θ), sin(θ)), p)
bd, ad, _ = build_mesh([[outer, hole], [other]], p)         # two drops
```

Discretize curves that come close to each other together, with `discretize_curves`, so the panels facing the gap are
short enough. See [Geometry](@ref method-geometry) for the construction.

## Nodes, weights and densities

The area nodes are `ad.x`, with weights `ad.w`. On ``\Gamma`` they are `bd.x`, with weights `bd.w`, outward normals
`bd.n`, tangents `bd.τ` and curvatures `bd.κ`.

An evaluator takes an area density in one of two forms:

- **`density = :stored`** (default): the stored values ``\tilde\mu``. On the edge panels
  ``\mu = \tilde\mu\,(1 + t)^{-1/2}``, with the factor in the weights and ``\tilde\mu`` a polynomial in
  ``\sqrt{1 + t}``: ``d^{-1/2}`` times a series in ``d^{1/2}``, the edge expansion of the unknown of a first-kind
  equation. Physical values are `μ̃ .* ad.wfac` (with an edge profile, below, `point_density(ad, μ̃)`).
- **`density = :smooth`**: physical values of a density smooth up to ``\Gamma``, integrated on an unweighted copy of
  the mesh (which carries no edge profile).

`smooth_weights(ad)` gives the weights of that unweighted rule for your own integrals:
``\int_\Omega f\,dA \approx`` `sum(smooth_weights(ad) .* f)`.

## An edge profile

The default weight fits ``d^{-1/2}`` times a series in ``d^{1/2}``. For any other known edge behaviour (a
logarithmic term such as ``d^{1/2}\log d``, another exponent, a profile from a Wiener–Hopf solution), pass the
profile ``\psi(d/\ell)`` to the mesh as an `EdgeWeight`:

```julia
tc = [cos(π * (2j - 1) / 32) for j in 1:16]
ψ = ScalarEdgeWeight(1.0, 1e-3, tc, vals; c1, c2, cinf, αinf)    # vals: 16 × 20 table on geometric panels
bd, ad, _ = build_mesh(pans, p; tw = with_scale(ψ, ℓ))
```

A `ScalarEdgeWeight` multiplies every component of the density and works with any real kernel; its head exponent
`β` makes the density bounded (``\beta = 1/2``) or vanishing at ``\Gamma``. A `TangentialEdgeWeight` multiplies
only the tangential component of a vector density, so it takes tensor kernels only. `point_density(ad, μ̃)` gives
``\mu`` at the nodes.
See [Limits](@ref limits-edge-profiles).
